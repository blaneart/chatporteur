import Darwin
import Foundation

/// Bounded, LRU-evicted on-disk cache of `.m5session` snapshots indexed by a lightweight `manifest.json`.
///
/// Storage layout:
/// - Directory created with POSIX mode `0700`.
/// - `<id>.m5session` files and `manifest.json` written atomically with mode `0600`.
/// - All writes execute asynchronously on a serial `.utility` queue; `bestMatch` waits only for a write it could use.
///
/// Several stores can share a folder, in one process or in several: the app and the command line use the same one by
/// default. The manifest on disk is the common truth. Every change is applied to its current content while holding a lock
/// on the folder, so stores see each other's sessions and the size limit covers all of them.
public final class DiskSessionStore: @unchecked Sendable {
    struct Entry: Codable, Equatable {
        let id: String
        let checksum: UInt64
        let kind: String
        let tokenCount: Int
        let mtpAligned: Bool
        let mediaSpans: [MediaSpan]
        let prefixDigest: UInt64
        let byteCount: Int
        var lastUsed: UInt64
    }

    private struct Manifest: Codable {
        var version: Int = DiskSessionStore.manifestVersion
        var clock: UInt64 = 0
        var entries: [Entry] = []
    }

    private struct EntryKey: Hashable {
        let checksum: UInt64
        let prefixDigest: UInt64
        let tokenCount: Int
        let mtpAligned: Bool
    }

    /// 2: checksums cover the learned weights. Version 1 entries could belong to another revision of a model.
    private static let manifestVersion = 2
    private static let manifestFilename = "manifest.json"
    private static let sessionExtension = "m5session"

    public static var defaultDirectory: URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        return caches.appendingPathComponent("Chatporteur/Sessions", isDirectory: true)
    }

    public let directory: URL
    public let maxBytes: Int

    private let lock = NSLock()
    let writeQueue = DispatchQueue(label: "chatporteur.disk-session-store", qos: .utility)
    /// The manifest as last read or written, and the file it was read from.
    private var entries: [Entry] = []
    private var manifestStamp: String?
    /// Entries used or found unreadable since the manifest was last written, uses in order.
    private var used: [String] = []
    private var unreadable = Set<String>()
    /// Valid sessions the engine can't hold.
    private var unsuitable = Set<String>()
    private var _onChange: (@Sendable () -> Void)?
    private var hits = 0
    private var inFlightKeys = Set<EntryKey>()
    private var clearGeneration: UInt64 = 0
    private var manifestWriteScheduled = false

    public init(directory: URL = DiskSessionStore.defaultDirectory, maxBytes: Int) {
        self.directory = directory
        self.maxBytes = max(0, maxBytes)
        Self.ensurePrivateDirectory(directory)
        loadAndRepairManifest()
    }

    /// Called on a background queue after the saved sessions changed.
    var onChange: (@Sendable () -> Void)? {
        get { lock.lock(); defer { lock.unlock() }; return _onChange }
        set { lock.lock(); _onChange = newValue; lock.unlock() }
    }

    /// Snapshot counts and byte usage suitable for telemetry / `GET /health`.
    public var stats: (entries: Int, bytes: Int, maxBytes: Int, hits: Int) {
        adoptManifest()
        lock.lock(); defer { lock.unlock() }
        let bytes = entries.reduce(0) { $0 + $1.byteCount }
        return (entries.count, bytes, maxBytes, hits)
    }

    /// Wait for all queued background writes and manifest updates to complete.
    public func flush() {
        writeQueue.sync {}
    }

    /// Persist a `.session` or `.checkpoint` snapshot asynchronously.
    /// Skips `.rewind`, empty token sequences, and snapshots exceeding `maxBytes`.
    public func saveAsync(_ snapshot: SessionSnapshot, checksum: UInt64) {
        guard snapshot.kind != .rewind, !snapshot.tokens.isEmpty, maxBytes > 0,
              snapshot.byteCount <= maxBytes else { return }

        let digest = Self.prefixDigest(tokens: snapshot.tokens[...], mediaSpans: snapshot.mediaSpans)
        let key = EntryKey(checksum: checksum, prefixDigest: digest,
                           tokenCount: snapshot.tokens.count, mtpAligned: snapshot.mtpAligned)

        adoptManifest()
        lock.lock()
        if let saved = entries.first(where: { Self.key(for: $0) == key }) {
            markUsedLocked(saved.id)
            lock.unlock()
            return
        }
        guard inFlightKeys.insert(key).inserted else { lock.unlock(); return }
        let generation = clearGeneration
        lock.unlock()

        let entry = Entry(id: UUID().uuidString.lowercased(), checksum: checksum, kind: snapshot.kind.rawValue,
                          tokenCount: snapshot.tokens.count, mtpAligned: snapshot.mtpAligned,
                          mediaSpans: snapshot.mediaSpans, prefixDigest: digest, byteCount: 0, lastUsed: 0)
        writeQueue.async { [self] in
            defer {
                lock.lock()
                inFlightKeys.remove(key)
                lock.unlock()
            }
            guard isCurrentGeneration(generation) else { return }
            let encoded = SessionFile.encode(snapshot, checksum: checksum)
            guard encoded.count <= maxBytes,
                  let file = try? TemporaryFile(encoded, for: fileURL(for: entry.id)) else { return }
            defer { file.discard() }
            let saved = updateManifest { m in
                guard isCurrentGeneration(generation) else { return }
                if let i = m.entries.firstIndex(where: { Self.key(for: $0) == key }) {
                    m.clock += 1
                    m.entries[i].lastUsed = m.clock
                } else if (try? file.publish()) != nil {
                    m.clock += 1
                    m.entries.append(entry.with(byteCount: encoded.count, lastUsed: m.clock))
                }
            }
            if !saved { try? FileManager.default.removeItem(at: fileURL(for: entry.id)) }
        }
    }

    /// Return the longest valid cached snapshot that is an exact strict prefix of `prompt` under `checksum` and covers
    /// more than `minimum` tokens. Only the manifest is searched; a snapshot file is opened once its entry matches.
    /// A session `accepts` turns down stays on disk for other engines, and is not offered to this one again.
    public func bestMatch(for prompt: [Int], mediaSpans: [MediaSpan] = [], checksum: UInt64,
                          requireMTP: Bool, longerThan minimum: Int = 0,
                          accepts: (SessionSnapshot) -> Bool = { _ in true }) -> SessionSnapshot? {
        guard prompt.count > minimum + 1 else { return nil }

        // Writing a large snapshot takes a while, so wait for the queue only if it holds an answer to this prompt.
        let inFlight: Set<EntryKey> = {
            lock.lock(); defer { lock.unlock() }
            return inFlightKeys
        }()
        let useful = inFlight.contains { key in
            guard key.checksum == checksum, key.tokenCount > minimum, key.tokenCount < prompt.count,
                  !requireMTP || key.mtpAligned else { return false }
            let spans = mediaSpans.filter { $0.position + $0.count <= key.tokenCount }
            return Self.prefixDigest(tokens: prompt[..<key.tokenCount], mediaSpans: spans) == key.prefixDigest
        }
        if useful { writeQueue.sync {} }
        adoptManifest()

        let candidates: [Entry] = {
            lock.lock(); defer { lock.unlock() }
            return entries
                .filter { entry in
                    entry.checksum == checksum
                        && entry.tokenCount > minimum
                        && entry.tokenCount < prompt.count
                        && (!requireMTP || entry.mtpAligned)
                        && !unsuitable.contains(entry.id)
                        && MediaSpan.prefixMatches(entry.mediaSpans, length: entry.tokenCount, in: mediaSpans)
                }
                .sorted {
                    if $0.tokenCount != $1.tokenCount { return $0.tokenCount > $1.tokenCount }
                    if Self.kindPriority($0.kind) != Self.kindPriority($1.kind) {
                        return Self.kindPriority($0.kind) > Self.kindPriority($1.kind)
                    }
                    return $0.lastUsed > $1.lastUsed
                }
        }()

        guard !candidates.isEmpty else { return nil }

        for candidate in candidates {
            let digest = Self.prefixDigest(tokens: prompt[..<candidate.tokenCount], mediaSpans: candidate.mediaSpans)
            guard digest == candidate.prefixDigest else { continue }
            let url = fileURL(for: candidate.id)
            guard let data = try? Data(contentsOf: url, options: .mappedIfSafe),
                  var snapshot = try? SessionFile.decode(data, checksum: checksum),
                  snapshot.canResume(prompt, mediaSpans: mediaSpans, requireMTP: requireMTP) else {
                removeCorruptEntry(id: candidate.id, url: url)
                continue
            }
            guard accepts(snapshot) else {
                lock.lock(); unsuitable.insert(candidate.id); lock.unlock()
                continue
            }
            snapshot.kind = SessionSnapshot.Kind(rawValue: candidate.kind) ?? .session
            recordHit(id: candidate.id)
            return snapshot
        }
        return nil
    }

    /// Wait for pending writes, remove all cached session files and manifest, and reset in-memory state.
    public func clear() {
        lock.lock()
        clearGeneration &+= 1
        lock.unlock()

        writeQueue.sync {}

        Self.clearDirectory(directory)
        lock.lock()
        entries = []
        manifestStamp = nil
        used = []
        unreadable = []
        unsuitable = []
        hits = 0
        lock.unlock()
        onChange?()
    }

    /// Inspect disk usage in `directory` without loading a `MistralEngine`.
    public static func currentUsage(directory: URL = defaultDirectory) -> (entries: Int, bytes: Int) {
        let fm = FileManager.default
        let manifestURL = directory.appendingPathComponent(manifestFilename)
        if let data = try? Data(contentsOf: manifestURL),
           let manifest = try? JSONDecoder().decode(Manifest.self, from: data),
           manifest.version == manifestVersion {
            var count = 0
            var total = 0
            for entry in manifest.entries where isSafeID(entry.id) && entry.tokenCount > 0 && entry.byteCount >= 0 {
                let url = directory.appendingPathComponent("\(entry.id).\(sessionExtension)")
                if fm.fileExists(atPath: url.path) {
                    count += 1
                    total += entry.byteCount
                }
            }
            return (count, total)
        }
        guard let urls = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey]) else {
            return (0, 0)
        }
        var count = 0
        var total = 0
        for url in urls where url.pathExtension == sessionExtension {
            if let values = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
               values.isRegularFile == true {
                count += 1
                total += values.fileSize ?? 0
            }
        }
        return (count, total)
    }

    /// Remove all `.m5session` files, `manifest.json`, and temp files inside `directory` without loading an engine.
    public static func clearDirectory(_ directory: URL = defaultDirectory) {
        withDirectoryLock(directory) { removeFiles(in: directory) }
    }

    /// Call with the folder locked. A store that is still writing a temp file then has nothing left to publish.
    private static func removeFiles(in directory: URL) {
        let fm = FileManager.default
        guard let urls = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) else { return }
        for url in urls {
            let name = url.lastPathComponent
            if url.pathExtension == sessionExtension
                || name == manifestFilename
                || (name.hasPrefix(".") && name.hasSuffix(".tmp")) {
                try? fm.removeItem(at: url)
            }
        }
    }

    /// Deterministic FNV-1a 64-bit digest of `tokens` (as little-endian `Int32`) and `mediaSpans`.
    static func prefixDigest(tokens: ArraySlice<Int>, mediaSpans: [MediaSpan]) -> UInt64 {
        var h: UInt64 = 0xcbf2_9ce4_8422_2325
        @inline(__always) func feedByte(_ b: UInt8) { h = (h ^ UInt64(b)) &* 0x100_0000_01b3 }
        @inline(__always) func feed<T: FixedWidthInteger>(_ v: T) {
            withUnsafeBytes(of: v.littleEndian) { raw in
                for b in raw { feedByte(b) }
            }
        }
        for t in tokens { feed(Int32(t)) }
        feedByte(0xff)
        feed(UInt64(mediaSpans.count))
        for m in mediaSpans {
            feed(UInt64(m.position))
            feed(UInt64(m.count))
            feed(m.digest)
        }
        return h
    }

    // MARK: Internals

    private var manifestURL: URL { directory.appendingPathComponent(Self.manifestFilename) }
    private func fileURL(for id: String) -> URL { directory.appendingPathComponent("\(id).\(Self.sessionExtension)") }

    private static func isSafeID(_ id: String) -> Bool {
        !id.isEmpty && !id.contains("/") && !id.contains("\\") && !id.contains("..")
    }

    private static func kindPriority(_ kind: String) -> Int {
        kind == SessionSnapshot.Kind.session.rawValue ? 2 : (kind == SessionSnapshot.Kind.checkpoint.rawValue ? 1 : 0)
    }

    private static func key(for e: Entry) -> EntryKey {
        EntryKey(checksum: e.checksum, prefixDigest: e.prefixDigest, tokenCount: e.tokenCount, mtpAligned: e.mtpAligned)
    }

    private func isCurrentGeneration(_ gen: UInt64) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return clearGeneration == gen
    }

    /// Run `body` while no other store, in this process or another, changes the folder. Held for milliseconds:
    /// sessions are written to temp files before taking it.
    private static func withDirectoryLock<T>(_ directory: URL, _ body: () -> T) -> T {
        let fd = Darwin.open(directory.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        defer { if fd >= 0 { Darwin.close(fd) } }   // also unlocks
        if fd >= 0 { while flock(fd, LOCK_EX) != 0 && errno == EINTR {} }
        return body()
    }

    private func readManifest() -> Manifest? {
        guard let data = try? Data(contentsOf: manifestURL),
              let m = try? JSONDecoder().decode(Manifest.self, from: data), m.version == Self.manifestVersion else { return nil }
        return m
    }

    /// Pick up what other stores saved or removed. Costs one `stat` if nothing changed.
    private func adoptManifest() {
        let stamp = FileStamp.of(path: manifestURL.path)   // before reading, so a later change is noticed next time
        lock.lock()
        let known = stamp == manifestStamp
        lock.unlock()
        guard !known else { return }
        let current = readManifest()?.entries ?? []
        lock.lock()
        entries = current.filter { !unreadable.contains($0.id) }
        manifestStamp = stamp
        lock.unlock()
    }

    /// Apply `change` and everything noted since the last write to the current manifest, then enforce the size limit.
    /// False if the manifest could not be written, which leaves the old one in place.
    @discardableResult
    private func updateManifest(_ change: (inout Manifest) -> Void = { _ in }) -> Bool {
        Self.ensurePrivateDirectory(directory)
        let written = Self.withDirectoryLock(directory) { () -> Bool in
            var m = readManifest() ?? Manifest()
            lock.lock()
            let (used, unreadable) = (self.used, self.unreadable)
            self.used = []
            lock.unlock()
            m.entries.removeAll { unreadable.contains($0.id) }
            for id in used {
                guard let i = m.entries.firstIndex(where: { $0.id == id }) else { continue }
                m.clock += 1
                m.entries[i].lastUsed = m.clock
            }
            change(&m)
            let evicted = evict(from: &m)
            guard (try? writeManifestAtomic(m)) != nil else { return false }
            for victim in evicted { try? FileManager.default.removeItem(at: fileURL(for: victim.id)) }
            adopt(m)
            return true
        }
        onChange?()
        return written
    }

    /// Call with the folder locked, after writing `m`.
    private func adopt(_ m: Manifest) {
        let stamp = FileStamp.of(path: manifestURL.path)
        lock.lock()
        entries = m.entries
        manifestStamp = stamp
        lock.unlock()
    }

    /// Drop the least recently used entries until the rest fit.
    private func evict(from m: inout Manifest) -> [Entry] {
        var evicted: [Entry] = []
        var total = m.entries.reduce(0) { $0 + $1.byteCount }
        while total > maxBytes, let i = m.entries.indices.min(by: { m.entries[$0].lastUsed < m.entries[$1].lastUsed }) {
            total -= m.entries[i].byteCount
            evicted.append(m.entries.remove(at: i))
        }
        return evicted
    }

    /// Note a use of `id`, to be written with the next manifest. Call with `lock` held.
    private func markUsedLocked(_ id: String) {
        used.removeAll { $0 == id }
        used.append(id)
        scheduleManifestWriteLocked()
    }

    private func scheduleManifestWriteLocked() {
        guard !manifestWriteScheduled else { return }
        manifestWriteScheduled = true
        let generation = clearGeneration
        writeQueue.async { [self] in
            lock.lock()
            manifestWriteScheduled = false
            let current = clearGeneration == generation
            lock.unlock()
            if current { updateManifest() }
        }
    }

    private func recordHit(id: String) {
        lock.lock(); defer { lock.unlock() }
        hits += 1
        markUsedLocked(id)
    }

    private func removeCorruptEntry(id: String, url: URL) {
        lock.lock()
        entries.removeAll { $0.id == id }
        unreadable.insert(id)
        scheduleManifestWriteLocked()
        lock.unlock()
        try? FileManager.default.removeItem(at: url)
    }

    private func writeManifestAtomic(_ manifest: Manifest) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        let file = try TemporaryFile(try enc.encode(manifest), for: manifestURL)
        defer { file.discard() }
        try file.publish()
    }

    private func loadAndRepairManifest() {
        Self.withDirectoryLock(directory) {
            let fm = FileManager.default
            var m = Manifest()
            var dirty = false
            if fm.fileExists(atPath: manifestURL.path) {
                if let loaded = readManifest() {
                    m = loaded
                } else {
                    // Corrupt or unsupported manifest: wipe everything in the cache directory cleanly.
                    Self.removeFiles(in: directory)
                    dirty = true
                }
            }

            var knownIDs = Set<String>()
            m.entries = m.entries.compactMap { e in
                guard Self.isSafeID(e.id), e.tokenCount > 0, e.byteCount >= 0,
                      e.kind != SessionSnapshot.Kind.rewind.rawValue,
                      knownIDs.insert(e.id).inserted,
                      let values = try? fileURL(for: e.id).resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                      values.isRegularFile == true else {
                    dirty = true
                    return nil
                }
                m.clock = max(m.clock, e.lastUsed)
                let actualBytes = values.fileSize ?? e.byteCount
                if actualBytes != e.byteCount { dirty = true }
                return e.with(byteCount: actualBytes, lastUsed: e.lastUsed)
            }

            // Delete orphan .m5session files and the temp files of stores that are gone.
            for url in (try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [] {
                let name = url.lastPathComponent
                if url.pathExtension == Self.sessionExtension {
                    if !knownIDs.contains(url.deletingPathExtension().lastPathComponent) { try? fm.removeItem(at: url) }
                } else if name.hasPrefix(".") && name.hasSuffix(".tmp") {
                    TemporaryFile.removeIfAbandoned(url)
                }
            }

            let evicted = evict(from: &m)
            for victim in evicted { try? fm.removeItem(at: fileURL(for: victim.id)) }
            if dirty || !evicted.isEmpty { try? writeManifestAtomic(m) }
            adopt(m)
        }
    }

    fileprivate static func ensurePrivateDirectory(_ dir: URL) {
        let fm = FileManager.default
        if !fm.fileExists(atPath: dir.path) {
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true,
                                    attributes: [.posixPermissions: 0o700])
        }
        Darwin.chmod(dir.path, 0o700)
    }
}

private extension DiskSessionStore.Entry {
    func with(byteCount: Int, lastUsed: UInt64) -> Self {
        Self(id: id, checksum: checksum, kind: kind, tokenCount: tokenCount, mtpAligned: mtpAligned, mediaSpans: mediaSpans,
             prefixDigest: prefixDigest, byteCount: byteCount, lastUsed: lastUsed)
    }
}

/// A complete `0600` file that takes its final name in one step. It stays locked until then, so a store that opens the
/// folder meanwhile can tell it from one a crash left behind.
private final class TemporaryFile {
    private let path: String
    private let target: String
    private var fd: Int32

    init(_ data: Data, for url: URL) throws {
        let folder = url.deletingLastPathComponent()
        DiskSessionStore.ensurePrivateDirectory(folder)
        target = url.path
        path = folder.appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString).tmp").path
        fd = Darwin.open(path, O_WRONLY | O_CREAT | O_TRUNC | O_EXLOCK | O_CLOEXEC, mode_t(0o600))
        guard fd >= 0 else { throw Self.lastError() }
        do {
            try data.withUnsafeBytes { raw in
                var off = 0
                while off < raw.count {
                    let n = Darwin.write(fd, raw.baseAddress! + off, raw.count - off)
                    if n < 0 && errno == EINTR { continue }
                    guard n > 0 else { throw Self.lastError() }
                    off += n
                }
            }
            _ = Darwin.fchmod(fd, mode_t(0o600))
        } catch {
            discard()
            throw error
        }
    }

    deinit { discard() }

    func publish() throws {
        guard Darwin.rename(path, target) == 0 else { throw Self.lastError() }
        close()
    }

    /// Delete the file unless it was published.
    func discard() {
        guard fd >= 0 else { return }
        _ = Darwin.unlink(path)
        close()
    }

    private func close() {
        if fd >= 0 { _ = Darwin.close(fd) }
        fd = -1
    }

    static func removeIfAbandoned(_ url: URL) {
        let fd = Darwin.open(url.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else { return }
        defer { _ = Darwin.close(fd) }
        if flock(fd, LOCK_EX | LOCK_NB) == 0 { _ = Darwin.unlink(url.path) }
    }

    private static func lastError() -> POSIXError { POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
}
