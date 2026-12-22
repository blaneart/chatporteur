import Darwin
import Foundation

/// Bounded, LRU-evicted on-disk cache of `.m5session` snapshots indexed by a lightweight `manifest.json`.
///
/// Storage layout:
/// - Directory created with POSIX mode `0700`.
/// - `<id>.m5session` files and `manifest.json` written atomically with mode `0600`.
/// - All writes execute asynchronously on a serial `.utility` queue; `bestMatch` waits only when writes are in flight.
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

    private static let manifestVersion = 1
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
    private let writeQueue = DispatchQueue(label: "chatporteur.disk-session-store", qos: .utility)
    private var entries: [Entry] = []
    private var clock: UInt64 = 0
    private var hits = 0
    private var pendingWrites = 0
    private var inFlightKeys = Set<EntryKey>()
    private var clearGeneration: UInt64 = 0
    private var manifestWriteScheduled = false

    public init(directory: URL = DiskSessionStore.defaultDirectory, maxBytes: Int) {
        self.directory = directory
        self.maxBytes = max(0, maxBytes)
        Self.ensurePrivateDirectory(directory)
        loadAndRepairManifest()
    }

    /// Snapshot counts and byte usage suitable for telemetry / `GET /health`.
    public var stats: (entries: Int, bytes: Int, maxBytes: Int, hits: Int) {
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

        var shouldSchedule = false
        let generation: UInt64

        lock.lock()
        if let idx = entries.firstIndex(where: { Self.key(for: $0) == key }) {
            clock &+= 1
            entries[idx].lastUsed = clock
            if !manifestWriteScheduled {
                manifestWriteScheduled = true
                shouldSchedule = true
            }
            lock.unlock()
            if shouldSchedule { scheduleManifestWrite() }
            return
        }
        if inFlightKeys.contains(key) {
            lock.unlock()
            return
        }
        inFlightKeys.insert(key)
        pendingWrites += 1
        generation = clearGeneration
        lock.unlock()

        let kindRaw = snapshot.kind.rawValue
        let tokenCount = snapshot.tokens.count
        let mtpAligned = snapshot.mtpAligned
        let mediaSpans = snapshot.mediaSpans

        writeQueue.async { [self] in
            defer {
                lock.lock()
                inFlightKeys.remove(key)
                pendingWrites = max(0, pendingWrites - 1)
                lock.unlock()
            }

            guard isCurrentGeneration(generation) else { return }
            let encoded = SessionFile.encode(snapshot, checksum: checksum)
            guard encoded.count <= maxBytes else { return }

            // Re-check deduplication in case an equivalent entry committed before us.
            lock.lock()
            guard clearGeneration == generation else { lock.unlock(); return }
            if let idx = entries.firstIndex(where: { Self.key(for: $0) == key }) {
                clock &+= 1
                entries[idx].lastUsed = clock
                let m = makeManifestLocked()
                lock.unlock()
                try? writeManifestAtomic(m)
                return
            }
            lock.unlock()

            let id = UUID().uuidString.lowercased()
            let url = fileURL(for: id)
            do {
                try Self.writeFileAtomic(encoded, to: url)
            } catch {
                return
            }

            var toDelete: [URL] = []
            let manifestCopy: Manifest
            lock.lock()
            guard clearGeneration == generation else {
                lock.unlock()
                try? FileManager.default.removeItem(at: url)
                return
            }
            clock &+= 1
            entries.append(Entry(id: id, checksum: checksum, kind: kindRaw, tokenCount: tokenCount,
                                 mtpAligned: mtpAligned, mediaSpans: mediaSpans,
                                 prefixDigest: digest, byteCount: encoded.count, lastUsed: clock))
            while totalBytesLocked() > maxBytes,
                  let victimIdx = entries.indices.min(by: { entries[$0].lastUsed < entries[$1].lastUsed }) {
                let victim = entries.remove(at: victimIdx)
                toDelete.append(fileURL(for: victim.id))
            }
            manifestCopy = makeManifestLocked()
            lock.unlock()

            let fm = FileManager.default
            for victimURL in toDelete {
                try? fm.removeItem(at: victimURL)
            }
            try? writeManifestAtomic(manifestCopy)
        }
    }

    /// Return the longest valid cached snapshot that is an exact strict prefix of `prompt` under `checksum`.
    public func bestMatch(for prompt: [Int], mediaSpans: [MediaSpan] = [], checksum: UInt64,
                          requireMTP: Bool) -> SessionSnapshot? {
        guard prompt.count > 1 else { return nil }

        // Drain queued writes only when something is in flight so steady-state misses stay fast.
        let needsDrain: Bool = {
            lock.lock(); defer { lock.unlock() }
            return pendingWrites > 0
        }()
        if needsDrain { writeQueue.sync {} }

        let candidates: [Entry] = {
            lock.lock(); defer { lock.unlock() }
            return entries
                .filter { entry in
                    entry.checksum == checksum
                        && entry.tokenCount > 0
                        && entry.tokenCount < prompt.count
                        && (!requireMTP || entry.mtpAligned)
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

        lock.lock()
        entries.removeAll()
        clock = 0
        hits = 0
        manifestWriteScheduled = false
        lock.unlock()

        Self.clearDirectory(directory)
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

    private func totalBytesLocked() -> Int {
        entries.reduce(0) { $0 + $1.byteCount }
    }

    private func makeManifestLocked() -> Manifest {
        Manifest(version: Self.manifestVersion, clock: clock, entries: entries)
    }

    private func isCurrentGeneration(_ gen: UInt64) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return clearGeneration == gen
    }

    private func scheduleManifestWrite() {
        lock.lock()
        let generation = clearGeneration
        lock.unlock()

        writeQueue.async { [self] in
            let manifestCopy: Manifest?
            lock.lock()
            manifestWriteScheduled = false
            guard clearGeneration == generation else { lock.unlock(); return }
            manifestCopy = makeManifestLocked()
            lock.unlock()
            if let manifestCopy {
                try? writeManifestAtomic(manifestCopy)
            }
        }
    }

    private func recordHit(id: String) {
        var shouldSchedule = false
        lock.lock()
        if let idx = entries.firstIndex(where: { $0.id == id }) {
            clock &+= 1
            entries[idx].lastUsed = clock
            hits += 1
            if !manifestWriteScheduled {
                manifestWriteScheduled = true
                shouldSchedule = true
            }
        }
        lock.unlock()
        if shouldSchedule { scheduleManifestWrite() }
    }

    private func removeCorruptEntry(id: String, url: URL) {
        var shouldSchedule = false
        lock.lock()
        let before = entries.count
        entries.removeAll { $0.id == id }
        if entries.count != before && !manifestWriteScheduled {
            manifestWriteScheduled = true
            shouldSchedule = true
        }
        lock.unlock()
        try? FileManager.default.removeItem(at: url)
        if shouldSchedule { scheduleManifestWrite() }
    }

    private func writeManifestAtomic(_ manifest: Manifest) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        let data = try enc.encode(manifest)
        try Self.writeFileAtomic(data, to: manifestURL)
    }

    private func loadAndRepairManifest() {
        let fm = FileManager.default
        var dirty = false
        var loaded: Manifest?

        if fm.fileExists(atPath: manifestURL.path) {
            if let data = try? Data(contentsOf: manifestURL),
               let m = try? JSONDecoder().decode(Manifest.self, from: data),
               m.version == Self.manifestVersion {
                loaded = m
            } else {
                // Corrupt or unsupported manifest: wipe everything in the cache directory cleanly.
                Self.clearDirectory(directory)
                entries = []
                clock = 0
                try? writeManifestAtomic(Manifest())
                return
            }
        }

        var validEntries: [Entry] = []
        var knownIDs = Set<String>()
        var maxLastUsed: UInt64 = 0

        if let loaded {
            clock = loaded.clock
            for e in loaded.entries {
                guard Self.isSafeID(e.id), e.tokenCount > 0, e.byteCount >= 0,
                      e.kind != SessionSnapshot.Kind.rewind.rawValue,
                      knownIDs.insert(e.id).inserted else {
                    dirty = true
                    continue
                }
                let url = fileURL(for: e.id)
                guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                      values.isRegularFile == true else {
                    dirty = true
                    continue
                }
                let actualBytes = values.fileSize ?? e.byteCount
                let fixed = (actualBytes == e.byteCount) ? e : Entry(
                    id: e.id, checksum: e.checksum, kind: e.kind, tokenCount: e.tokenCount,
                    mtpAligned: e.mtpAligned, mediaSpans: e.mediaSpans, prefixDigest: e.prefixDigest,
                    byteCount: actualBytes, lastUsed: e.lastUsed)
                if actualBytes != e.byteCount { dirty = true }
                maxLastUsed = max(maxLastUsed, fixed.lastUsed)
                validEntries.append(fixed)
            }
        }
        clock = max(clock, maxLastUsed)

        // Delete orphan .m5session files and stale temp files.
        if let urls = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) {
            for url in urls {
                let name = url.lastPathComponent
                if url.pathExtension == Self.sessionExtension {
                    let stem = url.deletingPathExtension().lastPathComponent
                    if !knownIDs.contains(stem) {
                        try? fm.removeItem(at: url)
                    }
                } else if name.hasPrefix(".") && name.hasSuffix(".tmp") {
                    try? fm.removeItem(at: url)
                }
            }
        }

        entries = validEntries
        while totalBytesLocked() > maxBytes,
              let victimIdx = entries.indices.min(by: { entries[$0].lastUsed < entries[$1].lastUsed }) {
            let victim = entries.remove(at: victimIdx)
            try? fm.removeItem(at: fileURL(for: victim.id))
            dirty = true
        }

        if dirty {
            try? writeManifestAtomic(makeManifestLocked())
        }
    }

    private static func ensurePrivateDirectory(_ dir: URL) {
        let fm = FileManager.default
        if !fm.fileExists(atPath: dir.path) {
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true,
                                    attributes: [.posixPermissions: 0o700])
        }
        Darwin.chmod(dir.path, 0o700)
    }

    /// Write `data` to a `0600` temp file in the same directory and atomically rename into place.
    private static func writeFileAtomic(_ data: Data, to url: URL) throws {
        ensurePrivateDirectory(url.deletingLastPathComponent())
        let tmpURL = url.deletingLastPathComponent()
            .appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString).tmp")
        let fd = Darwin.open(tmpURL.path, O_WRONLY | O_CREAT | O_TRUNC, mode_t(0o600))
        guard fd >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        let writeError: Error? = data.withUnsafeBytes { raw -> Error? in
            guard let base = raw.baseAddress, raw.count > 0 else { return nil }
            var off = 0
            while off < raw.count {
                let n = Darwin.write(fd, base.advanced(by: off), raw.count - off)
                if n < 0 {
                    if errno == EINTR { continue }
                    return POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
                off += n
            }
            return nil
        }
        _ = Darwin.fchmod(fd, mode_t(0o600))
        let closeRC = Darwin.close(fd)
        if let writeError {
            _ = Darwin.unlink(tmpURL.path)
            throw writeError
        }
        if closeRC != 0 {
            let err = POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            _ = Darwin.unlink(tmpURL.path)
            throw err
        }
        if Darwin.rename(tmpURL.path, url.path) != 0 {
            let err = POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            _ = Darwin.unlink(tmpURL.path)
            throw err
        }
    }
}
