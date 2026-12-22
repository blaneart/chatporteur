import Darwin
import Foundation

/// Bounded, LRU-evicted on-disk cache of session snapshots, indexed by `manifest.json`.
///
/// A conversation's attention cache only grows, so its finished pages are written once and then shared:
/// - `<id>.m5pages` holds full KV pages. Later snapshots of the conversation refer to them instead of copying them.
/// - `<id>.m5state` holds what is specific to one snapshot: tokens, recurrent states and the last, partial KV pages.
///
/// The directory has mode `0700` and every file `0600`. Writes stream page by page on a serial `.utility` queue, so
/// saving needs no extra copy of the snapshot in RAM. `bestMatch` waits only for a write it could use.
///
/// Several stores can share a folder, in one process or in several: the app and the command line use the same one by
/// default. The manifest on disk is the common truth. Every change is applied to its current content while holding a lock
/// on the folder, so stores see each other's sessions. The size limit is part of it: a folder has one limit, the one set
/// last, whichever program set it. So is its `epoch`, which lets every program notice that another one cleared the cache.
public final class DiskSessionStore: @unchecked Sendable {
    struct Entry: Codable, Equatable {
        let id: String
        let checksum: UInt64
        let kind: String
        let tokenCount: Int
        let mtpAligned: Bool
        let mediaSpans: [MediaSpan]
        let prefixDigest: UInt64
        /// Size of the `.m5state` file alone.
        let byteCount: Int
        /// `.m5pages` files this snapshot reads from.
        let segments: [String]
        /// Chats this snapshot was saved for. Empty for API clients, which have no chat to delete.
        var owners: [String]
        var lastUsed: UInt64
    }

    private struct Manifest: Codable {
        var version: Int = DiskSessionStore.manifestVersion
        /// Names the time since the folder was last cleared. A lost or deleted manifest counts as cleared too.
        var epoch = UUID().uuidString
        /// Size limit for all stores on the folder.
        var maxBytes: Int?
        var clock: UInt64 = 0
        var entries: [Entry] = []
        /// Byte size of every `.m5pages` file in use.
        var segments: [String: Int] = [:]

        var bytes: Int { entries.reduce(0) { $0 + $1.byteCount } + segments.values.reduce(0, +) }
        var fileNames: Set<String> {
            Set(entries.map { "\($0.id).\(stateExtension)" } + segments.keys.map { "\($0).\(pagesExtension)" })
        }

        mutating func use(_ i: Int, for owner: String?) {
            clock += 1
            entries[i].lastUsed = clock
            if let owner, !entries[i].owners.contains(owner) { entries[i].owners.append(owner) }
        }

        /// Forget page files no entry refers to.
        mutating func dropUnusedSegments() {
            let live = Set(entries.flatMap(\.segments))
            segments = segments.filter { live.contains($0.key) }
        }

        /// Drop the least recently used entries until the rest fit.
        mutating func evict(toFit maxBytes: Int) {
            dropUnusedSegments()
            while bytes > maxBytes, let i = entries.indices.min(by: { entries[$0].lastUsed < entries[$1].lastUsed }) {
                entries.remove(at: i)
                dropUnusedSegments()
            }
        }
    }

    private struct EntryKey: Hashable {
        let checksum: UInt64
        let prefixDigest: UInt64
        let tokenCount: Int
        let mtpAligned: Bool
    }

    /// Where one snapshot page lives: `segment` indexes `StateHeader.segments`, or is -1 for the state file itself.
    private struct PageRef: Codable {
        let segment: Int
        let offset: Int
        let length: Int
    }

    /// Start of a `.m5state` file, after the magic and its own length. The tokens and the private pages follow it.
    private struct StateHeader: Codable {
        let checksum: UInt64
        let tokenCount: Int
        let mtpPosition: Int
        let mtpAligned: Bool
        let mediaSpans: [MediaSpan]
        let segments: [String]
        let blobs: [[PageRef]]
    }

    private struct PageLocation {
        let segment: String
        let offset: Int
    }

    /// 2: checksums cover the learned weights. 3: shared page files. 4: epoch and shared size limit; checksums cover the
    /// files' change times. Other versions are deleted when a store opens.
    private static let manifestVersion = 4
    private static let manifestFilename = "manifest.json"
    private static let stateExtension = "m5state"
    private static let pagesExtension = "m5pages"
    /// Everything this cache has ever written, so clearing also removes files of older versions.
    private static let ownedExtensions: Set<String> = [stateExtension, pagesExtension, "m5session"]
    private static let stateMagic = Array("M5STATE\0".utf8)

    public static var defaultDirectory: URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        return caches.appendingPathComponent("Chatporteur/Sessions", isDirectory: true)
    }

    public let directory: URL

    private let lock = NSLock()
    let writeQueue = DispatchQueue(label: "chatporteur.disk-session-store", qos: .utility)
    // Guarded by `lock`.
    /// The folder's limit as last seen, or this store's own while the folder has none.
    private var capBytes: Int
    /// A limit set here that is not in the manifest yet.
    private var newLimit: Int?
    /// The manifest as last read or written, and the file it was read from.
    private var manifest = Manifest()
    private var manifestStamp: String?
    /// Uses of entries since the manifest was last written, in order.
    private var used: [(id: String, owner: String?)] = []
    private var unreadable = Set<String>()
    /// Valid sessions the engine can't hold.
    private var unsuitable = Set<String>()
    /// Deleted chats. Nothing is saved for them any more.
    private var forgottenOwners = Set<String>()
    /// Where the pages of snapshots saved or loaded by this store are on disk.
    private var pageLocations: [UInt64: PageLocation] = [:]
    private var _onChange: (@Sendable () -> Void)?
    private var hits = 0
    private var inFlightKeys = Set<EntryKey>()
    /// Bumped by `clear`: saves that started earlier stop at the next page and leave nothing behind.
    private var clearGeneration: UInt64 = 0
    private var manifestWriteScheduled = false

    /// Called before each attempt to publish a session, with its files written.
    var testBeforePublish: (() -> Void)?

    /// `maxBytes` becomes the limit for every store on the folder, unless `keepsSharedLimit` is set and the folder has one.
    public init(directory: URL = DiskSessionStore.defaultDirectory, maxBytes: Int, keepsSharedLimit: Bool = false) {
        self.directory = directory
        self.capBytes = max(0, maxBytes)
        Self.ensurePrivateDirectory(directory)
        loadAndRepairManifest(keepsSharedLimit: keepsSharedLimit)
    }

    private func locked<T>(_ body: () throws -> T) rethrows -> T {
        lock.lock(); defer { lock.unlock() }
        return try body()
    }

    /// The folder's size limit.
    public var maxBytes: Int {
        adoptManifest()
        return locked { capBytes }
    }

    /// Change the size limit for every store on the folder. It takes effect on disk in the background.
    public func setMaxBytes(_ bytes: Int) {
        locked {
            capBytes = max(0, bytes)
            newLimit = capBytes
            scheduleManifestWriteLocked()
        }
    }

    /// Changes when any program clears the folder. What was made under another epoch is not saved.
    var epoch: String {
        adoptManifest()
        return locked { manifest.epoch }
    }

    /// Called on a background queue after the saved sessions changed.
    var onChange: (@Sendable () -> Void)? {
        get { locked { _onChange } }
        set { locked { _onChange = newValue } }
    }

    /// Snapshot counts and byte usage suitable for telemetry / `GET /health`.
    public var stats: (entries: Int, bytes: Int, maxBytes: Int, hits: Int) {
        adoptManifest()
        return locked { (manifest.entries.count, manifest.bytes, capBytes, hits) }
    }

    /// Wait for all queued background writes and manifest updates to complete.
    public func flush() {
        writeQueue.sync {}
    }

    // MARK: Saving

    /// Persist a `.session` or `.checkpoint` snapshot asynchronously.
    /// Skips `.rewind`, empty token sequences, deleted chats, snapshots exceeding `maxBytes`, and those from before the
    /// folder was last cleared: `epoch` is the store's when the conversation was last used (nil: now).
    public func saveAsync(_ snapshot: SessionSnapshot, checksum: UInt64, epoch: String? = nil) {
        guard snapshot.kind != .rewind, !snapshot.tokens.isEmpty else { return }
        let key = EntryKey(checksum: checksum,
                           prefixDigest: Self.prefixDigest(tokens: snapshot.tokens[...], mediaSpans: snapshot.mediaSpans),
                           tokenCount: snapshot.tokens.count, mtpAligned: snapshot.mtpAligned)
        adoptManifest()
        let started: (generation: UInt64, epoch: String)? = locked {
            guard capBytes > 0, snapshot.byteCount <= capBytes, !isForgottenLocked(snapshot.owner),
                  epoch == nil || epoch == manifest.epoch else { return nil }
            if let saved = manifest.entries.first(where: { Self.key(for: $0) == key }) {
                markUsedLocked(saved.id, owner: snapshot.owner)
                return nil
            }
            return inFlightKeys.insert(key).inserted ? (clearGeneration, manifest.epoch) : nil
        }
        guard let started else { return }
        writeQueue.async { [self] in
            // Another store can delete a page file this session refers to while it is being written. The second attempt
            // then writes those pages again.
            if write(snapshot, key: key, generation: started.generation, epoch: started.epoch) == .pagesGone {
                _ = write(snapshot, key: key, generation: started.generation, epoch: started.epoch)
            }
            locked { _ = inFlightKeys.remove(key) }
        }
    }

    private enum WriteResult { case finished, pagesGone }

    private func isForgottenLocked(_ owner: String?) -> Bool { owner.map(forgottenOwners.contains) ?? false }

    private func write(_ snapshot: SessionSnapshot, key: EntryKey, generation: UInt64, epoch: String) -> WriteResult {
        let owner = snapshot.owner
        let isCancelled = { [self] in locked { clearGeneration != generation || isForgottenLocked(owner) } }
        guard !isCancelled() else { return .finished }

        // Split pages into ones already on disk, new shareable ones (one new `.m5pages` file) and private ones.
        adoptManifest()
        let known = locked { pageLocations }
        let id = UUID().uuidString.lowercased(), newSegment = UUID().uuidString.lowercased()
        var segmentNames: [String] = [], segmentIndex: [String: Int] = [:]
        var newPages: [Data] = [], newOffsets: [UInt64: Int] = [:], newBytes = 0
        var privatePages: [Data] = [], privateBytes = 0
        func index(of name: String) -> Int {
            if let i = segmentIndex[name] { return i }
            segmentNames.append(name)
            segmentIndex[name] = segmentNames.count - 1
            return segmentNames.count - 1
        }
        let blobs: [[PageRef]] = snapshot.pagedBlobs.map { blob in
            blob.pages.map { page in
                let n = page.data.count
                guard page.isShareable else {
                    privatePages.append(page.data)
                    defer { privateBytes += n }
                    return PageRef(segment: -1, offset: privateBytes, length: n)
                }
                if let at = known[page.id] { return PageRef(segment: index(of: at.segment), offset: at.offset, length: n) }
                if let at = newOffsets[page.id] { return PageRef(segment: index(of: newSegment), offset: at, length: n) }
                newPages.append(page.data)
                newOffsets[page.id] = newBytes
                defer { newBytes += n }
                return PageRef(segment: index(of: newSegment), offset: newBytes, length: n)
            }
        }
        let header = StateHeader(checksum: key.checksum, tokenCount: snapshot.tokens.count, mtpPosition: snapshot.mtpPosition,
                                 mtpAligned: snapshot.mtpAligned, mediaSpans: snapshot.mediaSpans,
                                 segments: segmentNames, blobs: blobs)
        guard let headerData = try? JSONEncoder().encode(header) else { return .finished }
        var prologue = Data(Self.stateMagic)
        withUnsafeBytes(of: UInt64(headerData.count).littleEndian) { prologue.append(contentsOf: $0) }
        prologue.append(headerData)
        for t in snapshot.tokens { withUnsafeBytes(of: Int32(t).littleEndian) { prologue.append(contentsOf: $0) } }

        let pagesURL = url(newSegment, Self.pagesExtension), stateURL = url(id, Self.stateExtension)
        var pagesFile: TemporaryFile?, stateFile: TemporaryFile?
        defer { pagesFile?.discard(); stateFile?.discard() }
        do {
            if !newPages.isEmpty { pagesFile = try TemporaryFile(newPages, for: pagesURL, isCancelled: isCancelled) }
            stateFile = try TemporaryFile([prologue] + privatePages, for: stateURL, isCancelled: isCancelled)
        } catch {
            return .finished
        }
        testBeforePublish?()

        var result = WriteResult.finished
        let written = updateManifest { m in
            // The folder is locked now, so another program can't clear it between this check and the publishing.
            guard !isCancelled(), m.epoch == epoch else { return }
            if let i = m.entries.firstIndex(where: { Self.key(for: $0) == key }) { m.use(i, for: owner); return }
            guard segmentNames.allSatisfy({ $0 == newSegment || m.segments[$0] != nil }) else { result = .pagesGone; return }
            guard (try? pagesFile?.publish()) != nil || pagesFile == nil, (try? stateFile?.publish()) != nil else {
                _ = Darwin.unlink(pagesURL.path)
                return
            }
            if !newPages.isEmpty { m.segments[newSegment] = newBytes }
            // The longer snapshot replaces earlier ones of the same conversation. Checkpoints stay: they serve branches.
            if snapshot.kind == .session { m.entries.removeAll { Self.isSuperseded($0, by: snapshot, checksum: key.checksum) } }
            m.clock += 1
            m.entries.append(Entry(id: id, checksum: key.checksum, kind: snapshot.kind.rawValue,
                                   tokenCount: snapshot.tokens.count, mtpAligned: snapshot.mtpAligned,
                                   mediaSpans: snapshot.mediaSpans, prefixDigest: key.prefixDigest,
                                   byteCount: prologue.count + privateBytes, segments: segmentNames,
                                   owners: owner.map { [$0] } ?? [], lastUsed: m.clock))
        }
        if written {
            locked {
                guard manifest.segments[newSegment] != nil else { return }
                for (page, offset) in newOffsets { pageLocations[page] = PageLocation(segment: newSegment, offset: offset) }
            }
        } else {
            _ = Darwin.unlink(pagesURL.path)
            _ = Darwin.unlink(stateURL.path)
        }
        return result
    }

    private static func isSuperseded(_ e: Entry, by s: SessionSnapshot, checksum: UInt64) -> Bool {
        e.kind == SessionSnapshot.Kind.session.rawValue && e.checksum == checksum
            && e.tokenCount < s.tokens.count && (s.mtpAligned || !e.mtpAligned)
            && e.owners.allSatisfy { $0 == s.owner }
            && MediaSpan.prefixMatches(e.mediaSpans, length: e.tokenCount, in: s.mediaSpans)
            && prefixDigest(tokens: s.tokens[..<e.tokenCount], mediaSpans: e.mediaSpans) == e.prefixDigest
    }

    // MARK: Loading

    /// Return the longest valid cached snapshot that is an exact strict prefix of `prompt` under `checksum` and covers
    /// more than `minimum` tokens. Only the manifest is searched; a snapshot's files are opened once its entry matches,
    /// and mapped, so nothing else is read from the SSD until the engine copies the pages.
    /// A session `accepts` turns down stays on disk for other engines, and is not offered to this one again.
    public func bestMatch(for prompt: [Int], mediaSpans: [MediaSpan] = [], checksum: UInt64,
                          requireMTP: Bool, longerThan minimum: Int = 0,
                          accepts: (SessionSnapshot) -> Bool = { _ in true }) -> SessionSnapshot? {
        guard prompt.count > minimum + 1 else { return nil }

        // Writing a large snapshot takes a while, so wait for the queue only if it holds an answer to this prompt.
        let useful = locked { inFlightKeys }.contains { key in
            guard key.checksum == checksum, key.tokenCount > minimum, key.tokenCount < prompt.count,
                  !requireMTP || key.mtpAligned else { return false }
            let spans = mediaSpans.filter { $0.position + $0.count <= key.tokenCount }
            return Self.prefixDigest(tokens: prompt[..<key.tokenCount], mediaSpans: spans) == key.prefixDigest
        }
        if useful { writeQueue.sync {} }
        adoptManifest()

        let candidates = locked {
            manifest.entries.filter { entry in
                entry.checksum == checksum
                    && entry.tokenCount > minimum
                    && entry.tokenCount < prompt.count
                    && (!requireMTP || entry.mtpAligned)
                    && !unsuitable.contains(entry.id)
                    && MediaSpan.prefixMatches(entry.mediaSpans, length: entry.tokenCount, in: mediaSpans)
            }
        }.sorted {
            if $0.tokenCount != $1.tokenCount { return $0.tokenCount > $1.tokenCount }
            if Self.kindPriority($0.kind) != Self.kindPriority($1.kind) {
                return Self.kindPriority($0.kind) > Self.kindPriority($1.kind)
            }
            return $0.lastUsed > $1.lastUsed
        }
        for candidate in candidates
        where Self.prefixDigest(tokens: prompt[..<candidate.tokenCount], mediaSpans: candidate.mediaSpans) == candidate.prefixDigest {
            guard let snapshot = load(candidate),
                  snapshot.canResume(prompt, mediaSpans: mediaSpans, requireMTP: requireMTP) else {
                locked {
                    unreadable.insert(candidate.id)
                    manifest.entries.removeAll { $0.id == candidate.id }
                    scheduleManifestWriteLocked()
                }
                continue
            }
            guard accepts(snapshot) else {
                locked { _ = unsuitable.insert(candidate.id) }
                continue
            }
            locked {
                hits += 1
                markUsedLocked(candidate.id, owner: nil)
            }
            return snapshot
        }
        return nil
    }

    private func load(_ entry: Entry) -> SessionSnapshot? {
        guard let state = try? Data(contentsOf: url(entry.id, Self.stateExtension), options: .mappedIfSafe) else { return nil }
        let magic = Self.stateMagic.count, headerStart = magic + 8
        guard state.count >= headerStart, Array(state.prefix(magic)) == Self.stateMagic else { return nil }
        let headerBytes = state.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(fromByteOffset: magic, as: UInt64.self)) }
        guard headerBytes <= UInt64(state.count - headerStart) else { return nil }
        let tokenStart = headerStart + Int(headerBytes)
        guard let h = try? JSONDecoder().decode(StateHeader.self, from: Data(state[headerStart..<tokenStart])),
              h.checksum == entry.checksum, h.tokenCount == entry.tokenCount, h.segments == entry.segments,
              h.mtpPosition >= 0, h.mtpPosition <= h.tokenCount, h.tokenCount <= (state.count - tokenStart) / 4 else { return nil }
        let tokens = state.withUnsafeBytes { raw in
            (0..<h.tokenCount).map { Int(Int32(littleEndian: raw.loadUnaligned(fromByteOffset: tokenStart + $0 * 4, as: Int32.self))) }
        }
        let privateStart = tokenStart + h.tokenCount * 4
        let sizes = locked { manifest.segments }
        var files: [Data] = []
        for name in h.segments {
            guard let d = try? Data(contentsOf: url(name, Self.pagesExtension), options: .mappedIfSafe),
                  sizes[name] == d.count else { return nil }
            files.append(d)
        }
        var locations: [UInt64: PageLocation] = [:]
        var blobs: [SnapshotBlob] = []
        for refs in h.blobs {
            var pages: [SnapshotPage] = []
            for r in refs {
                let shared = r.segment >= 0
                guard r.segment < files.count, r.offset >= 0, r.length >= 0 else { return nil }
                let file = shared ? files[r.segment] : state
                let base = shared ? 0 : privateStart
                guard r.offset <= file.count - base, r.length <= file.count - base - r.offset else { return nil }
                let start = file.startIndex + base + r.offset
                let page = SnapshotPage(data: file[start..<(start + r.length)], isShareable: shared)
                if shared { locations[page.id] = PageLocation(segment: h.segments[r.segment], offset: r.offset) }
                pages.append(page)
            }
            blobs.append(SnapshotBlob(pages: pages))
        }
        // Later snapshots that keep these pages can refer to the same files.
        locked { pageLocations.merge(locations.filter { manifest.segments[$0.value.segment] != nil }) { a, _ in a } }
        return SessionSnapshot(kind: SessionSnapshot.Kind(rawValue: entry.kind) ?? .session, tokens: tokens,
                               mediaSpans: h.mediaSpans, mtpPosition: h.mtpPosition, mtpAligned: h.mtpAligned, pagedBlobs: blobs)
    }

    // MARK: Deletion

    /// Delete everything saved for a chat in the background, and ignore any later or half-finished save for it.
    /// Snapshots also saved for another chat stay until that one is deleted too.
    public func forget(owner: String) {
        locked {
            forgottenOwners.insert(owner)
            manifest.entries = usableLocked(manifest.entries)
            scheduleManifestWriteLocked()
        }
    }

    /// Wait for pending writes, remove all cached session files, and reset in-memory state. The other stores on the folder,
    /// in any program, stop saving what they made before.
    public func clear() {
        locked { clearGeneration &+= 1 }
        writeQueue.sync {}
        Self.clearDirectory(directory)
        locked {
            manifest = Manifest()
            manifestStamp = nil
            pageLocations = [:]
            used = []
            unreadable = []
            unsuitable = []
            hits = 0
        }
        adoptManifest()
        onChange?()
    }

    private static func removing(_ isDeleted: (String) -> Bool, from entries: [Entry]) -> [Entry] {
        entries.compactMap { e in
            guard e.owners.contains(where: isDeleted) else { return e }
            var e = e
            e.owners.removeAll(where: isDeleted)
            return e.owners.isEmpty ? nil : e
        }
    }

    // MARK: Folder operations (no loaded engine needed)

    /// Inspect disk usage in `directory` without loading a `MistralEngine`.
    public static func currentUsage(directory: URL = defaultDirectory) -> (entries: Int, bytes: Int) {
        let files = ownedFiles(in: directory)
        let bytes = files.reduce(0) { $0 + ((try? $1.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0) }
        return (files.filter { $0.pathExtension != pagesExtension }.count, bytes)
    }

    /// Remove every file this cache wrote to `directory`, temp files included. All that stays is a manifest without
    /// sessions. Its new epoch keeps programs that still have earlier conversations in RAM from saving them again.
    public static func clearDirectory(_ directory: URL = defaultDirectory) {
        guard FileManager.default.fileExists(atPath: directory.path) else { return }
        withDirectoryLock(directory) {
            var m = Manifest()
            m.maxBytes = readManifest(in: directory)?.maxBytes
            // Delete first: on a full disk there is no room for the new manifest until then, and a missing one also
            // counts as a new epoch.
            removeFiles(in: directory)
            _ = replace([], with: m, in: directory)
        }
    }

    /// The size limit all stores on `directory` keep to. Nil if none was set yet.
    public static func sharedLimit(in directory: URL = defaultDirectory) -> Int? { readManifest(in: directory)?.maxBytes }

    /// Change the size limit of an existing cache folder. Stores that are open on it notice.
    public static func setSharedLimit(_ maxBytes: Int, in directory: URL = defaultDirectory) {
        guard FileManager.default.fileExists(atPath: directory.path) else { return }
        withDirectoryLock(directory) {
            var m = readManifest(in: directory) ?? Manifest()
            let files = m.fileNames
            m.maxBytes = max(0, maxBytes)
            m.evict(toFit: max(0, maxBytes))
            _ = replace(files, with: m, in: directory)
        }
    }

    /// Delete what was saved for chats that `isDeleted`. Stores that are open on the folder notice.
    public static func removeOwners(in directory: URL = defaultDirectory, where isDeleted: (String) -> Bool) {
        withDirectoryLock(directory) {
            guard let old = readManifest(in: directory) else { return }
            var m = old
            m.entries = removing(isDeleted, from: m.entries)
            guard m.entries != old.entries else { return }
            m.dropUnusedSegments()
            _ = replace(old.fileNames, with: m, in: directory)
        }
    }

    private static func ownedFiles(in directory: URL) -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.fileSizeKey])) ?? [])
            .filter { ownedExtensions.contains($0.pathExtension) }
    }

    /// Call with the folder locked. A store that is still writing a temp file then has nothing left to publish.
    private static func removeFiles(in directory: URL) {
        for url in (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        where ownedExtensions.contains(url.pathExtension) || url.lastPathComponent == manifestFilename || isTemporary(url) {
            _ = Darwin.unlink(url.path)
        }
    }

    private static func isTemporary(_ url: URL) -> Bool {
        url.lastPathComponent.hasPrefix(".") && url.pathExtension == "tmp"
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

    private func url(_ id: String, _ ext: String) -> URL { directory.appendingPathComponent("\(id).\(ext)") }

    private static func isSafeID(_ id: String) -> Bool {
        !id.isEmpty && !id.contains("/") && !id.contains("\\") && !id.contains("..")
    }

    private static func kindPriority(_ kind: String) -> Int {
        kind == SessionSnapshot.Kind.session.rawValue ? 2 : (kind == SessionSnapshot.Kind.checkpoint.rawValue ? 1 : 0)
    }

    private static func key(for e: Entry) -> EntryKey {
        EntryKey(checksum: e.checksum, prefixDigest: e.prefixDigest, tokenCount: e.tokenCount, mtpAligned: e.mtpAligned)
    }

    /// Run `body` while no other store, in this process or another, changes the folder. Held for milliseconds:
    /// sessions are written to temp files before taking it.
    private static func withDirectoryLock<T>(_ directory: URL, _ body: () -> T) -> T {
        let fd = Darwin.open(directory.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        defer { if fd >= 0 { Darwin.close(fd) } }   // also unlocks
        if fd >= 0 { while flock(fd, LOCK_EX) != 0 && errno == EINTR {} }
        return body()
    }

    private static func manifestURL(in directory: URL) -> URL { directory.appendingPathComponent(manifestFilename) }

    private static func readManifest(in directory: URL) -> Manifest? {
        guard let data = try? Data(contentsOf: manifestURL(in: directory)),
              let m = try? JSONDecoder().decode(Manifest.self, from: data), m.version == manifestVersion else { return nil }
        return m
    }

    /// Call with the folder locked. Write `m`, then delete those of `files` it doesn't refer to.
    /// False if it could not be written, which leaves the old manifest and its files in place.
    private static func replace(_ files: Set<String>, with m: Manifest, in directory: URL) -> Bool {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        guard let data = try? enc.encode(m), let file = try? TemporaryFile([data], for: manifestURL(in: directory)) else { return false }
        defer { file.discard() }
        guard (try? file.publish()) != nil else { return false }
        for name in files.subtracting(m.fileNames) { _ = Darwin.unlink(directory.appendingPathComponent(name).path) }
        return true
    }

    /// Entries without the ones found unreadable and those of deleted chats.
    private func usableLocked(_ entries: [Entry]) -> [Entry] {
        Self.removing(forgottenOwners.contains, from: entries.filter { !unreadable.contains($0.id) })
    }

    private func adoptLocked(_ m: Manifest, stamp: String?) {
        manifest = m
        if let shared = m.maxBytes, newLimit == nil { capBytes = shared }
        manifest.entries = usableLocked(m.entries)
        manifestStamp = stamp
        pageLocations = pageLocations.filter { m.segments[$0.value.segment] != nil }
    }

    /// Pick up what other stores saved or removed. Costs one `stat` if nothing changed.
    private func adoptManifest() {
        let stamp = FileStamp.of(path: Self.manifestURL(in: directory).path)   // before reading, so a later change is noticed
        guard locked({ stamp != manifestStamp }) else { return }
        if let current = Self.readManifest(in: directory) {
            locked { adoptLocked(current, stamp: stamp) }
        } else if !writeManifest() {
            // Someone deleted the manifest, and no new epoch could be written for the other stores to see.
            locked { adoptLocked(Manifest(), stamp: stamp) }
        }
    }

    /// Apply `change` and everything noted since the last write to the current manifest, then enforce the size limit.
    /// False if the manifest could not be written, which leaves the old one in place.
    @discardableResult
    private func updateManifest(_ change: (inout Manifest) -> Void = { _ in }) -> Bool {
        let written = writeManifest(change)
        onChange?()
        return written
    }

    /// `updateManifest` without telling `onChange`, for callers that may hold locks its handler needs.
    private func writeManifest(_ change: (inout Manifest) -> Void = { _ in }) -> Bool {
        Self.ensurePrivateDirectory(directory)
        return Self.withDirectoryLock(directory) { () -> Bool in
            var m = Self.readManifest(in: directory) ?? Manifest()
            var files = m.fileNames
            locked {
                m.entries = usableLocked(m.entries)
                for (id, owner) in used {
                    if let i = m.entries.firstIndex(where: { $0.id == id }) { m.use(i, for: owner) }
                }
                used = []
                if newLimit != nil || m.maxBytes == nil { m.maxBytes = capBytes }
            }
            change(&m)
            files.formUnion(m.fileNames)
            m.evict(toFit: m.maxBytes ?? 0)
            guard Self.replace(files, with: m, in: directory) else { return false }
            let stamp = FileStamp.of(path: Self.manifestURL(in: directory).path)
            locked {
                if newLimit == m.maxBytes { newLimit = nil }
                adoptLocked(m, stamp: stamp)
            }
            return true
        }
    }

    /// Note a use of `id`, to be written with the next manifest.
    private func markUsedLocked(_ id: String, owner: String?) {
        if owner == nil { used.removeAll { $0.id == id && $0.owner == nil } }
        used.append((id, owner))
        scheduleManifestWriteLocked()
    }

    private func scheduleManifestWriteLocked() {
        guard !manifestWriteScheduled else { return }
        manifestWriteScheduled = true
        writeQueue.async { [self] in
            locked { manifestWriteScheduled = false }
            updateManifest()
        }
    }

    private func loadAndRepairManifest(keepsSharedLimit: Bool) {
        Self.withDirectoryLock(directory) {
            let manifestPath = Self.manifestURL(in: directory).path
            var m = Manifest()
            var dirty = true
            if let loaded = Self.readManifest(in: directory) {
                m = loaded
                dirty = false
            } else if FileManager.default.fileExists(atPath: manifestPath) {
                // Corrupt or unsupported manifest: wipe everything in the cache directory cleanly.
                Self.removeFiles(in: directory)
            }
            let old = m
            let limit = locked { () -> Int in
                if keepsSharedLimit, let shared = m.maxBytes, shared > 0 { capBytes = shared }
                return capBytes
            }
            m.maxBytes = limit
            func size(_ url: URL) -> Int? {
                guard let v = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]), v.isRegularFile == true else { return nil }
                return v.fileSize
            }
            m.segments = m.segments.filter { Self.isSafeID($0.key) && size(url($0.key, Self.pagesExtension)) == $0.value }
            var seen = Set<String>()
            m.entries = m.entries.filter { e in
                Self.isSafeID(e.id) && e.tokenCount > 0 && e.kind != SessionSnapshot.Kind.rewind.rawValue
                    && size(url(e.id, Self.stateExtension)) == e.byteCount
                    && e.segments.allSatisfy { m.segments[$0] != nil } && seen.insert(e.id).inserted
            }
            m.clock = m.entries.reduce(m.clock) { max($0, $1.lastUsed) }
            m.evict(toFit: limit)
            if dirty || m.entries != old.entries || m.segments != old.segments || m.clock != old.clock || m.maxBytes != old.maxBytes {
                _ = Self.replace([], with: m, in: directory)
            }

            // Delete files nothing refers to and the temp files of stores that are gone.
            let live = m.fileNames
            for url in Self.ownedFiles(in: directory) where !live.contains(url.lastPathComponent) { _ = Darwin.unlink(url.path) }
            for url in (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
            where Self.isTemporary(url) { TemporaryFile.removeIfAbandoned(url) }
            let stamp = FileStamp.of(path: manifestPath)
            locked { adoptLocked(m, stamp: stamp) }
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

/// A complete `0600` file that takes its final name in one step. It stays locked until then, so a store that opens the
/// folder meanwhile can tell it from one a crash left behind.
private final class TemporaryFile {
    private let path: String
    private let target: String
    private var fd: Int32

    /// Streams `parts` to disk. Throws `CancellationError` if `isCancelled` turns true between two of them.
    init(_ parts: [Data], for url: URL, isCancelled: () -> Bool = { false }) throws {
        let folder = url.deletingLastPathComponent()
        DiskSessionStore.ensurePrivateDirectory(folder)
        target = url.path
        path = folder.appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString).tmp").path
        fd = Darwin.open(path, O_WRONLY | O_CREAT | O_TRUNC | O_EXLOCK | O_CLOEXEC, mode_t(0o600))
        guard fd >= 0 else { throw Self.lastError() }
        do {
            _ = fcntl(fd, F_NOCACHE, 1)   // a large save must not push model weights out of memory
            for part in parts {
                if isCancelled() { throw CancellationError() }
                try part.withUnsafeBytes { raw in
                    var off = 0
                    while off < raw.count {
                        let n = Darwin.write(fd, raw.baseAddress! + off, raw.count - off)
                        if n < 0 && errno == EINTR { continue }
                        guard n > 0 else { throw Self.lastError() }
                        off += n
                    }
                }
            }
            guard fsync(fd) == 0 else { throw Self.lastError() }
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
