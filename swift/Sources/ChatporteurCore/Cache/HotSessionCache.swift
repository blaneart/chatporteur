import Foundation

/// Identifies an embedded media span (e.g. `[IMG]...[IMG_END]`) inside a prompt's token sequence so
/// `HotSessionPool` never falsely cache-hits two different images that expand to the same placeholder tokens.
public struct MediaSpan: Sendable, Codable, Equatable {
    public let position: Int
    public let count: Int
    public let digest: UInt64

    public init(position: Int, count: Int, digest: UInt64) {
        self.position = position; self.count = count; self.digest = digest
    }

    /// True iff `prefixSpans` are exactly the spans of `fullSpans` that start before `prefixLen`. The last one may end after
    /// it: a state that ends inside an image lists the whole image, so only a prompt with the same image can go on from there.
    public static func prefixMatches(_ prefixSpans: [MediaSpan], length prefixLen: Int, in fullSpans: [MediaSpan]) -> Bool {
        var idx = 0
        for s in fullSpans {
            if s.position >= prefixLen { break }
            guard idx < prefixSpans.count, prefixSpans[idx] == s else { return false }
            idx += 1
        }
        return idx == prefixSpans.count
    }
}

private final class SnapshotPageID: @unchecked Sendable {
    static let shared = SnapshotPageID()
    private let lock = NSLock()
    private var nextID: UInt64 = 1

    static func next() -> UInt64 {
        shared.next()
    }

    func next() -> UInt64 {
        lock.lock(); defer { lock.unlock() }
        let id = nextID
        nextID &+= 1
        return id
    }
}

/// Immutable append-only KV page shared by reference across prefix-related snapshots.
final class SnapshotPage: @unchecked Sendable {
    let id = SnapshotPageID.next()
    let data: Data
    /// True for full KV pages, which later snapshots of the conversation reuse. `DiskSessionStore` writes them once.
    let isShareable: Bool

    init(data: Data, isShareable: Bool = false) {
        self.data = data
        self.isShareable = isShareable
    }
}

/// Snapshot buffer payload backed by one or more immutable `SnapshotPage`s.
struct SnapshotBlob: Sendable {
    let pages: [SnapshotPage]
    let byteCount: Int

    init(data: Data) {
        if data.isEmpty {
            self.pages = []
            self.byteCount = 0
        } else {
            self.pages = [SnapshotPage(data: data)]
            self.byteCount = data.count
        }
    }

    init(pages: [SnapshotPage]) {
        self.pages = pages
        self.byteCount = pages.reduce(0) { $0 + $1.data.count }
    }

    var flatData: Data {
        if pages.isEmpty { return Data() }
        if pages.count == 1 { return pages[0].data }
        var out = Data(capacity: byteCount)
        for p in pages { out.append(p.data) }
        return out
    }
}

/// A stretch of time in which conversations may go to the disk cache.
struct DiskPeriod: Equatable, Sendable {
    /// Moves on when this engine clears its disk cache or switches it on.
    var engine: UInt64 = 0
    /// `DiskSessionStore.epoch`, which changes when any program clears the folder. Nil while the disk cache is off.
    var folder: String?
}

/// CPU copy of the engine's complete decoding state after `tokens`: GDP conv + recurrent states, MQA / DSA-indexer
/// KV rows `[0, tokens.count)`, the MTP layer's KV rows `[0, mtpPosition)`, and the final hidden rows of the tokens
/// whose MTP feed is still pending (their MTP KV entry needs the *next* token, which only the next prompt knows).
///
/// GDP recurrent states cannot be rewound, so a snapshot can only resume a prompt it is an exact strict prefix of.
public struct SessionSnapshot: Sendable {
    public enum Kind: String, Sendable { case rewind, checkpoint, session }

    public var kind: Kind
    public let tokens: [Int]
    public let mediaSpans: [MediaSpan]
    /// MTP KV rows valid for `[0, mtpPosition)`; meaningful only when `mtpAligned`.
    public let mtpPosition: Int
    /// True when the MTP KV cache tracks `tokens` (every row `< mtpPosition` fed, the rest pending in `pagedBlobs.last`).
    public let mtpAligned: Bool
    /// Engine-defined state blobs (layer order; see `MistralEngine.captureSnapshot`).
    let pagedBlobs: [SnapshotBlob]
    /// Flattened view of `pagedBlobs` for backwards compatibility and `.m5session` serialization.
    var blobs: [Data] { pagedBlobs.map(\.flatData) }
    public var lastUsed: UInt64 = 0
    /// Which period of the disk cache this state was made in. Clearing the cache or switching it on starts a new one, and
    /// nothing from an earlier period is written to disk (see `MistralEngine.saveToDisk`).
    var diskPeriod = DiskPeriod()
    /// Chat it was made for (`GenerationOptions.sessionOwner`).
    var owner: String?

    public init(kind: Kind, tokens: [Int], mediaSpans: [MediaSpan] = [], mtpPosition: Int, mtpAligned: Bool,
                blobs: [Data], lastUsed: UInt64 = 0) {
        self.kind = kind; self.tokens = tokens; self.mediaSpans = mediaSpans
        self.mtpPosition = mtpPosition; self.mtpAligned = mtpAligned
        self.pagedBlobs = blobs.map { SnapshotBlob(data: $0) }
        self.lastUsed = lastUsed
    }

    init(kind: Kind, tokens: [Int], mediaSpans: [MediaSpan] = [], mtpPosition: Int, mtpAligned: Bool,
         pagedBlobs: [SnapshotBlob], lastUsed: UInt64 = 0) {
        self.kind = kind; self.tokens = tokens; self.mediaSpans = mediaSpans
        self.mtpPosition = mtpPosition; self.mtpAligned = mtpAligned
        self.pagedBlobs = pagedBlobs
        self.lastUsed = lastUsed
    }

    public var byteCount: Int { pagedBlobs.reduce(0) { $0 + $1.byteCount } + tokens.count * 8 }
    public var pendingMTPRows: Int { mtpAligned ? tokens.count - mtpPosition : 0 }

    /// IDs of all immutable `SnapshotPage`s referenced by this snapshot.
    var sharedPageIDs: Set<UInt64> {
        var ids = Set<UInt64>()
        for b in pagedBlobs {
            for p in b.pages { ids.insert(p.id) }
        }
        return ids
    }

    /// True if this snapshot can seed `prompt` exactly: its tokens and media spans are an exact strict prefix.
    public func canResume(_ prompt: [Int], mediaSpans promptMedia: [MediaSpan] = [], requireMTP: Bool) -> Bool {
        tokens.count > 0 && tokens.count < prompt.count && (!requireMTP || mtpAligned)
            && prompt.starts(with: tokens)
            && MediaSpan.prefixMatches(mediaSpans, length: tokens.count, in: promptMedia)
    }
}

/// Counters exposed in telemetry / `GET /health`.
public struct HotSessionStats: Sendable, Equatable {
    public var sessionSlots = 0
    public var maxSessionSlots = 0
    public var checkpointSlots = 0
    public var maxCheckpointSlots = 0
    public var hasRewindSlot = false
    public var bytes = 0
    /// Tokens currently resident in the engine's live GPU state (0 = invalid / reset).
    public var liveTokens = 0
    public var liveHits = 0
    public var poolHits = 0
    public var diskHits = 0
    public var misses = 0
    /// Prompt tokens served from cache (live + pool + disk) since load.
    public var cachedTokens = 0
    public var snapshots = 0
    public var diskEnabled = false
    public var diskEntries = 0
    public var diskBytes = 0
    public var diskMaxBytes = 0

    public var hits: Int { liveHits + poolHits + diskHits }
    public var hitRate: Double { hits + misses > 0 ? Double(hits) / Double(hits + misses) : 0 }
}

/// LRU pool of CPU session snapshots: up to `maxSessionSlots` conversation snapshots (switch between chats with no
/// re-prefill), up to `maxCheckpointSlots` sparse interior prompt checkpoints (shared system prompts and long-prompt
/// milestones), plus one *rewind* slot — the state just before the last prefill chunk of the most recent prompt — so
/// Retry / Stop + resend re-prefill at most one chunk. Thread-safe (stats are read from server threads).
public final class HotSessionPool: @unchecked Sendable {
    public let maxSessionSlots: Int
    public let maxCheckpointSlots: Int
    /// RAM ceiling for all snapshots together (deduplicating shared KV pages). The snapshot just inserted is always kept.
    public let maxBytes: Int
    private let lock = NSLock()
    private var sessions: [SessionSnapshot] = []
    private var checkpoints: [SessionSnapshot] = []
    private var rewind: SessionSnapshot?
    private var clock: UInt64 = 0
    private var counters = HotSessionStats()
    private var _onEvict: ((SessionSnapshot) -> Void)?

    /// Invoked outside the pool lock whenever a `.session` or `.checkpoint` is evicted by slot cap or byte cap.
    /// Not invoked on `.rewind` replacement, same-conversation supersede, or `removeAll()`.
    public var onEvict: ((SessionSnapshot) -> Void)? {
        get { lock.lock(); defer { lock.unlock() }; return _onEvict }
        set { lock.lock(); _onEvict = newValue; lock.unlock() }
    }

    public init(maxSessionSlots: Int = 3, maxCheckpointSlots: Int = 8, maxBytes: Int = .max) {
        self.maxSessionSlots = max(0, maxSessionSlots)
        self.maxCheckpointSlots = max(0, maxCheckpointSlots)
        self.maxBytes = maxBytes
    }

    private static func kindPriority(_ kind: SessionSnapshot.Kind) -> Int {
        switch kind {
        case .session: return 2
        case .checkpoint: return 1
        case .rewind: return 0
        }
    }

    /// Insert a snapshot. A new rewind snapshot replaces the old one; a new session snapshot evicts sessions it
    /// supersedes (same or shorter prefix of the same conversation) without touching checkpoints, then the least
    /// recently used beyond capacity; a new checkpoint deduplicates exact matches and evicts oldest checkpoints.
    public func insert(_ s: SessionSnapshot) {
        var evicted: [SessionSnapshot] = []
        let callback: ((SessionSnapshot) -> Void)?
        lock.lock()
        callback = _onEvict
        var s = s
        clock += 1
        s.lastUsed = clock
        counters.snapshots += 1
        switch s.kind {
        case .rewind:
            rewind = s
        case .session:
            guard maxSessionSlots > 0 else { lock.unlock(); return }
            sessions.removeAll {
                s.tokens.starts(with: $0.tokens)
                    && MediaSpan.prefixMatches($0.mediaSpans, length: $0.tokens.count, in: s.mediaSpans)
            }
            sessions.append(s)
            while sessions.count > maxSessionSlots {
                if let d = dropOldest(from: &sessions) { evicted.append(d) }
            }
        case .checkpoint:
            guard maxCheckpointSlots > 0 else { lock.unlock(); return }
            checkpoints.removeAll { $0.tokens == s.tokens && $0.mediaSpans == s.mediaSpans }
            checkpoints.append(s)
            while checkpoints.count > maxCheckpointSlots {
                if let d = dropOldest(from: &checkpoints) { evicted.append(d) }
            }
        }
        while totalBytes > maxBytes {
            let sIdx = sessions.indices.filter { sessions[$0].lastUsed != clock }.min {
                sessions[$0].lastUsed < sessions[$1].lastUsed
            }
            let cIdx = checkpoints.indices.filter { checkpoints[$0].lastUsed != clock }.min {
                checkpoints[$0].lastUsed < checkpoints[$1].lastUsed
            }
            switch (sIdx, cIdx) {
            case (let si?, let ci?):
                if sessions[si].lastUsed <= checkpoints[ci].lastUsed {
                    evicted.append(sessions.remove(at: si))
                } else {
                    evicted.append(checkpoints.remove(at: ci))
                }
            case (let si?, nil):
                evicted.append(sessions.remove(at: si))
            case (nil, let ci?):
                evicted.append(checkpoints.remove(at: ci))
            case (nil, nil):
                break
            }
            if sIdx == nil && cIdx == nil { break }
        }
        // Only the new snapshot and the rewind slot are left: a rewind point only saves re-reading, so it goes first.
        if totalBytes > maxBytes, s.kind != .rewind { rewind = nil }
        lock.unlock()
        if let callback {
            for snap in evicted { callback(snap) }
        }
    }

    private var totalBytes: Int {
        var seen = Set<UInt64>()
        var total = 0
        func add(_ s: SessionSnapshot) {
            total += s.tokens.count * 8
            for b in s.pagedBlobs {
                for p in b.pages where seen.insert(p.id).inserted {
                    total += p.data.count
                }
            }
        }
        for s in sessions { add(s) }
        for s in checkpoints { add(s) }
        if let r = rewind { add(r) }
        return total
    }

    private func dropOldest(from list: inout [SessionSnapshot]) -> SessionSnapshot? {
        guard let i = list.indices.min(by: { list[$0].lastUsed < list[$1].lastUsed }) else { return nil }
        return list.remove(at: i)
    }

    /// The longest snapshot that is an exact strict prefix of `prompt` (ties prefer `.session` > `.checkpoint` > `.rewind`).
    /// Marks it most recently used. Pure token logic: never touches the GPU.
    public func bestMatch(for prompt: [Int], mediaSpans: [MediaSpan] = [], requireMTP: Bool) -> SessionSnapshot? {
        lock.lock(); defer { lock.unlock() }
        var best: SessionSnapshot?
        for c in sessions + checkpoints + (rewind.map { [$0] } ?? [])
            where c.canResume(prompt, mediaSpans: mediaSpans, requireMTP: requireMTP) {
            if best == nil
                || c.tokens.count > best!.tokens.count
                || (c.tokens.count == best!.tokens.count && Self.kindPriority(c.kind) > Self.kindPriority(best!.kind)) {
                best = c
            }
        }
        guard let b = best else { return nil }
        clock += 1
        switch b.kind {
        case .session:
            if let i = sessions.firstIndex(where: { $0.tokens == b.tokens && $0.mediaSpans == b.mediaSpans }) {
                sessions[i].lastUsed = clock
            }
        case .checkpoint:
            if let i = checkpoints.firstIndex(where: { $0.tokens == b.tokens && $0.mediaSpans == b.mediaSpans }) {
                checkpoints[i].lastUsed = clock
            }
        case .rewind:
            rewind?.lastUsed = clock
        }
        return b
    }

    /// Longest snapshot whose tokens and media spans are a prefix of `tokens` (including equal length),
    /// used to share immutable full KV pages during `captureSnapshot`. Does not bump LRU timestamps.
    func longestPrefixForSharing(of tokens: [Int], mediaSpans: [MediaSpan] = []) -> SessionSnapshot? {
        lock.lock(); defer { lock.unlock() }
        var best: SessionSnapshot?
        for c in sessions + checkpoints + (rewind.map { [$0] } ?? [])
            where c.tokens.count <= tokens.count
                && tokens.starts(with: c.tokens)
                && MediaSpan.prefixMatches(c.mediaSpans, length: c.tokens.count, in: mediaSpans) {
            if best == nil
                || c.tokens.count > best!.tokens.count
                || (c.tokens.count == best!.tokens.count && Self.kindPriority(c.kind) > Self.kindPriority(best!.kind)) {
                best = c
            }
        }
        return best
    }

    /// Returns the rewind snapshot if it matches `prefix` and `mediaSpans` exactly.
    func rewindSnapshot(matching prefix: ArraySlice<Int>, mediaSpans: [MediaSpan] = []) -> SessionSnapshot? {
        lock.lock(); defer { lock.unlock() }
        guard let r = rewind, r.tokens.count == prefix.count, r.tokens.elementsEqual(prefix),
              r.mediaSpans == mediaSpans else { return nil }
        return r
    }

    /// Two questions about the same document can diverge well before the rewind point. Use the previous
    /// prompt only to choose where to save a fresh state on this pass. A partial match cannot resume GDP.
    func branchCheckpoint(for prompt: [Int], after resume: Int, before lastStart: Int, scheduled: Set<Int>) -> Int? {
        let minGain = 256  // Require at least one regular Nano prefill chunk beyond a reusable checkpoint.
        guard maxCheckpointSlots > 0, lastStart - resume > minGain else { return nil }
        let previous: [Int]? = lock.withLock {
            guard let rewind, rewind.owner == nil, rewind.mediaSpans.isEmpty else { return nil }
            return rewind.tokens
        }
        guard let previous else { return nil }
        let limit = min(previous.count, lastStart, prompt.count)
        guard limit - resume > minGain else { return nil }
        var shared = 0
        while shared < limit && previous[shared] == prompt[shared] { shared += 1 }
        guard shared < limit else { return nil }  // A retry or continuation already has a rewind point.

        // Stay on a whole block so the extra stop preserves the prefill math. A scheduled checkpoint
        // inside the common prefix can already save most or all of these tokens.
        let position = shared / MistralEngine.blockRows * MistralEngine.blockRows
        let covered = max(resume, scheduled.filter { $0 <= shared }.max() ?? 0)
        return position - covered >= minGain ? position : nil
    }

    /// Token sequences currently held in session slots (MRU first), for diagnostics / tests.
    public var slotTokens: [[Int]] {
        lock.lock(); defer { lock.unlock() }
        return sessions.sorted { $0.lastUsed > $1.lastUsed }.map(\.tokens)
    }

    /// Token sequences currently held in checkpoint slots (MRU first), for diagnostics / tests.
    public var checkpointTokens: [[Int]] {
        lock.lock(); defer { lock.unlock() }
        return checkpoints.sorted { $0.lastUsed > $1.lastUsed }.map(\.tokens)
    }

    public var rewindTokens: [Int]? { lock.lock(); defer { lock.unlock() }; return rewind?.tokens }
    public var rewindMediaSpans: [MediaSpan]? { lock.lock(); defer { lock.unlock() }; return rewind?.mediaSpans }

    /// Drop everything made for one chat, without reporting it to `onEvict`.
    func remove(owner: String) {
        lock.lock(); defer { lock.unlock() }
        sessions.removeAll { $0.owner == owner }
        checkpoints.removeAll { $0.owner == owner }
        if rewind?.owner == owner { rewind = nil }
    }

    public func removeAll() {
        lock.lock(); defer { lock.unlock() }
        sessions.removeAll()
        checkpoints.removeAll()
        rewind = nil
    }

    public var stats: HotSessionStats {
        lock.lock(); defer { lock.unlock() }
        var s = counters
        s.sessionSlots = sessions.count
        s.maxSessionSlots = maxSessionSlots
        s.checkpointSlots = checkpoints.count
        s.maxCheckpointSlots = maxCheckpointSlots
        s.hasRewindSlot = rewind != nil
        s.bytes = totalBytes
        return s
    }

    func record(live: Bool = false, pool: Bool = false, disk: Bool = false, cached: Int) {
        lock.lock(); defer { lock.unlock() }
        if live { counters.liveHits += 1 }
        else if pool { counters.poolHits += 1 }
        else if disk { counters.diskHits += 1 }
        else { counters.misses += 1 }
        counters.cachedTokens += cached
    }

    func setLiveTokens(_ n: Int) { lock.lock(); counters.liveTokens = n; lock.unlock() }
}

// MARK: - `.m5session` files

public enum SessionFileError: Error, LocalizedError, CustomStringConvertible {
    case noLiveSession
    case badMagic
    case unsupportedVersion(UInt32)
    case configMismatch
    case corrupt(String)

    public var description: String {
        switch self {
        case .noLiveSession: return "no live session to save (generate first)"
        case .badMagic: return "not a .m5session file"
        case .unsupportedVersion(let v): return "unsupported .m5session version \(v)"
        case .configMismatch: return ".m5session was written by a different model / engine configuration"
        case .corrupt(let s): return ".m5session corrupt: \(s)"
        }
    }

    public var errorDescription: String? { description }
}

/// Binary layout (little endian): magic `M5SESSN\0`, u32 version, u64 config checksum, u32 flags (bit 0 = MTP aligned),
/// u64 token count, u64 MTP position, u64 blob count, u64 blob lengths..., i32 tokens..., blob bytes...
enum SessionFile {
    static let magic = Array("M5SESSN\0".utf8)
    static let version: UInt32 = 1
    static let versionWithMedia: UInt32 = 2

    static func encode(_ s: SessionSnapshot, checksum: UInt64) -> Data {
        let blobs = s.pagedBlobs.map(\.flatData)
        var d = Data(capacity: 64 + s.byteCount)
        d.append(contentsOf: magic)
        func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        let ver = s.mediaSpans.isEmpty ? version : versionWithMedia
        put(ver); put(checksum); put(UInt32(s.mtpAligned ? 1 : 0))
        put(UInt64(s.tokens.count)); put(UInt64(s.mtpPosition)); put(UInt64(blobs.count))
        if ver == versionWithMedia {
            put(UInt64(s.mediaSpans.count))
            for m in s.mediaSpans { put(UInt64(m.position)); put(UInt64(m.count)); put(m.digest) }
        }
        for b in blobs { put(UInt64(b.count)) }
        for t in s.tokens { put(Int32(t)) }
        for b in blobs { d.append(b) }
        return d
    }

    static func decode(_ d: Data, checksum: UInt64) throws -> SessionSnapshot {
        var off = 0
        func take(_ n: Int) throws -> Data {
            guard n >= 0, n <= d.count - off else { throw SessionFileError.corrupt("truncated at byte \(off)") }
            defer { off += n }
            return d.subdata(in: (d.startIndex + off)..<(d.startIndex + off + n))
        }
        func get<T: FixedWidthInteger>(_: T.Type) throws -> T {
            let b = try take(MemoryLayout<T>.size)
            return T(littleEndian: b.withUnsafeBytes { $0.loadUnaligned(as: T.self) })
        }
        func size() throws -> Int {
            guard let n = Int(exactly: try get(UInt64.self)) else { throw SessionFileError.corrupt("size at byte \(off - 8)") }
            return n
        }
        guard d.count >= magic.count, Array(try take(magic.count)) == magic else { throw SessionFileError.badMagic }
        let v = try get(UInt32.self)
        guard v == version || v == versionWithMedia else { throw SessionFileError.unsupportedVersion(v) }
        guard try get(UInt64.self) == checksum else { throw SessionFileError.configMismatch }
        let flags = try get(UInt32.self)
        let nTok = try size(), mtpPos = try size(), nBlobs = try size()
        guard nTok > 0, nTok < 1 << 28, mtpPos <= nTok, nBlobs < 1 << 16 else { throw SessionFileError.corrupt("header") }
        var mediaSpans: [MediaSpan] = []
        if v == versionWithMedia {
            let nMedia = try size()
            guard nMedia < 1 << 16 else { throw SessionFileError.corrupt("media header") }
            mediaSpans.reserveCapacity(nMedia)
            for _ in 0..<nMedia {
                let pos = try size()
                let cnt = try size()
                guard pos < 1 << 28, cnt < 1 << 28 else { throw SessionFileError.corrupt("media span") }
                let dig = try get(UInt64.self)
                mediaSpans.append(MediaSpan(position: pos, count: cnt, digest: dig))
            }
        }
        let lens = try (0..<nBlobs).map { _ in try size() }
        let tokens = try (0..<nTok).map { _ in Int(try get(Int32.self)) }
        let blobs = try lens.map { try take($0) }
        guard off == d.count else { throw SessionFileError.corrupt("\(d.count - off) trailing bytes") }
        return SessionSnapshot(kind: .session, tokens: tokens, mediaSpans: mediaSpans,
                               mtpPosition: mtpPos, mtpAligned: flags & 1 != 0, blobs: blobs)
    }

    /// FNV-1a 64.
    static func fnv1a(_ bytes: some Sequence<UInt8>, seed: UInt64 = 0xcbf2_9ce4_8422_2325) -> UInt64 {
        var h = seed
        for b in bytes { h = (h ^ UInt64(b)) &* 0x100_0000_01b3 }
        return h
    }
}
