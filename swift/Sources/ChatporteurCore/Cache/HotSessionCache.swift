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

    /// True iff `prefixSpans` (covering `[0, prefixLen)`) exactly matches the media prefix of `fullSpans`
    /// and no span in `fullSpans` straddles `prefixLen`.
    public static func prefixMatches(_ prefixSpans: [MediaSpan], length prefixLen: Int, in fullSpans: [MediaSpan]) -> Bool {
        var idx = 0
        for s in fullSpans {
            if s.position >= prefixLen { break }
            if s.position + s.count > prefixLen { return false } // straddles cut boundary
            guard idx < prefixSpans.count, prefixSpans[idx] == s else { return false }
            idx += 1
        }
        return idx == prefixSpans.count
    }
}

/// CPU copy of the engine's complete decoding state after `tokens`: GDP conv + recurrent states, MQA / DSA-indexer
/// KV rows `[0, tokens.count)`, the MTP layer's KV rows `[0, mtpPosition)`, and the final hidden rows of the tokens
/// whose MTP feed is still pending (their MTP KV entry needs the *next* token, which only the next prompt knows).
///
/// GDP recurrent states cannot be rewound, so a snapshot can only resume a prompt it is an exact strict prefix of.
public struct SessionSnapshot: Sendable {
    public enum Kind: String, Sendable { case rewind, session }

    public var kind: Kind
    public let tokens: [Int]
    public let mediaSpans: [MediaSpan]
    /// MTP KV rows valid for `[0, mtpPosition)`; meaningful only when `mtpAligned`.
    public let mtpPosition: Int
    /// True when the MTP KV cache tracks `tokens` (every row `< mtpPosition` fed, the rest pending in `blobs.last`).
    public let mtpAligned: Bool
    /// Engine-defined state blobs (layer order; see `MistralEngine.captureSnapshot`).
    let blobs: [Data]
    public var lastUsed: UInt64 = 0

    public init(kind: Kind, tokens: [Int], mediaSpans: [MediaSpan] = [], mtpPosition: Int, mtpAligned: Bool,
                blobs: [Data], lastUsed: UInt64 = 0) {
        self.kind = kind; self.tokens = tokens; self.mediaSpans = mediaSpans
        self.mtpPosition = mtpPosition; self.mtpAligned = mtpAligned; self.blobs = blobs; self.lastUsed = lastUsed
    }

    public var byteCount: Int { blobs.reduce(0) { $0 + $1.count } + tokens.count * 8 }
    public var pendingMTPRows: Int { mtpAligned ? tokens.count - mtpPosition : 0 }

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
    public var hasRewindSlot = false
    public var bytes = 0
    /// Tokens currently resident in the engine's live GPU state (0 = invalid / reset).
    public var liveTokens = 0
    public var liveHits = 0
    public var poolHits = 0
    public var misses = 0
    /// Prompt tokens served from cache (live + pool) since load.
    public var cachedTokens = 0
    public var snapshots = 0

    public var hits: Int { liveHits + poolHits }
    public var hitRate: Double { hits + misses > 0 ? Double(hits) / Double(hits + misses) : 0 }
}

/// LRU pool of CPU session snapshots: up to `maxSessionSlots` conversation snapshots (switch between chats with no
/// re-prefill) plus one *rewind* slot — the state just before the last prefill chunk of the most recent prompt — so
/// Retry / Stop + resend re-prefill at most one chunk. Thread-safe (stats are read from server threads).
public final class HotSessionPool: @unchecked Sendable {
    public let maxSessionSlots: Int
    /// RAM ceiling for all snapshots together. The snapshot just inserted is always kept.
    public let maxBytes: Int
    private let lock = NSLock()
    private var sessions: [SessionSnapshot] = []
    private var rewind: SessionSnapshot?
    private var clock: UInt64 = 0
    private var counters = HotSessionStats()

    public init(maxSessionSlots: Int = 3, maxBytes: Int = .max) {
        self.maxSessionSlots = max(0, maxSessionSlots)
        self.maxBytes = maxBytes
    }

    /// Insert a snapshot. A new rewind snapshot replaces the old one; a new session snapshot evicts sessions it
    /// supersedes (same or shorter prefix of the same conversation), then the least recently used beyond capacity.
    public func insert(_ s: SessionSnapshot) {
        lock.lock(); defer { lock.unlock() }
        var s = s
        clock += 1
        s.lastUsed = clock
        counters.snapshots += 1
        switch s.kind {
        case .rewind:
            rewind = s
        case .session:
            guard maxSessionSlots > 0 else { return }
            sessions.removeAll {
                s.tokens.starts(with: $0.tokens)
                    && MediaSpan.prefixMatches($0.mediaSpans, length: $0.tokens.count, in: s.mediaSpans)
            }
            sessions.append(s)
            while sessions.count > maxSessionSlots { dropOldestSession() }
        }
        while totalBytes > maxBytes, sessions.contains(where: { $0.lastUsed != clock }) { dropOldestSession() }
        // Only the new snapshot and the rewind slot are left: a rewind point only saves re-reading, so it goes first.
        if totalBytes > maxBytes, s.kind == .session { rewind = nil }
    }

    private var totalBytes: Int { sessions.reduce(rewind?.byteCount ?? 0) { $0 + $1.byteCount } }

    private func dropOldestSession() {
        if let i = sessions.indices.min(by: { sessions[$0].lastUsed < sessions[$1].lastUsed }) { sessions.remove(at: i) }
    }

    /// The longest snapshot that is an exact strict prefix of `prompt` (ties prefer conversation snapshots). Marks it
    /// most recently used. Pure token logic: never touches the GPU.
    public func bestMatch(for prompt: [Int], mediaSpans: [MediaSpan] = [], requireMTP: Bool) -> SessionSnapshot? {
        lock.lock(); defer { lock.unlock() }
        var best: SessionSnapshot?
        for c in sessions + (rewind.map { [$0] } ?? []) where c.canResume(prompt, mediaSpans: mediaSpans, requireMTP: requireMTP) {
            if best == nil || c.tokens.count > best!.tokens.count { best = c }
        }
        guard let b = best else { return nil }
        clock += 1
        if b.kind == .session, let i = sessions.firstIndex(where: { $0.tokens == b.tokens && $0.mediaSpans == b.mediaSpans }) {
            sessions[i].lastUsed = clock
        }
        if b.kind == .rewind { rewind?.lastUsed = clock }
        return b
    }

    /// Token sequences currently held (MRU first), for diagnostics / tests.
    public var slotTokens: [[Int]] {
        lock.lock(); defer { lock.unlock() }
        return sessions.sorted { $0.lastUsed > $1.lastUsed }.map(\.tokens)
    }

    public var rewindTokens: [Int]? { lock.lock(); defer { lock.unlock() }; return rewind?.tokens }
    public var rewindMediaSpans: [MediaSpan]? { lock.lock(); defer { lock.unlock() }; return rewind?.mediaSpans }

    public func removeAll() {
        lock.lock(); defer { lock.unlock() }
        sessions.removeAll()
        rewind = nil
    }

    public var stats: HotSessionStats {
        lock.lock(); defer { lock.unlock() }
        var s = counters
        s.sessionSlots = sessions.count
        s.maxSessionSlots = maxSessionSlots
        s.hasRewindSlot = rewind != nil
        s.bytes = totalBytes
        return s
    }

    func record(live: Bool = false, pool: Bool = false, cached: Int) {
        lock.lock(); defer { lock.unlock() }
        if live { counters.liveHits += 1 } else if pool { counters.poolHits += 1 } else { counters.misses += 1 }
        counters.cachedTokens += cached
    }

    func setLiveTokens(_ n: Int) { lock.lock(); counters.liveTokens = n; lock.unlock() }
}

// MARK: - `.m5session` files

public enum SessionFileError: Error, CustomStringConvertible {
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
}

/// Binary layout (little endian): magic `M5SESSN\0`, u32 version, u64 config checksum, u32 flags (bit 0 = MTP aligned),
/// u64 token count, u64 MTP position, u64 blob count, u64 blob lengths..., i32 tokens..., blob bytes...
enum SessionFile {
    static let magic = Array("M5SESSN\0".utf8)
    static let version: UInt32 = 1
    static let versionWithMedia: UInt32 = 2

    static func encode(_ s: SessionSnapshot, checksum: UInt64) -> Data {
        var d = Data(capacity: 64 + s.byteCount)
        d.append(contentsOf: magic)
        func put<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        let ver = s.mediaSpans.isEmpty ? version : versionWithMedia
        put(ver); put(checksum); put(UInt32(s.mtpAligned ? 1 : 0))
        put(UInt64(s.tokens.count)); put(UInt64(s.mtpPosition)); put(UInt64(s.blobs.count))
        if ver == versionWithMedia {
            put(UInt64(s.mediaSpans.count))
            for m in s.mediaSpans { put(UInt64(m.position)); put(UInt64(m.count)); put(m.digest) }
        }
        for b in s.blobs { put(UInt64(b.count)) }
        for t in s.tokens { put(Int32(t)) }
        for b in s.blobs { d.append(b) }
        return d
    }

    static func decode(_ d: Data, checksum: UInt64) throws -> SessionSnapshot {
        var off = 0
        func take(_ n: Int) throws -> Data {
            guard n >= 0, off + n <= d.count else { throw SessionFileError.corrupt("truncated at byte \(off)") }
            defer { off += n }
            return d.subdata(in: (d.startIndex + off)..<(d.startIndex + off + n))
        }
        func get<T: FixedWidthInteger>(_: T.Type) throws -> T {
            let b = try take(MemoryLayout<T>.size)
            return T(littleEndian: b.withUnsafeBytes { $0.loadUnaligned(as: T.self) })
        }
        guard d.count >= magic.count, Array(try take(magic.count)) == magic else { throw SessionFileError.badMagic }
        let v = try get(UInt32.self)
        guard v == version || v == versionWithMedia else { throw SessionFileError.unsupportedVersion(v) }
        guard try get(UInt64.self) == checksum else { throw SessionFileError.configMismatch }
        let flags = try get(UInt32.self)
        let nTok = Int(try get(UInt64.self)), mtpPos = Int(try get(UInt64.self)), nBlobs = Int(try get(UInt64.self))
        guard nTok > 0, nTok < 1 << 28, mtpPos <= nTok, nBlobs < 1 << 16 else { throw SessionFileError.corrupt("header") }
        var mediaSpans: [MediaSpan] = []
        if v == versionWithMedia {
            let nMedia = Int(try get(UInt64.self))
            guard nMedia >= 0, nMedia < 1 << 16 else { throw SessionFileError.corrupt("media header") }
            mediaSpans.reserveCapacity(nMedia)
            for _ in 0..<nMedia {
                let pos = Int(try get(UInt64.self))
                let cnt = Int(try get(UInt64.self))
                let dig = try get(UInt64.self)
                mediaSpans.append(MediaSpan(position: pos, count: cnt, digest: dig))
            }
        }
        let lens = try (0..<nBlobs).map { _ in Int(try get(UInt64.self)) }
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
