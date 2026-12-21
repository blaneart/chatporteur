import Foundation
import Metal

/// Live snapshot of LFRU cache behaviour.
public struct CacheMetrics: Sendable, Equatable {
    public var hits: Int = 0
    public var misses: Int = 0
    public var promotions: Int = 0
    public var evictions: Int = 0
    public var decays: Int = 0
    public var residentExperts: Int = 0
    public var slots: Int = 0

    public init() {}

    public var accesses: Int { hits + misses }
    public var hitRate: Double { accesses > 0 ? Double(hits) / Double(accesses) : 0 }

    public static func + (a: CacheMetrics, b: CacheMetrics) -> CacheMetrics {
        var r = CacheMetrics()
        r.hits = a.hits + b.hits; r.misses = a.misses + b.misses; r.promotions = a.promotions + b.promotions
        r.evictions = a.evictions + b.evictions; r.decays = a.decays + b.decays
        r.residentExperts = a.residentExperts + b.residentExperts; r.slots = a.slots + b.slots
        return r
    }
}

/// Colibri-style LFRU hot-expert tracker (bit-identical decisions to `mf_lfru_*` / `_PyLFRU`).
///
/// * score = `(heat << 8) | recency`, recency = `255 - age` (0 when age >= 255)
/// * a miss may only evict a resident whose score `s` satisfies `score(new) > s + s/4 + (4 << 8)`
///   (25% + 4-heat hysteresis); empty slots are always filled
/// * every `decayInterval` routing steps all heats are halved
/// * slots touched in the current step are pinned (never evicted within the step)
public final class LFRUExpertCache: @unchecked Sendable {
    public let numExperts: Int
    public let numSlots: Int
    public let decayInterval: Int

    public private(set) var clock: UInt32 = 1
    private var sinceDecay = 0
    public private(set) var expertToSlot: [Int32]
    public private(set) var slotToExpert: [Int32]
    public private(set) var heat: [UInt32]
    private var last: [UInt32]
    private var pin: [UInt32]
    private var metrics = CacheMetrics()

    public struct AccessResult: Sendable {
        /// Slot of each expert BEFORE this step (-1 = miss).
        public var slot: [Int32]
        /// Slot each missed expert was promoted into (-1 = not promoted).
        public var promoted: [Int32]
        /// Expert evicted by that promotion (-1 = none).
        public var evicted: [Int32]
    }

    public init(numExperts: Int, numSlots: Int, decayInterval: Int = 512) {
        self.numExperts = numExperts
        self.numSlots = numSlots
        self.decayInterval = decayInterval
        expertToSlot = Array(repeating: -1, count: numExperts)
        slotToExpert = Array(repeating: -1, count: max(numSlots, 1))
        heat = Array(repeating: 0, count: numExperts)
        last = Array(repeating: 0, count: numExperts)
        pin = Array(repeating: 0, count: max(numSlots, 1))
        metrics.slots = numSlots
    }

    @inline(__always) public static func score(heat: UInt32, last: UInt32, clock: UInt32) -> UInt64 {
        let age = clock &- last
        let rec: UInt64 = age < 255 ? UInt64(255 - age) : 0
        return (UInt64(heat) << 8) | rec
    }

    @inline(__always) public static func shouldPromote(candidate: UInt64, resident: UInt64) -> Bool {
        candidate > resident + (resident >> 2) + (4 << 8)
    }

    /// O(1) lookup.
    @inline(__always) public func slot(of expert: Int) -> Int {
        guard expert >= 0 && expert < numExperts else { return -1 }
        return Int(expertToSlot[expert])
    }

    public func expert(in slot: Int) -> Int {
        guard slot >= 0 && slot < numSlots else { return -1 }
        return Int(slotToExpert[slot])
    }

    public func decay() {
        for i in 0..<heat.count { heat[i] >>= 1 }
        metrics.decays += 1
    }

    /// Force-place expert `e` into slot `s` (warm start) with optional rank-ordered initial heat so globally hot
    /// experts stay protected while tail slots can absorb a new prompt's dominant experts during prefill.
    @discardableResult
    public func insert(expert e: Int, slot s: Int, initialHeat: UInt32 = 0) -> Int {
        let old = Int(expertToSlot[e])
        if old >= 0 { slotToExpert[old] = -1 }
        let victim = Int(slotToExpert[s])
        if victim >= 0 { expertToSlot[victim] = -1 }
        slotToExpert[s] = Int32(e)
        expertToSlot[e] = Int32(s)
        if initialHeat > 0 {
            heat[e] = max(heat[e], initialHeat)
            last[e] = clock
        }
        return victim
    }

    /// One routing step over UNIQUE expert ids (optional per-expert token `counts` weights multi-token prefill chunks;
    /// `forcePromote` bypasses the +4 hysteresis gate during prefill/topic warming so a new prompt's experts immediately
    /// claim cold tail slots while preserving higher-heat global core slots).
    public func access(_ experts: [Int], counts: [UInt32]? = nil, forcePromote: Bool = false) -> AccessResult {
        let n = experts.count
        let clk = clock
        var outSlot = [Int32](repeating: -1, count: n)
        var outProm = [Int32](repeating: -1, count: n)
        var outEvict = [Int32](repeating: -1, count: n)
        for i in 0..<n {
            let e = experts[i]
            guard e >= 0 && e < numExperts else { continue }
            let inc: UInt32 = (counts != nil && i < counts!.count) ? max(1, counts![i]) : 1
            heat[e] = min(0xFFFFFF, heat[e] &+ inc)
            last[e] = clk
            let s = expertToSlot[e]
            outSlot[i] = s
            if s >= 0 { pin[Int(s)] = clk }
        }
        for i in 0..<n {
            let e = experts[i]
            guard e >= 0 && e < numExperts else { continue }
            if outSlot[i] >= 0 { metrics.hits += 1; continue }
            metrics.misses += 1
            if numSlots == 0 { continue }
            var best = -1
            var bestScore: UInt64 = 0
            for s in 0..<numSlots {
                if pin[s] == clk { continue }
                let r = Int(slotToExpert[s])
                if r < 0 { best = s; bestScore = 0; break }
                let sc = Self.score(heat: heat[r], last: last[r], clock: clk)
                if best < 0 || sc < bestScore { best = s; bestScore = sc }
            }
            if best < 0 { continue }
            let victim = Int(slotToExpert[best])
            if victim >= 0 {
                let hs = Self.score(heat: heat[e], last: last[e], clock: clk)
                if forcePromote {
                    // During prefill/topic-warming, admit new prompt experts into cold tail slots while still
                    // protecting ultra-hot global core experts (`heat > 8x` candidate heat).
                    if heat[victim] > max(heat[e], 1) * 8 { continue }
                } else if !Self.shouldPromote(candidate: hs, resident: bestScore) {
                    continue
                }
                expertToSlot[victim] = -1
                metrics.evictions += 1
            }
            slotToExpert[best] = Int32(e)
            expertToSlot[e] = Int32(best)
            pin[best] = clk
            metrics.promotions += 1
            outProm[i] = Int32(best)
            outEvict[i] = Int32(victim)
        }
        clock = clk &+ 1
        if clock == 0 { clock = 1 }
        if decayInterval > 0 {
            sinceDecay += 1
            if sinceDecay >= decayInterval { sinceDecay = 0; decay() }
        }
        return AccessResult(slot: outSlot, promoted: outProm, evicted: outEvict)
    }

    public var snapshot: CacheMetrics {
        var m = metrics
        m.residentExperts = slotToExpert.prefix(numSlots).filter { $0 >= 0 }.count
        return m
    }
}

/// LFRU-managed streamed MoE layer: hot tier `[0, hotSlots)` in `slab` + transient cold staging slots
/// `[hotSlots, hotSlots + coldSlots)` either inline in `slab` (legacy/affine2) or in a `SharedColdSlab`
/// reused across all layers (oQh2, saving ~3.5 GiB on Flash 422B).
public final class StreamedExpertLayer: @unchecked Sendable {
    public let layerIdx: Int
    public let cache: LFRUExpertCache
    public let slab: ExpertSlab
    public let sharedColdSlab: SharedColdSlab?
    public let streamer: PreadExpertStreamer
    public let hotSlots: Int
    public let coldSlots: Int
    /// Live `[numExperts]` Int32 GPU lookup table (`expert -> hotSlot`, or `-1` if cold).
    /// Powers BOTH soft cache-aware routing (`slot >= 0`) AND zero-sync GPU-direct resident-only routing!
    public let slotLUTBuffer: MTLBuffer
    private var residentCount = 0

    public init(context: MetalContext, streamer: PreadExpertStreamer, layer: Int, hotSlots: Int, coldSlots: Int,
                decayInterval: Int = 512, sharedColdSlab: SharedColdSlab? = nil) throws {
        guard let lay = streamer.layout(layer) else { throw SafetensorsError.io("layer \(layer) not packed") }
        layerIdx = layer
        self.streamer = streamer
        self.hotSlots = min(hotSlots, lay.numExperts)
        self.sharedColdSlab = sharedColdSlab
        self.coldSlots = sharedColdSlab?.slots ?? max(coldSlots, 1)
        cache = LFRUExpertCache(numExperts: lay.numExperts, numSlots: self.hotSlots, decayInterval: decayInterval)
        let ownSlots = sharedColdSlab == nil ? (self.hotSlots + self.coldSlots) : max(1, self.hotSlots)
        slab = try ExpertSlab(context: context, layout: lay, slots: ownSlots)
        slotLUTBuffer = try context.makeBuffer(length: max(1, lay.numExperts) * 4, label: "slotlut.layer\(layer)")
        let p = slotLUTBuffer.contents().assumingMemoryBound(to: Int32.self)
        for i in 0..<lay.numExperts { p[i] = -1 }
    }

    /// True once the hot tier is populated enough for cache-aware / zero-sync routing (avoids cold-start lock-in).
    public var isCacheWarm: Bool { hotSlots > 0 && residentCount >= max(1, (hotSlots * 4) / 5) }

    public var slotLUTRef: BufferRef { BufferRef(slotLUTBuffer) }

    private func setSlotLUT(_ expert: Int, slot: Int32) {
        guard expert >= 0 && expert < cache.numExperts else { return }
        slotLUTBuffer.contents().assumingMemoryBound(to: Int32.self)[expert] = slot
    }

    /// Count of unique active experts (`scores == nil || scores[i] != 0`) NOT currently resident in the LFRU hot tier.
    public func coldMissCount(for expertIds: [Int32], scores: [Float]? = nil) -> Int {
        var seen = Set<Int>()
        var misses = 0
        for (i, raw) in expertIds.enumerated() {
            if let sc = scores, i < sc.count, sc[i] == 0 { continue }
            let e = Int(raw)
            guard e >= 0 && seen.insert(e).inserted else { continue }
            if cache.slot(of: e) < 0 { misses += 1 }
        }
        return misses
    }

    /// Plan LFRU slot assignments & NVMe `pread` jobs without executing I/O yet (enables async overlap with GPU).
    /// Zero-score slots (dynamic top-p) are skipped with zero I/O and zero cache pollution.
    public func planResolve(expertIds: [Int32], scores: [Float]? = nil, forcePromote: Bool = false) throws -> (slots: [Int32], jobs: [PreadExpertStreamer.LoadJob]) {
        var unique: [Int] = []
        var counts: [UInt32] = []
        var idxOf: [Int: Int] = [:]
        for (i, raw) in expertIds.enumerated() {
            if let sc = scores, i < sc.count, sc[i] == 0 { continue }
            let e = Int(raw)
            guard e >= 0 else { continue }
            if let ui = idxOf[e] {
                counts[ui] &+= 1
            } else {
                idxOf[e] = unique.count
                unique.append(e)
                counts.append(1)
            }
        }
        guard !unique.isEmpty else { return (Array(repeating: 0, count: expertIds.count), []) }
        let res = cache.access(unique, counts: counts, forcePromote: forcePromote)
        var mapping: [Int: Int32] = [:]
        var jobs: [PreadExpertStreamer.LoadJob] = []
        var cold = 0
        let useShared = sharedColdSlab != nil
        for (i, e) in unique.enumerated() {
            if res.slot[i] >= 0 {
                mapping[e] = res.slot[i]
            } else if res.promoted[i] >= 0 {
                let s = Int(res.promoted[i])
                mapping[e] = Int32(s)
                jobs.append(.init(expert: e, slot: s, isCold: false))
                if res.evicted[i] >= 0 {
                    setSlotLUT(Int(res.evicted[i]), slot: -1)
                } else {
                    residentCount += 1
                }
                setSlotLUT(e, slot: Int32(s))
            } else {
                guard cold < coldSlots else {
                    throw SafetensorsError.io("layer \(layerIdx): more cold misses than \(coldSlots) staging slots")
                }
                let globalSlot = hotSlots + cold
                mapping[e] = Int32(globalSlot)
                jobs.append(.init(expert: e, slot: useShared ? cold : globalSlot, isCold: useShared))
                cold += 1
            }
        }
        let mapped = expertIds.enumerated().map { (i, raw) -> Int32 in
            if let sc = scores, i < sc.count, sc[i] == 0 { return 0 }
            return raw >= 0 ? (mapping[Int(raw)] ?? 0) : 0
        }
        return (mapped, jobs)
    }

    /// Map routed expert ids to slab slots, streaming every miss synchronously.
    public func resolve(expertIds: [Int32], scores: [Float]? = nil, forcePromote: Bool = false) throws -> [Int32] {
        let (mapped, jobs) = try planResolve(expertIds: expertIds, scores: scores, forcePromote: forcePromote)
        if !jobs.isEmpty {
            try streamer.load(layer: layerIdx, jobs: jobs, hotSlab: slab, coldSlab: sharedColdSlab)
        }
        return mapped
    }

    /// Snapshot currently resident expert IDs (sorted by LFRU heat descending) for warm-cache persistence.
    public func residentExpertsByHeat() -> [Int] {
        var list: [(Int, UInt32)] = []
        for s in 0..<hotSlots {
            let e = cache.expert(in: s)
            if e >= 0 { list.append((e, cache.heat[e])) }
        }
        return list.sorted { $0.1 > $1.1 }.map(\.0)
    }

    /// Preload a list of warm expert IDs straight into the hot slab at startup (eliminates cold-start thrashing).
    public func warmLoad(experts: [Int]) throws {
        let pick = Array(experts.filter { $0 >= 0 && $0 < cache.numExperts }.prefix(hotSlots))
        guard !pick.isEmpty else { return }
        var jobs: [PreadExpertStreamer.LoadJob] = []
        var slot = 0
        for (idx, e) in pick.enumerated() {
            if cache.slot(of: e) >= 0 { continue }
            while slot < hotSlots && cache.expert(in: slot) >= 0 { slot += 1 }
            guard slot < hotSlots else { break }
            let initHeat = UInt32(max(1, 8 - (idx * 7) / max(1, pick.count - 1)))
            _ = cache.insert(expert: e, slot: slot, initialHeat: initHeat)
            setSlotLUT(e, slot: Int32(slot))
            residentCount += 1
            jobs.append(.init(expert: e, slot: slot, isCold: false))
            slot += 1
        }
        if !jobs.isEmpty {
            try streamer.load(layer: layerIdx, jobs: jobs, hotSlab: slab, coldSlab: nil)
        }
    }
}
