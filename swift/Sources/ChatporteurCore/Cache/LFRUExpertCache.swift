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

    public static func - (a: CacheMetrics, b: CacheMetrics) -> CacheMetrics {
        var r = CacheMetrics()
        r.hits = a.hits - b.hits; r.misses = a.misses - b.misses; r.promotions = a.promotions - b.promotions
        r.evictions = a.evictions - b.evictions; r.decays = a.decays - b.decays
        r.residentExperts = a.residentExperts; r.slots = a.slots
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

    /// Keep true top-k tail experts if resident or already requested by earlier rows.
    /// Never change an earlier token's routing based on later prompt or draft tokens.
    func retainAvailableExperts(ids: [Int32], scores: inout [Float], topK: Int, floor: Int, normalize: Bool) {
        guard floor > 0, floor < topK else { return }
        var requested = Set<Int32>()
        for start in stride(from: 0, to: ids.count, by: topK) {
            var total: Float = 0, kept: Float = 0
            for i in start..<(start + topK) where scores[i] != 0 {
                total += scores[i]
                if i < start + floor {
                    requested.insert(ids[i])
                } else if slot(of: Int(ids[i])) < 0 && !requested.contains(ids[i]) {
                    scores[i] = 0
                }
                kept += scores[i]
            }
            if normalize && kept > 0 && kept != total {
                let factor = total / kept
                for i in start..<(start + topK) { scores[i] *= factor }
            }
        }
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

    /// Empty slot `s` because its contents are unknown. Returns the expert it was assigned to (-1 = none).
    @discardableResult
    public func invalidate(slot s: Int) -> Int {
        let e = expert(in: s)
        if e >= 0 {
            slotToExpert[s] = -1
            expertToSlot[e] = -1
        }
        return e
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
                    // During prefill/topic-warming, admit new prompt experts into cold tail slots while protecting
                    // ultra-hot core experts (`heat > 8x` candidate heat). Because `planResolve` sorts unique
                    // experts by descending router mass, top-rank experts claim and pin hot slots first.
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

    /// Fold GPU zero-sync decode hit counts back into LFRU recency, gentle heat, and periodic decay.
    /// Does not advance `clock` (preserving prefill recency on repeat runs) while counting `steps` toward decay.
    public func recordResidentHits(_ slotHits: [(slot: Int, hits: UInt32)], steps: Int) {
        let stepCount = max(1, steps)
        let clk = clock
        for (s, rawHits) in slotHits {
            guard s >= 0 && s < numSlots && rawHits > 0 else { continue }
            let e = Int(slotToExpert[s])
            guard e >= 0 && e < numExperts else { continue }
            // Keep decode-active experts fresh; add gentle +1 heat only for sustained reuse (avoids cache ossification).
            if rawHits >= 16 {
                heat[e] = min(0xFFFFFF, heat[e] &+ 1)
            }
            last[e] = clk
        }
        if decayInterval > 0 {
            sinceDecay += stepCount
            while sinceDecay >= decayInterval {
                sinceDecay -= decayInterval
                decay()
            }
        }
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
    /// Per-hot-slot atomic hit accumulator written on GPU during zero-sync decode (folded back into LFRU on CPU).
    public let slotHitsBuffer: MTLBuffer
    private var residentCount = 0
    /// Hot slots the latest plan assigned to new experts. The cache lists those experts as resident before their bytes
    /// arrive, so a load that fails must be followed by `discardLatestPromotions`.
    private var promotedSlots: [Int] = []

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
        slotHitsBuffer = try context.makeBuffer(length: max(1, self.hotSlots) * 4, label: "slothits.layer\(layer)")
        memset(slotHitsBuffer.contents(), 0, slotHitsBuffer.length)
    }

    /// True once the hot tier is populated enough for cache-aware / zero-sync routing (avoids cold-start lock-in).
    public var isCacheWarm: Bool { hotSlots > 0 && residentCount >= max(1, (hotSlots * 4) / 5) }
    /// Fraction of hot-tier slots currently populated (`0.0...1.0`; `0.0` if `hotSlots == 0`).
    public var warmFraction: Double { hotSlots > 0 ? min(1.0, Double(residentCount) / Double(hotSlots)) : 0.0 }

    public var slotLUTRef: BufferRef { BufferRef(slotLUTBuffer) }
    public var slotHitsRef: BufferRef { BufferRef(slotHitsBuffer) }

    public func clearSlotHits() {
        memset(slotHitsBuffer.contents(), 0, slotHitsBuffer.length)
    }

    /// Read and clear GPU decode hit weights accumulated per hot slot.
    public func consumeSlotHits() -> [(slot: Int, hits: UInt32)] {
        guard hotSlots > 0 else { return [] }
        let p = slotHitsBuffer.contents().assumingMemoryBound(to: UInt32.self)
        var out: [(Int, UInt32)] = []
        for s in 0..<hotSlots {
            let v = p[s]
            if v > 0 {
                p[s] = 0
                out.append((s, v))
            }
        }
        return out
    }

    private func setSlotLUT(_ expert: Int, slot: Int32) {
        guard expert >= 0 && expert < cache.numExperts else { return }
        slotLUTBuffer.contents().assumingMemoryBound(to: Int32.self)[expert] = slot
    }

    /// Publish the slots a cache access just reassigned.
    private func recordPromotions(_ access: LFRUExpertCache.AccessResult, of experts: [Int]) {
        promotedSlots.removeAll(keepingCapacity: true)
        for (i, e) in experts.enumerated() where access.promoted[i] >= 0 {
            if access.evicted[i] >= 0 {
                setSlotLUT(Int(access.evicted[i]), slot: -1)
            } else {
                residentCount += 1
            }
            setSlotLUT(e, slot: access.promoted[i])
            promotedSlots.append(Int(access.promoted[i]))
        }
    }

    /// Forget every expert the latest plan promoted, because loading them failed: their slots may hold old, partial or no
    /// data. Call it only once no read is still writing into the slab.
    public func discardLatestPromotions() {
        for s in promotedSlots {
            let e = cache.invalidate(slot: s)
            guard e >= 0 else { continue }
            setSlotLUT(e, slot: -1)
            residentCount -= 1
        }
        promotedSlots.removeAll(keepingCapacity: true)
    }

    /// Run the reads of the latest plan. If one fails, nothing that plan promoted stays resident.
    public func load(_ jobs: [PreadExpertStreamer.LoadJob]) throws {
        guard !jobs.isEmpty else { return }
        do {
            try streamer.load(layer: layerIdx, jobs: jobs, hotSlab: slab, coldSlab: sharedColdSlab)
        } catch {
            discardLatestPromotions()
            throw error
        }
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

    /// Upper bound on transient cold staging slots needed for this chunk (empty hot slots always absorb misses first).
    public func maxColdStagingNeeded(for expertIds: [Int32], scores: [Float]? = nil) -> Int {
        let misses = coldMissCount(for: expertIds, scores: scores)
        let emptyHot = max(0, hotSlots - residentCount)
        return max(0, misses - emptyHot)
    }

    /// Plan LFRU slot assignments & NVMe `pread` jobs without executing I/O yet (enables async overlap with GPU).
    /// Zero-score slots (dynamic top-p) are skipped with zero I/O and zero cache pollution.
    /// When router `scores` are supplied, experts are ordered and heat-weighted by cumulative router mass so
    /// high-weight top-rank experts claim hot slots ahead of rank-tail singletons.
    public func planResolve(expertIds: [Int32], scores: [Float]? = nil, forcePromote: Bool = false) throws -> (slots: [Int32], jobs: [PreadExpertStreamer.LoadJob]) {
        let r = try planResolvePrefetched(expertIds: expertIds, scores: scores, forcePromote: forcePromote,
                                          prefetchedReady: [:], prefetchedInFlight: [:], coldCap: nil)
        return (r.slots, r.jobs)
    }

    /// Extended `planResolve` supporting zero-copy Region B prefetched experts (ready or in-flight) in `SharedColdSlab`.
    public func planResolvePrefetched(
        expertIds: [Int32], scores: [Float]? = nil, forcePromote: Bool = false,
        prefetchedReady: [Int: Int], prefetchedInFlight: [Int: Int], coldCap: Int?
    ) throws -> (slots: [Int32], jobs: [PreadExpertStreamer.LoadJob], deferredPromotes: [(expert: Int, hotSlot: Int, coldSlot: Int)]) {
        var unique: [Int] = []
        var occ: [UInt32] = []
        var weightSum: [Float] = []
        var idxOf: [Int: Int] = [:]
        var activeSlots = 0
        var totalScore: Float = 0
        for (i, raw) in expertIds.enumerated() {
            let sVal: Float
            if let sc = scores, i < sc.count {
                sVal = sc[i]
                if sVal == 0 { continue }
            } else {
                sVal = 1.0
            }
            let e = Int(raw)
            guard e >= 0 else { continue }
            activeSlots += 1
            totalScore += abs(sVal)
            if let ui = idxOf[e] {
                occ[ui] &+= 1
                weightSum[ui] += abs(sVal)
            } else {
                idxOf[e] = unique.count
                unique.append(e)
                occ.append(1)
                weightSum.append(abs(sVal))
            }
        }
        guard !unique.isEmpty else { return (Array(repeating: 0, count: expertIds.count), [], []) }
        let orderedUnique: [Int]
        let counts: [UInt32]
        if scores != nil && activeSlots > 0 && totalScore > 0 {
            let order = (0..<unique.count).sorted { a, b in
                if weightSum[a] != weightSum[b] { return weightSum[a] > weightSum[b] }
                if occ[a] != occ[b] { return occ[a] > occ[b] }
                return a < b
            }
            orderedUnique = order.map { unique[$0] }
            counts = order.map { occ[$0] }
        } else {
            orderedUnique = unique
            counts = occ
        }
        let res = cache.access(orderedUnique, counts: counts, forcePromote: forcePromote)
        recordPromotions(res, of: orderedUnique)
        var mapping: [Int: Int32] = [:]
        var jobs: [PreadExpertStreamer.LoadJob] = []
        var deferredPromotes: [(expert: Int, hotSlot: Int, coldSlot: Int)] = []
        var cold = 0
        let useShared = sharedColdSlab != nil
        let effectiveColdCap = coldCap ?? coldSlots
        for (i, e) in orderedUnique.enumerated() {
            if res.slot[i] >= 0 {
                mapping[e] = res.slot[i]
            } else if res.promoted[i] >= 0 {
                let s = Int(res.promoted[i])
                mapping[e] = Int32(s)
                if let pfSlot = prefetchedReady[e], let cs = sharedColdSlab {
                    let len = slab.layout.readBytes(expert: e)
                    memcpy(slab.pointer(slot: s), cs.pointer(slot: pfSlot), len)
                } else if let pfSlot = prefetchedInFlight[e], useShared {
                    deferredPromotes.append((expert: e, hotSlot: s, coldSlot: pfSlot))
                } else {
                    jobs.append(.init(expert: e, slot: s, isCold: false))
                }
            } else if let pfSlot = prefetchedReady[e] ?? prefetchedInFlight[e], useShared {
                mapping[e] = Int32(hotSlots + pfSlot)
            } else {
                guard cold < effectiveColdCap else {
                    discardLatestPromotions()
                    throw SafetensorsError.io("layer \(layerIdx): more cold misses than \(effectiveColdCap) staging slots")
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
        return (mapped, jobs, deferredPromotes)
    }

    /// One wave of a multi-wave prefill plan (`planResolveWaves`).
    /// - `slots`: length `expertIds.count` (`T * K`); holds the valid hot/cold slab slot for each `(t, k)` handled
    ///   in this wave and `-1` for every `(t, k)` handled in another wave (or inactive with `score == 0`).
    /// - `jobs`: SSD reads required before executing this wave (targeting hot slab and/or cold staging slab).
    public struct PrefillWave: Sendable {
        public let slots: [Int32]
        public let jobs: [PreadExpertStreamer.LoadJob]
        public init(slots: [Int32], jobs: [PreadExpertStreamer.LoadJob]) {
            self.slots = slots
            self.jobs = jobs
        }
    }

    /// Plan wave-batched LFRU resolutions for a large chunk (`T * K`) even when cold misses exceed `coldSlots`.
    /// - LFRU `cache.access(...)` runs exactly once for the whole chunk so heat/recency/hit/miss accounting is never
    ///   double-counted across waves, and every active `(t, k)` (`score != 0 && expert >= 0`) appears in EXACTLY ONE
    ///   wave (100% bit-exact).
    /// - Wave 0 carries all hot hits, hot promotions (empty hot slots & valid evictions), and up to `coldSlots` cold misses.
    /// - Remaining unique cold misses are sorted by ascending `expertId` (ascending LBA order) and partitioned into
    ///   waves of size `<= coldSlots`; Wave `w >= 1` carries ONLY wave `w`'s cold misses (`-1` everywhere else).
    /// - Always returns at least one wave (Wave 0).
    public func planResolveWaves(
        expertIds: [Int32],
        scores: [Float]? = nil,
        forcePromote: Bool = false
    ) -> [PrefillWave] {
        var unique: [Int] = []
        var occ: [UInt32] = []
        var weightSum: [Float] = []
        var idxOf: [Int: Int] = [:]
        var activeSlots = 0
        var totalScore: Float = 0
        for (i, raw) in expertIds.enumerated() {
            let sVal: Float
            if let sc = scores, i < sc.count {
                sVal = sc[i]
                if sVal == 0 { continue }
            } else {
                sVal = 1.0
            }
            let e = Int(raw)
            guard e >= 0 && e < cache.numExperts else { continue }
            activeSlots += 1
            totalScore += abs(sVal)
            if let ui = idxOf[e] {
                occ[ui] &+= 1
                weightSum[ui] += abs(sVal)
            } else {
                idxOf[e] = unique.count
                unique.append(e)
                occ.append(1)
                weightSum.append(abs(sVal))
            }
        }
        guard !unique.isEmpty else {
            return [PrefillWave(slots: Array(repeating: -1, count: expertIds.count), jobs: [])]
        }
        let orderedUnique: [Int]
        let counts: [UInt32]
        if scores != nil && activeSlots > 0 && totalScore > 0 {
            let order = (0..<unique.count).sorted { a, b in
                if weightSum[a] != weightSum[b] { return weightSum[a] > weightSum[b] }
                if occ[a] != occ[b] { return occ[a] > occ[b] }
                return a < b
            }
            orderedUnique = order.map { unique[$0] }
            counts = order.map { occ[$0] }
        } else {
            orderedUnique = unique
            counts = occ
        }

        let res = cache.access(orderedUnique, counts: counts, forcePromote: forcePromote)
        recordPromotions(res, of: orderedUnique)
        var hotMapping: [Int: Int32] = [:]
        hotMapping.reserveCapacity(orderedUnique.count)
        var hotJobs: [PreadExpertStreamer.LoadJob] = []
        var coldMisses: [Int] = []
        for (i, e) in orderedUnique.enumerated() {
            if res.slot[i] >= 0 {
                hotMapping[e] = res.slot[i]
            } else if res.promoted[i] >= 0 {
                let s = Int(res.promoted[i])
                hotMapping[e] = Int32(s)
                hotJobs.append(.init(expert: e, slot: s, isCold: false))
            } else {
                coldMisses.append(e)
            }
        }

        if coldMisses.count > 1 { coldMisses.sort() }

        let useShared = sharedColdSlab != nil
        let waveCap = max(1, coldSlots)
        let numWaves = max(1, (coldMisses.count + waveCap - 1) / waveCap)
        var waves: [PrefillWave] = []
        waves.reserveCapacity(numWaves)

        for w in 0..<numWaves {
            let start = w * waveCap
            let end = min(coldMisses.count, start + waveCap)
            var waveMapping: [Int: Int32]
            var waveJobs: [PreadExpertStreamer.LoadJob]
            if w == 0 {
                waveMapping = hotMapping
                waveJobs = hotJobs
            } else {
                waveMapping = [:]
                waveJobs = []
            }
            if start < end {
                waveMapping.reserveCapacity(waveMapping.count + (end - start))
                waveJobs.reserveCapacity(waveJobs.count + (end - start))
                for idx in start..<end {
                    let coldIdx = idx - start
                    let e = coldMisses[idx]
                    let globalSlot = hotSlots + coldIdx
                    waveMapping[e] = Int32(globalSlot)
                    waveJobs.append(.init(expert: e, slot: useShared ? coldIdx : globalSlot, isCold: useShared))
                }
            }
            var waveSlots = [Int32](repeating: -1, count: expertIds.count)
            for (i, raw) in expertIds.enumerated() {
                if let sc = scores, i < sc.count, sc[i] == 0 { continue }
                let e = Int(raw)
                if e >= 0, let mapped = waveMapping[e] {
                    waveSlots[i] = mapped
                }
            }
            waves.append(PrefillWave(slots: waveSlots, jobs: waveJobs))
        }
        return waves
    }

    /// Map routed expert ids to slab slots, streaming every miss synchronously.
    public func resolve(expertIds: [Int32], scores: [Float]? = nil, forcePromote: Bool = false) throws -> [Int32] {
        let (mapped, jobs) = try planResolve(expertIds: expertIds, scores: scores, forcePromote: forcePromote)
        try load(jobs)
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
        var heats: [UInt32] = []
        var seen = Set<Int>()
        var slot = 0
        for (idx, e) in pick.enumerated() {
            if cache.slot(of: e) >= 0 || !seen.insert(e).inserted { continue }
            while slot < hotSlots && cache.expert(in: slot) >= 0 { slot += 1 }
            guard slot < hotSlots else { break }
            heats.append(UInt32(max(1, 8 - (idx * 7) / max(1, pick.count - 1))))
            jobs.append(.init(expert: e, slot: slot, isCold: false))
            slot += 1
        }
        guard !jobs.isEmpty else { return }
        try streamer.load(layer: layerIdx, jobs: jobs, hotSlab: slab, coldSlab: nil)
        for (job, heat) in zip(jobs, heats) {
            _ = cache.insert(expert: job.expert, slot: job.slot, initialHeat: heat)
            setSlotLUT(job.expert, slot: Int32(job.slot))
            residentCount += 1
        }
    }
}
