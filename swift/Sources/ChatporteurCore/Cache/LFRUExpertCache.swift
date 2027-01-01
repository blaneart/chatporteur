import Foundation
import Metal

/// Live snapshot of LFRU cache behaviour.
public struct CacheMetrics: Sendable, Equatable {
    public var hits: Int = 0
    public var misses: Int = 0
    public var promotions: Int = 0
    public var evictions: Int = 0
    public var residentExperts: Int = 0
    public var slots: Int = 0

    public init() {}

    public var accesses: Int { hits + misses }
    public var hitRate: Double { accesses > 0 ? Double(hits) / Double(accesses) : 0 }

    public static func + (a: CacheMetrics, b: CacheMetrics) -> CacheMetrics {
        var r = CacheMetrics()
        r.hits = a.hits + b.hits; r.misses = a.misses + b.misses; r.promotions = a.promotions + b.promotions
        r.evictions = a.evictions + b.evictions
        r.residentExperts = a.residentExperts + b.residentExperts; r.slots = a.slots + b.slots
        return r
    }

    public static func - (a: CacheMetrics, b: CacheMetrics) -> CacheMetrics {
        var r = CacheMetrics()
        r.hits = a.hits - b.hits; r.misses = a.misses - b.misses; r.promotions = a.promotions - b.promotions
        r.evictions = a.evictions - b.evictions
        r.residentExperts = a.residentExperts; r.slots = a.slots
        return r
    }
}

/// Decides which experts of one layer stay in its hot slots.
///
/// An expert's score is the number of rounds that used it, where a use counts 2% less with every round that has passed
/// since. Experts a reply keeps coming back to stay, and one-off experts are the first to leave. A missed expert always
/// takes the slot with the lowest score, except that slots used in the current round are never given away.
///
/// Don't make newcomers earn their slot. An expert that was read but not kept is often needed again a few rounds later, and
/// reading it again costs more than losing a cold one. `docs/BENCHMARKS.md` has the measurements.
public final class LFRUExpertCache: @unchecked Sendable {
    /// What a use is still worth one round later. Faster fading forgets text that comes back, slower fading holds on to the
    /// previous topic. Anything from 0.95 to 0.99 reads about the same amount.
    static let fade = 0.98

    public let numExperts: Int
    public let numSlots: Int

    public private(set) var expertToSlot: [Int32]
    public private(set) var slotToExpert: [Int32]
    /// Scores in units of `useValue`. Raising the value of new uses every round ranks experts exactly as lowering all
    /// earlier scores would, without touching them.
    private var scores: [Double]
    private var useValue = 1.0
    private var round: UInt32 = 0
    /// Round in which each slot was last needed.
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

    public init(numExperts: Int, numSlots: Int) {
        self.numExperts = numExperts
        self.numSlots = numSlots
        expertToSlot = Array(repeating: -1, count: numExperts)
        slotToExpert = Array(repeating: -1, count: max(numSlots, 1))
        scores = Array(repeating: 0, count: numExperts)
        pin = Array(repeating: 0, count: max(numSlots, 1))
        metrics.slots = numSlots
    }

    /// Recent uses of an expert: 1 right after a single use, at most 50 for one used in every round.
    public func score(of expert: Int) -> Double { scores[expert] / useValue }

    private func pass(rounds: Int) {
        useValue /= pow(Self.fade, Double(rounds))
        guard useValue > 1e30 else { return }
        for e in scores.indices { scores[e] /= useValue }
        useValue = 1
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

    /// Put expert `e` into slot `s` without a use, as if `uses` recent rounds had used it (warm start). Returns the expert
    /// it displaced (-1 = none).
    @discardableResult
    public func insert(expert e: Int, slot s: Int, uses: Double = 0) -> Int {
        let old = Int(expertToSlot[e])
        if old >= 0 { slotToExpert[old] = -1 }
        let victim = Int(slotToExpert[s])
        if victim >= 0 { expertToSlot[victim] = -1 }
        slotToExpert[s] = Int32(e)
        expertToSlot[e] = Int32(s)
        scores[e] = max(scores[e], uses * useValue)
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

    /// One round over UNIQUE expert ids. When slots run short, experts listed first get them.
    public func access(_ experts: [Int]) -> AccessResult {
        let n = experts.count
        var outSlot = [Int32](repeating: -1, count: n)
        var outProm = [Int32](repeating: -1, count: n)
        var outEvict = [Int32](repeating: -1, count: n)
        round &+= 1
        pass(rounds: 1)
        for i in 0..<n {
            let e = experts[i]
            guard e >= 0 && e < numExperts else { continue }
            scores[e] += useValue
            let s = expertToSlot[e]
            outSlot[i] = s
            if s >= 0 { pin[Int(s)] = round }
        }
        for i in 0..<n {
            let e = experts[i]
            guard e >= 0 && e < numExperts else { continue }
            if outSlot[i] >= 0 { metrics.hits += 1; continue }
            metrics.misses += 1
            guard let s = slotToTake() else { continue }
            let victim = slotToExpert[s]
            if victim >= 0 {
                expertToSlot[Int(victim)] = -1
                metrics.evictions += 1
            }
            slotToExpert[s] = Int32(e)
            expertToSlot[e] = Int32(s)
            pin[s] = round
            metrics.promotions += 1
            outProm[i] = Int32(s)
            outEvict[i] = victim
        }
        return AccessResult(slot: outSlot, promoted: outProm, evicted: outEvict)
    }

    /// An empty slot, or the one with the lowest score. Nil if this round needs every slot.
    private func slotToTake() -> Int? {
        var lowest: Int?
        for s in 0..<numSlots where pin[s] != round {
            guard slotToExpert[s] >= 0 else { return s }
            if lowest == nil || scores[Int(slotToExpert[s])] < scores[Int(slotToExpert[lowest!])] { lowest = s }
        }
        return lowest
    }

    /// Catch up after `rounds` rounds in which the GPU routed among cached experts by itself and counted each slot's hits.
    public func recordResidentHits(_ slotHits: [(slot: Int, hits: UInt32)], rounds: Int) {
        let rounds = max(1, rounds)
        pass(rounds: rounds)
        // Which rounds the hits fell in is unknown, so spread them evenly.
        let everyRound = (1 - pow(Self.fade, Double(rounds))) / (1 - Self.fade)
        for (s, hits) in slotHits {
            let e = expert(in: s)
            guard e >= 0 else { continue }
            scores[e] += min(1, Double(hits) / Double(rounds)) * everyRound * useValue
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
    private let countActiveSlots: Bool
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
                sharedColdSlab: SharedColdSlab? = nil) throws {
        guard let lay = streamer.layout(layer) else { throw SafetensorsError.io("layer \(layer) not packed") }
        layerIdx = layer
        self.streamer = streamer
        self.hotSlots = min(hotSlots, lay.numExperts)
        self.sharedColdSlab = sharedColdSlab
        self.coldSlots = sharedColdSlab?.slots ?? max(coldSlots, 1)
        countActiveSlots = sharedColdSlab == nil && lay.numExperts == 512
            && (lay.mode == "mxfp4" || (lay.mode == "affine" && lay.bits == 2))
        cache = LFRUExpertCache(numExperts: lay.numExperts, numSlots: self.hotSlots)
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

    /// Upper bound on transient cold staging slots needed for this chunk.
    public func maxColdStagingNeeded(for expertIds: [Int32], scores: [Float]? = nil) -> Int {
        if countActiveSlots {
            // access() pins the hits, then assigns every remaining hot slot to a miss. Even a full
            // slab needs staging only for active experts beyond its hot capacity.
            if expertIds.count <= hotSlots { return 0 }
            var active = Set<Int32>()
            for (i, id) in expertIds.enumerated() where id >= 0 {
                if let scores, i < scores.count, scores[i] == 0 { continue }
                active.insert(id)
            }
            return max(0, active.count - hotSlots)
        }
        let misses = coldMissCount(for: expertIds, scores: scores)
        let emptyHot = max(0, hotSlots - residentCount)
        return max(0, misses - emptyHot)
    }

    /// Plan LFRU slot assignments & NVMe `pread` jobs without executing I/O yet (enables async overlap with GPU).
    /// Zero-score slots (dynamic top-p) are skipped with zero I/O and zero cache pollution.
    /// When router `scores` are supplied, experts are ordered by cumulative router mass so high-weight top-rank experts
    /// claim hot slots ahead of rank-tail singletons.
    public func planResolve(expertIds: [Int32], scores: [Float]? = nil) throws -> (slots: [Int32], jobs: [PreadExpertStreamer.LoadJob]) {
        let r = try planResolvePrefetched(expertIds: expertIds, scores: scores,
                                          prefetchedReady: [:], prefetchedInFlight: [:], coldCap: nil)
        return (r.slots, r.jobs)
    }

    /// Extended `planResolve` supporting zero-copy Region B prefetched experts (ready or in-flight) in `SharedColdSlab`.
    public func planResolvePrefetched(
        expertIds: [Int32], scores: [Float]? = nil,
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
        if scores != nil && activeSlots > 0 && totalScore > 0 {
            let order = (0..<unique.count).sorted { a, b in
                if weightSum[a] != weightSum[b] { return weightSum[a] > weightSum[b] }
                if occ[a] != occ[b] { return occ[a] > occ[b] }
                return a < b
            }
            orderedUnique = order.map { unique[$0] }
        } else {
            orderedUnique = unique
        }
        let res = cache.access(orderedUnique)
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
    /// - LFRU `cache.access(...)` runs exactly once for the whole chunk so use/hit/miss accounting is never
    ///   double-counted across waves, and every active `(t, k)` (`score != 0 && expert >= 0`) appears in EXACTLY ONE
    ///   wave (100% bit-exact).
    /// - Wave 0 carries all hot hits, hot promotions (empty hot slots & valid evictions), and up to `coldSlots` cold misses.
    /// - Remaining unique cold misses are sorted by ascending `expertId` (ascending LBA order) and partitioned into
    ///   waves of size `<= coldSlots`; Wave `w >= 1` carries ONLY wave `w`'s cold misses (`-1` everywhere else).
    /// - Always returns at least one wave (Wave 0).
    /// - With `staging`, Wave 0 carries no cold misses. The later waves take up to `staging` each and alternate between slots
    ///   `0 ..< staging` and `staging ..< 2 * staging` of a separate slab, so one wave can be read while another is in use.
    public func planResolveWaves(expertIds: [Int32], scores: [Float]? = nil, staging: Int? = nil) -> [PrefillWave] {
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
        if scores != nil && activeSlots > 0 && totalScore > 0 {
            let order = (0..<unique.count).sorted { a, b in
                if weightSum[a] != weightSum[b] { return weightSum[a] > weightSum[b] }
                if occ[a] != occ[b] { return occ[a] > occ[b] }
                return a < b
            }
            orderedUnique = order.map { unique[$0] }
        } else {
            orderedUnique = unique
        }

        let res = cache.access(orderedUnique)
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

        let useShared = staging != nil || sharedColdSlab != nil
        let waveCap = max(1, staging ?? coldSlots)
        let coldWaves = (coldMisses.count + waveCap - 1) / waveCap
        let numWaves = staging != nil ? 1 + coldWaves : max(1, coldWaves)
        var waves: [PrefillWave] = []
        waves.reserveCapacity(numWaves)

        for w in 0..<numWaves {
            let start = max(0, staging != nil ? w - 1 : w) * waveCap
            let end = staging != nil && w == 0 ? 0 : min(coldMisses.count, start + waveCap)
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
                    let coldIdx = idx - start + (staging != nil && w % 2 == 0 ? waveCap : 0)
                    let e = coldMisses[idx]
                    let globalSlot = staging != nil ? coldIdx : hotSlots + coldIdx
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
    public func resolve(expertIds: [Int32], scores: [Float]? = nil) throws -> [Int32] {
        let (mapped, jobs) = try planResolve(expertIds: expertIds, scores: scores)
        try load(jobs)
        return mapped
    }

    /// Snapshot currently resident expert IDs (most used recently first) for warm-cache persistence.
    public func residentExpertsByHeat() -> [Int] {
        var list: [(Int, Double)] = []
        for s in 0..<hotSlots {
            let e = cache.expert(in: s)
            if e >= 0 { list.append((e, cache.score(of: e))) }
        }
        return list.sorted { $0.1 > $1.1 }.map(\.0)
    }

    /// Preload a list of warm expert IDs straight into the hot slab at startup (eliminates cold-start thrashing).
    public func warmLoad(experts: [Int]) throws {
        let pick = Array(experts.filter { $0 >= 0 && $0 < cache.numExperts }.prefix(hotSlots))
        guard !pick.isEmpty else { return }
        var jobs: [PreadExpertStreamer.LoadJob] = []
        var uses: [Double] = []
        var seen = Set<Int>()
        var slot = 0
        for (idx, e) in pick.enumerated() {
            if cache.slot(of: e) >= 0 || !seen.insert(e).inserted { continue }
            while slot < hotSlots && cache.expert(in: slot) >= 0 { slot += 1 }
            guard slot < hotSlots else { break }
            uses.append(8 - 7 * Double(idx) / Double(max(1, pick.count - 1)))   // first in the list leaves last
            jobs.append(.init(expert: e, slot: slot, isCold: false))
            slot += 1
        }
        guard !jobs.isEmpty else { return }
        try streamer.load(layer: layerIdx, jobs: jobs, hotSlab: slab, coldSlab: nil)
        for (job, uses) in zip(jobs, uses) {
            _ = cache.insert(expert: job.expert, slot: job.slot, uses: uses)
            setSlotLUT(job.expert, slot: Int32(job.slot))
            residentCount += 1
        }
    }
}
