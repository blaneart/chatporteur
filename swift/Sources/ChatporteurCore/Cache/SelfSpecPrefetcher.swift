import Foundation

/// Cross-phase & cross-layer speculative NVMe prefetcher for Resident-Expert Self-Speculation.
///
/// Partitions `SharedColdSlab` into two disjoint regions during a self-speculation round:
/// - Region A `[0, fallbackSlots)`: synchronous/per-layer async fallback for rare unpredicted exact misses.
/// - Region B `[fallbackSlots, totalSlots)`: sliding prefetch ring continuously filled on a background queue
///   using true-top-K missing expert IDs recorded at zero cost during RAM-only Turbo drafting.
///
/// Exactness & synchronization invariant:
/// - During Turbo drafting, GPU reads ONLY hot slabs (`ExpertSlab`), never `SharedColdSlab`, so Region B writes
///   run completely concurrently with Turbo drafting (eliminating the NVMe idle window).
/// - During Exact Verify of layer `L`, `releaseLayersBefore(L)` runs immediately after layer `L`'s router `s.sync()`,
///   which guarantees on Metal's FIFO queue that layer `< L`'s routed-expert pass (`CB_C`) has finished reading Region B.
///   All completed Region B slots from `< L` are recycled immediately so the background prefetcher streams layers
///   `L+1, L+2, ...` at full NVMe queue depth while GPU computes layer `L`.
/// - Exact Verify always routes with exact FP32 top-K weights; prefetched weights are byte-identical to on-demand reads.
final class SelfSpecPrefetcher: @unchecked Sendable {
    struct ClaimResult: Sendable {
        /// Experts already 100% loaded into Region B (`expertId -> coldSlabSlot`).
        var ready: [Int: Int]
        /// Experts currently being `pread` into Region B (`expertId -> coldSlabSlot`).
        var inFlight: [Int: Int]
    }

    struct Diagnostics: Sendable, Equatable {
        let hits: Int
        let misses: Int
        let prefetchedTotal: Int
        let unpredictedMisses: Int
        let skippedLate: Int
        let completedLate: Int
        let batches: Int
        let highPriorityEnqueued: Int
        let normalPriorityEnqueued: Int
    }

    private enum EntryState: Equatable {
        case loading(slot: Int)
        case ready(slot: Int)
        case failed
    }

    let streamer: PreadExpertStreamer
    let coldSlab: SharedColdSlab
    let fallbackSlots: Int
    let prefetchSlots: Int

    private let cond = NSCondition()
    private let workerQueue = DispatchQueue(label: "chatporteur.selfspec-prefetch", qos: .userInitiated)
    private let maxLayers: Int
    private let maxBatch: Int

    private var active = false
    private var cancelled = false
    private var draftDone = false
    private var urgentIO = false
    private var workerRunning = false
    private var activeVerifyLayer = 0
    private var freeSlots: [Int] = []
    private var highPendingByLayer: [[Int]]
    private var pendingByLayer: [[Int]]
    private var queuedKeys = Set<UInt64>()
    private var entries: [UInt64: EntryState] = [:]
    private var layerOwnedSlots: [Int: [Int]] = [:]
    private var inFlightSlots = Set<Int>()

    /// Telemetry accumulated across the current request.
    private var _prefetchHits = 0
    private var _prefetchMisses = 0
    private var _prefetchedTotal = 0
    private var _unpredictedMisses = 0
    private var _skippedLate = 0
    private var _completedLate = 0
    private var _batches = 0
    private var _highPriorityEnqueued = 0
    private var _normalPriorityEnqueued = 0

    init?(streamer: PreadExpertStreamer, coldSlab: SharedColdSlab, numLayers: Int, maxBatch: Int = 12) {
        let total = coldSlab.slots
        guard total >= 48 else { return nil }
        let fb = min(32, max(20, total / 4))
        let pf = total - fb
        guard pf >= 16 else { return nil }
        self.streamer = streamer
        self.coldSlab = coldSlab
        self.fallbackSlots = fb
        self.prefetchSlots = pf
        self.maxLayers = max(64, numLayers)
        self.maxBatch = max(4, min(maxBatch, pf))
        self.highPendingByLayer = Array(repeating: [], count: max(64, numLayers))
        self.pendingByLayer = Array(repeating: [], count: max(64, numLayers))
    }

    @inline(__always) private static func key(_ layer: Int, _ expert: Int) -> UInt64 {
        (UInt64(UInt32(bitPattern: Int32(layer))) << 32) | UInt64(UInt32(bitPattern: Int32(expert)))
    }

    var stats: (hits: Int, misses: Int, prefetched: Int) {
        cond.lock(); defer { cond.unlock() }
        return (_prefetchHits, _prefetchMisses, _prefetchedTotal)
    }

    var isRunning: Bool {
        cond.lock(); defer { cond.unlock() }
        return workerRunning
    }

    /// Whether Region A can hold every unpredicted miss of a layer. Empty hot slots don't count: the cache hands them out
    /// by router weight, so prefetched experts may take all of them.
    func canStage(unpredictedMisses: Int) -> Bool { unpredictedMisses <= fallbackSlots }

    var prefetchedTotal: Int {
        cond.lock(); defer { cond.unlock() }
        return _prefetchedTotal
    }

    var skippedLate: Int {
        cond.lock(); defer { cond.unlock() }
        return _skippedLate
    }

    var unpredictedMisses: Int {
        cond.lock(); defer { cond.unlock() }
        return _unpredictedMisses
    }

    var diagnostics: Diagnostics {
        cond.lock(); defer { cond.unlock() }
        return Diagnostics(
            hits: _prefetchHits,
            misses: _prefetchMisses,
            prefetchedTotal: _prefetchedTotal,
            unpredictedMisses: _unpredictedMisses,
            skippedLate: _skippedLate,
            completedLate: _completedLate,
            batches: _batches,
            highPriorityEnqueued: _highPriorityEnqueued,
            normalPriorityEnqueued: _normalPriorityEnqueued
        )
    }

    func resetStats() {
        cond.lock()
        _prefetchHits = 0
        _prefetchMisses = 0
        _prefetchedTotal = 0
        _unpredictedMisses = 0
        _skippedLate = 0
        _completedLate = 0
        _batches = 0
        _highPriorityEnqueued = 0
        _normalPriorityEnqueued = 0
        cond.unlock()
    }

    /// Start a new prefetch round (called at the start of Turbo drafting).
    func beginRound() {
        stopAndWait()
        cond.lock()
        active = true
        cancelled = false
        draftDone = false
        urgentIO = false
        activeVerifyLayer = 0
        freeSlots = Array(fallbackSlots..<coldSlab.slots)
        for i in 0..<pendingByLayer.count {
            highPendingByLayer[i].removeAll(keepingCapacity: true)
            pendingByLayer[i].removeAll(keepingCapacity: true)
        }
        queuedKeys.removeAll(keepingCapacity: true)
        entries.removeAll(keepingCapacity: true)
        layerOwnedSlots.removeAll(keepingCapacity: true)
        inFlightSlots.removeAll(keepingCapacity: true)
        workerRunning = true
        cond.unlock()
        workerQueue.async { [weak self] in self?.workerLoop() }
    }

    /// Enqueue predicted missing experts for `layer` (deduplicated, ascending layer priority).
    /// Within each layer, `highPriority == true` (e.g. 100%-guaranteed `row 0` misses) always prefetches ahead of
    /// normal-priority speculative rows, while FIFO order is preserved within each priority tier.
    func enqueue(layer: Int, experts: [Int], highPriority: Bool = false) {
        guard layer >= 0 && layer < maxLayers && !experts.isEmpty else { return }
        cond.lock()
        guard active && !cancelled && layer >= activeVerifyLayer else { cond.unlock(); return }
        var added = false
        for e in experts where e >= 0 {
            let k = Self.key(layer, e)
            if queuedKeys.insert(k).inserted {
                if highPriority {
                    highPendingByLayer[layer].append(e)
                    _highPriorityEnqueued += 1
                } else {
                    pendingByLayer[layer].append(e)
                    _normalPriorityEnqueued += 1
                }
                added = true
            } else if highPriority && entries[k] == nil {
                if let idx = pendingByLayer[layer].firstIndex(of: e) {
                    pendingByLayer[layer].remove(at: idx)
                    highPendingByLayer[layer].append(e)
                    _highPriorityEnqueued += 1
                    added = true
                }
            }
        }
        if added { cond.broadcast() }
        cond.unlock()
    }

    /// Signal whether Exact Verify's critical-path `loadAsync` is actively using NVMe, so the background
    /// prefetcher yields immediately instead of contending with urgent misses.
    func setUrgentIO(_ urgent: Bool) {
        cond.lock()
        urgentIO = urgent
        if !urgent { cond.broadcast() }
        cond.unlock()
    }

    /// Signal that drafting for this round has finished (worker continues draining remaining layers ahead of verify).
    func finishDrafting() {
        cond.lock()
        draftDone = true
        cond.broadcast()
        cond.unlock()
    }

    /// Called right after `layer`'s router `s.sync()`: GPU is guaranteed finished with all layers `< layer`.
    /// Recycles completed Region B slots from `< layer` and advances `activeVerifyLayer` past `layer` so the
    /// background worker immediately focuses on `layer + 1 ...`.
    func releaseLayersBefore(_ layer: Int) {
        cond.lock()
        guard active else { cond.unlock(); return }
        let prev = activeVerifyLayer
        if layer + 1 > activeVerifyLayer { activeVerifyLayer = layer + 1 }
        // Discard any unstarted pending items for <= layer (layer itself will be handled directly if not prefetched).
        let clearHi = min(layer + 1, pendingByLayer.count)
        if prev < clearHi {
            for l in prev..<clearHi {
                _skippedLate += highPendingByLayer[l].count + pendingByLayer[l].count
                highPendingByLayer[l].removeAll(keepingCapacity: true)
                pendingByLayer[l].removeAll(keepingCapacity: true)
            }
        }
        var recycled = false
        let expiredLayers = layerOwnedSlots.keys.filter { $0 < layer }
        for ownedL in expiredLayers {
            if let slots = layerOwnedSlots.removeValue(forKey: ownedL) {
                for s in slots where !inFlightSlots.contains(s) {
                    freeSlots.append(s)
                    recycled = true
                }
            }
        }
        if recycled { cond.broadcast() }
        cond.unlock()
    }

    /// Claim any ready or currently in-flight prefetched experts for `layer` among `missedExperts`.
    func claim(layer: Int, missedExperts: [Int]) -> ClaimResult {
        var ready: [Int: Int] = [:]
        var inFlight: [Int: Int] = [:]
        guard !missedExperts.isEmpty else { return ClaimResult(ready: ready, inFlight: inFlight) }
        cond.lock()
        for e in missedExperts {
            let k = Self.key(layer, e)
            switch entries[k] {
            case .ready(let slot):
                ready[e] = slot
                _prefetchHits += 1
            case .loading(let slot):
                inFlight[e] = slot
                _prefetchHits += 1
            default:
                _prefetchMisses += 1
                if !queuedKeys.contains(k) {
                    _unpredictedMisses += 1
                }
            }
        }
        cond.unlock()
        return ClaimResult(ready: ready, inFlight: inFlight)
    }

    /// Wait until all claimed `inFlight` experts for `layer` finish `pread`ing into Region B.
    /// Returns any experts whose prefetch failed (so caller can fall back synchronously).
    func waitInFlight(layer: Int, experts: [Int]) -> [Int] {
        guard !experts.isEmpty else { return [] }
        var failed: [Int] = []
        cond.lock()
        for e in experts {
            let k = Self.key(layer, e)
            while true {
                if case .loading = entries[k] {
                    cond.wait()
                } else {
                    break
                }
            }
            if case .ready = entries[k] {
                continue
            } else {
                failed.append(e)
            }
        }
        cond.unlock()
        return failed
    }

    /// Cancel any remaining queued prefetches and wait for any active `pread` batch to finish.
    func stopAndWait() {
        cond.lock()
        cancelled = true
        draftDone = true
        cond.broadcast()
        while workerRunning { cond.wait() }
        active = false
        cond.unlock()
    }

    private func workerLoop() {
        while true {
            var batch: [(layer: Int, expert: Int, coldSlot: Int)] = []
            cond.lock()
            while true {
                if cancelled {
                    workerRunning = false
                    cond.broadcast()
                    cond.unlock()
                    return
                }
                // Yield to Exact Verify's critical-path `loadAsync` when urgent fallback I/O is in flight.
                if urgentIO {
                    cond.wait()
                    continue
                }
                // Find lowest layer >= activeVerifyLayer that has pending experts, while freeSlots is non-empty.
                // During verify, use batchCap = min(6, maxBatch) to keep NVMe near 4.4 GB/s while still yielding quickly
                // to urgent fallback I/O. Within each layer, drain high-priority (row 0) strictly before normal rows.
                let batchCap = draftDone ? min(6, maxBatch) : maxBatch
                var hasAnyPending = false
                if !freeSlots.isEmpty {
                    let startL = max(0, activeVerifyLayer)
                    for l in startL..<pendingByLayer.count {
                        if !highPendingByLayer[l].isEmpty || !pendingByLayer[l].isEmpty {
                            hasAnyPending = true
                            while !highPendingByLayer[l].isEmpty && !freeSlots.isEmpty && batch.count < batchCap {
                                let e = highPendingByLayer[l].removeFirst()
                                let s = freeSlots.removeLast()
                                let k = Self.key(l, e)
                                entries[k] = .loading(slot: s)
                                inFlightSlots.insert(s)
                                layerOwnedSlots[l, default: []].append(s)
                                batch.append((layer: l, expert: e, coldSlot: s))
                            }
                            while !pendingByLayer[l].isEmpty && !freeSlots.isEmpty && batch.count < batchCap {
                                let e = pendingByLayer[l].removeFirst()
                                let s = freeSlots.removeLast()
                                let k = Self.key(l, e)
                                entries[k] = .loading(slot: s)
                                inFlightSlots.insert(s)
                                layerOwnedSlots[l, default: []].append(s)
                                batch.append((layer: l, expert: e, coldSlot: s))
                            }
                            if batch.count >= batchCap || freeSlots.isEmpty { break }
                        }
                    }
                } else {
                    let startL = max(0, activeVerifyLayer)
                    for l in startL..<pendingByLayer.count where !highPendingByLayer[l].isEmpty || !pendingByLayer[l].isEmpty {
                        hasAnyPending = true; break
                    }
                }
                if !batch.isEmpty {
                    _batches += 1
                    break
                }
                if draftDone && !hasAnyPending {
                    workerRunning = false
                    cond.broadcast()
                    cond.unlock()
                    return
                }
                cond.wait()
            }
            cond.unlock()

            // Execute batch preads at full NVMe queue depth across layer files!
            let ok: Bool
            do {
                try streamer.loadColdBatch(items: batch, coldSlab: coldSlab)
                ok = true
            } catch {
                ok = false
            }

            cond.lock()
            for item in batch {
                let k = Self.key(item.layer, item.expert)
                inFlightSlots.remove(item.coldSlot)
                if ok && !cancelled && item.layer >= activeVerifyLayer - 1 {
                    entries[k] = .ready(slot: item.coldSlot)
                    _prefetchedTotal += 1
                } else {
                    if ok && !cancelled { _completedLate += 1 }
                    entries[k] = .failed
                    // Layer was already passed (or cancelled): recycle slot immediately if not still tracked in layerOwnedSlots.
                    if layerOwnedSlots[item.layer] == nil {
                        freeSlots.append(item.coldSlot)
                    } else if cancelled {
                        freeSlots.append(item.coldSlot)
                    }
                }
            }
            cond.broadcast()
            cond.unlock()
        }
    }
}
