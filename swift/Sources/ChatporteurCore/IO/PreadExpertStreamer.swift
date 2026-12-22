import Darwin
import Foundation
import Metal

/// One GPU slab of expert records: `slots` page-aligned records of `recordBytes` each, in a single
/// reusable `storageModeShared` buffer. Kernels address slot `s` as `base + s * stride`.
public final class ExpertSlab: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let slots: Int
    public let recordBytes: Int
    public let layout: PackedLayer

    public init(context: MetalContext, layout: PackedLayer, slots: Int) throws {
        self.layout = layout
        self.slots = slots
        self.recordBytes = layout.recordBytes
        buffer = try context.makeBuffer(length: slots * layout.recordBytes, label: "slab.layer\(layout.layerIdx)")
        precondition(Int(bitPattern: buffer.contents()) % PackedExperts.pageSize == 0)
    }

    public func pointer(slot: Int) -> UnsafeMutableRawPointer { buffer.contents() + slot * recordBytes }

    /// Binding of one segment (e.g. "w1.weight") at slot 0; per-slot stride is `recordBytes`.
    public func segmentRef(_ name: String) -> BufferRef? {
        guard let s = layout.segment(name) else { return nil }
        return BufferRef(buffer, offset: s.offset)
    }
}

/// Shared global cold-expert staging slab reused sequentially across all streamed MoE layers.
/// Eliminates `numLayers * coldSlots * recordBytes` duplication (frees ~3.5 GiB on Flash 422B while expanding
/// per-layer cold capacity from 20 -> 64 slots so T=4..8 verify never falls back to serial T=1).
public final class SharedColdSlab: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let slots: Int
    public let recordBytes: Int

    public init(context: MetalContext, recordBytes: Int, slots: Int) throws {
        self.recordBytes = recordBytes
        self.slots = slots
        buffer = try context.makeBuffer(length: slots * recordBytes, label: "slab.shared_cold")
        precondition(Int(bitPattern: buffer.contents()) % PackedExperts.pageSize == 0)
    }

    public func pointer(slot: Int) -> UnsafeMutableRawPointer { buffer.contents() + slot * recordBytes }

    public func segmentRef(_ name: String, layout: PackedLayer) -> BufferRef? {
        guard let s = layout.segment(name) else { return nil }
        return BufferRef(buffer, offset: s.offset)
    }
}

/// Concurrent GCD `pread(2)` expert streamer over `packed_experts/layer_XX.bin` files.
public final class PreadExpertStreamer: @unchecked Sendable {
    public struct Stats: Sendable {
        public var reads: Int = 0
        public var bytes: Int = 0
        public var seconds: Double = 0
        public var advises: Int = 0
        public var gbPerSecond: Double { seconds > 0 ? Double(bytes) / seconds / 1e9 : 0 }
    }

    public struct LoadJob: Sendable {
        public let expert: Int
        public let slot: Int
        public let isCold: Bool
        public init(expert: Int, slot: Int, isCold: Bool = false) {
            self.expert = expert; self.slot = slot; self.isCold = isCold
        }
    }

    public let directory: String
    public let manifest: PackedManifest
    public let noCache: Bool
    private var fds: [Int: Int32] = [:]
    private let lock = NSLock()
    private var _stats = Stats()
    private let ioQueue = DispatchQueue(label: "chatporteur.nvme-io", qos: .userInitiated, attributes: .concurrent)

    public init(directory: String, noCache: Bool = true) throws {
        self.directory = directory
        self.manifest = try PackedManifest.load(directory: directory)
        self.noCache = noCache
        for li in manifest.layerIndices {
            guard let lay = manifest.layer(li) else { continue }
            let path = (directory as NSString).appendingPathComponent(lay.file)
            let fd = open(path, O_RDONLY)
            guard fd >= 0 else { throw SafetensorsError.io("open \(path): \(String(cString: strerror(errno)))") }
            if noCache { RDAdvice.setNoCache(fd: fd) }
            RDAdvice.setReadAhead(fd: fd, false)
            fds[li] = fd
        }
    }

    deinit { for fd in fds.values { close(fd) } }

    public var stats: Stats {
        lock.lock(); defer { lock.unlock() }
        return _stats
    }

    public func layout(_ layer: Int) -> PackedLayer? { manifest.layer(layer) }

    /// Hint the kernel to start fetching these experts (`F_RDADVISE`).
    public func prefetch(layer: Int, experts: [Int]) {
        guard let fd = fds[layer], let lay = manifest.layer(layer) else { return }
        var n = 0
        for e in experts where e >= 0 && e < lay.numExperts {
            if RDAdvice.advise(fd: fd, offset: lay.fileOffset(expert: e), length: lay.readBytes(expert: e)) { n += 1 }
        }
        lock.lock(); _stats.advises += n; lock.unlock()
    }

    /// Read expert records straight into slab slots: `jobs = [(expert, slot)]`, concurrent `pread`s.
    public func load(layer: Int, jobs: [(expert: Int, slot: Int)], into slab: ExpertSlab) throws {
        try load(layer: layer, jobs: jobs.map { LoadJob(expert: $0.expert, slot: $0.slot, isCold: false) },
                 hotSlab: slab, coldSlab: nil)
    }

    private static let splitThresholdBytes = 2 << 20   // split reads >= 2 MiB
    private static let chunkReadBytes = 1 << 20        // 1 MiB page-aligned chunk
    private static let minTailChunkBytes = 512 << 10   // avoid tiny trailing IOPS (< 512 KiB)

    /// Read expert records into hot slab (`isCold == false`) and/or shared cold slab (`isCold == true`),
    /// using concurrent `pread(2)` calls sorted by ascending file offset with page-aligned chunk splitting.
    public func load(layer: Int, jobs: [LoadJob], hotSlab: ExpertSlab, coldSlab: SharedColdSlab?) throws {
        guard !jobs.isEmpty else { return }
        guard let fd = fds[layer], let lay = manifest.layer(layer) else {
            throw SafetensorsError.io("layer \(layer) not in packed manifest")
        }
        let hotRec = lay.recordBytes
        let coldRec = coldSlab?.recordBytes ?? hotRec
        let hotBase = UInt(bitPattern: hotSlab.buffer.contents())
        let coldBase = UInt(bitPattern: coldSlab?.buffer.contents() ?? hotSlab.buffer.contents())
        let t0 = DispatchTime.now().uptimeNanoseconds

        // Build I/O work items:
        // - For small/medium batches (<= 5), split reads >= 2 MiB into 2 page-aligned halves (~1-2 MiB chunks,
        //   saturating NVMe QD without over-fragmenting urgent verify fallbacks).
        // - For larger batches (>= 6), split reads >= 2 MiB into 1 MiB page-aligned chunks (with >= 512 KiB tail)
        //   and sort by ascending fileOffset to maximize Apple NVMe throughput (+6-8% cold bandwidth).
        let splitTwoHalves = jobs.count <= 5
        var items: [(dst: UInt, off: Int, len: Int, expert: Int)] = []
        items.reserveCapacity(jobs.count * (splitTwoHalves ? 2 : 3))
        var totalBytes = 0
        for j in jobs {
            let off = lay.fileOffset(expert: j.expert)
            let len = lay.readBytes(expert: j.expert)
            let dst = (j.isCold ? coldBase + UInt(j.slot * coldRec) : hotBase + UInt(j.slot * hotRec))
            totalBytes += len
            if len >= Self.splitThresholdBytes {
                if splitTwoHalves {
                    let half = (len / 2) & ~(PackedExperts.pageSize - 1)
                    if half > 0 && half < len {
                        items.append((dst, off, half, j.expert))
                        items.append((dst + UInt(half), off + half, len - half, j.expert))
                        continue
                    }
                } else {
                    var cur = 0
                    while len - cur >= Self.chunkReadBytes + Self.minTailChunkBytes {
                        items.append((dst + UInt(cur), off + cur, Self.chunkReadBytes, j.expert))
                        cur += Self.chunkReadBytes
                    }
                    items.append((dst + UInt(cur), off + cur, len - cur, j.expert))
                    continue
                }
            }
            items.append((dst, off, len, j.expert))
        }
        if items.count > 1 {
            items.sort { $0.off < $1.off }
        }

        let workItems = items
        let failures = UnsafeMutablePointer<Int32>.allocate(capacity: workItems.count)
        failures.initialize(repeating: 0, count: workItems.count)
        defer { failures.deallocate() }
        let sendableFail = UInt(bitPattern: failures)
        DispatchQueue.concurrentPerform(iterations: workItems.count) { i in
            let item = workItems[i]
            let dst = UnsafeMutableRawPointer(bitPattern: item.dst)!
            var done = 0
            while done < item.len {
                let n = pread(fd, dst + done, item.len - done, off_t(item.off + done))
                if n <= 0 {
                    if n < 0 && errno == EINTR { continue }
                    UnsafeMutablePointer<Int32>(bitPattern: sendableFail)![i] = n == 0 ? EIO : errno
                    return
                }
                done += n
            }
        }
        for i in 0..<workItems.count where failures[i] != 0 {
            throw SafetensorsError.io("pread layer \(layer) expert \(workItems[i].expert): \(String(cString: strerror(failures[i])))")
        }
        let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        lock.lock()
        _stats.reads += jobs.count
        _stats.bytes += totalBytes
        _stats.seconds += dt
        lock.unlock()
    }

    /// Launch `load` asynchronously on the NVMe I/O queue so GPU attention + shared_experts execute in parallel.
    public final class AsyncLoadHandle: @unchecked Sendable {
        private let group = DispatchGroup()
        private let lock = NSLock()
        private var err: Error?
        fileprivate func enter() { group.enter() }
        fileprivate func finish(_ error: Error?) {
            if let error { lock.lock(); err = error; lock.unlock() }
            group.leave()
        }
        public func wait() throws {
            group.wait()
            lock.lock(); defer { lock.unlock() }
            if let err { throw err }
        }
    }

    public func loadAsync(layer: Int, jobs: [LoadJob], hotSlab: ExpertSlab, coldSlab: SharedColdSlab?) -> AsyncLoadHandle? {
        guard !jobs.isEmpty else { return nil }
        let handle = AsyncLoadHandle()
        handle.enter()
        ioQueue.async {
            do {
                try self.load(layer: layer, jobs: jobs, hotSlab: hotSlab, coldSlab: coldSlab)
                handle.finish(nil)
            } catch {
                handle.finish(error)
            }
        }
        return handle
    }

    /// Read a batch of experts (potentially spanning multiple layers) concurrently into `coldSlab` slots.
    /// Used by `SelfSpecPrefetcher` to keep NVMe queue depth saturated across layers during drafting and verify.
    public func loadColdBatch(items: [(layer: Int, expert: Int, coldSlot: Int)], coldSlab: SharedColdSlab) throws {
        guard !items.isEmpty else { return }
        let coldRec = coldSlab.recordBytes
        let coldBase = UInt(bitPattern: coldSlab.buffer.contents())
        let t0 = DispatchTime.now().uptimeNanoseconds

        let splitTwoHalves = items.count <= 5
        var work: [(fd: Int32, dst: UInt, off: Int, len: Int, layer: Int, expert: Int)] = []
        work.reserveCapacity(items.count * (splitTwoHalves ? 2 : 3))
        var totalBytes = 0
        for it in items {
            guard let fd = fds[it.layer], let lay = manifest.layer(it.layer) else {
                throw SafetensorsError.io("layer \(it.layer) not in packed manifest")
            }
            let off = lay.fileOffset(expert: it.expert)
            let len = lay.readBytes(expert: it.expert)
            let dst = coldBase + UInt(it.coldSlot * coldRec)
            totalBytes += len
            if len >= Self.splitThresholdBytes {
                if splitTwoHalves {
                    let half = (len / 2) & ~(PackedExperts.pageSize - 1)
                    if half > 0 && half < len {
                        work.append((fd, dst, off, half, it.layer, it.expert))
                        work.append((fd, dst + UInt(half), off + half, len - half, it.layer, it.expert))
                        continue
                    }
                } else {
                    var cur = 0
                    while len - cur >= Self.chunkReadBytes + Self.minTailChunkBytes {
                        work.append((fd, dst + UInt(cur), off + cur, Self.chunkReadBytes, it.layer, it.expert))
                        cur += Self.chunkReadBytes
                    }
                    work.append((fd, dst + UInt(cur), off + cur, len - cur, it.layer, it.expert))
                    continue
                }
            }
            work.append((fd, dst, off, len, it.layer, it.expert))
        }
        if work.count > 1 {
            work.sort { a, b in
                if a.fd != b.fd { return a.fd < b.fd }
                return a.off < b.off
            }
        }

        let workItems = work
        let failures = UnsafeMutablePointer<Int32>.allocate(capacity: workItems.count)
        failures.initialize(repeating: 0, count: workItems.count)
        defer { failures.deallocate() }
        let sendableFail = UInt(bitPattern: failures)
        DispatchQueue.concurrentPerform(iterations: workItems.count) { i in
            let item = workItems[i]
            let dst = UnsafeMutableRawPointer(bitPattern: item.dst)!
            var done = 0
            while done < item.len {
                let n = pread(item.fd, dst + done, item.len - done, off_t(item.off + done))
                if n <= 0 {
                    if n < 0 && errno == EINTR { continue }
                    UnsafeMutablePointer<Int32>(bitPattern: sendableFail)![i] = n == 0 ? EIO : errno
                    return
                }
                done += n
            }
        }
        for i in 0..<workItems.count where failures[i] != 0 {
            throw SafetensorsError.io("pread layer \(workItems[i].layer) expert \(workItems[i].expert): \(String(cString: strerror(failures[i])))")
        }
        let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        lock.lock()
        _stats.reads += items.count
        _stats.bytes += totalBytes
        _stats.seconds += dt
        lock.unlock()
    }
}
