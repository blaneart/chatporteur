import Darwin
import Foundation
import Metal

public enum SafetensorsError: Error, LocalizedError, CustomStringConvertible {
    case io(String)
    case badHeader(String)
    case missingTensor(String)
    case dtype(String)
    case stalled(file: String)

    public var description: String {
        switch self {
        case .io(let s): return "safetensors I/O: \(s)"
        case .badHeader(let s): return "safetensors header: \(s)"
        case .missingTensor(let s): return "missing tensor \(s)"
        case .dtype(let s): return "dtype: \(s)"
        case .stalled(let file):
            return "The SSD stopped answering while the model was reading \(file). Try again. If this comes back, restart your Mac."
        }
    }

    public var errorDescription: String? { description }
}

public enum TensorDType: String, Sendable, Codable {
    case bf16 = "BF16", f16 = "F16", f32 = "F32", u8 = "U8", i8 = "I8", u16 = "U16", i16 = "I16"
    case u32 = "U32", i32 = "I32", u64 = "U64", i64 = "I64", f64 = "F64", bool = "BOOL"

    public var byteSize: Int {
        switch self {
        case .u8, .i8, .bool: return 1
        case .bf16, .f16, .u16, .i16: return 2
        case .f32, .u32, .i32: return 4
        case .u64, .i64, .f64: return 8
        }
    }

    /// numpy-style name used by the `.mfpack` manifest.
    public var numpyName: String {
        switch self {
        case .bf16: return "bfloat16"
        case .f16: return "float16"
        case .f32: return "float32"
        case .u8: return "uint8"
        case .i8: return "int8"
        case .u16: return "uint16"
        case .i16: return "int16"
        case .u32: return "uint32"
        case .i32: return "int32"
        case .u64: return "uint64"
        case .i64: return "int64"
        case .f64: return "float64"
        case .bool: return "bool"
        }
    }
}

/// One tensor inside a (possibly memory-mapped) shard.
public struct TensorInfo: Sendable {
    public let name: String
    public let dtype: TensorDType
    public let shape: [Int]
    public let shard: String
    /// Absolute byte offset inside the shard file.
    public let fileOffset: Int
    public let byteCount: Int

    public var elementCount: Int { shape.reduce(1, *) }
}

/// A memory-mapped safetensors file.
public final class MappedShard: @unchecked Sendable {
    public let path: String
    public let base: UnsafeMutableRawPointer
    public let mappedLength: Int
    public let fileLength: Int
    public let headerLength: Int
    /// `FileStamp` of the mapped file when it was opened.
    let stamp: String
    private var gpuBuffer: MTLBuffer?
    private let lock = NSLock()

    public init(path: String) throws {
        self.path = path
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { throw SafetensorsError.io("open \(path): \(String(cString: strerror(errno)))") }
        defer { close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0 else { throw SafetensorsError.io("fstat \(path)") }
        fileLength = Int(st.st_size)
        stamp = FileStamp.of(st, path: path)
        guard fileLength >= 8 else { throw SafetensorsError.badHeader("\(path) too small") }
        let ps = MetalContext.pageSize
        mappedLength = (fileLength + ps - 1) / ps * ps
        // Copy-on-write private mapping: pages stay file-backed (zero-copy, evictable) while Metal is
        // free to treat the region as an ordinary read/write shared-storage allocation.
        guard let p = mmap(nil, mappedLength, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0), p != MAP_FAILED else {
            throw SafetensorsError.io("mmap \(path): \(String(cString: strerror(errno)))")
        }
        base = p
        let length = base.loadUnaligned(as: UInt64.self).littleEndian
        guard length > 0, length <= UInt64(fileLength - 8) else {
            munmap(base, mappedLength)
            throw SafetensorsError.badHeader("\(path): header length \(length)")
        }
        headerLength = Int(length)
    }

    deinit { munmap(base, mappedLength) }

    public var dataStart: Int { 8 + headerLength }

    public func headerJSON() throws -> [String: Any] {
        let data = Data(bytesNoCopy: base + 8, count: headerLength, deallocator: .none)
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw SafetensorsError.badHeader("\(path): not a JSON object")
        }
        return obj
    }

    /// Zero-copy `MTLBuffer` over the whole mapped file (page-aligned `bytesNoCopy`).
    public func buffer(context: MetalContext) throws -> MTLBuffer {
        lock.lock(); defer { lock.unlock() }
        if let b = gpuBuffer { return b }
        let b = try context.makeNoCopyBuffer(pointer: base, length: mappedLength)
        b.label = (path as NSString).lastPathComponent
        gpuBuffer = b
        return b
    }

    /// The zero-copy buffer if one was ever requested (nil for shards whose tensors were all copied).
    public var existingBuffer: MTLBuffer? {
        lock.lock(); defer { lock.unlock() }
        return gpuBuffer
    }

    /// Read `count` bytes at absolute file `offset` into `dst` (uncached `pread`, so the copy does not also
    /// leave the source pages in the unified-memory file cache).
    public func read(into dst: UnsafeMutableRawPointer, offset: Int, count: Int, isCancelled: () -> Bool = { false }) throws {
        try readUncached(path, offset: offset, count: count, into: dst, isCancelled: isCancelled)
    }
}

/// Zero-copy safetensors reader: single file or multi-shard `model.safetensors.index.json` checkpoints.
public final class SafetensorsReader: TensorSource, @unchecked Sendable {
    public static let visionPrefixes = ["vision_tower.", "multi_modal_projector.",
                                        "language_model.vision_tower.", "model.vision_tower."]

    public let directory: String
    public private(set) var tensors: [String: TensorInfo] = [:]
    /// Header metadata of skipped vision/projector tensors (recorded with zero RAM/GPU allocation so
    /// `PixtralVisionEncoder` can stream them on demand via `pread` without pinning 3.11 GiB in unified RAM).
    public private(set) var visionTensors: [String: TensorInfo] = [:]
    private var visionShardPaths: [String: String] = [:]
    /// Path and `FileStamp` of every file this checkpoint reads tensors from, vision weights included, as they were when
    /// this reader opened them. A file replaced since then doesn't lend its identity to the weights read here.
    private(set) var fileStamps: [String: String] = [:]
    private let visionFDLock = NSLock()
    private var visionFDs: [String: Int32] = [:]
    public private(set) var shards: [String: MappedShard] = [:]
    public private(set) var skippedTensorCount = 0
    public private(set) var skippedBytes = 0
    public let metadata: [String: String]

    /// - Parameters:
    ///   - path: a directory (with `model.safetensors.index.json` or `*.safetensors`) or a single file.
    ///   - skipVision: drop Pixtral vision tower / projector tensors at header-parse time.
    ///   - stripLanguagePrefix: normalize `language_model.` prefixes away.
    public init(path: String, skipVision: Bool = true, stripLanguagePrefix: Bool = true) throws {
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDir) else {
            throw SafetensorsError.io("\(path) does not exist")
        }
        var files: [String]
        if isDir.boolValue {
            directory = path
            let index = (path as NSString).appendingPathComponent("model.safetensors.index.json")
            if FileManager.default.fileExists(atPath: index) {
                let data = try Data(contentsOf: URL(fileURLWithPath: index))
                guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let wm = obj["weight_map"] as? [String: String] else {
                    throw SafetensorsError.badHeader("bad index \(index)")
                }
                files = Array(Set(wm.values)).sorted()
            } else {
                files = try FileManager.default.contentsOfDirectory(atPath: path)
                    .filter { $0.hasSuffix(".safetensors") }.sorted()
            }
            files = files.map { (path as NSString).appendingPathComponent($0) }
        } else {
            directory = (path as NSString).deletingLastPathComponent
            files = [path]
        }
        guard !files.isEmpty else { throw SafetensorsError.io("no .safetensors files in \(path)") }
        var meta: [String: String] = [:]
        for file in files {
            let shard = try MappedShard(path: file)
            let header = try shard.headerJSON()
            let shardName = (file as NSString).lastPathComponent
            var used = false
            for (rawName, value) in header {
                if rawName == "__metadata__" {
                    if let m = value as? [String: String] { meta.merge(m) { a, _ in a } }
                    continue
                }
                let info = try Self.tensorInfo(rawName, value, in: shard, named: shardName)
                if skipVision && Self.visionPrefixes.contains(where: { rawName.hasPrefix($0) }) {
                    skippedTensorCount += 1
                    skippedBytes += info.byteCount
                    visionTensors[rawName] = info
                    visionShardPaths[shardName] = file
                    fileStamps[file] = shard.stamp
                    continue
                }
                var name = rawName
                if stripLanguagePrefix && name.hasPrefix("language_model.") {
                    name.removeFirst("language_model.".count)
                }
                tensors[name] = TensorInfo(name: name, dtype: info.dtype, shape: info.shape, shard: shardName,
                                           fileOffset: info.fileOffset, byteCount: info.byteCount)
                used = true
            }
            if used {
                shards[shardName] = shard
                fileStamps[file] = shard.stamp
            }
        }
        // Optional sidecar `vision.safetensors` (e.g. official Flash 422B vision weights attached alongside
        // a text-only quantized checkpoint). Parsed for header offsets only and unmapped immediately (zero idle RAM).
        if isDir.boolValue && skipVision && visionTensors.isEmpty {
            let sidecar = (path as NSString).appendingPathComponent("vision.safetensors")
            if FileManager.default.fileExists(atPath: sidecar), !files.contains(sidecar) {
                let shard = try MappedShard(path: sidecar)
                let header = try shard.headerJSON()
                let shardName = "vision.safetensors"
                for (rawName, value) in header {
                    if rawName == "__metadata__" { continue }
                    guard Self.visionPrefixes.contains(where: { rawName.hasPrefix($0) }),
                          let info = try? Self.tensorInfo(rawName, value, in: shard, named: shardName) else { continue }
                    skippedTensorCount += 1
                    skippedBytes += info.byteCount
                    visionTensors[rawName] = info
                    visionShardPaths[shardName] = sidecar
                    fileStamps[sidecar] = shard.stamp
                }
            }
        }
        metadata = meta
    }

    /// A header entry whose bytes lie inside the file and match its shape, so nothing reads past them later.
    private static func tensorInfo(_ name: String, _ value: Any, in shard: MappedShard, named shardName: String) throws -> TensorInfo {
        guard let d = value as? [String: Any], let dt = d["dtype"] as? String,
              let shape = d["shape"] as? [Int], let offs = d["data_offsets"] as? [Int], offs.count == 2,
              offs[0] >= 0, offs[0] <= offs[1], offs[1] <= shard.fileLength - shard.dataStart else {
            throw SafetensorsError.badHeader("\(shardName): bad entry \(name)")
        }
        guard let dtype = TensorDType(rawValue: dt) else { throw SafetensorsError.dtype("\(name): \(dt)") }
        var bytes = dtype.byteSize
        for n in shape {
            let (product, overflow) = bytes.multipliedReportingOverflow(by: n)
            guard n >= 0, !overflow else { throw SafetensorsError.badHeader("\(shardName): bad shape of \(name)") }
            bytes = product
        }
        guard bytes == offs[1] - offs[0] else {
            throw SafetensorsError.badHeader("\(shardName): \(name) has \(offs[1] - offs[0]) bytes, its shape needs \(bytes)")
        }
        return TensorInfo(name: name, dtype: dtype, shape: shape, shard: shardName,
                          fileOffset: shard.dataStart + offs[0], byteCount: bytes)
    }

    public var tensorNames: [String] { tensors.keys.sorted() }
    public var totalBytes: Int { tensors.values.reduce(0) { $0 + $1.byteCount } }

    public func info(_ name: String) throws -> TensorInfo {
        guard let t = tensors[name] else { throw SafetensorsError.missingTensor(name) }
        return t
    }

    public func tensorShape(_ name: String) -> (dtype: TensorDType, shape: [Int])? {
        tensors[name].map { ($0.dtype, $0.shape) }
    }

    public func readBytes(_ name: String, offset: Int, count: Int, into dst: UnsafeMutableRawPointer) throws {
        let t = try info(name)
        guard let shard = shards[t.shard] else { throw SafetensorsError.io("shard \(t.shard) not mapped") }
        guard offset >= 0, count >= 0, offset + count <= t.byteCount else {
            throw SafetensorsError.io("\(name): bytes \(offset)..<\(offset + count) are outside the tensor")
        }
        try shard.read(into: dst, offset: t.fileOffset + offset, count: count)
    }

    /// Raw host pointer to a tensor's bytes (inside the mmap).
    public func rawPointer(_ name: String) throws -> UnsafeRawPointer {
        let t = try info(name)
        guard let shard = shards[t.shard] else { throw SafetensorsError.io("shard \(t.shard) not mapped") }
        return UnsafeRawPointer(shard.base + t.fileOffset)
    }

    /// Byte alignment a GPU kernel needs to read a tensor of `dtype` (widest vector load used on it:
    /// `bfloat4` for BF16/F16 dense matrices, `uint`/`uchar4` for packed U32 / U8 tensors, `float4` for F32).
    ///
    /// Apple GPUs do **not** fault on misaligned loads: they silently mask the low address bits, i.e. read the
    /// wrong bytes. MLX writes unpadded safetensors headers, so most real-checkpoint tensors start at odd offsets.
    public static func requiredAlignment(_ dtype: TensorDType) -> Int {
        switch dtype {
        case .bf16, .f16, .u16, .i16: return 8
        case .u8, .i8, .bool, .u32, .i32: return 4
        case .f32, .u64, .i64, .f64: return 16
        }
    }

    /// A shard is bound zero-copy only when (almost) all of its bytes are kernel-aligned. Otherwise every tensor of
    /// it is copied and the shard is never wrapped in a no-copy buffer: pinning a whole shard while also holding
    /// copies of most of its tensors would double its unified-memory footprint.
    public static let zeroCopyAlignedFraction = 0.9

    /// Tensors that will never be bound to the GPU (e.g. NVMe-streamed `switch_mlp` experts). They are skipped by
    /// `prefetchAlignedCopies`, and a shard holding any of them is never wrapped as a whole-shard no-copy buffer
    /// (that would pin the streamed bytes in unified memory again); its other tensors are copied instead.
    public private(set) var excludedTensors: Set<String> = []
    public var excludedBytes: Int { excludedTensors.reduce(0) { $0 + (tensors[$1]?.byteCount ?? 0) } }

    /// Mark tensors as never GPU-bound. Call before any `bufferRef` / prefetch.
    public func exclude(_ names: Set<String>) {
        copyLock.lock(); defer { copyLock.unlock() }
        excludedTensors.formUnion(names.filter { tensors[$0] != nil })
        zeroCopyShards = [:]
    }

    public func isZeroCopyShard(_ shard: String) -> Bool {
        copyLock.lock(); defer { copyLock.unlock() }
        if let v = zeroCopyShards[shard] { return v }
        if tensors.values.contains(where: { $0.shard == shard && excludedTensors.contains($0.name) }) {
            zeroCopyShards[shard] = false
            return false
        }
        var aligned = 0, total = 0
        for t in tensors.values where t.shard == shard {
            total += t.byteCount
            if t.fileOffset % Self.bindingAlignment(t) == 0 { aligned += t.byteCount }
        }
        let v = total == 0 || Double(aligned) >= Self.zeroCopyAlignedFraction * Double(total)
        zeroCopyShards[shard] = v
        return v
    }

    private var zeroCopyShards: [String: Bool] = [:]
    private let copyLock = NSLock()
    private var alignedCopies: [String: MTLBuffer] = [:]
    /// Bytes of tensors that had to be copied into aligned buffers (misaligned in their shard).
    public private(set) var copiedBytes = 0
    public var copiedTensorCount: Int { copyLock.lock(); defer { copyLock.unlock() }; return alignedCopies.count }

    /// GPU binding of a tensor. Zero-copy (whole-shard no-copy buffer + byte offset) when the tensor's file offset
    /// satisfies `alignment` (default: `requiredAlignment(dtype)`); otherwise the bytes are read once into an aligned
    /// shared-storage buffer, since a misaligned binding would make the kernel read garbage.
    public func bufferRef(_ name: String, context: MetalContext, alignment: Int? = nil) throws -> BufferRef {
        let t = try info(name)
        guard let shard = shards[t.shard] else { throw SafetensorsError.io("shard \(t.shard) not mapped") }
        guard !isExcluded(name) else { throw SafetensorsError.io("\(name) is NVMe-streamed, not GPU-bound") }
        let align = max(1, alignment ?? Self.requiredAlignment(t.dtype))
        if let b = cachedCopy(name) { return BufferRef(b) }
        if t.fileOffset % align == 0 && isZeroCopyShard(t.shard) {
            return BufferRef(try shard.buffer(context: context), offset: t.fileOffset)
        }
        copyLock.lock(); defer { copyLock.unlock() }
        if let b = alignedCopies[name] { return BufferRef(b) }
        let b = try context.makeBuffer(length: t.byteCount, label: name)
        try shard.read(into: b.contents(), offset: t.fileOffset, count: t.byteCount)
        alignedCopies[name] = b
        copiedBytes += t.byteCount
        return BufferRef(b)
    }

    /// Decode any float tensor to `[Float]` (BF16 / F16 / F32).
    public func floats(_ name: String) throws -> [Float] {
        let t = try info(name)
        let p = try rawPointer(name)
        let n = t.elementCount
        return try decodeFloats(p, count: n, dtype: t.dtype, name: name)
    }

    /// Hint the kernel to drop the (clean, file-backed) mmap pages of these tensors after a one-pass read (packing).
    public func releasePages(_ infos: [TensorInfo]) {
        let ps = MetalContext.pageSize
        for t in infos {
            guard let shard = shards[t.shard], t.byteCount > 0 else { continue }
            let lo = t.fileOffset / ps * ps
            let hi = min(shard.mappedLength, (t.fileOffset + t.byteCount + ps - 1) / ps * ps)
            guard hi > lo else { continue }
            _ = madvise(shard.base + lo, hi - lo, MADV_DONTNEED)
        }
    }

    private func isExcluded(_ name: String) -> Bool {
        copyLock.lock(); defer { copyLock.unlock() }
        return excludedTensors.contains(name)
    }

    private func cachedCopy(_ name: String) -> MTLBuffer? {
        copyLock.lock(); defer { copyLock.unlock() }
        return alignedCopies[name]
    }

    /// Alignment `bufferRef` callers use for a tensor: scales / biases are read as scalars, everything else with
    /// its dtype's widest vector load.
    public static func bindingAlignment(_ t: TensorInfo) -> Int {
        t.name.hasSuffix(".scales") || t.name.hasSuffix(".biases") || t.name.hasSuffix(".rscale")
            ? t.dtype.byteSize : requiredAlignment(t.dtype)
    }

    /// Whether `bufferRef(name)` (with `bindingAlignment`) will have to copy the tensor.
    public func needsAlignedCopy(_ name: String) -> Bool {
        guard let t = tensors[name] else { return false }
        return t.fileOffset % Self.bindingAlignment(t) != 0 || !isZeroCopyShard(t.shard)
    }

    /// Eagerly read every GPU-bound tensor that needs an aligned copy, `threads` preads in flight (one-time load
    /// cost; NVMe needs several outstanding reads to reach full bandwidth). F32 and 1-D BF16 tensors are skipped:
    /// the engine decodes those on the CPU. Returns the number of bytes copied.
    /// Throws `CancellationError` soon after `isCancelled`, which runs on several threads, turns true.
    @discardableResult
    public func prefetchAlignedCopies(context: MetalContext, threads: Int = 8,
                                      include: (String) -> Bool = { _ in true },
                                      isCancelled: @Sendable () -> Bool = { false }) throws -> Int {
        let excluded = excludedTensors
        let todo = tensors.values
            .filter { t in
                t.dtype != .f32 && !(t.shape.count == 1 && (t.dtype == .bf16 || t.dtype == .f16))
                    && !excluded.contains(t.name) && include(t.name) && needsAlignedCopy(t.name) && cachedCopy(t.name) == nil
            }
            .sorted { $0.byteCount > $1.byteCount }
        guard !todo.isEmpty else { return 0 }
        var allocated: [MTLBuffer] = []
        allocated.reserveCapacity(todo.count)
        for t in todo { allocated.append(try context.makeBuffer(length: t.byteCount, label: t.name)) }
        let job = CopyJob(zip(todo, allocated).map { ($0, $1.contents()) })
        let shardMap = shards
        DispatchQueue.concurrentPerform(iterations: max(1, min(threads, todo.count))) { _ in
            while let (t, dst) = job.next() {
                do {
                    guard let shard = shardMap[t.shard] else { throw SafetensorsError.io("shard \(t.shard) not mapped") }
                    try shard.read(into: dst, offset: t.fileOffset, count: t.byteCount, isCancelled: isCancelled)
                } catch {
                    job.fail(error)
                    return
                }
            }
        }
        if let e = job.error { throw e }
        copyLock.lock(); defer { copyLock.unlock() }
        var total = 0
        for (t, b) in zip(todo, allocated) where alignedCopies[t.name] == nil {
            alignedCopies[t.name] = b
            total += t.byteCount
        }
        copiedBytes += total
        return total
    }

    /// Every GPU buffer handed out so far: zero-copy shard buffers that are actually bound + aligned copies.
    /// (Shards whose tensors were all copied are not wrapped, so they are never pinned twice.)
    public var boundBuffers: [MTLBuffer] {
        copyLock.lock(); defer { copyLock.unlock() }
        return shards.keys.sorted().compactMap { shards[$0]?.existingBuffer } + alignedCopies.keys.sorted().map { alignedCopies[$0]! }
    }

    /// Zero-copy buffers over every shard (forces creation).
    public func allBuffers(context: MetalContext) throws -> [MTLBuffer] {
        try shards.values.map { try $0.buffer(context: context) }
    }

    deinit {
        for fd in visionFDs.values where fd >= 0 { Darwin.close(fd) }
    }

    /// True if skipped vision/projector tensors were recorded in the checkpoint headers.
    public var hasVisionTensors: Bool { !visionTensors.isEmpty }

    /// Look up header metadata for a vision/projector tensor (checks both `visionTensors` and `tensors`).
    public func visionInfo(_ name: String) -> TensorInfo? {
        visionTensors[name] ?? tensors[name]
    }

    /// Read a vision/projector tensor directly from its safetensors shard via `pread` (zero wired-RAM overhead).
    public func readVisionTensor(_ name: String, into dst: UnsafeMutableRawPointer) throws {
        guard let t = visionInfo(name) else { throw SafetensorsError.missingTensor(name) }
        if let shard = shards[t.shard] {
            try shard.read(into: dst, offset: t.fileOffset, count: t.byteCount)
            return
        }
        guard let path = visionShardPaths[t.shard] else {
            throw SafetensorsError.io("vision shard \(t.shard) path unavailable")
        }
        let fd: Int32 = try visionFDLock.withLock {
            if let existing = visionFDs[t.shard] { return existing }
            let opened = Darwin.open(path, O_RDONLY)
            guard opened >= 0 else {
                throw SafetensorsError.io("open \(path): \(String(cString: strerror(errno)))")
            }
            visionFDs[t.shard] = opened
            return opened
        }
        var done = 0
        while done < t.byteCount {
            let n = Darwin.pread(fd, dst + done, t.byteCount - done, off_t(t.fileOffset + done))
            if n < 0 && errno == EINTR { continue }
            guard n > 0 else {
                throw SafetensorsError.io("pread \(path) @\(t.fileOffset + done): \(n < 0 ? String(cString: strerror(errno)) : "EOF")")
            }
            done += n
        }
    }

    /// Decode a small 1-D vision norm tensor to `[Float]` via `pread`.
    public func readVisionFloats(_ name: String) throws -> [Float] {
        guard let t = visionInfo(name) else { throw SafetensorsError.missingTensor(name) }
        var raw = Data(count: t.byteCount)
        try raw.withUnsafeMutableBytes { ptr in
            guard let base = ptr.baseAddress else { return }
            try readVisionTensor(name, into: base)
        }
        return try raw.withUnsafeBytes { ptr in
            try decodeFloats(ptr.baseAddress!, count: t.elementCount, dtype: t.dtype, name: name)
        }
    }
}

// MARK: - Writer (tests, synthetic checkpoints)

public enum SafetensorsWriter {
    public struct Entry {
        public var name: String
        public var dtype: TensorDType
        public var shape: [Int]
        public var data: Data
        public init(name: String, dtype: TensorDType, shape: [Int], data: Data) {
            self.name = name; self.dtype = dtype; self.shape = shape; self.data = data
        }
    }

    /// - Parameter dataStartModulo: `nil` pads the header so the data section starts 8-byte aligned (spec
    ///   recommendation). A value `r` instead pads until `(8 + header) % 16 == r`, reproducing the unpadded
    ///   headers MLX writes, where tensors start at arbitrary (often odd) file offsets.
    public static func write(_ entries: [Entry], to path: String, metadata: [String: String] = ["format": "mlx"],
                             dataStartModulo: Int? = nil, stream: Bool = false) throws {
        var header: [String: Any] = ["__metadata__": metadata]
        var offset = 0
        for e in entries {
            header[e.name] = ["dtype": e.dtype.rawValue, "shape": e.shape, "data_offsets": [offset, offset + e.data.count]]
            offset += e.data.count
        }
        var hdr = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        if let r = dataStartModulo {
            while (8 + hdr.count) % 16 != r % 16 { hdr.append(0x20) }
        } else {
            while (8 + hdr.count) % 8 != 0 { hdr.append(0x20) }
        }
        var out = Data()
        var len = UInt64(hdr.count).littleEndian
        withUnsafeBytes(of: &len) { out.append(contentsOf: $0) }
        out.append(hdr)
        if stream {
            // Installer shards can be several GiB. Keep the payload file-backed.
            let url = URL(fileURLWithPath: path)
            try out.write(to: url)
            let handle = try FileHandle(forWritingTo: url)
            defer { try? handle.close() }
            try handle.seekToEnd()
            for e in entries {
                for start in stride(from: 0, to: e.data.count, by: 4 << 20) {
                    try Task.checkCancellation()
                    try handle.write(contentsOf: e.data[start..<min(start + (4 << 20), e.data.count)])
                }
            }
            try handle.synchronize()
            return
        }
        for e in entries { out.append(e.data) }
        try out.write(to: URL(fileURLWithPath: path))
    }
}

/// Alignment-safe decode of a float tensor (safetensors offsets are not guaranteed to be aligned).
func decodeFloats(_ p: UnsafeRawPointer, count n: Int, dtype: TensorDType, name: String) throws -> [Float] {
    switch dtype {
    case .f32:
        var out = [Float](repeating: 0, count: n)
        out.withUnsafeMutableBytes { _ = memcpy($0.baseAddress!, p, n * 4) }
        return out
    case .bf16:
        var raw = [UInt16](repeating: 0, count: n)
        raw.withUnsafeMutableBytes { _ = memcpy($0.baseAddress!, p, n * 2) }
        return raw.map(BF16.toFloat)
    case .f16:
        var raw = [Float16](repeating: 0, count: n)
        raw.withUnsafeMutableBytes { _ = memcpy($0.baseAddress!, p, n * 2) }
        return raw.map(Float.init)
    default:
        throw SafetensorsError.dtype("\(name) is \(dtype.rawValue), not a float tensor")
    }
}

/// Work queue + first error for `prefetchAlignedCopies` (destinations are distinct, page-aligned buffers).
final class CopyJob: @unchecked Sendable {
    private let items: [(TensorInfo, UnsafeMutableRawPointer)]
    private var cursor = 0
    private(set) var error: Error?
    private let lock = NSLock()
    init(_ items: [(TensorInfo, UnsafeMutableRawPointer)]) { self.items = items }
    func next() -> (TensorInfo, UnsafeMutableRawPointer)? {
        lock.lock(); defer { lock.unlock() }
        guard error == nil, cursor < items.count else { return nil }
        cursor += 1
        return items[cursor - 1]
    }
    func fail(_ e: Error) { lock.lock(); if error == nil { error = e }; lock.unlock() }
}
