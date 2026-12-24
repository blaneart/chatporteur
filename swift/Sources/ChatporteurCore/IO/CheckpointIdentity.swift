import CryptoKit
import Darwin
import Foundation

/// Named tensors whose raw bytes can be read in small pieces, without binding or mapping the whole tensor.
public protocol TensorSource: Sendable {
    func tensorShape(_ name: String) -> (dtype: TensorDType, shape: [Int])?
    /// Copy `count` bytes starting `offset` bytes into the tensor.
    func readBytes(_ name: String, offset: Int, count: Int, into dst: UnsafeMutableRawPointer) throws
}

/// Tells checkpoints apart by their learned weights. Two checkpoints with the same architecture have identical configs
/// and tensor shapes, so anything derived from the weights (expert packs, saved sessions) has to be tied to their bytes.
/// Hashing 40-110 GB at every load would take longer than loading, so the fingerprint reads small windows of every tensor
/// and a pack is compared in full only when its files or the checkpoint's changed since the last full comparison.
enum CheckpointIdentity {
    static let windowBytes = 4096
    /// Experts compared per packed layer. Requantized or retrained weights differ in every expert.
    static let expertsPerLayer = 64

    private enum Origin: Sendable {
        case tensor(String)
        case file(String)
    }

    private struct Window: Sendable {
        let origin: Origin
        let offset: Int
        let count: Int
    }

    /// Hex digest of the weights behind an engine: tensor names, shapes and sampled bytes, plus the `FileStamp` of the files
    /// they come from. The stamps catch an edit that falls between two windows, also one that put the modification time
    /// back. `packOnly` are the packed layers that `PackedExperts.verify` could not match with a copy in this checkpoint.
    /// On a volume that doesn't record changes reliably, every load gets its own fingerprint: sessions saved from it are
    /// not reused after a restart, since nothing can show that the weights are still the same.
    static func fingerprint(weights: WeightStore, packDirectory: String?, packOnly: [PackedLayer]) throws -> String {
        var sha = SHA256()
        func feed(_ s: String) { sha.update(data: Data((s + "\n").utf8)) }
        var windows: [Window] = []
        if let reader = (weights as? SafetensorsWeightStore)?.reader {
            for (path, stamp) in reader.fileStamps.sorted(by: { $0.key < $1.key }) {
                feed(stamp)
                if !FileStamp.showsEveryChange(path: path) { feed(UUID().uuidString) }
            }
            for (name, t) in reader.visionTensors.sorted(by: { $0.key < $1.key }) {
                feed("\(name) \(t.dtype.rawValue) \(t.shape) \(t.fileOffset)")
            }
        }
        for name in weights.tensorNames.sorted() {
            guard let (dtype, shape) = weights.tensorShape(name) else { continue }
            feed("\(name) \(dtype.rawValue) \(shape)")
            windows += spread(.tensor(name), byteCount: shape.reduce(dtype.byteSize, *))
        }
        if let packDirectory {
            for layer in packOnly {
                let path = (packDirectory as NSString).appendingPathComponent(layer.file)
                guard let stamp = FileStamp.of(path: path) else {
                    throw SafetensorsError.io("stat \(path): \(String(cString: strerror(errno)))")
                }
                feed("layer \(layer.layerIdx) \(layer.layoutDigest) \(stamp)")
                if !FileStamp.showsEveryChange(path: path) { feed(UUID().uuidString) }
                windows += spread(.file(path), byteCount: layer.fileBytes)
            }
        }
        sha.update(data: try read(windows, tensors: weights))
        return sha.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// The checkpoint tensors a packed layer holds a plain copy of, and the prefix of their names. Pruned packs store a
    /// rearranged W1, but W2 is still a plain copy.
    private static func shared(_ layer: PackedLayer, _ li: Int, _ tensors: TensorSource) -> (prefix: String, segments: [PackedSegment]) {
        var prefix = PackedExperts.switchPrefix(layer: li)
        if tensors.tensorShape(prefix + "w1.weight") == nil { prefix = "model.layers.\(li).mlp.experts." }
        return (prefix, layer.segments.filter {
            !(layer.isPrunedW1 && $0.name.hasPrefix("w1.")) && tensors.tensorShape(prefix + $0.name) != nil
        })
    }

    struct Comparison {
        /// Layers holding other weights.
        var foreign: [Int] = []
        /// Layers the checkpoint has no copy of, so there is nothing to compare (Flash keeps its experts only in the pack).
        var packOnly: [Int] = []
        /// Pruned layers whose records contradict the manifest.
        var damaged: [Int] = []
    }

    /// Compare a pack with the checkpoint's own copy of the same experts, and pruned records with the manifest.
    ///
    /// Samples find a pack of another model in milliseconds, but can miss a change to a few experts. So each layer in
    /// `complete` (default: all) is also compared byte for byte, unless `PackRecord` shows that this was done before and
    /// neither side's files nor the layer's layout changed since. That reads both copies once, 5 to 10 seconds for all of
    /// Nano. `PackedLayer.problem` must have accepted the layouts.
    static func compare(_ manifest: PackedManifest, in directory: String, with tensors: TensorSource,
                        complete: Set<Int>? = nil) throws -> Comparison {
        var foreign = Set<Int>()
        var packOnly: [Int] = []
        var windows: [Window] = []   // checkpoint, pack, checkpoint, pack, ...
        var layerOfPair: [Int] = []
        for li in manifest.layerIndices {
            guard let layer = manifest.layer(li) else { continue }
            let experts = layer.numExperts
            let (prefix, shared) = shared(layer, li, tensors)
            guard !shared.isEmpty else { packOnly.append(li); continue }
            let sameLayout = shared.allSatisfy { seg in
                guard let (dtype, shape) = tensors.tensorShape(prefix + seg.name) else { return false }
                return shape == [experts] + seg.shape && dtype.numpyName == seg.dtype
            } && PackedExperts.allStreamedSegments.allSatisfy {
                // The checkpoint's format decides which kernels are right, so the pack may not lack a part of it.
                tensors.tensorShape(prefix + $0) == nil || layer.segment($0) != nil
            }
            guard sameLayout else { foreign.insert(li); continue }
            let path = (directory as NSString).appendingPathComponent(layer.file)
            for (n, e) in stride(from: 0, to: experts, by: max(1, experts / expertsPerLayer)).enumerated() {
                let seg = shared[n % shared.count]
                let count = min(windowBytes, seg.nbytes)
                let start = seg.nbytes > count ? (n * 37 * windowBytes) % (seg.nbytes - count) : 0
                windows.append(Window(origin: .tensor(prefix + seg.name), offset: e * seg.nbytes + start, count: count))
                windows.append(Window(origin: .file(path), offset: layer.fileOffset(expert: e) + seg.offset + start,
                                      count: count))
                layerOfPair.append(li)
            }
        }
        let bytes = try read(windows, tensors: tensors)
        bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var at = 0
            for (pair, li) in layerOfPair.enumerated() {
                let count = windows[2 * pair].count
                if memcmp(base + at, base + at + count, count) != 0 { foreign.insert(li) }
                at += 2 * count
            }
        }
        // A pack of another model needs no closer look.
        if complete == nil && !foreign.isEmpty { return Comparison(foreign: foreign.sorted(), packOnly: packOnly) }

        var record = PackRecord.load(directory: directory)
        var pending: [(layer: PackedLayer, entry: PackRecord.Entry?)] = []
        for li in manifest.layerIndices where !foreign.contains(li) {
            guard complete?.contains(li) ?? true, let layer = manifest.layer(li) else { continue }
            let hasCopy = !packOnly.contains(li)
            guard hasCopy || layer.isPrunedW1 else { continue }
            // Taken before the comparison, so a change during it is noticed the next time.
            let entry = PackRecord.entry(for: layer, li, in: directory, tensors: tensors, hasCopy: hasCopy)
            if entry == nil || record.layers[String(li)] != entry { pending.append((layer, entry)) }
        }
        guard !pending.isEmpty else { return Comparison(foreign: foreign.sorted(), packOnly: packOnly) }
        let damaged = Set(try pending.map(\.layer).filter { try !$0.prunedRecordsAreConsistent(in: directory) }.map(\.layerIdx))
        let different = try differing(pending.map(\.layer.layerIdx).filter { !packOnly.contains($0) && !damaged.contains($0) },
                                      of: manifest, in: directory, from: tensors)
        for (layer, entry) in pending {
            let li = layer.layerIdx
            record.layers[String(li)] = different.contains(li) || damaged.contains(li) ? nil : entry
        }
        record.save(directory: directory)
        return Comparison(foreign: foreign.union(different).sorted(), packOnly: packOnly, damaged: damaged.sorted())
    }

    /// The layers whose experts are not all byte-identical to the checkpoint's.
    private static func differing(_ layers: [Int], of manifest: PackedManifest, in directory: String,
                                  from tensors: TensorSource) throws -> Set<Int> {
        struct Job: Sendable { let li, expert: Int; let path, prefix: String; let layer: PackedLayer; let segments: [PackedSegment] }
        var jobs: [Job] = []
        for li in layers {
            guard let layer = manifest.layer(li) else { continue }
            let (prefix, segments) = shared(layer, li, tensors)
            let path = (directory as NSString).appendingPathComponent(layer.file)
            for e in 0..<layer.numExperts {
                jobs.append(Job(li: li, expert: e, path: path, prefix: prefix, layer: layer, segments: segments))
            }
        }
        let all = jobs, failure = FirstError(), found = LayerSet()
        DispatchQueue.concurrentPerform(iterations: all.count) { i in
            let job = all[i]
            guard failure.error == nil, !found.contains(job.li) else { return }
            let start = job.segments.map(\.offset).min() ?? 0
            let end = job.segments.map { $0.offset + $0.nbytes }.max() ?? 0
            let largest = job.segments.map(\.nbytes).max() ?? 0
            let packed = UnsafeMutableRawPointer.allocate(byteCount: max(1, end - start), alignment: PackedExperts.pageSize)
            let original = UnsafeMutableRawPointer.allocate(byteCount: max(1, largest), alignment: PackedExperts.pageSize)
            defer { packed.deallocate(); original.deallocate() }
            do {
                try readUncached(job.path, offset: job.layer.fileOffset(expert: job.expert) + start, count: end - start, into: packed)
                for seg in job.segments {
                    try tensors.readBytes(job.prefix + seg.name, offset: job.expert * seg.nbytes, count: seg.nbytes, into: original)
                    guard memcmp(packed + (seg.offset - start), original, seg.nbytes) == 0 else { found.insert(job.li); return }
                }
            } catch {
                failure.set(error)
            }
        }
        if let e = failure.error { throw e }
        return found.all
    }

    /// One window per 16 MiB, at least one and at most 16, spread evenly from the first byte to the last.
    private static func spread(_ origin: Origin, byteCount: Int) -> [Window] {
        guard byteCount > 0 else { return [] }
        let count = min(windowBytes, byteCount)
        let n = min(16, 1 + byteCount >> 24)
        return (0..<n).map { i in
            Window(origin: origin, offset: n == 1 ? (byteCount - count) / 2 : (byteCount - count) / (n - 1) * i, count: count)
        }
    }

    /// Read every window, back to back. Many small reads are in flight at once, as NVMe needs to be fast.
    private static func read(_ windows: [Window], tensors: TensorSource) throws -> Data {
        var starts: [Int] = []
        starts.reserveCapacity(windows.count)
        var total = 0
        for w in windows { starts.append(total); total += w.count }
        guard total > 0 else { return Data() }
        var out = Data(count: total)
        let failure = FirstError()
        let offsets = starts
        out.withUnsafeMutableBytes { raw in
            let base = UInt(bitPattern: raw.baseAddress!)
            DispatchQueue.concurrentPerform(iterations: windows.count) { i in
                let w = windows[i]
                let dst = UnsafeMutableRawPointer(bitPattern: base + UInt(offsets[i]))!
                do {
                    switch w.origin {
                    case .tensor(let name): try tensors.readBytes(name, offset: w.offset, count: w.count, into: dst)
                    case .file(let path): try readUncached(path, offset: w.offset, count: w.count, into: dst)
                    }
                } catch {
                    failure.set(error)
                }
            }
        }
        if let e = failure.error { throw e }
        return out
    }

    private final class LayerSet: @unchecked Sendable {
        private let lock = NSLock()
        private var layers = Set<Int>()
        func insert(_ li: Int) { lock.lock(); layers.insert(li); lock.unlock() }
        func contains(_ li: Int) -> Bool { lock.lock(); defer { lock.unlock() }; return layers.contains(li) }
        var all: Set<Int> { lock.lock(); defer { lock.unlock() }; return layers }
    }

    private final class FirstError: @unchecked Sendable {
        private let lock = NSLock()
        private var first: Error?
        func set(_ e: Error) { lock.lock(); if first == nil { first = e }; lock.unlock() }
        var error: Error? { lock.lock(); defer { lock.unlock() }; return first }
    }
}

/// Which files a pack was last found, or made, byte-identical to, and how the manifest described it then. Kept next to the
/// pack. Losing it or failing to write it only costs another full comparison.
struct PackRecord: Codable, Equatable {
    struct Entry: Codable, Equatable {
        /// `FileStamp` of the layer's packed file.
        var packed: String
        /// `PackedLayer.layoutDigest`: the same file read at other offsets or shapes holds other experts.
        var layout: String
        /// `FileStamp` of every checkpoint file the layer's experts come from. Empty if only the pack has them.
        var checkpoint: [String]
    }

    var layers: [String: Entry] = [:]

    static func load(directory: String) -> PackRecord {
        let url = URL(fileURLWithPath: directory).appendingPathComponent(PackedExperts.verificationName)
        return (try? JSONDecoder().decode(PackRecord.self, from: Data(contentsOf: url))) ?? PackRecord()
    }

    func save(directory: String) {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let url = URL(fileURLWithPath: directory).appendingPathComponent(PackedExperts.verificationName)
        try? enc.encode(self).write(to: url, options: .atomic)
    }

    /// Nil if the weights don't come from files, so nothing can show later that they are still the same.
    /// `hasCopy`: the checkpoint holds these experts too, and they were compared with it.
    static func entry(for layer: PackedLayer, _ li: Int, in directory: String, tensors: TensorSource,
                      hasCopy: Bool = true) -> Entry? {
        guard let reader = (tensors as? SafetensorsReader) ?? (tensors as? SafetensorsWeightStore)?.reader,
              let packed = FileStamp.of(path: (directory as NSString).appendingPathComponent(layer.file)) else { return nil }
        guard hasCopy else { return Entry(packed: packed, layout: layer.layoutDigest, checkpoint: []) }
        let prefix = PackedExperts.expertPrefix(reader: reader, layer: li)
        let shards = Set(layer.segments.compactMap { reader.tensors[prefix + $0.name]?.shard })
        let stamps = shards.compactMap { reader.shards[$0]?.stamp }
        guard !stamps.isEmpty, stamps.count == shards.count else { return nil }
        return Entry(packed: packed, layout: layer.layoutDigest, checkpoint: stamps.sorted())
    }
}

/// Name, size, modification and status-change time of a file. The last one can't be set back, so it also shows an edit
/// that kept the modification time.
enum FileStamp {
    static func of(path: String) -> String? {
        var st = stat()
        return stat(path, &st) == 0 ? of(st, path: path) : nil
    }

    /// False on volumes like exFAT that have no status-change time and report the modification time in its place.
    static func showsEveryChange(path: String) -> Bool {
        var fs = statfs()
        guard statfs(path, &fs) == 0 else { return false }
        let type = withUnsafeBytes(of: &fs.f_fstypename) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        return type == "apfs" || type == "hfs"
    }

    static func of(_ st: stat, path: String) -> String {
        "\((path as NSString).lastPathComponent) \(st.st_size) \(st.st_mtimespec.tv_sec).\(st.st_mtimespec.tv_nsec) "
            + "\(st.st_ctimespec.tv_sec).\(st.st_ctimespec.tv_nsec)"
    }
}

/// Read `count` bytes at absolute file `offset` into `dst` (uncached `pread`, so the copy does not also leave the source
/// pages in the unified-memory file cache).
func readUncached(_ path: String, offset: Int, count: Int, into dst: UnsafeMutableRawPointer,
                  isCancelled: () -> Bool = { false }) throws {
    let fd = open(path, O_RDONLY)
    guard fd >= 0 else { throw SafetensorsError.io("open \(path): \(String(cString: strerror(errno)))") }
    defer { close(fd) }
    _ = fcntl(fd, F_NOCACHE, 1)
    var done = 0
    while done < count {
        if isCancelled() { throw CancellationError() }
        let n = pread(fd, dst + done, min(count - done, 1 << 26), off_t(offset + done))
        if n < 0 && errno == EINTR { continue }
        guard n > 0 else {
            throw SafetensorsError.io("pread \(path) @\(offset + done): \(n < 0 ? String(cString: strerror(errno)) : "EOF")")
        }
        done += n
    }
}

extension PackedExperts {
    /// The selected pack holds the experts of some other checkpoint.
    public struct WrongCheckpoint: Error, LocalizedError, CustomStringConvertible {
        public let packDirectory: String
        public let checkpointDirectory: String
        /// Packed layers that differ from the checkpoint. Empty when the checkpoint has no copy to compare with.
        public let layers: [Int]

        public var errorDescription: String? { description }
        public var description: String {
            if layers.isEmpty {
                return "The expert pack in \(packDirectory) can't be checked: \(checkpointDirectory) has no other copy of "
                    + "these experts. Use the pack that came with this model, in its packed_experts folder "
                    + "(a symbolic link is fine)."
            }
            return "The expert pack in \(packDirectory) was made from different weights than \(checkpointDirectory) "
                + "(\(layers.count) layer\(layers.count == 1 ? "" : "s") differ). Pack this model's experts again, "
                + "or choose the folder that holds its own pack."
        }
    }

    /// Check that a pack belongs to `weights` before its experts replace the checkpoint's. Returns the layers that are
    /// not proven to be a plain copy of the checkpoint's: those only the pack holds, and those with a pruned W1.
    /// `checkLayouts` comes first.
    static func verify(_ manifest: PackedManifest, in directory: String, against weights: WeightStore) throws -> [PackedLayer] {
        let checkpoint = (weights as? SafetensorsWeightStore)?.reader.directory
        let result = try CheckpointIdentity.compare(manifest, in: directory, with: weights), packOnly = result.packOnly
        func refuse(_ layers: [Int]) -> WrongCheckpoint {
            WrongCheckpoint(packDirectory: directory, checkpointDirectory: checkpoint ?? "this checkpoint", layers: layers)
        }
        guard result.foreign.isEmpty else { throw refuse(result.foreign) }
        guard result.damaged.isEmpty else {
            throw DamagedPack(packDirectory: directory, reason: "the experts of layer "
                + result.damaged.map(String.init).joined(separator: ", ") + " are not where the manifest says")
        }
        if !packOnly.isEmpty {
            // Nothing to compare with, so the pack must be the one stored with, or made from, this very folder.
            func real(_ path: String) -> String {
                URL(fileURLWithPath: path).resolvingSymlinksInPath().standardizedFileURL.path
            }
            guard let checkpoint else { throw refuse([]) }
            let embedded = real((checkpoint as NSString).appendingPathComponent("packed_experts"))
            guard real(directory) == embedded || (!manifest.source.isEmpty && real(manifest.source) == real(checkpoint))
            else { throw refuse([]) }
        }
        return manifest.layerIndices.compactMap { manifest.layer($0) }.filter { packOnly.contains($0.layerIdx) || $0.isPrunedW1 }
    }
}
