import Foundation
import XCTest
@testable import ChatporteurCore

/// The engine with FP8 context caches on its main layers. `PromptChunkTests` has a checkpoint with Nano's attention shapes;
/// the small one most engine tests use stays FP32. The kernels themselves are covered by `FP8CacheTests`.
final class FP8EngineTests: XCTestCase {
    static let cfg = PromptChunkTests.cfg

    private func makeEngine(fp8: Bool = true, step: Int = 4_096, slots: Int = 3) throws -> MistralEngine {
        var o = EngineOptions()
        o.maxContext = 4_096
        o.contextGrowthStep = step
        o.fp8Cache = fp8
        o.sessionSlots = slots
        o.lmHeadPasses = 4
        o.pinResidency = false
        return try MistralEngine(config: Self.cfg, weights: PromptChunkTests.store, options: o, context: TS.ctx)
    }

    private func prompt(_ seed: UInt64, _ n: Int) -> [Int] {
        var r = SplitMix64(seed: seed)
        return (0..<n).map { _ in Int(r.next() % 512) }
    }

    private func gen(_ e: MistralEngine, _ p: [Int], _ n: Int, cache: Bool = true,
                     _ change: (inout GenerationOptions) -> Void = { _ in }) throws -> ([Int], TelemetrySnapshot) {
        var o = GenerationOptions(maxTokens: n, useMTP: true)
        o.stopOnEOS = false
        o.usePrefixCache = cache
        change(&o)
        let r = try e.generateTokens(prompt: p, options: o)
        return (r.tokens, r.telemetry)
    }

    private func cacheBytes(_ e: MistralEngine) -> [Data] {
        e.layers.compactMap(\.mqa).flatMap(\.rowBuffers).map { Data(bytes: $0.buffer.contents(), count: e.position * $0.rowBytes) }
    }

    private func isFP8(_ a: MistralEngine.MQALayer) -> Bool { if case .fp8 = a.kv { return true } else { return false } }

    func testMainLayersAreFP8AndTheMTPLayerIsNot() throws {
        let e = try makeEngine(), off = try makeEngine(fp8: false)
        XCTAssertTrue(e.usesFP8Cache)
        XCTAssertTrue(e.layers.compactMap(\.mqa).allSatisfy(isFP8))
        XCTAssertFalse(isFP8(try XCTUnwrap(e.mtp).mqa))
        XCTAssertFalse(off.usesFP8Cache)
        XCTAssertFalse(off.layers.compactMap(\.mqa).contains(where: isFP8))
        XCTAssertFalse(MistralModelConfig.synthetic().supportsFP8Cache)
        XCTAssertTrue(MistralModelConfig().supportsFP8Cache)
    }

    func testMemoryEstimateMatchesTheBuffers() throws {
        for fp8 in [true, false] {
            let e = try makeEngine(fp8: fp8)
            let all = e.layers.compactMap(\.mqa) + [try XCTUnwrap(e.mtp).mqa]
            let rowBytes = all.flatMap(\.rowBuffers).reduce(0) { $0 + $1.rowBytes }
            XCTAssertEqual(Self.cfg.kvCacheBytes(maxContext: 1, maxRows: 0, fp8: fp8), rowBytes)
        }
        let nano = MistralModelConfig()
        XCTAssertEqual(nano.kvCacheBytes(maxContext: 1, includeMTP: false, maxRows: 0, fp8: true), 8 * (528 + 132))
        XCTAssertEqual(nano.kvCacheBytes(maxContext: 1, includeMTP: false, maxRows: 0), 8 * 640 * 4)
    }

    /// Growth, one-token decoding, draft blocks and the tree's row copies must all leave the rows a plain run leaves.
    func testGrowthAndDraftsMatchPlainDecoding() throws {
        for n in [40, 2_030, 2_300] {
            let p = prompt(UInt64(n), n)
            let plain = try makeEngine(), small = try makeEngine(step: 128)
            let want = try gen(plain, p, 60) { $0.useMTP = false; $0.usePLD = false }.0
            XCTAssertEqual(want.count, 60)
            XCTAssertEqual(try gen(small, p, 60) { $0.useMTP = false; $0.usePLD = false }.0, want, "\(n): growing")
            XCTAssertEqual(cacheBytes(small), cacheBytes(plain), "\(n): growing")
            XCTAssertEqual(try gen(try makeEngine(), p, 60).0, want, "\(n): drafts")
            for branch in [1, 2] {
                let tree = try gen(try makeEngine(), p, 60) {
                    $0.usePLD = false; $0.adaptiveMTP = false; $0.treeMTP = true
                    $0.treeMTPBranchB = branch; $0.mtpDepthOverride = 4
                }
                XCTAssertEqual(tree.0, want, "\(n): tree with branch \(branch)")
            }
        }
    }

    func testSavedConversationResumesExactly() throws {
        let e = try makeEngine(step: 128), cold = try makeEngine()
        let long = prompt(3, 2_200)
        let first = try gen(e, long, 16).0
        _ = try gen(e, prompt(4, 50), 8)
        let next = long + first + prompt(5, 12)
        let (tokens, tel) = try gen(e, next, 16)
        XCTAssertEqual(tel.prefixCacheSource, "pool")
        XCTAssertGreaterThan(tel.cachedPrefixTokens, 2_100)
        XCTAssertEqual(tokens, try gen(cold, next, 16, cache: false).0)
    }

    /// Rows of one format must never be read as the other, whichever engine wrote the file.
    func testSessionFilesOfTheOtherFormatAreRejected() throws {
        for writer in [false, true] {
            let path = FileManager.default.temporaryDirectory.appendingPathComponent("fp8-\(UUID().uuidString).m5session").path
            defer { try? FileManager.default.removeItem(atPath: path) }
            let a = try makeEngine(fp8: writer), same = try makeEngine(fp8: writer), other = try makeEngine(fp8: !writer)
            _ = try gen(a, prompt(6, 300), 8)
            try a.saveSession(to: path)
            XCTAssertThrowsError(try other.loadSession(from: path), "written with fp8 = \(writer)") {
                XCTAssertTrue("\($0)".contains("different model"), "\($0)")
            }
            XCTAssertEqual(try same.loadSession(from: path), a.liveTokens)
        }
    }

    /// The disk session store finds entries by this checksum, so entries of the other format are never matched.
    func testSessionChecksumDependsOnTheFormat() throws {
        let profile = PrefixStateProfile(GenerationOptions())
        XCTAssertNotEqual(try makeEngine().sessionChecksum(for: profile), try makeEngine(fp8: false).sessionChecksum(for: profile))
    }
}
