import Foundation
import Metal
import XCTest
@testable import ChatporteurCore

/// Context caches that start small and grow must be indistinguishable from caches allocated at full size.
final class ContextGrowthTests: XCTestCase {
    func makeEngine(step: Int, maxContext: Int = 1024, slots: Int = 3) throws -> MistralEngine {
        var o = EngineOptions()
        o.maxContext = maxContext
        o.contextGrowthStep = step
        o.lmHeadPasses = 4
        o.pinResidency = false
        o.sessionSlots = slots
        return try MistralEngine(config: EngineTests.cfg, weights: EngineTests.store, options: o, context: TS.ctx)
    }

    func gen(_ e: MistralEngine, _ prompt: [Int], _ n: Int, mtp: Bool = true, cache: Bool = true) throws -> ([Int], TelemetrySnapshot) {
        var o = GenerationOptions(maxTokens: n, useMTP: mtp)
        o.stopOnEOS = false
        o.usePrefixCache = cache
        let r = try e.generateTokens(prompt: prompt, options: o)
        return (r.tokens, r.telemetry)
    }

    func prompt(_ seed: Int, _ n: Int) -> [Int] { (0..<n).map { ($0 * 53 + seed * 97 + 11) % 512 } }

    /// Every KV / indexer row written so far, as raw bytes.
    func cacheBytes(_ e: MistralEngine, rows: Int) -> [Data] {
        e.layers.compactMap(\.mqa).flatMap { a -> [Data] in
            a.rowBuffers.map {
                Data(bytes: $0.buffer.contents(), count: rows * $0.rowBytes)
            }
        }
    }

    func testRowsRoundUpToTheStepAndStopAtMaxContext() throws {
        XCTAssertEqual(try makeEngine(step: 128).contextCapacity, 128)
        XCTAssertEqual(try makeEngine(step: 4096).contextCapacity, 1024, "a step past maxContext allocates everything")
        XCTAssertEqual(EngineOptions().contextGrowthStep, 8_192)
    }

    func testGrowingDuringDecodeMatchesFullAllocation() throws {
        for mtp in [false, true] {
            let small = try makeEngine(step: 128), full = try makeEngine(step: 1024)
            let p = prompt(1, 30)
            let a = try gen(small, p, 400, mtp: mtp).0, b = try gen(full, p, 400, mtp: mtp).0
            XCTAssertEqual(a.count, 400)
            XCTAssertEqual(a, b, "mtp=\(mtp)")
            XCTAssertGreaterThanOrEqual(small.contextCapacity, 430)
            XCTAssertLessThan(small.contextCapacity, 1024)
            XCTAssertEqual(small.position, full.position)
            XCTAssertEqual(cacheBytes(small, rows: small.position), cacheBytes(full, rows: full.position), "mtp=\(mtp)")
        }
    }

    func testLongPromptIsSizedOnceAndMatches() throws {
        let small = try makeEngine(step: 128), full = try makeEngine(step: 1024)
        let p = prompt(2, 700)
        XCTAssertEqual(try gen(small, p, 24).0, try gen(full, p, 24).0)
        XCTAssertEqual(small.contextCapacity, 896, "700 + margin, rounded up to 128")
    }

    /// Up to 256 rows are written at once here, more than the margin a single step reserves.
    func testLongBlocksFromAnyPositionGrowTheCaches() throws {
        let small = try makeEngine(step: 128), full = try makeEngine(step: 1024)
        let p = prompt(12, 400)
        for e in [small, full] { _ = try e.forwardArgmax(Array(p[..<100])) }
        XCTAssertEqual(try small.forwardArgmax(Array(p[100...])), try full.forwardArgmax(Array(p[100...])))

        let fresh = try makeEngine(step: 128)
        var o = GenerationOptions()
        o.mtpDepthOverride = 255   // score 256 rows at a time
        XCTAssertEqual(try fresh.evalLogits(tokens: p, evalStart: 100, options: o),
                       try full.evalLogits(tokens: p, evalStart: 100, options: o))
    }

    func testShortChatGivesMemoryBackAndLongChatResumesExactly() throws {
        let e = try makeEngine(step: 128), cold = try makeEngine(step: 1024)
        let long = prompt(3, 600)
        let first = try gen(e, long, 16).0
        let grown = e.contextCapacity
        let short = prompt(4, 20)
        XCTAssertEqual(try gen(e, short, 8).0, try gen(cold, short, 8, cache: false).0)
        XCTAssertLessThan(e.contextCapacity, grown / 2)

        let followUp = long + first + prompt(5, 12)
        let (tokens, tel) = try gen(e, followUp, 16)
        XCTAssertEqual(tel.prefixCacheSource, "pool")
        XCTAssertGreaterThan(tel.cachedPrefixTokens, 590)
        XCTAssertEqual(tokens, try gen(cold, followUp, 16, cache: false).0)
    }

    func testSessionFileLoadsIntoAnEngineThatHasNotGrown() throws {
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("ctx-\(UUID().uuidString).m5session").path
        defer { try? FileManager.default.removeItem(atPath: path) }
        let a = try makeEngine(step: 128), b = try makeEngine(step: 128), cold = try makeEngine(step: 1024)
        let p = prompt(6, 500)
        let first = try gen(a, p, 12).0
        try a.saveSession(to: path)
        XCTAssertEqual(b.contextCapacity, 128)
        let live = try b.loadSession(from: path)
        XCTAssertGreaterThanOrEqual(b.contextCapacity, live.count)
        let next = p + first + prompt(7, 9)
        let (tokens, tel) = try gen(b, next, 12)
        XCTAssertEqual(tel.prefixCacheSource, "live")
        XCTAssertEqual(tokens, try gen(cold, next, 12, cache: false).0)
    }

    func testStopsCleanlyAtMaxContext() throws {
        let small = try makeEngine(step: 128, maxContext: 300), full = try makeEngine(step: 300, maxContext: 300)
        let p = prompt(8, 250)
        let a = try gen(small, p, 200), b = try gen(full, p, 200)
        XCTAssertEqual(a.0, b.0)
        XCTAssertLessThan(a.0.count, 200, "the context fills before maxTokens")
        XCTAssertEqual(small.contextCapacity, 300)
    }

    /// A window larger than GPU memory ends the reply where memory runs out, with the same tokens up to there.
    func testStopsCleanlyWhereGPUMemoryRunsOut() throws {
        let small = try makeEngine(step: 128), full = try makeEngine(step: 1024)
        XCTAssertEqual(small.contextLimit, 1024)
        let p = prompt(10, 30)
        _ = try gen(small, p, 40, cache: false)   // allocates what the engine creates on first use
        let rowBytes = EngineTests.cfg.kvCacheBytes(maxContext: 1, includeMTP: small.hasMTP, maxRows: 0, fp8: small.usesFP8Cache)
        small.gpuMemoryLimit = TS.ctx.device.currentAllocatedSize + small.contextReserveBytes + 450 * rowBytes
        let limit = small.contextLimit
        XCTAssertGreaterThan(limit, 128)
        XCTAssertLessThan(limit, 1024)

        var o = GenerationOptions(maxTokens: 900, useMTP: true)
        o.stopOnEOS = false
        o.usePrefixCache = false
        var reason: FinishReason?
        _ = try small.generateCore(prompt: p, options: o, cancel: nil, emit: {
            if case .finished(let r, _) = $0 { reason = r }
        })
        XCTAssertEqual(reason, .contextFull)
        XCTAssertLessThanOrEqual(small.contextCapacity, small.contextRowsThatFit)
        let a = try gen(small, p, 900, cache: false).0, b = try gen(full, p, 900, cache: false).0
        let tokens = a.count
        XCTAssertEqual(tokens, small.contextLimit - p.count)
        XCTAssertEqual(a, Array(b.prefix(tokens)))
        XCTAssertThrowsError(try gen(small, prompt(11, 900), 4)) { XCTAssertTrue("\($0)".contains("GPU memory"), "\($0)") }

        // With no room left, the caches keep the size they have. They don't become unlimited.
        small.gpuMemoryLimit = TS.ctx.device.currentAllocatedSize - 1
        XCTAssertEqual(small.contextRowsThatFit, small.contextCapacity)
        small.gpuMemoryLimit = .max
        XCTAssertEqual(small.contextLimit, 1024)
    }

    /// Buffers created by the first replies come out of the reserve, so the limit doesn't move from one reply to the next.
    func testTheMemoryLimitStaysTheSameAfterReplies() throws {
        let e = try makeEngine(step: 128)
        let rowBytes = EngineTests.cfg.kvCacheBytes(maxContext: 1, includeMTP: e.hasMTP, maxRows: 0, fp8: e.usesFP8Cache)
        e.gpuMemoryLimit = TS.ctx.device.currentAllocatedSize + e.contextReserveBytes + 450 * rowBytes
        let atLoad = e.contextLimit
        XCTAssertLessThan(atLoad, 1024)
        for i in 0..<3 {
            _ = try gen(e, prompt(20 + i, 30), 20)
            XCTAssertEqual(e.contextLimit, atLoad, "reply \(i)")
        }
    }

    func testTheModelsOwnLimitIsReadAndEnforced() throws {
        let json = #"{"text_config": {"max_position_embeddings": 4096}}"#
        XCTAssertEqual(try MistralModelConfig.parse(data: Data(json.utf8)).maxPositionEmbeddings, 4096)
        XCTAssertEqual(MistralModelConfig().maxPositionEmbeddings, 1_048_576)
        XCTAssertThrowsError(try makeEngine(step: 128, maxContext: 1_048_577))
    }

    /// Old allocations must go away as soon as a cache is resized, not when the reply ends: a long reply grows many times.
    func testOldBuffersAreFreedDuringTheReply() throws {
        final class Weak { weak var buffer: MTLBuffer?; init(_ b: MTLBuffer) { buffer = b } }
        let e = try makeEngine(step: 128)
        func current() -> [Weak] { e.layers.compactMap(\.mqa).flatMap { $0.rowBuffers.map { Weak($0.buffer) } } }
        var seen = autoreleasepool { current() }
        var capacity = e.contextCapacity, resizes = 0, leaked = 0
        var o = GenerationOptions(maxTokens: 500, useMTP: true)
        o.stopOnEOS = false
        _ = try e.generateCore(prompt: prompt(9, 30), options: o, cancel: nil, emit: { _ in
            guard e.contextCapacity != capacity else { return }
            capacity = e.contextCapacity
            resizes += 1
            leaked += seen.filter { $0.buffer != nil }.count
            seen = autoreleasepool { current() }
        })
        XCTAssertGreaterThanOrEqual(resizes, 3)
        XCTAssertEqual(leaked, 0, "old cache buffers still allocated after a resize")
    }
}
