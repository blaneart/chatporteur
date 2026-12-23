import Foundation
import XCTest
@testable import ChatporteurCore

/// Cancelling a request before its first token: while queued, or between prompt chunks.
final class CancellationTests: XCTestCase {
    private func makeEngine() throws -> MistralEngine {
        var o = EngineOptions()
        o.maxContext = 512
        o.maxBatchRows = 32
        o.prefillChunkRows = 32
        o.lmHeadPasses = 4
        o.pinResidency = false
        return try MistralEngine(config: EngineTests.cfg, weights: EngineTests.store, options: o, context: TS.ctx)
    }

    private func options(mtp: Bool) -> GenerationOptions {
        var o = GenerationOptions(maxTokens: 12, useMTP: mtp)
        o.stopOnEOS = false
        return o
    }

    private let prompt = (0..<150).map { ($0 * 53 + 11) % 512 }

    func testCancelDuringPromptKeepsWhatWasReadAndResumesExactly() throws {
        for mtp in [false, true] {
            let cold = try makeEngine().generateTokens(prompt: prompt, options: options(mtp: mtp)).tokens
            for polls in [1, 2, 4] {   // the first poll is before the request starts; then one per chunk
                let e = try makeEngine()
                var seen = 0
                var finish: FinishReason?
                let r = try e.generateTokens(prompt: prompt, options: options(mtp: mtp), isCancelled: {
                    defer { seen += 1 }
                    return seen >= polls
                }) { if case .finished(let f, _) = $0 { finish = f } }
                XCTAssertEqual(finish, .cancelled)
                XCTAssertEqual(r.tokens, [])
                XCTAssertEqual(seen, polls + 1, "stops at the first poll that says so")
                XCTAssertEqual(e.liveTokens, Array(prompt[..<((polls - 1) * 32)]))

                let again = try e.generateTokens(prompt: prompt, options: options(mtp: mtp))
                XCTAssertEqual(again.telemetry.cachedPrefixTokens, (polls - 1) * 32)
                XCTAssertEqual(again.tokens, cold, "MTP=\(mtp) after \(polls) polls")
            }
        }
    }

    func testCancelledWhileQueuedLeavesTheLiveSessionAlone() throws {
        let e = try makeEngine()
        _ = try e.generateTokens(prompt: prompt, options: options(mtp: true))
        let live = e.liveTokens
        let r = try e.generateTokens(prompt: [1, 2, 3], options: options(mtp: true), isCancelled: { true })
        XCTAssertEqual(r.tokens, [])
        XCTAssertEqual(e.liveTokens, live)
    }
}
