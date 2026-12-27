import XCTest
@testable import ChatporteurCore

final class ConfidenceDraftTests: XCTestCase {
    func testJointConfidenceAndBoundaries() {
        XCTAssertEqual(ConfidenceDraft.depth(first: 0.09, second: 1), 0)
        XCTAssertEqual(ConfidenceDraft.depth(first: 0.1, second: 1), 1)
        XCTAssertEqual(ConfidenceDraft.depth(first: 0.7, second: 0.7), 1)
        XCTAssertEqual(ConfidenceDraft.depth(first: 1, second: 0.5), 2)
        XCTAssertEqual(ConfidenceDraft.depth(first: 1, second: 0.7), 3)
        XCTAssertEqual(ConfidenceDraft.depth(first: 1, second: 0.9), 4)
        XCTAssertEqual(ConfidenceDraft.depth(first: 1, second: .nan), 0)
    }

    func testProbeRollbackAndExtensionMatchSerial() throws {
        let config = EngineTests.cfg
        let prompt = [1, 23, 42, 97, 122, 85]
        // Flatten or sharpen the same synthetic logits to exercise both outcomes of the GPU probe.
        for scale: Float in [0.01, 128] {
            let weights = try SyntheticCheckpoint.build(config: config, context: TS.ctx, seed: 7)
            for name in ["lm_head.scales", "lm_head.biases"] {
                let values = try weights.floats(name).map { BF16.fromFloat($0 * scale) }
                let shape = try XCTUnwrap(weights.tensorShape(name)).shape
                try weights.add(name, dtype: .bf16, shape: shape, array: values)
            }
            var settings = EngineOptions()
            settings.maxContext = 64
            settings.maxBatchRows = 5
            settings.fastDraftHeadPasses = 4 // 16 candidates, so a nearly uniform winner can score below 0.1
            let engine = try MistralEngine(config: config, weights: weights, options: settings, context: TS.ctx)
            defer { engine.releaseResources() }
            var o = GenerationOptions(maxTokens: 17, useMTP: false, stopOnEOS: false)
            o.usePrefixCache = false
            o.usePLD = false
            let reference = try engine.generateTokens(prompt: prompt, options: o).tokens
            o.useMTP = true
            o.confidenceMTP = true
            let (tokens, t) = try engine.generateTokens(prompt: prompt, options: o)
            XCTAssertEqual(tokens, reference)
            XCTAssertGreaterThan(t.draftGPUSeconds, 0)
            if scale < 1 { XCTAssertGreaterThan(t.mtpZeroDraftRounds, 0) }
            else { XCTAssertGreaterThan(t.verifyRowsHistogram[5], 0) }
            o.mtpDepthOverride = 1
            let fixed = try engine.generateTokens(prompt: prompt, options: o)
            XCTAssertEqual(fixed.tokens, reference)
            XCTAssertEqual(fixed.telemetry.draftGPUSeconds, 0, "fixed depth keeps the fused path")
        }
    }
}
