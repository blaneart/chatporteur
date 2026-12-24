import Foundation
import XCTest
@testable import ChatporteurCore

/// Exercise the conversion and compatibility checks without a Metal context or model weights.
final class LoRAConversionTests: XCTestCase {
    private typealias Tensor = SafetensorsWriter.Entry

    private func matrix(_ name: String, _ rows: Int, _ columns: Int, _ values: [Float]? = nil) -> Tensor {
        let data = values?.withUnsafeBytes { Data($0) } ?? Data(count: rows * columns * 4)
        return Tensor(name: name, dtype: .f32, shape: [rows, columns], data: data)
    }

    private func inspect(_ tensors: [Tensor], layout: LoRAFileLayout, config: String?,
                         model: MistralModelConfig, requireComplete: Bool = true) throws -> LoRAConversion {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try SafetensorsWriter.write(tensors, to: folder.appendingPathComponent(layout.rawValue).path)
        if let config {
            try Data(config.utf8).write(to: folder.appendingPathComponent(layout.configName))
        }
        // The reader keeps its private mapping alive even after the test files are unlinked.
        return try LoRAConversion(directory: folder.path, model: model, requireComplete: requireComplete)
    }

    func testNeMoSplitsMixerAndRestoresHeadMajorRows() throws {
        var model = MistralModelConfig.synthetic(pattern: "M-*E", withMTP: false)
        model.linearKeyHeadDim = 2
        model.linearValueHeadDim = 1
        let name = "model.language_model.layers.0.mixer.in_proj"
        let tensors = [
            matrix(name + ".lora_A", 2, model.hiddenSize),
            matrix(name + ".lora_B", 32, 2, (0..<64).map { Float($0) }),
        ]
        let config = #"{"r":2,"alpha":6,"target_modules":["\#(name)"]}"#
        let plan = try inspect(tensors, layout: .nemo, config: config, model: model)
        XCTAssertEqual(plan.skipped, 0)
        let entry = try XCTUnwrap(plan.entries.first)
        XCTAssertEqual(entry.scale, 3)
        XCTAssertEqual(entry.outputs.map(\.target), [.gdpQKVGate(0), .gdpDecayBeta(0)])
        // Two heads, three Householder steps. Each source row has two distinct rank values.
        let expected = [
            [20, 21, 22, 23, 8, 9, 12, 13, 16, 17, 10, 11, 14, 15, 18, 19, 2, 4, 6, 3, 5, 7, 0, 1],
            [30, 31, 24, 26, 28, 25, 27, 29],
        ]
        for (output, rows) in zip(entry.outputs, expected) {
            let actual = try plan.convertedValues(entry.b, rows: output.sourceRows).map(BF16.toFloat)
            XCTAssertEqual(actual, rows.flatMap { [Float(2 * $0), Float(2 * $0 + 1)] })
        }
    }

    func testNanoNeMoSlotNumbersAndCoverage() throws {
        let model = MistralModelConfig()
        var tensors: [Tensor] = []
        func add(_ slot: Int, _ module: String, _ input: Int, _ output: Int) {
            let name = "model.language_model.layers.\(slot).\(module)"
            tensors.append(matrix(name + ".lora_A", 1, input))
            tensors.append(matrix(name + ".lora_B", output, 1))
        }
        // NeMo numbers dense MLPs separately and gives MoE projections the attention slot.
        let dense = [1, 3, 41, 43]
        let attention = [5, 9, 14, 19, 24, 29, 34, 38]
        let moe = [5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17, 19, 20, 21, 22,
                   24, 25, 26, 27, 29, 30, 31, 32, 34, 35, 36, 38, 39]
        for slot in 0..<44 {
            if dense.contains(slot) {
                add(slot, "mlp.up_proj", 3072, 12288)
                add(slot, "mlp.down_proj", 12288, 3072)
            } else if attention.contains(slot) {
                add(slot, "self_attn.q_proj", 3072, 4096)
                add(slot, "self_attn.k_proj", 3072, 256)
                add(slot, "self_attn.v_proj", 3072, 256)
                add(slot, "self_attn.o_proj", 4096, 3072)
            } else {
                add(slot, "mixer.in_proj", 3072, 18528)
                add(slot, "mixer.out_proj", 1536, 3072)
            }
            if moe.contains(slot) {
                add(slot, "moe.fc1_latent_proj", 3072, 768)
                add(slot, "moe.fc2_latent_proj", 768, 3072)
                add(slot, "moe.shared_experts.up_proj", 3072, 4096)
                add(slot, "moe.shared_experts.down_proj", 4096, 3072)
            }
        }
        let plan = try inspect(tensors, layout: .nemo, config: #"{"r":1,"alpha":2}"#, model: model)
        XCTAssertEqual(plan.entries.count, 216)
        XCTAssertEqual(plan.skipped, 0)
        let targets = Set(plan.entries.flatMap { $0.outputs.map(\.target) })
        XCTAssertEqual(targets.count, 248)
        XCTAssertTrue(targets.contains(.mqaQ(36)))
        XCTAssertTrue(targets.contains(.moeUp(36)))
        XCTAssertTrue(targets.contains(.denseW2(39)))
        XCTAssertTrue(targets.contains(.gdpDecayBeta(39)))
    }

    func testMLXTransposesBothFactorsAndUsesScaleDirectly() throws {
        var model = MistralModelConfig.synthetic(pattern: "M-", withMTP: false)
        model.hiddenSize = 3
        model.linearKeyHeadDim = 2
        let name = "language_model.model.layers.0.self_attn.q_proj"
        let tensors = [
            matrix(name + ".lora_a", 3, 2, [1, 2, 3, 4, 5, 6]),
            matrix(name + ".lora_b", 2, 4, [7, 8, 9, 10, 11, 12, 13, 14]),
        ]
        let config = #"{"fine_tune_type":"lora","lora_parameters":{"rank":2,"scale":0.75}}"#
        let plan = try inspect(tensors, layout: .mlx, config: config, model: model)
        let entry = try XCTUnwrap(plan.entries.first)
        XCTAssertEqual(entry.scale, 0.75)
        XCTAssertEqual(entry.outputs.map(\.target), [.gdpQ(0)])
        XCTAssertEqual(try plan.convertedValues(entry.a).map(BF16.toFloat), [1, 3, 5, 2, 4, 6])
        XCTAssertEqual(try plan.convertedValues(entry.b).map(BF16.toFloat), [7, 11, 8, 12, 9, 13, 10, 14])
        XCTAssertThrowsError(try inspect(tensors, layout: .mlx, config: nil, model: model))
        XCTAssertThrowsError(try inspect(tensors, layout: .mlx, config: #"{"lora_parameters":{"rank":3,"scale":1}}"#, model: model))
    }

    func testPreflightRejectsPartialOrAmbiguousConversions() throws {
        let model = MistralModelConfig()
        let name = "model.language_model.layers.5.self_attn.q_proj"
        let a = matrix(name + ".lora_A", 1, 3072)
        let b = matrix(name + ".lora_B", 4096, 1)
        let config = #"{"r":1,"alpha":2}"#
        for invalid in [[a], [a, b, matrix("readout.weight", 2, 2)],
                        [a, b, matrix("layers.5.self_attn.q_proj.lora_A", 1, 3072)],
                        [a, b, matrix("layers.1.mlp.up_proj.lora_A", 1, 3072)],
                        [a, matrix(name + ".lora_B", 4095, 1)]] {
            XCTAssertThrowsError(try inspect(invalid, layout: .nemo, config: config, model: model))
        }
        for invalid in [nil, "{}", #"{"r":1,"alpha":2,"target_modules":["layers.5.self_attn.v_proj"]}"#,
                        #"{"r":1,"alpha":2,"think_only":true}"#] as [String?] {
            XCTAssertThrowsError(try inspect([a, b], layout: .nemo, config: invalid, model: model))
        }
    }

    /// DoRA also rescales the base weights. Applied as plain LoRA it gives wrong replies without any warning.
    func testDoRAIsRefusedByItsSettingsAndByItsWeights() throws {
        let model = MistralModelConfig()
        let name = "layers.64.shared_experts.w1"
        let lora = [matrix(name + ".lora_A.weight", 1, 3072), matrix(name + ".lora_B.weight", 4096, 1)]
        func check(_ tensors: [Tensor], _ config: String?, line: UInt = #line) {
            for complete in [true, false] {   // the app, and the more lenient command line
                XCTAssertThrowsError(try inspect(tensors, layout: .peft, config: config, model: model, requireComplete: complete),
                                     "complete: \(complete)", line: line) { XCTAssertTrue("\($0)".contains("DoRA"), "\($0)", line: line) }
            }
        }
        check(lora, #"{"r":1,"lora_alpha":1,"use_dora":true}"#)
        check(lora, #"{"r":1,"lora_alpha":1,"fine_tune_type":"dora"}"#)
        for magnitude in [".lora_magnitude_vector", ".lora_magnitude_vector.weight", ".lora_magnitude_vector.default.weight", ".dora_scale", ".m"] {
            let tensors = lora + [Tensor(name: name + magnitude, dtype: .f32, shape: [4096], data: Data(count: 4096 * 4))]
            check(tensors, nil)
            check(tensors, #"{"r":1,"lora_alpha":1}"#)
        }
        // Plain LoRA still loads, and the command line still skips other parts it doesn't know.
        XCTAssertEqual(try inspect(lora, layout: .peft, config: #"{"r":1,"use_dora":false}"#, model: model).entries.count, 1)
        XCTAssertEqual(try inspect(lora + [matrix("lm_head.lora_A.weight", 1, 8)], layout: .peft, config: nil, model: model,
                                   requireComplete: false).entries.count, 1)
    }

    func testPEFTMegatronSharedExpertsStillUseMixerSlots() throws {
        let plan = try inspect([
            matrix("layers.64.shared_experts.w1.lora_A.weight", 2, 3072),
            matrix("layers.64.shared_experts.w1.lora_B.weight", 4096, 2),
        ], layout: .peft, config: #"{"r":2,"lora_alpha":4}"#, model: MistralModelConfig())
        XCTAssertEqual(plan.entries.first?.outputs.first?.target, .sharedW1(36))
    }
}
