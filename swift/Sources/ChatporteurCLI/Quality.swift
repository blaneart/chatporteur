import ChatporteurCore
import Darwin
import Foundation
import Metal

private struct QualityCase: Decodable {
    let id: String
    let messages: [ChatMessage]
    /// Reply cap (default 64).
    let maxTokens: Int?
    /// When set, the model reasons at this effort before answering. Otherwise reasoning is skipped.
    let effort: String?
    /// Most tokens to spend on reasoning, as in the app. Default: no limit besides `maxTokens`.
    let reasoningLimit: Int?
}

private struct QualityResult: Encodable {
    let id: String
    let answer: String
    let tokens: [Int]
    let finish: String
    let promptTokens, generatedTokens, streamedBytes, gpuBytes: Int
    let loadSeconds, prefillSeconds, decodeSeconds, elapsedSeconds: Double
    let firstContentSeconds: Double?
    let peakRSSBytes: Int
    let swapBeforeLoadBytes, swapUsedBytes: UInt64?
}

private func swapUsedBytes() -> UInt64? {
    var usage = xsw_usage()
    var size = MemoryLayout.size(ofValue: usage)
    guard sysctlbyname("vm.swapusage", &usage, &size, nil, 0) == 0 else { return nil }
    return usage.xsu_used
}

/// Keep a single engine per model and mode. Retain the expert cache across prompts, never the KV prefix.
func quality(_ directory: String, _ args: [String]) throws {
    func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }
    let initialSwap = swapUsedBytes()
    var eo = EngineOptions()
    if args.contains("--fp32-cache") { eo.fp8Cache = false }
    eo.pairPromptChunks = !args.contains("--no-pair-chunks")
    eo.maxContext = flagValue(args, "--max-context").flatMap(Int.init) ?? 16_384
    let packed = (directory as NSString).appendingPathComponent("packed_experts")
    if PackedExperts.hasPack(in: packed) {
        eo.packedExpertsDirectory = packed
        eo.ramBudgetGB = 32
        eo.earlyLayerBoost = 1.5
    }
    let start = now()
    let engine = try MistralEngine.load(modelDirectory: directory, options: eo)
    let loadSeconds = now() - start
    guard let tokenizer = engine.tokenizer, let ts = tokenizer.thinkStartId, let te = tokenizer.thinkEndId else {
        fail("quality requires a tokenizer with reasoning delimiters")
    }
    var options = modeOptions("opt", args, maxTokens: 64, effort: .low)
    options.usePrefixCache = false
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    while let line = readLine() {
        let item = try JSONDecoder().decode(QualityCase.self, from: Data(line.utf8))
        options.maxTokens = item.maxTokens ?? 64
        options.reasoningLimit = item.reasoningLimit
        let prompt: [Int]
        if let name = item.effort {
            guard let effort = ReasoningEffort(rawValue: name) else { fail("unknown effort '\(name)' in \(item.id)") }
            prompt = tokenizer.encodeChat(item.messages, reasoningEffort: effort)
        } else {
            prompt = tokenizer.encodeChat(item.messages, reasoningEffort: .low) + [ts, te]
        }
        var answer = "", finish = ""
        var first: Double?
        let begin = now()
        let (tokens, t) = try engine.generateTokens(prompt: prompt, options: options) { event in
            switch event {
            case .content(let s):
                if first == nil && !s.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { first = now() - begin }
                answer += s
            case .finished(let reason, _): finish = reason.rawValue
            default: break
            }
        }
        let elapsed = now() - begin
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        let result = QualityResult(id: item.id, answer: answer, tokens: tokens, finish: finish,
            promptTokens: t.promptTokens, generatedTokens: t.generatedTokens, streamedBytes: t.streamedBytes,
            gpuBytes: engine.context.device.currentAllocatedSize, loadSeconds: loadSeconds,
            prefillSeconds: t.prefillSeconds, decodeSeconds: t.decodeSeconds, elapsedSeconds: elapsed,
            firstContentSeconds: first, peakRSSBytes: usage.ru_maxrss,
            swapBeforeLoadBytes: initialSwap, swapUsedBytes: swapUsedBytes())
        FileHandle.standardOutput.write(try encoder.encode(result) + Data([10]))
    }
}
