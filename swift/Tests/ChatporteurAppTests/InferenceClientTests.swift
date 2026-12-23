import Foundation
import XCTest
@testable import ChatporteurAppCore
import ChatporteurCore

final class SSEWireParsingTests: XCTestCase {
    static let streamingJSON = """
    {"enabled": true, "layers": 28, "hot_slots": 64, "cold_slots": 32, "total_experts": 512, "hits": 900, \
    "misses": 100, "hit_rate": 0.9, "promotions": 12, "evictions": 7, "cold_loads": 100, \
    "nvme_bytes_read": 123456789, "nvme_mb_read": 123.457, "io_ms": 456.5, "resolve_ms": 3.25}
    """

    func testHealthDecodingWithStreaming() throws {
        let json = """
        {"status": "ok", "model": "nemochonk-nano-oq2e", "preset": "exact-fast-draft", "has_mtp": true,
         "prefix_cache_entries": 3,
         "active_bytes": {"dense_mb": 812.5, "routed_moe_mb": 401.2, "lm_head_mb": 302.1, "total_mb": 1515.8,
                          "dense_amortizable_pct": 73.5},
         "streaming": \(Self.streamingJSON)}
        """
        let h = try SSEParser.decodeHealth(Data(json.utf8))
        XCTAssertTrue(h.isOK)
        XCTAssertEqual(h.model, "nemochonk-nano-oq2e")
        XCTAssertEqual(h.hasMtp, true)
        XCTAssertEqual(h.prefixCacheEntries, 3)
        XCTAssertEqual(h.activeMBPerToken ?? 0, 1515.8, accuracy: 1e-9)
        let s = try XCTUnwrap(h.streaming)
        XCTAssertEqual(s.hotSlots, 64)
        XCTAssertEqual(s.totalExperts, 512)
        XCTAssertEqual(s.hitRate, 0.9, accuracy: 1e-12)
        XCTAssertEqual(s.nvmeMbRead, 123.457, accuracy: 1e-9)
        XCTAssertEqual(s.ioMs, 456.5, accuracy: 1e-9)
        XCTAssertEqual(s.hits, 900)
        XCTAssertEqual(s.misses, 100)
        XCTAssertEqual(s.promotions, 12)
        XCTAssertEqual(s.nvmeBytesRead, 123_456_789)
    }

    func testHealthDecodingResidentModel() throws {
        let h = try SSEParser.decodeHealth(Data(#"{"status":"ok","model":"m","has_mtp":false,"prefix_cache_entries":0,"active_bytes":{"total_mb":10},"streaming":null}"#.utf8))
        XCTAssertNil(h.streaming)
        XCTAssertEqual(h.hasMtp, false)
        let s = try JSONDecoder().decode(StreamingStats.self, from: Data(#"{"hit_rate": 0, "hot_slots": 8}"#.utf8))
        XCTAssertEqual(s.hitRate, 0)
        XCTAssertTrue(s.enabled)
    }

    static let sseBody = """
    data: {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"index": 0, "delta": {"content": "[THINK]Two"}, "finish_reason": null}], "telemetry": {"streaming": \(streamingJSON)}}

    data: {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"index": 0, "delta": {"content": " plus two.[/TH"}, "finish_reason": null}]}

    : keep-alive comment

    data: {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"index": 0, "delta": {"content": "INK]It is **4**."}, "finish_reason": null}]}

    data: {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"index": 0, "delta": {"content": "</s>"}, "finish_reason": null}]}

    data: {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 21, "completion_tokens": 12, "total_tokens": 33, "streaming": \(streamingJSON)}, "timings": {"prompt_tokens": 21, "cached_prefix_tokens": 0, "generated_tokens": 12, "prefill_ms": 30.5, "decode_ms": 180.0, "ttft_ms": 38.2, "prefill_tps": 688.5, "decode_tps": 64.2, "tokens_per_round": 2.8, "acceptance_rate": 0.7143, "proposed_draft_tokens": 14, "accepted_draft_tokens": 10, "verification_rounds": 4}, "streaming": \(streamingJSON)}

    data: [DONE]

    """

    func testSSEParsing() throws {
        let events = try SSEParser.parse(body: Self.sseBody)
        XCTAssertEqual(events.count, 6)
        XCTAssertEqual(events.last, .done)
        guard case .chunk(let first) = events[0] else { return XCTFail() }
        XCTAssertEqual(first.delta?.content, "[THINK]Two")
        XCTAssertEqual(first.streamingStats?.hotSlots, 64)
        guard case .chunk(let fin) = events[4] else { return XCTFail() }
        XCTAssertEqual(fin.finishReason, "stop")
        XCTAssertEqual(fin.usage?.completionTokens, 12)
        XCTAssertEqual(fin.timings?.decodeTps, 64.2)
        XCTAssertEqual(fin.timings?.acceptanceRate, 0.7143)
        XCTAssertNil(try SSEParser.parse(line: ": comment"))
        XCTAssertNil(try SSEParser.parse(line: ""))
        XCTAssertThrowsError(try SSEParser.parse(line: "data: {broken"))
    }

    func testReasoningContentDeltaField() throws {
        guard case .chunk(let c)? = try SSEParser.parse(line: #"data: {"choices":[{"delta":{"reasoning_content":"hmm","content":null}}]}"#) else {
            return XCTFail()
        }
        XCTAssertEqual(c.delta?.reasoningContent, "hmm")
        var acc = StreamAccumulator(start: Date())
        XCTAssertEqual(acc.consume(.chunk(c), now: Date()), [.reasoning("hmm")])
    }

    func testAccumulatorSplitsReasoningAndMapsFinalTimings() throws {
        let start = Date()
        var acc = StreamAccumulator(start: start)
        var reasoning = "", content = ""
        var streaming: StreamingStats?
        var final: TurnMetrics?
        var sawLiveMetrics = false
        var t = start
        for ev in try SSEParser.parse(body: Self.sseBody) {
            t = t.addingTimeInterval(0.3)
            for out in acc.consume(ev, now: t) {
                switch out {
                case .reasoning(let r): reasoning += r
                case .content(let c): content += c
                case .streaming(let s): streaming = s
                case .promptProgress: break
                case .metrics(let m): sawLiveMetrics = true; XCTAssertTrue(m.isEstimate)
                case .finished(let m, _): final = m
                }
            }
        }
        for out in acc.finish(now: t) {
            switch out {
            case .content(let c): content += c
            case .finished(let m, _): final = m
            default: break
            }
        }
        XCTAssertEqual(reasoning, "Two plus two.")
        XCTAssertEqual(content, "It is **4**.")
        XCTAssertTrue(sawLiveMetrics)
        XCTAssertEqual(streaming?.totalExperts, 512)
        let f = try XCTUnwrap(final)
        XCTAssertFalse(f.isEstimate)
        XCTAssertEqual(f.decodeTokensPerSecond, 64.2)
        XCTAssertEqual(f.ttftMilliseconds, 38.2)
        XCTAssertEqual(f.tokensPerRound, 2.8)
        XCTAssertEqual(f.generatedTokens, 12)
        XCTAssertEqual(f.promptTokens, 21)
        XCTAssertNotNil(f.reasoningSeconds)
        XCTAssertEqual(f.summary, "64.2 tok/s · 38 ms TTFT · 2.8 tok/rnd · 12 tok")
    }
}

final class MemorySamplerTests: XCTestCase {
    func testPhysFootprint() {
        let gib = MemorySampler.physFootprintGiB
        XCTAssertGreaterThan(gib, 0)
        XCTAssertLessThan(gib, MemorySampler.systemTotalGiB)
        XCTAssertGreaterThan(MemorySampler.systemTotalGiB, 1)
        XCTAssertFalse(MemorySampler.chipName.isEmpty)
    }
}

/// Native Metal backend in synthetic demo mode (tiny random weights; runs real kernels).
final class NativeDemoBackendTests: XCTestCase {
    func testDemoStreamProducesReasoningContentAndMetrics() async throws {
        let client = NativeMetalInferenceClient()
        let info = try await client.load(BackendConfiguration(modelPath: "", demoMode: true))
        XCTAssertTrue(info.isDemo)
        var reasoning = "", content = ""
        var final: TurnMetrics?
        let req = InferenceRequest(messages: [PromptMessage(role: .user, content: "hello")], reasoningEffort: .low,
                                   maxTokens: 4096)
        for try await ev in await client.stream(req) {
            switch ev {
            case .reasoning(let r): reasoning += r
            case .content(let c): content += c
            case .finished(let m, _): final = m
            default: break
            }
        }
        XCTAssertTrue(reasoning.contains("synthetic demo engine"))
        XCTAssertTrue(content.contains("```swift"))
        XCTAssertFalse(content.contains("MLX+Metal Server"))
        let f = try XCTUnwrap(final)
        XCTAssertGreaterThan(f.generatedTokens, 50)
        XCTAssertGreaterThan(f.decodeTokensPerSecond, 0)
        XCTAssertFalse(f.isEstimate)
        await client.unload()
    }

    func testNativeWeightSummary() {
        typealias W = MistralEngine.WeightMemory
        XCTAssertEqual(NativeMetalInferenceClient.weightSummary(W(copiedBytes: 22_700_000_000, mappedBytes: 12_700_000_000)),
                       "35.4 GB weights (22.7 GB aligned copy + 12.7 GB mmap)")
        XCTAssertEqual(NativeMetalInferenceClient.weightSummary(W(copiedBytes: 0, mappedBytes: 5_000_000_000)),
                       "5.0 GB weights (zero-copy mmap)")
        XCTAssertEqual(NativeMetalInferenceClient.weightSummary(W(copiedBytes: 1_000_000_000, mappedBytes: 0)), "1.0 GB weights")
        XCTAssertGreaterThanOrEqual(MemorySampler.metalAllocatedBytes(), 0)
    }

    func testSplitWordsIsLossless() {
        let s = "a  b\n\n```x```\tc "
        XCTAssertEqual(NativeMetalInferenceClient.splitWords(s).joined(), s)
    }

    func testZeroLossTogglesMapToGenerationOptions() {
        let msgs = [PromptMessage(role: .user, content: "hi")]
        let on = NativeMetalInferenceClient.generationOptions(for: InferenceRequest(messages: msgs, maxTokens: 64))
        XCTAssertTrue(on.fastDraftHead && on.fastMoEKernel && on.usePLD && on.adaptiveMTP && on.lowLatencyScheduling)
        XCTAssertTrue(on.useMTP)
        XCTAssertEqual(on.maxTokens, 64)
        let off = NativeMetalInferenceClient.generationOptions(
            for: InferenceRequest(messages: msgs, optimizations: .allOff))
        XCTAssertFalse(off.fastDraftHead || off.fastMoEKernel || off.usePLD || off.adaptiveMTP || off.lowLatencyScheduling)
        let mixed = NativeMetalInferenceClient.generationOptions(
            for: InferenceRequest(messages: msgs, optimizations: ZeroLossOptimizations(fastMoEKernel: false, adaptiveMTP: false)))
        XCTAssertTrue(mixed.fastDraftHead && mixed.usePLD && mixed.lowLatencyScheduling)
        XCTAssertFalse(mixed.fastMoEKernel || mixed.adaptiveMTP)
        // speculation off = plain serial decode, no PLD drafts
        let chat = UUID()
        XCTAssertEqual(NativeMetalInferenceClient.generationOptions(
            for: InferenceRequest(messages: msgs, conversationID: chat)).sessionOwner, chat.uuidString)
        let serial = NativeMetalInferenceClient.generationOptions(for: InferenceRequest(messages: msgs, speculative: false))
        XCTAssertFalse(serial.useMTP || serial.usePLD)
    }

    func testPLDTelemetrySurfacesInTurnMetrics() throws {
        var t = TelemetrySnapshot()
        t.generatedTokens = 100; t.decodeSeconds = 1; t.verifyRounds = 20
        XCTAssertNil(NativeMetalInferenceClient.metrics(t, final: true).pldRounds, "no PLD -> nil")
        t.pldRounds = 4; t.pldDrafted = 60; t.pldAccepted = 45
        let m = NativeMetalInferenceClient.metrics(t, final: true)
        XCTAssertEqual(m.pldRounds, 4)
        XCTAssertEqual(m.pldDrafted, 60)
        XCTAssertEqual(m.pldAccepted, 45)
        XCTAssertEqual(try XCTUnwrap(m.pldAcceptanceRate), 0.75, accuracy: 1e-9)
        XCTAssertTrue(m.summary.contains("PLD 45/60 in 4 rnd"), m.summary)
        let old = #"{"decodeTokensPerSecond":1,"ttftMilliseconds":2,"tokensPerRound":0,"generatedTokens":3,"promptTokens":4,"isEstimate":false}"#
        let d = try JSONDecoder().decode(TurnMetrics.self, from: Data(old.utf8))
        XCTAssertNil(d.pldRounds)
        let rt = try JSONDecoder().decode(TurnMetrics.self, from: JSONEncoder().encode(m))
        XCTAssertEqual(rt, m)
    }

    func testCachedPrefixTokensSurfaceInMetricsAndSummary() throws {
        var t = TelemetrySnapshot()
        t.promptTokens = 140; t.generatedTokens = 10; t.decodeSeconds = 1
        let cold = NativeMetalInferenceClient.metrics(t, final: true)
        XCTAssertNil(cold.cachedPrefixTokens)
        XCTAssertFalse(cold.summary.contains("cached"))
        t.cachedPrefixTokens = 120
        let hot = NativeMetalInferenceClient.metrics(t, final: true)
        XCTAssertEqual(hot.cachedPrefixTokens, 120)
        XCTAssertTrue(hot.summary.hasSuffix("cached 120 tok"), hot.summary)
        XCTAssertEqual(try JSONDecoder().decode(TurnMetrics.self, from: JSONEncoder().encode(hot)), hot)
        var acc = StreamAccumulator(start: Date())
        let line = #"data: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"prompt_tokens":140,"cached_prefix_tokens":96,"generated_tokens":5,"decode_tps":12}}"#
        _ = acc.consume(try XCTUnwrap(SSEParser.parse(line: line)), now: Date())
        guard case .finished(let m, _)? = acc.finish(now: Date()).last else { return XCTFail("no finished event") }
        XCTAssertEqual(m.cachedPrefixTokens, 96)
        let opt = try JSONDecoder().decode(ZeroLossOptimizations.self, from: Data(#"{"fastDraftHead":false}"#.utf8))
        XCTAssertEqual(opt, ZeroLossOptimizations(fastDraftHead: false))
        XCTAssertTrue(NativeMetalInferenceClient.generationOptions(
            for: InferenceRequest(messages: [], optimizations: .allOn)).usePrefixCache)
        XCTAssertFalse(NativeMetalInferenceClient.generationOptions(
            for: InferenceRequest(messages: [], optimizations: .allOff)).usePrefixCache)
    }
}
