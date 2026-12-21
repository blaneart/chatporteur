import Darwin
import Foundation
import MistralFastCore

// `mistral-fast-swift serve`: thin CLI entry point around `MistralFastCore.LocalHTTPServer`.
// Shares the exact same OpenAI + Anthropic (`/v1/messages` + `tool_use` + `HotSessionPool`) HTTP server
// embedded inside `MistralFast.app`.

func serve(_ dir: String, _ args: [String]) throws {
    var cfg = LocalServerConfig(logToStderr: true)
    if let h = flagValue(args, "--host") { cfg.host = h }
    if let p = flagValue(args, "--port").flatMap(Int.init) { cfg.port = p }
    cfg.useMTP = !args.contains("--no-mtp")
    cfg.usePrefixCache = !args.contains("--no-prefix-cache")
    cfg.forceGreedy = args.contains("--greedy")
    if let e = flagValue(args, "--effort").flatMap(ReasoningEffort.init(rawValue:)) { cfg.defaultEffort = e }
    if let n = flagValue(args, "--default-max-tokens").flatMap(Int.init) { cfg.defaultMaxTokens = n }

    // Bind synchronously before loading weights so a busy port fails in milliseconds.
    let server = try LocalHTTPServer(config: cfg)

    // Clean shutdown on Ctrl-C (SIGINT) and SIGTERM.
    let signalQueue = DispatchQueue(label: "mistral-fast.cli.signals")
    var signalSources: [DispatchSourceSignal] = []
    for sig in [SIGINT, SIGTERM] {
        signal(sig, SIG_IGN)
        let src = DispatchSource.makeSignalSource(signal: sig, queue: signalQueue)
        src.setEventHandler {
            server.log("received signal \(sig); shutting down…")
            server.stop()
        }
        src.resume()
        signalSources.append(src)
    }
    defer { signalSources.forEach { $0.cancel() } }

    var eo = EngineOptions()
    eo.maxContext = flagValue(args, "--max-context").flatMap(Int.init) ?? 32768
    eo.loadMTP = cfg.useMTP
    if let p = flagValue(args, "--packed-experts") { eo.packedExpertsDirectory = p }
    if let n = flagValue(args, "--session-slots").flatMap(Int.init) { eo.sessionSlots = n }

    let t0 = Date()
    server.log("bound \(cfg.host):\(server.boundPort); loading \(dir) …")
    let engine = try MistralEngine.load(modelDirectory: dir, options: eo)
    guard engine.tokenizer != nil else {
        server.stop()
        fail("checkpoint has no tokenizer.json")
    }
    server.attach(engine, name: URL(fileURLWithPath: dir).lastPathComponent)
    server.log(String(format: "loaded in %.1f s (MTP %@, prefix cache %@, context %d) — listening on http://%@:%d",
                      Date().timeIntervalSince(t0), engine.hasMTP ? "on" : "off", cfg.usePrefixCache ? "on" : "off",
                      eo.maxContext, cfg.host, server.boundPort))
    server.log("  OpenAI:    POST /v1/chat/completions   Anthropic: POST /v1/messages, /v1/messages/count_tokens")
    server.runBlocking()
    engine.releaseResources()
}
