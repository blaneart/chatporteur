import Darwin
import Foundation
import ChatporteurCore

// `chatporteur-swift serve`: thin CLI entry point around `ChatporteurCore.LocalHTTPServer`.
// Shares the exact same OpenAI + Anthropic (`/v1/messages` + `tool_use` + `HotSessionPool`) HTTP server
// embedded inside `Chatporteur.app`.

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
    let signalQueue = DispatchQueue(label: "chatporteur.cli.signals")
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
    eo.loadMTP = cfg.useMTP
    if let p = flagValue(args, "--packed-experts") {
        eo.packedExpertsDirectory = p
    } else {
        let embedded = (dir as NSString).appendingPathComponent("packed_experts")
        if FileManager.default.fileExists(atPath: (embedded as NSString).appendingPathComponent(PackedExperts.manifestName)) {
            eo.packedExpertsDirectory = embedded
        }
    }
    // A resident model only pays for the context it uses. Streaming reserves the full context out of its RAM budget.
    eo.maxContext = flagValue(args, "--max-context").flatMap(Int.init)
        ?? (eo.packedExpertsDirectory == nil ? 65_536 : 32_768)
    if let rb = flagValue(args, "--ram-budget").flatMap(Double.init) {
        eo.ramBudgetGB = rb
    } else if eo.packedExpertsDirectory != nil {
        eo.ramBudgetGB = 32
    }
    if let eb = flagValue(args, "--early-boost").flatMap(Double.init) {
        eo.earlyLayerBoost = eb
    } else if eo.packedExpertsDirectory != nil {
        eo.earlyLayerBoost = 1.5
    }
    if let n = flagValue(args, "--session-slots").flatMap(Int.init) { eo.sessionSlots = n }

    let flashTurbo = args.contains("--flash-turbo")
    if flashTurbo {
        server.optionsTransform = { o in
            o.applyFlashTurbo()
        }
    }

    let t0 = Date()
    server.log("bound \(cfg.host):\(server.boundPort); loading \(dir) …")
    let engine = try MistralEngine.load(modelDirectory: dir, options: eo)
    guard engine.tokenizer != nil else {
        server.stop()
        fail("checkpoint has no tokenizer.json")
    }
    server.attach(engine, name: URL(fileURLWithPath: dir).lastPathComponent)
    var extras: [String] = []
    if engine.streamedLayerCount > 0 {
        var s = "streaming \(engine.streamedLayerCount) layers (\(engine.plannedHotSlots) hot / \(engine.plannedColdSlots) cold"
        if let rb = eo.ramBudgetGB { s += String(format: ", %.1f GB budget", rb) }
        s += String(format: ", boost %.2f)", eo.earlyLayerBoost)
        extras.append(s)
    }
    if flashTurbo { extras.append("Flash Turbo on") }
    let extraNote = extras.isEmpty ? "" : ", " + extras.joined(separator: ", ")
    server.log(String(format: "loaded in %.1f s (MTP %@, vision %@, prefix cache %@, context %d%@) — listening on http://%@:%d",
                      Date().timeIntervalSince(t0), engine.hasMTP ? "on" : "off",
                      engine.supportsVision ? "on" : "off", cfg.usePrefixCache ? "on" : "off",
                      eo.maxContext, extraNote, cfg.host, server.boundPort))
    server.log("  OpenAI:    POST /v1/chat/completions   Anthropic: POST /v1/messages, /v1/messages/count_tokens")
    server.runBlocking()
    engine.releaseResources()
}
