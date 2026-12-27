import Darwin
import Foundation
@testable import ChatporteurCore
import XCTest
@testable import ChatporteurAppCore

/// Builds a tiny valid byte-level BPE `tokenizer.json` (vocab <= 512) so `LocalHTTPServer` + `AppState`
/// end-to-end HTTP tests run standalone without requiring the 35 GB checkpoint on disk.
func makeSyntheticTokenizer(in dir: String) throws -> TekkenTokenizer {
    try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
    // GPT-2 byte-to-unicode mapping (matches TekkenTokenizer.byteEncoder).
    var bs: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
    var cs = bs
    var n = 0
    for b in 0..<256 where !bs.contains(b) {
        bs.append(b)
        cs.append(256 + n)
        n += 1
    }
    var vocab: [String: Int] = [:]
    for (i, cp) in cs.enumerated() {
        let s = String(UnicodeScalar(cp)!)
        vocab[s] = 64 + i
    }
    let added: [[String: Any]] = [
        ["id": 0, "content": "<unk>", "special": true],
        ["id": 1, "content": "<s>", "special": true],
        ["id": 2, "content": "</s>", "special": true],
        ["id": 3, "content": "[INST]", "special": true],
        ["id": 4, "content": "[/INST]", "special": true],
        ["id": 5, "content": "[AVAILABLE_TOOLS]", "special": true],
        ["id": 6, "content": "[/AVAILABLE_TOOLS]", "special": true],
        ["id": 7, "content": "[TOOL_RESULTS]", "special": true],
        ["id": 8, "content": "[/TOOL_RESULTS]", "special": true],
        ["id": 9, "content": "[TOOL_CALLS]", "special": true],
        ["id": 17, "content": "[SYSTEM_PROMPT]", "special": true],
        ["id": 18, "content": "[/SYSTEM_PROMPT]", "special": true],
        ["id": 32, "content": "[ARGS]", "special": true],
        ["id": 33, "content": "[CALL_ID]", "special": true],
        ["id": 34, "content": "[THINK]", "special": false],
        ["id": 35, "content": "[/THINK]", "special": false],
        ["id": 36, "content": "[MODEL_SETTINGS]", "special": true],
        ["id": 37, "content": "[/MODEL_SETTINGS]", "special": true],
    ]
    for a in added {
        if let key = a["content"] as? String, let id = a["id"] as? Int {
            vocab[key] = id
        }
    }
    let root: [String: Any] = [
        "added_tokens": added,
        "model": ["type": "BPE", "vocab": vocab, "merges": [String]()],
    ]
    let path = (dir as NSString).appendingPathComponent("tokenizer.json")
    try JSONSerialization.data(withJSONObject: root).write(to: URL(fileURLWithPath: path))
    return try TekkenTokenizer(tokenizerJSON: path)
}

func makeTinyEngine(tokenizer: TekkenTokenizer? = nil, maxContext: Int = 256) throws -> MistralEngine {
    let ctx = try MetalContext.shared()
    let cfg = MistralModelConfig.synthetic(pattern: "M-M*E", hidden: 256, vocab: 512, experts: 64, topK: 4)
    let store = try SyntheticCheckpoint.build(config: cfg, context: ctx, seed: 7)
    var opts = EngineOptions()
    opts.maxContext = maxContext
    return try MistralEngine(config: cfg, weights: store, tokenizer: tokenizer, options: opts, context: ctx)
}

/// Test backend that exposes a real tiny `MistralEngine` + `TekkenTokenizer` so `AppState` starts the real
/// embedded `LocalHTTPServer` on an ephemeral port and serves live HTTP requests.
private final class SyntheticEngineBackend: InferenceBackend, @unchecked Sendable {
    private let lock = NSLock()
    private let tokenizer: TekkenTokenizer
    private var engine: MistralEngine?
    private var _loads = 0, _unloads = 0
    var loads: Int { lock.withLock { _loads } }
    var unloads: Int { lock.withLock { _unloads } }

    init(tokenizer: TekkenTokenizer) { self.tokenizer = tokenizer }

    func loadedEngine() async -> (engine: MistralEngine, modelName: String)? {
        lock.withLock { engine.map { ($0, "tiny-local-model") } }
    }

    func load(_ config: BackendConfiguration) async throws -> BackendInfo {
        let e = try makeTinyEngine(tokenizer: tokenizer)
        lock.withLock { engine = e; _loads += 1 }
        return BackendInfo(modelName: "tiny-local-model", hasMTP: e.hasMTP, detail: "tiny synthetic", isDemo: false)
    }

    func unload() async {
        let e: MistralEngine? = lock.withLock {
            _unloads += 1
            let old = engine
            engine = nil
            return old
        }
        e?.releaseResources()
    }

    func stream(_ request: InferenceRequest) async -> AsyncThrowingStream<InferenceEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }
}

final class LocalHTTPServerTests: XCTestCase {
    var tmp = ""

    override func setUp() async throws {
        tmp = NSTemporaryDirectory() + "mf-local-http-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: tmp, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(atPath: tmp)
    }

    private static func get(_ url: String) async throws -> (Int, Data) {
        let (data, resp) = try await URLSession.shared.data(from: URL(string: url)!)
        return ((resp as? HTTPURLResponse)?.statusCode ?? 0, data)
    }

    private static func post(_ url: String, body: Data) async throws -> (Int, Data) {
        var req = URLRequest(url: URL(string: url)!)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = body
        let (data, resp) = try await URLSession.shared.data(for: req)
        return ((resp as? HTTPURLResponse)?.statusCode ?? 0, data)
    }

    private static func jsonObject(_ data: Data) -> [String: Any] {
        (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
    }

    private static func jsonData(_ obj: [String: Any]) throws -> Data {
        try JSONSerialization.data(withJSONObject: obj)
    }

    private static func rawHTTP(port: Int, request: String) throws -> (status: Int, headers: [String: String], body: String) {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
        defer { Darwin.close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(UInt16(port)).bigEndian
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr)
        let rc = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard rc == 0 else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
        let reqBytes = Array(request.utf8)
        var sent = 0
        while sent < reqBytes.count {
            let n = reqBytes.withUnsafeBytes { Darwin.write(fd, $0.baseAddress! + sent, reqBytes.count - sent) }
            guard n > 0 else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
            sent += n
        }
        var respData = Data()
        var buf = [UInt8](repeating: 0, count: 4096)
        while true {
            let n = Darwin.read(fd, &buf, buf.count)
            if n <= 0 { break }
            respData.append(contentsOf: buf[0..<n])
        }
        let raw = String(decoding: respData, as: UTF8.self)
        let parts = raw.components(separatedBy: "\r\n\r\n")
        var lines = parts[0].components(separatedBy: "\r\n")
        let statusLine = lines.removeFirst().split(separator: " ")
        let status = statusLine.count >= 2 ? (Int(statusLine[1]) ?? 0) : 0
        var headers: [String: String] = [:]
        for line in lines {
            guard let colon = line.firstIndex(of: ":") else { continue }
            headers[line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()] =
                line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        let body = parts.count > 1 ? parts.dropFirst().joined(separator: "\r\n\r\n") : ""
        return (status, headers, body)
    }

    func testLoopbackOriginAndHostValidationHelpers() {
        XCTAssertTrue(LocalHTTPServer.isLoopbackOrigin("http://localhost"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackOrigin("http://localhost:3000"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackOrigin("https://localhost:8443"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackOrigin("http://127.0.0.1:8766"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackOrigin("http://[::1]:8080"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackOrigin("https://[::1]"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackOrigin("HTTP://LOCALHOST:3000"))

        XCTAssertFalse(LocalHTTPServer.isLoopbackOrigin(""))
        XCTAssertFalse(LocalHTTPServer.isLoopbackOrigin("null"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackOrigin("https://evil.example"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackOrigin("http://localhost.evil.com"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackOrigin("http://127.0.0.1.evil.com:8766"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackOrigin("http://localhost@evil.com"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackOrigin("http://localhost:3000/path"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackOrigin("http://localhost:3000?a=1"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackOrigin("http://localhost:3000#frag"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackOrigin("http://localhost:"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackOrigin("file:///tmp/index.html"))

        XCTAssertTrue(LocalHTTPServer.isLoopbackHostHeader("127.0.0.1"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackHostHeader("127.0.0.1:8766"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackHostHeader("localhost"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackHostHeader("localhost:8766"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackHostHeader("LOCALHOST:8766"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackHostHeader("::1"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackHostHeader("[::1]"))
        XCTAssertTrue(LocalHTTPServer.isLoopbackHostHeader("[::1]:8766"))

        XCTAssertFalse(LocalHTTPServer.isLoopbackHostHeader(""))
        XCTAssertFalse(LocalHTTPServer.isLoopbackHostHeader("evil.example"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackHostHeader("evil.example:8766"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackHostHeader("localhost.evil.com"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackHostHeader("127.0.0.1.evil.com:8766"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackHostHeader("127.0.0.1:abc"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackHostHeader("127.0.0.1:99999"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackHostHeader("[::1]:"))
        XCTAssertFalse(LocalHTTPServer.isLoopbackHostHeader("0.0.0.0:8766"))
    }

    func testCORSAndDNSRebindingEnforcement() throws {
        let server = try LocalHTTPServer(config: LocalServerConfig(host: "127.0.0.1", port: 0, autoPickPort: false))
        server.start()
        defer { server.stop() }
        let port = server.boundPort

        // Normal request without Origin: 200 and no ACAO header.
        let rPlain = try Self.rawHTTP(port: port,
                                      request: "GET /health HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nConnection: close\r\n\r\n")
        XCTAssertEqual(rPlain.status, 200)
        XCTAssertNil(rPlain.headers["access-control-allow-origin"])

        // Loopback Origin on GET: echoes Origin + Vary: Origin.
        let localOrigin = "http://localhost:3000"
        let rGetLocal = try Self.rawHTTP(
            port: port,
            request: "GET /health HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nOrigin: \(localOrigin)\r\nConnection: close\r\n\r\n"
        )
        XCTAssertEqual(rGetLocal.status, 200)
        XCTAssertEqual(rGetLocal.headers["access-control-allow-origin"], localOrigin)
        XCTAssertEqual(rGetLocal.headers["vary"], "Origin")

        // Loopback Origin on OPTIONS preflight: 204 with explicit headers.
        let ipOrigin = "http://127.0.0.1:8766"
        let rOptLocal = try Self.rawHTTP(
            port: port,
            request: "OPTIONS /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nOrigin: \(ipOrigin)\r\nConnection: close\r\n\r\n"
        )
        XCTAssertEqual(rOptLocal.status, 204)
        XCTAssertEqual(rOptLocal.headers["access-control-allow-origin"], ipOrigin)
        XCTAssertEqual(rOptLocal.headers["vary"], "Origin")
        XCTAssertTrue(rOptLocal.headers["access-control-allow-headers"]?.contains("x-api-key") == true)

        // Disallowed Origin on OPTIONS and POST: 403 with no ACAO header.
        let rOptEvil = try Self.rawHTTP(
            port: port,
            request: "OPTIONS /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n"
        )
        XCTAssertEqual(rOptEvil.status, 403)
        XCTAssertNil(rOptEvil.headers["access-control-allow-origin"])

        let rPostEvil = try Self.rawHTTP(
            port: port,
            request: "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nOrigin: https://evil.example\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}"
        )
        XCTAssertEqual(rPostEvil.status, 403)
        XCTAssertNil(rPostEvil.headers["access-control-allow-origin"])

        // Disallowed Host header (DNS rebinding): 403 with no ACAO header.
        let rBadHost = try Self.rawHTTP(
            port: port,
            request: "GET /health HTTP/1.1\r\nHost: evil.example:\(port)\r\nConnection: close\r\n\r\n"
        )
        XCTAssertEqual(rBadHost.status, 403)
        XCTAssertNil(rBadHost.headers["access-control-allow-origin"])
    }

    /// Browsers open spare connections and never use them. Each one held a server thread for good.
    func testSilentConnectionsAreClosed() throws {
        let server = try LocalHTTPServer(config: LocalServerConfig(port: 0, receiveTimeout: 0.2))
        server.start()
        defer { server.stop() }
        let began = Date()
        XCTAssertEqual(try Self.rawHTTP(port: server.boundPort, request: "GET /health HTTP/1.1\r\nHost: local").status, 0)
        XCTAssertGreaterThan(Date().timeIntervalSince(began), 0.15)
        XCTAssertLessThan(Date().timeIntervalSince(began), 5)
        let bad = "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2x\r\n\r\n"
        XCTAssertEqual(try Self.rawHTTP(port: server.boundPort, request: bad).status, 400)
        let good = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
        XCTAssertEqual(try Self.rawHTTP(port: server.boundPort, request: good).status, 200)
    }

    func testBranchCheckpointsFollowServerSetting() async throws {
        let engine = try makeTinyEngine(tokenizer: makeSyntheticTokenizer(in: tmp), maxContext: 512)
        defer { engine.releaseResources() }
        let server = try LocalHTTPServer(config: LocalServerConfig(port: 0))
        defer { server.stop() }
        server.attach(engine, name: "tiny-test")
        server.start()
        let url = "http://127.0.0.1:\(server.boundPort)/v1/chat/completions"
        let document = String(repeating: "text ", count: 60)
        server.configTransform = { $0.useBranchCheckpoints = false }
        for question in 1...4 {
            if question == 3 { server.configTransform = nil }
            let text = document + "\(question) What does this passage say?"
            let (code, data) = try await Self.post(url, body: Self.jsonData([
                "model": "tiny-test", "max_tokens": 2, "temperature": 0,
                "messages": [["role": "user", "content": text]],
            ]))
            XCTAssertEqual(code, 200)
            let timings = try XCTUnwrap(Self.jsonObject(data)["timings"] as? [String: Any])
            let cached = try XCTUnwrap(timings["cached_prefix_tokens"] as? Int)
            if question < 4 { XCTAssertEqual(cached, 0) }
            else { XCTAssertGreaterThanOrEqual(cached, 256) }
        }
    }

    func testEphemeralStartEndpointsAndCleanStop() async throws {
        let tok = try makeSyntheticTokenizer(in: tmp)
        let engine = try makeTinyEngine(tokenizer: tok)
        defer { engine.releaseResources() }

        let server = try LocalHTTPServer(config: LocalServerConfig(port: 0, autoPickPort: false))
        server.start()
        defer { server.stop() }
        let port = server.boundPort
        XCTAssertGreaterThan(port, 0)
        let base = "http://127.0.0.1:\(port)"

        // Before attach: /health reports loading, /v1/messages returns 503.
        let (c0, d0) = try await Self.get("\(base)/health")
        let h0 = Self.jsonObject(d0)
        XCTAssertEqual(c0, 200)
        XCTAssertEqual(h0["status"] as? String, "loading")
        XCTAssertEqual(h0["port"] as? Int, port)

        server.attach(engine, name: "tiny-test")

        let (c1, d1) = try await Self.get("\(base)/health")
        let h1 = Self.jsonObject(d1)
        XCTAssertEqual(c1, 200)
        XCTAssertEqual(h1["status"] as? String, "ok")
        XCTAssertEqual(h1["model"] as? String, "tiny-test")
        XCTAssertEqual(h1["backend"] as? String, "swift-metal")

        let (cm, dm) = try await Self.get("\(base)/v1/models")
        let models = Self.jsonObject(dm)
        XCTAssertEqual(cm, 200)
        let list = try XCTUnwrap(models["data"] as? [[String: Any]])
        XCTAssertEqual(list.first?["id"] as? String, "tiny-test")

        let (ct, dt) = try await Self.post("\(base)/v1/messages/count_tokens",
                                           body: try Self.jsonData(["model": "tiny-test", "messages": [["role": "user", "content": "hi"]]]))
        let countResp = Self.jsonObject(dt)
        XCTAssertEqual(ct, 200)
        XCTAssertGreaterThan(countResp["input_tokens"] as? Int ?? 0, 0)

        let (ca, da) = try await Self.post("\(base)/v1/messages?beta=true", body: try Self.jsonData([
            "model": "tiny-test", "max_tokens": 3, "temperature": 0,
            "messages": [["role": "user", "content": "hi"]],
        ]))
        let msgResp = Self.jsonObject(da)
        XCTAssertEqual(ca, 200)
        XCTAssertEqual(msgResp["type"] as? String, "message")
        XCTAssertEqual(server.requestCount, 1)

        let (co, doai) = try await Self.post("\(base)/v1/chat/completions", body: try Self.jsonData([
            "model": "tiny-test", "max_tokens": 3, "temperature": 0,
            "messages": [["role": "user", "content": "hi"]],
        ]))
        let oaiResp = Self.jsonObject(doai)
        XCTAssertEqual(co, 200)
        XCTAssertEqual(oaiResp["object"] as? String, "chat.completion")
        XCTAssertEqual(server.requestCount, 2)

        // Stop releases the listening socket cleanly.
        server.stop()
        var freed = false
        for _ in 0..<100 {
            if LocalHTTPServer.isPortFree(port: port) { freed = true; break }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertTrue(freed, "listening port \(port) should be free after stop()")
    }

    func testAutoPickPortSkipsOccupiedAndFailFastRejectsOccupied() throws {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(fd, 0)
        defer { Darwin.close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr)
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let bound = withUnsafeMutablePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { p -> Bool in
                Darwin.bind(fd, p, len) == 0 && Darwin.listen(fd, 1) == 0 && Darwin.getsockname(fd, p, &len) == 0
            }
        }
        XCTAssertTrue(bound)
        let busy = Int(UInt16(bigEndian: addr.sin_port))
        XCTAssertFalse(LocalHTTPServer.isPortFree(port: busy))

        XCTAssertThrowsError(try LocalHTTPServer(config: LocalServerConfig(port: busy, autoPickPort: false))) { err in
            guard case LocalServerError.bindFailed(_, let p, _) = err else { return XCTFail("unexpected \(err)") }
            XCTAssertEqual(p, busy)
        }

        let auto = try LocalHTTPServer(config: LocalServerConfig(port: busy, autoPickPort: true))
        defer { auto.stop() }
        XCTAssertNotEqual(auto.boundPort, busy)
        XCTAssertTrue((busy + 1 ..< busy + 32).contains(auto.boundPort))
    }

    func testConcurrentEngineGenerationsSerializeSafely() throws {
        let engine = try makeTinyEngine()
        defer { engine.releaseResources() }
        let prompt = [1, 10, 20, 30]
        var o = GenerationOptions(maxTokens: 6, temperature: 0, useMTP: false)
        o.stopOnEOS = false
        let opts = o

        final class Collector: @unchecked Sendable {
            private let lock = NSLock()
            var results: [[Int]] = []
            var errors: [Error] = []
            func addResult(_ r: [Int]) { lock.withLock { results.append(r) } }
            func addError(_ e: Error) { lock.withLock { errors.append(e) } }
        }
        let collector = Collector()
        let group = DispatchGroup()

        for _ in 0..<2 {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { group.leave() }
                do {
                    let (toks, _) = try engine.generateTokens(prompt: prompt, options: opts)
                    collector.addResult(toks)
                } catch {
                    collector.addError(error)
                }
            }
        }
        group.wait()
        XCTAssertTrue(collector.errors.isEmpty, "concurrent errors: \(collector.errors)")
        XCTAssertEqual(collector.results.count, 2)
        XCTAssertEqual(collector.results[0], collector.results[1])
        XCTAssertEqual(collector.results[0].count, 6)
    }

    func testEngineRejectsGenerationAfterReleaseResources() throws {
        let engine = try makeTinyEngine()
        engine.releaseResources()
        XCTAssertThrowsError(try engine.generateTokens(prompt: [1, 2, 3], options: GenerationOptions(maxTokens: 2)))
        XCTAssertThrowsError(try engine.setLoRA(nil), "an adapter that was still loading must not reach it")
    }

    func testActiveRequestsAreCountedWhileTheModelAnswers() async throws {
        final class Seen: @unchecked Sendable {
            private let lock = NSLock(); private var values: [String] = []
            func add(_ s: String) { lock.withLock { values.append(s) } }
            var all: [String] { lock.withLock { values } }
        }
        let tok = try makeSyntheticTokenizer(in: tmp)
        let server = try LocalHTTPServer(config: LocalServerConfig(host: "127.0.0.1", port: 0, autoPickPort: false))
        defer { server.stop() }
        let seen = Seen()
        server.onActivityChanged = { [unowned server] in seen.add("\(server.activeRequests)\(server.isReadingPrompt ? " reading" : "")") }
        let request = ["1", "1 reading", "1", "0"]
        server.attach(try makeTinyEngine(tokenizer: tok), name: "tiny")
        server.start()
        let base = "http://127.0.0.1:\(server.boundPort)"
        func settled(_ n: Int) async throws {
            for _ in 0..<200 where seen.all.count < n { try await Task.sleep(for: .milliseconds(5)) }
        }
        func body(_ content: Any) throws -> Data {
            try Self.jsonData(["max_tokens": 2, "temperature": 0, "messages": [["role": "user", "content": content]]])
        }
        _ = try await Self.post(base + "/v1/chat/completions", body: body("hello"))
        try await settled(4)
        XCTAssertEqual(seen.all, request)
        _ = try await Self.post(base + "/v1/messages", body: body("hello"))
        try await settled(8)
        XCTAssertEqual(seen.all, request + request)
        _ = try await Self.post(base + "/v1/responses", body: Self.jsonData(["max_output_tokens": 2, "input": "hello"]))
        try await settled(12)
        XCTAssertEqual(seen.all, request + request + request)
        let (rejected, _) = try await Self.post(base + "/v1/messages", body: body(String(repeating: "a", count: 400)))
        XCTAssertEqual(rejected, 400)
        XCTAssertEqual(seen.all.count, 12, "a rejected request never reaches the model")
    }

    /// A read that never returns must reach the client as an error, not leave it waiting.
    func testStalledReadIsReportedToTheClient() async throws {
        let cfg = MistralModelConfig.synthetic(pattern: "M-M*E", hidden: 256, vocab: 512, experts: 64, topK: 4)
        let store = try SyntheticCheckpoint.build(config: cfg, context: MetalContext.shared(), seed: 7)
        try store.writeSafetensors(path: tmp + "/model.safetensors")
        try JSONEncoder().encode(cfg).write(to: URL(fileURLWithPath: tmp + "/config.json"))
        try PackedExpertsWriter.packCheckpoint(modelDirectory: tmp, to: tmp + "/packed")
        var opts = EngineOptions()
        opts.maxContext = 256
        opts.packedExpertsDirectory = tmp + "/packed"
        opts.hotSlots = 6
        let engine = try MistralEngine(config: cfg, weights: store, tokenizer: makeSyntheticTokenizer(in: tmp), options: opts,
                                       context: MetalContext.shared())
        let streamer = try XCTUnwrap(engine.streamer), pending = DispatchSemaphore(value: 0)
        streamer.stallSeconds = 0.3
        streamer.readCall = { fd, dst, count, offset in
            pending.wait(); pending.signal()
            return pread(fd, dst, count, offset)
        }
        defer { pending.signal() }
        let server = try LocalHTTPServer(config: LocalServerConfig(host: "127.0.0.1", port: 0, autoPickPort: false))
        defer { server.stop() }
        server.attach(engine, name: "tiny")
        server.start()
        for (path, stream) in [("chat/completions", true), ("chat/completions", false), ("messages", true), ("responses", true)] {
            let key = path == "responses" ? "input" : "messages"
            let value: Any = path == "responses" ? "hello" : [["role": "user", "content": "hello"]]
            let body = try Self.jsonData(["max_tokens": 2, "stream": stream, key: value])
            let (status, data) = try await Self.post("http://127.0.0.1:\(server.boundPort)/v1/\(path)", body: body)
            XCTAssertEqual(status, stream ? 200 : 500)
            XCTAssertTrue(String(decoding: data, as: UTF8.self).contains("The SSD stopped answering"), path)
        }
        for _ in 0..<200 where server.activeRequests > 0 { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertEqual(server.activeRequests, 0)
        XCTAssertFalse(server.isReadingPrompt)
    }

    @MainActor
    func testIdleServerFollowsModelSelectionAndFolderChanges() async throws {
        let root = URL(fileURLWithPath: tmp)
        let nano = root.appendingPathComponent("nano"), flash = root.appendingPathComponent("flash")
        for folder in [nano, flash] {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            for name in ["config.json", "model.safetensors"] {
                try Data("{}".utf8).write(to: folder.appendingPathComponent(name))
            }
        }
        let suite = "LocalHTTPServerTests.\(UUID().uuidString)", defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set(flash.path, forKey: "flash.modelPath")
        let s = AppState(store: ConversationStore(directory: root.appendingPathComponent("conv")),
                         defaults: defaults, sampleMemory: false, downloads: ModelDownloads(root: root)) {
            XCTFail("Listing models must not load a backend")
            return MockBackend()
        }
        defer { s.shutdown() }
        s.modelPath = nano.path
        s.apiServerPort = 0
        s.apiServerEnabled = true
        s.loadLastUsedModel()
        let base = try XCTUnwrap(s.apiBaseURL)
        s.selectModel(.flash)
        XCTAssertEqual(s.apiBaseURL, base)
        let (status, data) = try await Self.get(base + "/v1/models")
        XCTAssertEqual(status, 200)
        let models = try XCTUnwrap(Self.jsonObject(data)["data"] as? [[String: Any]])
        XCTAssertEqual(models.first?["id"] as? String, "flash")
        XCTAssertEqual(s.loadState, .idle)

        s.modelPath = root.appendingPathComponent("missing").path
        XCTAssertNil(s.apiBaseURL, "an unavailable folder must not leave the old model advertised")
        s.selectModel(.nano)
        let restored = try XCTUnwrap(s.apiBaseURL)
        let (_, restoredData) = try await Self.get(restored + "/v1/models")
        let restoredModels = try XCTUnwrap(Self.jsonObject(restoredData)["data"] as? [[String: Any]])
        XCTAssertEqual(restoredModels.first?["id"] as? String, "nano")
        s.selectModel(.flash)
        XCTAssertNil(s.apiBaseURL, "switching to an unavailable model should stop the listener")
    }

    @MainActor
    func testMissingSavedAdapterFailsTheWaitingAPIRequest() async throws {
        let root = URL(fileURLWithPath: tmp)
        let tokenizer = try makeSyntheticTokenizer(in: tmp)
        for name in ["config.json", "model.safetensors"] {
            try Data("{}".utf8).write(to: root.appendingPathComponent(name))
        }
        let suite = "LocalHTTPServerTests.\(UUID().uuidString)", defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let adapter = try XCTUnwrap(LoRACatalog.builtIn.first { $0.model == .nano })
        defaults.set(adapter.id, forKey: "lora.adapterID")
        let s = AppState(store: ConversationStore(directory: root.appendingPathComponent("conv")),
                         defaults: defaults, sampleMemory: false,
                         adapters: AdapterDownloads(root: root.appendingPathComponent("offline"))) {
            SyntheticEngineBackend(tokenizer: tokenizer)
        }
        defer { s.shutdown() }
        s.modelPath = tmp
        s.apiServerPort = 0
        s.apiServerEnabled = true
        s.loadLastUsedModel()
        let endpoint = try XCTUnwrap(s.apiBaseURL) + "/v1/chat/completions"
        let body = try Self.jsonData(["max_tokens": 1, "messages": [["role": "user", "content": "hello"]]])
        let (first, _) = try await Self.post(endpoint, body: body)
        XCTAssertEqual(first, 503, "the request was meant for the missing adapter")
        XCTAssertTrue(s.errorBanner?.contains(adapter.name) == true)
        let (next, _) = try await Self.post(endpoint, body: body)
        XCTAssertEqual(next, 200, "later requests may use the base model")
    }

    @MainActor
    func testTheFirstRequestLoadsTheModel() async throws {
        let tok = try makeSyntheticTokenizer(in: tmp)
        for name in ["config.json", "model.safetensors"] { try Data("{}".utf8).write(to: URL(fileURLWithPath: tmp + "/" + name)) }
        let suite = "LocalHTTPServerTests.\(UUID().uuidString)", defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set("nano", forKey: "selectedModel")
        var created: [SyntheticEngineBackend] = []
        let s = AppState(store: ConversationStore(directory: URL(fileURLWithPath: tmp + "/conv")), defaults: defaults, sampleMemory: false,
                         voxtral: VoxtralDownload(root: URL(fileURLWithPath: tmp + "/none"))) {
            let b = SyntheticEngineBackend(tokenizer: tok)
            created.append(b)
            return b
        }
        s.modelPath = tmp
        s.apiServerPort = 0
        s.apiServerEnabled = true
        XCTAssertFalse(s.apiServerStatus.isRunning, "not before the app has started")
        s.loadLastUsedModel()
        let base = try XCTUnwrap(s.apiBaseURL)
        XCTAssertEqual(s.loadState, .idle)
        XCTAssertTrue(s.apiServerSummary.contains("loads Nano when used"), s.apiServerSummary)
        XCTAssertTrue(try XCTUnwrap(s.claudeCodeCommand).hasSuffix("--model \((tmp as NSString).lastPathComponent)"))
        let (_, health) = try await Self.get(base + "/health")
        XCTAssertEqual(Self.jsonObject(health)["status"] as? String, "idle")
        let upload = "--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nx\r\n--b--\r\n"
        let audio = try Self.rawHTTP(port: XCTUnwrap(URL(string: base)?.port), request: "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            + "Content-Type: multipart/form-data; boundary=b\r\nContent-Length: \(upload.utf8.count)\r\n\r\n" + upload)
        XCTAssertEqual(audio.status, 400)
        XCTAssertTrue(audio.body.contains("turn on Dictation"), audio.body)
        XCTAssertEqual(created.count, 0, "neither needs the chat model")

        let body = try Self.jsonData(["max_tokens": 2, "temperature": 0, "messages": [["role": "user", "content": "hello"]]])
        async let a = Self.post(base + "/v1/messages", body: body)
        async let b = Self.post(base + "/v1/chat/completions", body: body)
        let codes = try await [a.0, b.0]
        XCTAssertEqual(codes, [200, 200])
        XCTAssertEqual(created.map(\.loads), [1], "both waited for the same load")
        XCTAssertEqual(s.apiBaseURL, base, "the address stays the same")

        // After Unload, a client that retries must not bring the model back.
        await s.unload().value
        XCTAssertNil(s.apiBaseURL)
        XCTAssertEqual(s.apiServerSummary, "Waiting for a model")
        s.apiServerEnabled = false
        s.apiServerEnabled = true
        XCTAssertTrue(s.apiServerStatus.isRunning, "turning the server on again asks for it")

        // Cancelling the load answers the request that waits for it.
        let again = try XCTUnwrap(s.apiBaseURL)
        async let waiting = Self.post(again + "/v1/messages", body: body)
        for _ in 0..<400 where !s.loadState.isLoading && !s.loadState.isReady { try await Task.sleep(for: .milliseconds(2)) }
        s.cancelLoad()
        let code = try? await waiting.0
        if s.loadState.isReady { XCTAssertEqual(code, 200) } else { XCTAssertNotEqual(code, 200, "a cancelled load answers the request") }
        s.shutdown()
    }

    @MainActor
    func testAppStateEmbeddedServerLifecycleNeverUnloadsModelOnToggle() async throws {
        let tok = try makeSyntheticTokenizer(in: tmp)
        let suite = "LocalHTTPServerTests.\(UUID().uuidString)"
        var created: [SyntheticEngineBackend] = []
        let s = AppState(store: ConversationStore(directory: URL(fileURLWithPath: tmp + "/conv")),
                         defaults: UserDefaults(suiteName: suite)!, sampleMemory: false) {
            let b = SyntheticEngineBackend(tokenizer: tok)
            created.append(b)
            return b
        }
        s.nativeDemoMode = false
        s.modelPath = tmp
        s.apiServerEnabled = true
        s.apiServerPort = 0 // ephemeral port for deterministic CI-safe test

        s.load()
        for _ in 0..<200 where !s.loadState.isReady { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(s.loadState.isReady)
        let backend = try XCTUnwrap(created.last)

        guard case .running(let port1, let reqs0) = s.apiServerStatus else {
            return XCTFail("expected embedded API server to auto-start, got \(s.apiServerStatus)")
        }
        XCTAssertGreaterThan(port1, 0)
        XCTAssertEqual(reqs0, 0)
        XCTAssertEqual(s.apiBaseURL, "http://127.0.0.1:\(port1)")
        XCTAssertEqual(s.claudeCodeCommand, "CLAUDE_CODE_MAX_CONTEXT_TOKENS=256 ANTHROPIC_BASE_URL=http://127.0.0.1:\(port1) "
            + "ANTHROPIC_API_KEY=local claude --model tiny-local-model")
        XCTAssertEqual(AppState.shellQuoted("my model's"), #"'my model'\''s'"#)

        // Hit live /health + /v1/messages on the app's embedded server.
        let (ch, dh) = try await Self.get("http://127.0.0.1:\(port1)/health")
        let health = Self.jsonObject(dh)
        XCTAssertEqual(ch, 200)
        XCTAssertEqual(health["model"] as? String, "tiny-local-model")
        let body = try Self.jsonData([
            "model": "tiny-local-model", "max_tokens": 2, "temperature": 0,
            "messages": [["role": "user", "content": "hello"]],
        ])
        let (cm, _) = try await Self.post("http://127.0.0.1:\(port1)/v1/messages", body: body)
        XCTAssertEqual(cm, 200)
        for _ in 0..<100 where s.apiServerStatus.requests < 1 { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(s.apiServerStatus.requests, 1)
        for _ in 0..<100 where s.activeAPIRequests > 0 { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(s.apiServerSummary, "Ready on port \(port1)")
        XCTAssertEqual(s.openAIBaseURL, "http://127.0.0.1:\(port1)/v1")

        // Settings changed in the app apply to the running server.
        func ask() async throws -> (prompt: Int, drafted: Int) {
            let body = try Self.jsonData(["max_tokens": 24, "temperature": 0, "messages": [["role": "user", "content": "hello"]]])
            let (_, data) = try await Self.post("http://127.0.0.1:\(port1)/v1/chat/completions", body: body)
            let t = try XCTUnwrap(Self.jsonObject(data)["timings"] as? [String: Any])
            return (t["prompt_tokens"] as! Int, t["proposed_draft_tokens"] as! Int)
        }
        s.speculativeEnabled = false
        s.reasoningEffort = .low
        let plain = try await ask()
        XCTAssertEqual(plain.drafted, 0)
        s.speculativeEnabled = true
        s.reasoningEffort = .high
        let changed = try await ask()
        XCTAssertGreaterThan(changed.drafted, 0)
        XCTAssertEqual(changed.prompt, plain.prompt + 1, "\"high\" is one letter longer than \"low\"")

        // Toggling API server OFF stops the listener WITHOUT unloading the model.
        s.apiServerEnabled = false
        XCTAssertEqual(s.apiServerStatus, .stopped)
        XCTAssertNil(s.apiBaseURL)
        XCTAssertTrue(s.loadState.isReady)
        XCTAssertEqual(backend.unloads, 0)

        // Toggling back ON restarts the server WITHOUT reloading the model.
        s.apiServerEnabled = true
        XCTAssertTrue(s.apiServerStatus.isRunning)
        XCTAssertEqual(backend.loads, 1)
        XCTAssertEqual(backend.unloads, 0)

        // Unloading the model cleanly stops the embedded API server.
        await s.unload().value
        XCTAssertEqual(s.apiServerStatus, .stopped)
        XCTAssertEqual(backend.unloads, 1)
    }
}
