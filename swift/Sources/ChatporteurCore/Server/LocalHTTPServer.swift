import Darwin
import Foundation

// Dependency-free HTTP/1.1 server (POSIX sockets + poll self-pipe + GCD + Foundation JSON) exposing
// OpenAI Chat Completions, OpenAI Responses and the Anthropic Messages API (including Mistral 5 tool_use + HotSession
// prefix cache) on top of an in-process `MistralEngine`. Shared by both `chatporteur-swift serve` and `Chatporteur.app`.

public struct LocalServerConfig: Sendable, Equatable {
    public var host: String
    public var port: Int
    /// When true, scans `port ..< port + 32` if `port` is already occupied instead of failing immediately.
    public var autoPickPort: Bool
    public var useMTP: Bool
    public var usePrefixCache: Bool
    /// Learn where consecutive API requests branch beyond the system prompt.
    public var useBranchCheckpoints = true
    public var defaultEffort: ReasoningEffort
    public var defaultMaxTokens: Int
    /// Force greedy decoding (exact MTP / PLD speculation) whatever temperature clients send.
    public var forceGreedy: Bool
    /// Write request & turn logs to stderr (CLI mode).
    public var logToStderr: Bool
    /// Seconds without output before a streaming response sends a ping, so clients don't time out during a long prompt.
    public var pingInterval: Double
    /// Seconds a client may stay silent while it sends its request. A connection that never sends one holds a thread.
    public var receiveTimeout: Double

    public init(host: String = "127.0.0.1", port: Int = 8766, autoPickPort: Bool = false, useMTP: Bool = true,
                usePrefixCache: Bool = true, defaultEffort: ReasoningEffort = .high, defaultMaxTokens: Int = 4096,
                forceGreedy: Bool = false, logToStderr: Bool = false, pingInterval: Double = 10,
                receiveTimeout: Double = 30) {
        self.host = host; self.port = port; self.autoPickPort = autoPickPort; self.useMTP = useMTP
        self.usePrefixCache = usePrefixCache; self.defaultEffort = defaultEffort
        self.defaultMaxTokens = defaultMaxTokens; self.forceGreedy = forceGreedy; self.logToStderr = logToStderr
        self.pingInterval = pingInterval; self.receiveTimeout = receiveTimeout
    }
}

public enum LocalServerError: Error, LocalizedError, CustomStringConvertible, Equatable {
    case invalidHost(String)
    case bindFailed(host: String, port: Int, reason: String)
    case socketFailed(String)

    public var description: String {
        switch self {
        case .invalidHost(let h): return "invalid IPv4 host \(h)"
        case .bindFailed(let h, let p, let r): return "cannot bind \(h):\(p): \(r)"
        case .socketFailed(let m): return m
        }
    }

    public var errorDescription: String? { description }
}

private struct HTTPRequest {
    var method: String
    var path: String
    var headers: [String: String]
    var body: Data
}

private enum HTTPReadError: Error, CustomStringConvertible {
    case closed, tooLarge, malformed(String)
    var description: String {
        switch self {
        case .closed: return "connection closed"
        case .tooLarge: return "request too large"
        case .malformed(let m): return m
        }
    }
}

/// One accepted TCP connection. `write` only queues output: the engine generates one reply at a time, so waiting for a
/// client that has stopped reading would hold up every other request. The queue can't outgrow the reply, which the
/// context window limits. Writes report (and remember) a vanished client so generation stops early; `cancel()` unblocks
/// any blocked `read()` or send via `shutdown()` without double-closing `fd`.
private final class HTTPConnection: @unchecked Sendable {
    let fd: Int32
    /// Guards everything below. Signalled when `sending` ends.
    private let lock = NSCondition()
    private var _closed = false
    private var _fdClosed = false
    private var _corsOrigin: String?
    /// Output not handed to the socket yet. Each `write` is added whole, so a ping can't land inside another event.
    private var unsent = Data()
    /// True while `sendQueue` is sending. `close()` waits for it, so nothing is sent on a closed descriptor.
    private var sending = false
    private let sendQueue = DispatchQueue(label: "chatporteur.http.send", qos: .userInitiated)
    private var lastSend = DispatchTime.now()
    private var pings: DispatchSourceTimer?

    var isClosed: Bool { lock.lock(); defer { lock.unlock() }; return _closed }

    init(fd: Int32, receiveTimeout: Double) {
        self.fd = fd
        var one: Int32 = 1
        // A read that times out fails with EAGAIN, which ends the connection.
        var timeout = timeval(tv_sec: Int(receiveTimeout),
                              tv_usec: Int32(receiveTimeout.truncatingRemainder(dividingBy: 1) * 1_000_000))
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, socklen_t(MemoryLayout<Int32>.size))
    }

    /// Cooperative cancellation from `LocalHTTPServer.stop()` / `detach()`. Safe from any thread.
    func cancel() {
        lock.lock(); defer { lock.unlock() }
        _closed = true
        if !_fdClosed { _ = Darwin.shutdown(fd, SHUT_RDWR) }
    }

    /// True once the client has hung up. This checks the socket, so a request that isn't writing anything yet (its
    /// reply isn't streamed, or the prompt is still being read) can stop too. Call from the connection's own thread.
    func clientGone() -> Bool {
        if isClosed { return true }
        var byte: UInt8 = 0
        let n = Darwin.recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT)
        if n > 0 || (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) { return false }
        lock.lock(); _closed = true; lock.unlock()
        return true
    }

    /// Send `ping` whenever the stream has been quiet for about `interval` seconds, until the connection closes.
    func startPings(_ ping: String, every interval: Double) {
        guard interval > 0 else { return }
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "chatporteur.http.ping"))
        timer.schedule(deadline: .now() + interval, repeating: interval)
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            self.lock.lock(); defer { self.lock.unlock() }
            // Still sending: not quiet, or the client isn't reading and pings would only pile up.
            if !self.sending && .now() >= self.lastSend + interval / 2 { self.queue(Data(ping.utf8)) }
        }
        pings = timer
        timer.resume()
    }

    /// Close once everything written has been sent, or the client is gone. Not for a thread that holds the engine.
    func close() {
        pings?.cancel()
        lock.lock()
        while sending { lock.wait() }
        _closed = true
        let shouldClose = !_fdClosed
        _fdClosed = true
        lock.unlock()
        if shouldClose { Darwin.close(fd) }
    }

    func readRequest(maxHeader: Int = 1 << 16, maxBody: Int = 256 << 20) throws -> HTTPRequest {
        var buf = Data()
        var chunk = [UInt8](repeating: 0, count: 65536)
        let sep = Data("\r\n\r\n".utf8)
        var headerEnd: Range<Data.Index>?
        while headerEnd == nil {
            let n = Darwin.read(fd, &chunk, chunk.count)
            if n < 0 { if errno == EINTR { continue }; throw HTTPReadError.closed }
            if n == 0 { throw HTTPReadError.closed }
            buf.append(contentsOf: chunk[0..<n])
            headerEnd = buf.range(of: sep)
            if headerEnd == nil && buf.count > maxHeader { throw HTTPReadError.tooLarge }
        }
        let head = String(decoding: buf[buf.startIndex..<headerEnd!.lowerBound], as: UTF8.self)
        var lines = head.components(separatedBy: "\r\n")
        let parts = lines.removeFirst().split(separator: " ")
        guard parts.count >= 2 else { throw HTTPReadError.malformed("bad request line") }
        var headers: [String: String] = [:]
        for l in lines {
            guard let c = l.firstIndex(of: ":") else { continue }
            headers[l[..<c].trimmingCharacters(in: .whitespaces).lowercased()] =
                l[l.index(after: c)...].trimmingCharacters(in: .whitespaces)
        }
        var body = Data(buf[headerEnd!.upperBound...])
        if headers["transfer-encoding"]?.lowercased().contains("chunked") == true {
            throw HTTPReadError.malformed("chunked request bodies are not supported; send Content-Length")
        }
        guard let length = Int(headers["content-length"] ?? "0") else { throw HTTPReadError.malformed("bad Content-Length") }
        guard length >= 0 && length <= maxBody else { throw HTTPReadError.tooLarge }
        while body.count < length {
            let n = Darwin.read(fd, &chunk, min(chunk.count, length - body.count))
            if n < 0 { if errno == EINTR { continue }; throw HTTPReadError.closed }
            if n == 0 { throw HTTPReadError.closed }
            body.append(contentsOf: chunk[0..<n])
        }
        let path = String(parts[1]).split(separator: "?", maxSplits: 1).first.map(String.init) ?? "/"
        return HTTPRequest(method: String(parts[0]).uppercased(), path: path, headers: headers, body: body)
    }

    /// Queue `data` to be sent, without waiting for the client. False if the client is gone.
    @discardableResult
    func write(_ data: Data) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return queue(data)
    }

    /// Call with `lock` held.
    @discardableResult
    private func queue(_ data: Data) -> Bool {
        if _closed { return false }
        unsent.append(data)
        if !sending {
            sending = true
            sendQueue.async { [self] in sendAll() }
        }
        return true
    }

    /// Runs on `sendQueue` until nothing is left to send or the client is gone.
    private func sendAll() {
        lock.lock(); defer { lock.unlock() }
        while !_closed && !unsent.isEmpty {
            let batch = unsent
            unsent = Data()
            lock.unlock()
            let ok = send(batch)
            lock.lock()
            if !ok { _closed = true }
            lastSend = .now()
        }
        unsent = Data()
        sending = false
        lock.broadcast()
    }

    /// Blocks until the socket has taken all of `data`. False if the client is gone.
    private func send(_ data: Data) -> Bool {
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return true }
            var off = 0
            while off < raw.count {
                let n = Darwin.write(fd, base + off, raw.count - off)
                if n < 0 { if errno == EINTR { continue }; return false }
                off += n
            }
            return true
        }
    }

    @discardableResult func write(_ s: String) -> Bool { write(Data(s.utf8)) }

    static func reason(_ status: Int) -> String {
        switch status {
        case 200: return "OK"
        case 204: return "No Content"
        case 400: return "Bad Request"
        case 403: return "Forbidden"
        case 404: return "Not Found"
        case 405: return "Method Not Allowed"
        case 413: return "Payload Too Large"
        case 500: return "Internal Server Error"
        case 503: return "Service Unavailable"
        default: return "Status"
        }
    }

    static let allowHeaders = "Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta"
    static let allowMethods = "GET, POST, OPTIONS"

    func setCORSOrigin(_ origin: String?) {
        lock.lock()
        _corsOrigin = origin
        lock.unlock()
    }

    private func corsHeaders() -> String {
        lock.lock()
        let origin = _corsOrigin
        lock.unlock()
        guard let origin else { return "" }
        return "Access-Control-Allow-Origin: \(origin)\r\nVary: Origin\r\n"
            + "Access-Control-Allow-Headers: \(Self.allowHeaders)\r\n"
            + "Access-Control-Allow-Methods: \(Self.allowMethods)\r\n"
    }

    func respond(_ status: Int, json: Any) { respond(status, Data(JSONText.encode(json).utf8), type: "application/json") }
    func respond(_ status: Int, text: String) { respond(status, Data(text.utf8), type: "text/plain; charset=utf-8") }

    private func respond(_ status: Int, _ body: Data, type: String) {
        write("HTTP/1.1 \(status) \(Self.reason(status))\r\nContent-Type: \(type)\r\nContent-Length: \(body.count)\r\n"
              + corsHeaders() + "Connection: close\r\n\r\n")
        write(body)
    }

    func respondEmpty(_ status: Int) {
        write("HTTP/1.1 \(status) \(Self.reason(status))\r\nContent-Length: 0\r\n" + corsHeaders() + "Connection: close\r\n\r\n")
    }

    func startEventStream() {
        write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n"
              + corsHeaders() + "Connection: close\r\n\r\n")
    }
}

public final class LocalHTTPServer: @unchecked Sendable {
    public let config: LocalServerConfig
    public let boundPort: Int
    public let started = Date()

    /// Optional per-request hook to apply live optimization/speculation toggles (used by `Chatporteur.app`).
    public var optionsTransform: (@Sendable (inout GenerationOptions) -> Void)? {
        get { stateLock.withLock { _optionsTransform } }
        set { stateLock.withLock { _optionsTransform = newValue } }
    }

    /// Updates the request defaults in the server's configuration before each request, so a host app's settings apply
    /// without a restart. What a client asks for explicitly still wins. The address and port can't change.
    public var configTransform: (@Sendable (inout LocalServerConfig) -> Void)? {
        get { stateLock.withLock { _configTransform } }
        set { stateLock.withLock { _configTransform = newValue } }
    }

    private var requestConfig: LocalServerConfig {
        var c = config
        configTransform?(&c)
        return c
    }
    /// Runs on a server thread each time `activeRequests` or `isReadingPrompt` changes. Read them there, since calls can
    /// arrive out of order.
    public var onActivityChanged: (@Sendable () -> Void)? {
        get { stateLock.withLock { _onActivityChanged } }
        set { stateLock.withLock { _onActivityChanged = newValue } }
    }
    /// Runs on a server thread when a request needs a model and none is attached. The request then waits until the host
    /// calls `attach` or `engineUnavailable()`. Without this hook it fails at once.
    public var onEngineNeeded: (@Sendable () -> Void)? {
        get { stateLock.withLock { _onEngineNeeded } }
        set { stateLock.withLock { _onEngineNeeded = newValue } }
    }
    /// Turns the audio file at a URL into text, on a server thread. The second argument says whether the client has hung up.
    /// Without this hook, audio is refused.
    public var onTranscribe: (@Sendable (URL, @escaping () -> Bool) throws -> String)? {
        get { stateLock.withLock { _onTranscribe } }
        set { stateLock.withLock { _onTranscribe = newValue } }
    }
    /// Fail the requests that wait for a model.
    public func engineUnavailable() { stateLock.withLock { _engineMisses += 1 } }
    /// What `/v1/models` lists until a model is attached.
    public func announce(name: String) { stateLock.withLock { if _engine == nil { _modelName = name } } }
    /// Requests being answered by the model or waiting for their turn.
    public var activeRequests: Int { stateLock.withLock { _activeRequests } }
    /// Whether the model is still reading a request's prompt, so no reply has begun.
    public var isReadingPrompt: Bool { stateLock.withLock { _readingRequest != nil } }
    /// Optional completion hook `(telemetry, totalCompletedRequests)` for live UI telemetry.
    public var onRequestCompleted: (@Sendable (TelemetrySnapshot, Int) -> Void)? {
        get { stateLock.withLock { _onRequestCompleted } }
        set { stateLock.withLock { _onRequestCompleted = newValue } }
    }

    private let stateLock = NSLock()
    private var listenFD: Int32
    private var wakeReadFD: Int32
    private var wakeWriteFD: Int32
    private var _engine: MistralEngine?
    private var _modelName = "chatporteur"
    private var _stopped = false
    private var _loopStarted = false
    private var _socketsClosed = false
    private var _requestCount = 0
    private var _onEngineNeeded: (@Sendable () -> Void)?
    private var _engineMisses = 0
    private var _onTranscribe: (@Sendable (URL, @escaping () -> Bool) throws -> String)?
    private var _activeRequests = 0
    private var _readingRequest: UUID?   // the model takes one request at a time
    private var _onActivityChanged: (@Sendable () -> Void)?
    private var _active: [ObjectIdentifier: HTTPConnection] = [:]
    private var _optionsTransform: (@Sendable (inout GenerationOptions) -> Void)?
    private var _configTransform: (@Sendable (inout LocalServerConfig) -> Void)?
    private var _onRequestCompleted: (@Sendable (TelemetrySnapshot, Int) -> Void)?

    private let acceptQueue = DispatchQueue(label: "chatporteur.http.accept", qos: .userInitiated)
    private let workerQueue = DispatchQueue(label: "chatporteur.http.worker", attributes: .concurrent)

    private static let loopbackHosts: Set<String> = ["127.0.0.1", "localhost", "::1"]

    /// True only for strict `http`/`https` origins whose host is exactly `localhost`, `127.0.0.1`, or `::1`
    /// with no userinfo, path, query, or fragment.
    public static func isLoopbackOrigin(_ origin: String) -> Bool {
        guard !origin.isEmpty,
              origin == origin.trimmingCharacters(in: .whitespacesAndNewlines),
              !origin.hasSuffix(":"),
              let parts = URLComponents(string: origin),
              let scheme = parts.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let rawHost = parts.host?.lowercased(),
              parts.user == nil,
              parts.password == nil,
              parts.path.isEmpty,
              parts.query == nil,
              parts.fragment == nil else {
            return false
        }
        if let port = parts.port, !(1...65535).contains(port) { return false }
        let host = (rawHost.hasPrefix("[") && rawHost.hasSuffix("]"))
            ? String(rawHost.dropFirst().dropLast())
            : rawHost
        return loopbackHosts.contains(host)
    }

    /// True if an HTTP `Host` header (or bind address) names `127.0.0.1`, `localhost`, or `::1`, with an optional valid port.
    public static func isLoopbackHostHeader(_ hostHeader: String) -> Bool {
        let trimmed = hostHeader.trimmingCharacters(in: .whitespaces).lowercased()
        guard !trimmed.isEmpty else { return false }
        if trimmed == "::1" { return true }
        let host: String
        if trimmed.hasPrefix("[") {
            guard let close = trimmed.firstIndex(of: "]") else { return false }
            host = String(trimmed[trimmed.index(after: trimmed.startIndex)..<close])
            let rest = trimmed[trimmed.index(after: close)...]
            if !rest.isEmpty {
                let portStr = rest.dropFirst()
                guard rest.hasPrefix(":"),
                      !portStr.isEmpty,
                      portStr.allSatisfy({ $0 >= "0" && $0 <= "9" }),
                      let port = Int(portStr),
                      (1...65535).contains(port) else { return false }
            }
            return host == "::1"
        } else if let colon = trimmed.firstIndex(of: ":") {
            let portStr = trimmed[trimmed.index(after: colon)...]
            guard !portStr.contains(":"),
                  !portStr.isEmpty,
                  portStr.allSatisfy({ $0 >= "0" && $0 <= "9" }),
                  let port = Int(portStr),
                  (1...65535).contains(port) else { return false }
            host = String(trimmed[..<colon])
        } else {
            host = trimmed
        }
        return loopbackHosts.contains(host)
    }

    /// True if a TCP socket can bind `host:port` right now (SO_REUSEADDR).
    public static func isPortFree(host: String = "127.0.0.1", port: Int) -> Bool {
        guard port > 0, port < 65536 else { return false }
        return (try? bindListener(host: host, port: port)).map { fd, _ in Darwin.close(fd); return true } ?? false
    }

    /// `preferred` if free, else the first free port in `preferred+1 ..< min(65536, preferred+32)`.
    public static func pickFreePort(host: String = "127.0.0.1", preferred: Int) -> Int? {
        guard preferred > 0, preferred < 65536 else { return nil }
        let hi = min(65536, preferred + 32)
        return (preferred..<hi).first { isPortFree(host: host, port: $0) }
    }

    private static func bindListener(host: String, port: Int) throws -> (fd: Int32, port: Int) {
        guard port >= 0, port < 65536 else {
            throw LocalServerError.bindFailed(host: host, port: port, reason: "port out of range")
        }
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw LocalServerError.socketFailed("socket(): \(String(cString: strerror(errno)))") }
        var one: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, socklen_t(MemoryLayout<Int32>.size))
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(UInt16(port)).bigEndian
        let ip = host == "localhost" ? "127.0.0.1" : host
        guard inet_pton(AF_INET, ip, &addr.sin_addr) == 1 else {
            Darwin.close(fd)
            throw LocalServerError.invalidHost(host)
        }
        let rc = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard rc == 0 else {
            let reason = String(cString: strerror(errno))
            Darwin.close(fd)
            throw LocalServerError.bindFailed(host: host, port: port, reason: reason)
        }
        guard Darwin.listen(fd, 64) == 0 else {
            let reason = String(cString: strerror(errno))
            Darwin.close(fd)
            throw LocalServerError.socketFailed("listen(): \(reason)")
        }
        var bound = sockaddr_in()
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let got = withUnsafeMutablePointer(to: &bound) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.getsockname(fd, $0, &len) }
        }
        let actualPort = got == 0 ? Int(UInt16(bigEndian: bound.sin_port)) : port
        return (fd, actualPort)
    }

    /// Bind synchronously (before weights load when used by CLI, so a busy port fails in milliseconds).
    public init(config: LocalServerConfig = LocalServerConfig()) throws {
        self.config = config
        let bound: (fd: Int32, port: Int)
        if config.port == 0 || !config.autoPickPort {
            bound = try Self.bindListener(host: config.host, port: config.port)
        } else {
            var lastErr: Error = LocalServerError.bindFailed(host: config.host, port: config.port, reason: "no free port")
            var picked: (fd: Int32, port: Int)?
            let hi = min(65536, max(1, config.port) + 32)
            for p in max(1, config.port)..<hi {
                do { picked = try Self.bindListener(host: config.host, port: p); break }
                catch { lastErr = error }
            }
            guard let ok = picked else { throw lastErr }
            bound = ok
        }
        var fds: [Int32] = [-1, -1]
        guard pipe(&fds) == 0 else {
            let reason = String(cString: strerror(errno))
            Darwin.close(bound.fd)
            throw LocalServerError.socketFailed("pipe(): \(reason)")
        }
        _ = fcntl(fds[0], F_SETFL, O_NONBLOCK)
        _ = fcntl(fds[1], F_SETFL, O_NONBLOCK)
        self.listenFD = bound.fd
        self.boundPort = bound.port
        self.wakeReadFD = fds[0]
        self.wakeWriteFD = fds[1]
    }

    deinit { stop() }

    public var isRunning: Bool {
        stateLock.withLock { _loopStarted && !_stopped }
    }

    public var requestCount: Int { stateLock.withLock { _requestCount } }
    /// Connections still being answered, including those whose reply is finished but not fully sent.
    var openConnections: Int { stateLock.withLock { _active.count } }

    public func attach(_ engine: MistralEngine, name: String) {
        stateLock.withLock {
            _engine = engine
            _modelName = name
        }
    }

    /// Detach the engine and cancel any active streaming clients so the engine can be released cleanly.
    public func detach() {
        let conns: [HTTPConnection] = stateLock.withLock {
            _engine = nil
            return Array(_active.values)
        }
        conns.forEach { $0.cancel() }
    }

    /// Start accepting HTTP connections on a background queue. Safe to call once.
    public func start() {
        let shouldStart: Bool = stateLock.withLock {
            guard !_loopStarted, !_stopped else { return false }
            _loopStarted = true
            return true
        }
        guard shouldStart else { return }
        acceptQueue.async { [self] in acceptLoop() }
    }

    /// Run the accept loop on the current thread until `stop()` is called (used by `chatporteur-swift serve`).
    public func runBlocking() {
        let shouldStart: Bool = stateLock.withLock {
            guard !_loopStarted, !_stopped else { return false }
            _loopStarted = true
            return true
        }
        guard shouldStart else { return }
        acceptLoop()
    }

    /// Stop accepting new connections, cancel in-flight clients, and release the listening socket. Idempotent.
    public func stop() {
        let (conns, wakeFD, closeNow): ([HTTPConnection], Int32, Bool) = stateLock.withLock {
            _stopped = true
            _engine = nil
            let c = Array(_active.values)
            let w = wakeWriteFD
            let closeDirectly = !_loopStarted && !_socketsClosed
            if closeDirectly { _socketsClosed = true }
            return (c, w, closeDirectly)
        }
        conns.forEach { $0.cancel() }
        if wakeFD >= 0 {
            var b: UInt8 = 1
            _ = Darwin.write(wakeFD, &b, 1)
        }
        if closeNow { closeListenerSockets() }
    }

    private func closeListenerSockets() {
        let (l, r, w): (Int32, Int32, Int32) = stateLock.withLock {
            let res = (listenFD, wakeReadFD, wakeWriteFD)
            listenFD = -1; wakeReadFD = -1; wakeWriteFD = -1
            _socketsClosed = true
            return res
        }
        if l >= 0 { Darwin.close(l) }
        if r >= 0 { Darwin.close(r) }
        if w >= 0 { Darwin.close(w) }
    }

    private func acceptLoop() {
        defer { closeListenerSockets() }
        while true {
            let (stopped, lfd, wfd) = stateLock.withLock { (_stopped, listenFD, wakeReadFD) }
            if stopped || lfd < 0 { break }
            var pfds = [
                pollfd(fd: lfd, events: Int16(POLLIN), revents: 0),
                pollfd(fd: wfd, events: Int16(POLLIN), revents: 0),
            ]
            let ready = Darwin.poll(&pfds, nfds_t(pfds.count), -1)
            if ready < 0 {
                if errno == EINTR { continue }
                break
            }
            if stateLock.withLock({ _stopped }) || (pfds[1].revents & Int16(POLLIN | POLLHUP)) != 0 { break }
            if (pfds[0].revents & Int16(POLLIN)) == 0 { continue }
            let c = Darwin.accept(lfd, nil, nil)
            if c < 0 {
                if errno == EINTR || errno == ECONNABORTED || errno == EAGAIN { continue }
                if stateLock.withLock({ _stopped }) { break }
                log("accept(): \(String(cString: strerror(errno)))")
                continue
            }
            let conn = HTTPConnection(fd: c, receiveTimeout: config.receiveTimeout)
            let key = ObjectIdentifier(conn)
            let stillStopped: Bool = stateLock.withLock {
                if _stopped { return true }
                _active[key] = conn
                return false
            }
            if stillStopped { conn.close(); break }
            workerQueue.async { [self] in
                defer {
                    conn.close()   // may wait for a slow client, so `stop()` must still find the connection
                    _ = stateLock.withLock { _active.removeValue(forKey: key) }
                }
                do {
                    let req = try conn.readRequest()
                    route(req, conn)
                } catch HTTPReadError.tooLarge {
                    conn.respond(413, json: OpenAIAPI.error("request too large"))
                } catch HTTPReadError.malformed(let m) {
                    conn.respond(400, json: OpenAIAPI.error(m))
                } catch {}
            }
        }
    }

    // MARK: Routing

    /// The model for a request. Without one, asks the host for it and waits, up to minutes on a busy Mac.
    private func engine(for c: HTTPConnection) -> (engine: MistralEngine, name: String)? {
        if let e = currentEngine() { return e }
        let (needed, misses) = stateLock.withLock { (_onEngineNeeded, _engineMisses) }
        guard let needed else { return nil }
        needed()
        while !c.clientGone() {
            let (e, gaveUp) = stateLock.withLock { (_engine.map { ($0, _modelName) }, _stopped || _engineMisses != misses) }
            if gaveUp { return nil }   // first: a model can be attached right after the requests waiting for it were failed
            if let e { return e }
            Thread.sleep(forTimeInterval: 0.05)
        }
        return nil
    }

    private func currentEngine() -> (engine: MistralEngine, name: String)? {
        stateLock.withLock { _engine.map { ($0, _modelName) } }
    }

    private func route(_ r: HTTPRequest, _ c: HTTPConnection) {
        let t0 = Date()
        defer {
            log(String(format: "%@ %@ %.0f ms%@", r.method, r.path, Date().timeIntervalSince(t0) * 1000,
                       c.isClosed ? " (client gone)" : ""))
        }
        // Block DNS rebinding when bound to a loopback interface.
        if Self.isLoopbackHostHeader(config.host), let host = r.headers["host"], !Self.isLoopbackHostHeader(host) {
            c.respond(403, json: OpenAIAPI.error("forbidden host header", type: "invalid_request_error"))
            return
        }
        // Allow CORS only for strict loopback browser origins; reject external origins on all methods.
        if let origin = r.headers["origin"] {
            guard Self.isLoopbackOrigin(origin) else {
                c.respond(403, json: OpenAIAPI.error("forbidden origin", type: "invalid_request_error"))
                return
            }
            c.setCORSOrigin(origin)
        }
        if r.method == "OPTIONS" { c.respondEmpty(204); return }
        switch (r.method, r.path) {
        case ("GET", "/health"), ("GET", "/"):
            c.respond(200, json: health())
        case ("GET", "/v1/models"):
            let name = stateLock.withLock { _modelName }
            c.respond(200, json: ["object": "list", "data": [[
                "id": name, "object": "model", "type": "model",
                "created": Int(started.timeIntervalSince1970), "owned_by": "chatporteur",
                "display_name": name,
            ]]])
        case ("POST", "/v1/chat/completions"):
            chatCompletions(r, c)
        case ("POST", "/v1/responses"):
            responses(r, c)
        case ("POST", "/v1/messages"):
            messages(r, c)
        case ("POST", "/v1/messages/count_tokens"):
            countTokens(r, c)
        case ("POST", "/v1/audio/transcriptions"):
            transcribe(r, c)
        case (_, "/health"), (_, "/v1/models"), (_, "/v1/chat/completions"), (_, "/v1/responses"),
             (_, "/v1/messages"), (_, "/v1/messages/count_tokens"), (_, "/v1/audio/transcriptions"):
            c.respond(405, json: OpenAIAPI.error("method not allowed"))
        default:
            c.respond(404, json: OpenAIAPI.error("no route for \(r.method) \(r.path)", type: "not_found_error"))
        }
    }

    public func health() -> [String: Any] {
        guard let (e, name) = currentEngine() else {
            return ["status": onEngineNeeded == nil ? "loading" : "idle", "backend": "swift-metal", "port": boundPort]
        }
        let h = e.hotSessionStats
        var out: [String: Any] = [
            "status": "ok", "model": name, "backend": "swift-metal", "port": boundPort,
            "layers": e.config.layerSpecs.count, "has_mtp": e.hasMTP, "supports_vision": e.supportsVision,
            "max_context": e.contextLimit,
            "uptime_s": Int(Date().timeIntervalSince(started)), "requests": requestCount,
            "gpu_allocated_gib": Double(e.context.device.currentAllocatedSize) / Double(1 << 30),
            "prefix_cache": [
                "enabled": requestConfig.usePrefixCache, "session_slots": h.sessionSlots,
                "max_session_slots": h.maxSessionSlots, "checkpoint_slots": h.checkpointSlots,
                "rewind_slot": h.hasRewindSlot,
                "bytes": h.bytes, "live_tokens": h.liveTokens, "live_hits": h.liveHits,
                "pool_hits": h.poolHits, "disk_hits": h.diskHits, "misses": h.misses, "hit_rate": h.hitRate,
                "cached_tokens": h.cachedTokens, "snapshots": h.snapshots,
                "disk_cache_enabled": h.diskEnabled, "disk_entries": h.diskEntries,
                "disk_bytes": h.diskBytes, "disk_max_bytes": h.diskMaxBytes,
            ] as [String: Any],
        ]
        if e.streamedLayerCount > 0 {
            let n = e.streamedLayerCount
            let c = e.expertCacheMetrics
            let st = e.streamer?.stats
            out["streaming"] = [
                "enabled": true, "layers": n, "hot_slots": (c?.slots ?? (e.plannedHotSlots * n)) / max(1, n),
                "cold_slots": e.plannedColdSlots,
                "total_experts": e.config.nRoutedExperts,
                "hits": c?.hits ?? 0, "misses": c?.misses ?? 0, "hit_rate": c?.hitRate ?? 0,
                "promotions": c?.promotions ?? 0, "evictions": c?.evictions ?? 0, "cold_loads": c?.misses ?? 0,
                "nvme_bytes_read": st?.bytes ?? 0, "nvme_mb_read": Double(st?.bytes ?? 0) / 1e6,
                "io_ms": (st?.seconds ?? 0) * 1000,
            ] as [String: Any]
        }
        return out
    }

    private func prepare(_ p: ParsedChatRequest, engine e: MistralEngine,
                         config: LocalServerConfig) throws -> (prompt: MultimodalPrompt, options: GenerationOptions)? {
        guard let tok = e.tokenizer else { return nil }
        if p.hasImages && !e.supportsVision { throw VisionImageError.visionUnsupported }
        var p = p
        if config.forceGreedy { p.temperature = 0 }
        var o = p.generationOptions(useMTP: config.useMTP, usePrefixCache: config.usePrefixCache)
        o.inferBranchCheckpoint = config.useBranchCheckpoints
        if let transform = optionsTransform {
            transform(&o)
            if !p.speculative { o.useMTP = false; o.usePLD = false }
        }
        let prompt = try p.multimodalPrompt(tok, config: e.config)
        if let sysLen = tok.systemPrefixTokenCount(p.messages, reasoningEffort: p.reasoningEffort, toolsJSON: p.toolsJSON),
           sysLen >= 64 && sysLen < prompt.tokens.count {
            o.checkpointPositions.append(sysLen)
        }
        return (prompt, o)
    }

    /// A 400 message if the prompt doesn't fit the context window. Checked before a stream starts, since a stream has
    /// already answered 200. Clients look for "prompt is too long" to shorten the conversation.
    private func promptTooLong(_ prompt: [Int], _ e: MistralEngine) -> String? {
        let limit = e.contextLimit - 1   // leave room for one reply token
        return prompt.count > limit ? "prompt is too long: \(prompt.count) tokens > \(limit) maximum" : nil
    }

    private func countActive(_ change: Int) {
        stateLock.withLock { _activeRequests += change }
        onActivityChanged?()
    }

    /// `generateTokens` that also tracks whether the prompt is still being read.
    private func generate(_ e: MistralEngine, _ prompt: MultimodalPrompt, _ o: GenerationOptions, isCancelled: @escaping () -> Bool,
                          onEvent: @escaping (GenerationEvent) -> Void) throws -> (tokens: [Int], telemetry: TelemetrySnapshot) {
        let id = UUID()
        func setReading(_ reading: Bool) {
            let changed = stateLock.withLock { () -> Bool in
                guard (_readingRequest == id) != reading else { return false }
                _readingRequest = reading ? id : nil
                return true
            }
            if changed { onActivityChanged?() }
        }
        defer { setReading(false) }
        return try e.generateTokens(prompt: prompt, options: o, isCancelled: isCancelled) { event in
            switch event {
            case .promptProgress: setReading(true)
            case .token: setReading(false)
            default: break
            }
            onEvent(event)
        }
    }

    private func recordCompletion(_ t: TelemetrySnapshot, toolCalls: [ToolCall]) {
        let count = stateLock.withLock { () -> Int in
            _requestCount += 1
            return _requestCount
        }
        logTurn(t, toolCalls: toolCalls)
        onRequestCompleted?(t, count)
    }

    static func newID(_ prefix: String) -> String {
        prefix + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(24)
    }

    // MARK: OpenAI

    private func chatCompletions(_ r: HTTPRequest, _ c: HTTPConnection) {
        let config = requestConfig
        let req: ParsedChatRequest
        do { req = try OpenAIAPI.parseRequest(r.body, defaultEffort: config.defaultEffort, defaultMaxTokens: config.defaultMaxTokens) }
        catch { c.respond(400, json: OpenAIAPI.error("\(error)")); return }
        guard let (e, model) = engine(for: c) else {
            c.respond(503, json: OpenAIAPI.error("model not loaded")); return
        }
        let prepared: (prompt: MultimodalPrompt, options: GenerationOptions)?
        do { prepared = try prepare(req, engine: e, config: config) }
        catch { c.respond(400, json: OpenAIAPI.error("\(error)")); return }
        guard let (prompt, o) = prepared else {
            c.respond(503, json: OpenAIAPI.error("model not loaded")); return
        }
        if let message = promptTooLong(prompt.tokens, e) {
            c.respond(400, json: OpenAIAPI.error(message, code: "context_length_exceeded")); return
        }
        countActive(1)
        defer { countActive(-1) }
        let id = Self.newID("chatcmpl-"), created = Int(Date().timeIntervalSince1970)
        var content = "", reasoning = ""
        var calls: [ToolCall] = []
        var stop = StopSequenceFilter(req.stopSequences)
        func send(_ chunk: [String: Any]) {
            var chunk = chunk
            if req.streamsUsage && chunk["usage"] == nil { chunk["usage"] = NSNull() }   // as OpenAI does until the last chunk
            c.write(OpenAIAPI.sse(chunk))
        }
        if req.stream {
            c.startEventStream()
            send(OpenAIAPI.chunk(id: id, model: model, created: created, role: true))
            c.startPings(OpenAIAPI.ping, every: config.pingInterval)
        }
        do {
            var finish = FinishReason.eos
            let (_, t) = try generate(e, prompt, o, isCancelled: { stop.matched != nil || c.clientGone() }) { event in
                for ev in stop.filter(event) { switch ev {
                case .reasoning(let s):
                    if req.stream { send(OpenAIAPI.chunk(id: id, model: model, created: created, reasoning: s)) }
                    else { reasoning += s }
                case .content(let s):
                    if req.stream { send(OpenAIAPI.chunk(id: id, model: model, created: created, content: s)) }
                    else { content += s }
                case .toolCall(let tc):
                    if req.stream {
                        send(OpenAIAPI.chunk(id: id, model: model, created: created, toolCall: (calls.count, tc)))
                    }
                    calls.append(tc)
                case .finished(let f, _): finish = f
                default: break
                } }
            }
            if finish == .cancelled && t.generatedTokens == 0 { return }   // the client left before the reply began
            recordCompletion(t, toolCalls: calls)
            if !calls.isEmpty && finish == .eos { finish = .toolCalls }
            // The last token allowed can complete a stop sequence. The reply then ends there, not at the limit.
            let reason = OpenAIAPI.finishReason(stop.matched != nil ? .eos : finish)
            if req.stream {
                var last = OpenAIAPI.chunk(id: id, model: model, created: created, finishReason: reason)
                if !req.streamsUsage { last["usage"] = OpenAIAPI.usage(t) }
                last["timings"] = OpenAIAPI.timings(t)
                send(last)
                if req.streamsUsage { send(OpenAIAPI.usageChunk(id: id, model: model, created: created, telemetry: t)) }
                c.write(OpenAIAPI.done)
            } else {
                c.respond(200, json: OpenAIAPI.completion(id: id, model: model, created: created, content: content, reasoning: reasoning,
                                                          toolCalls: calls, finishReason: reason, telemetry: t))
            }
        } catch {
            if req.stream { c.write(OpenAIAPI.sse(OpenAIAPI.error("\(error)", type: "server_error"))); c.write(OpenAIAPI.done) }
            else { c.respond(500, json: OpenAIAPI.error("\(error)", type: "server_error")) }
        }
    }

    private func responses(_ r: HTTPRequest, _ c: HTTPConnection) {
        let config = requestConfig
        let req: ResponsesRequest
        do { req = try ResponsesAPI.parseRequest(r.body, defaultEffort: config.defaultEffort) }
        catch { c.respond(400, json: OpenAIAPI.error("\(error)")); return }
        guard let (e, model) = engine(for: c) else {
            c.respond(503, json: OpenAIAPI.error("model not loaded")); return
        }
        let prepared: (prompt: MultimodalPrompt, options: GenerationOptions)?
        do { prepared = try prepare(req.chat, engine: e, config: config) }
        catch { c.respond(400, json: OpenAIAPI.error("\(error)")); return }
        guard let (prompt, o) = prepared else {
            c.respond(503, json: OpenAIAPI.error("model not loaded")); return
        }
        if let message = promptTooLong(prompt.tokens, e) {
            c.respond(400, json: OpenAIAPI.error(message, code: "context_length_exceeded")); return
        }
        countActive(1)
        defer { countActive(-1) }
        let stream = req.chat.stream
        var enc = ResponsesAPI.Encoder(id: Self.newID("resp_"), model: model, created: Int(Date().timeIntervalSince1970), request: req)
        var calls: [ToolCall] = []
        var tokens = 0, reasoningTokens = 0
        func send(_ events: String) { if stream && !events.isEmpty { c.write(events) } }
        if stream { c.startEventStream() }
        send(enc.start())
        if stream { c.startPings(ResponsesAPI.ping, every: config.pingInterval) }
        do {
            var finish = FinishReason.eos
            let (_, t) = try generate(e, prompt, o, isCancelled: { c.clientGone() }) { event in
                switch event {
                case .token: tokens += 1
                case .reasoning(let s): reasoningTokens = tokens; send(enc.reasoning(s))
                case .content(let s): send(enc.text(s))
                case .toolCall(let tc): send(enc.toolCall(tc)); calls.append(tc)
                case .finished(let f, _): finish = f
                default: break
                }
            }
            if finish == .cancelled && t.generatedTokens == 0 { return }   // the client left before the reply began
            recordCompletion(t, toolCalls: calls)
            send(enc.finish(finish, telemetry: t, reasoningTokens: reasoningTokens))
            if !stream { c.respond(200, json: enc.response) }
        } catch {
            if stream { send(enc.fail("\(error)")) }
            else { c.respond(500, json: OpenAIAPI.error("\(error)", type: "server_error")) }
        }
    }

    // MARK: Anthropic

    private func messages(_ r: HTTPRequest, _ c: HTTPConnection) {
        let config = requestConfig
        let req: ParsedChatRequest
        do { req = try AnthropicAPI.parseRequest(r.body, defaultEffort: config.defaultEffort, defaultMaxTokens: config.defaultMaxTokens) }
        catch { c.respond(400, json: AnthropicAPI.error("invalid_request_error", "\(error)")); return }
        guard let (e, defaultModel) = engine(for: c) else {
            c.respond(503, json: AnthropicAPI.error("api_error", "model not loaded")); return
        }
        let prepared: (prompt: MultimodalPrompt, options: GenerationOptions)?
        do { prepared = try prepare(req, engine: e, config: config) }
        catch { c.respond(400, json: AnthropicAPI.error("invalid_request_error", "\(error)")); return }
        guard let (prompt, o) = prepared else {
            c.respond(503, json: AnthropicAPI.error("api_error", "model not loaded")); return
        }
        if let message = promptTooLong(prompt.tokens, e) {
            c.respond(400, json: AnthropicAPI.error("invalid_request_error", message)); return
        }
        countActive(1)
        defer { countActive(-1) }
        let id = Self.newID("msg_"), model = req.model ?? defaultModel
        var enc = AnthropicAPI.StreamEncoder(id: id, model: model, inputTokens: prompt.tokens.count)
        var content = "", reasoning = ""
        var calls: [ToolCall] = []
        var stop = StopSequenceFilter(req.stopSequences)
        if req.stream {
            c.startEventStream()
            c.write(enc.start())
            c.startPings(AnthropicAPI.ping, every: config.pingInterval)
        }
        do {
            var finish = FinishReason.eos
            let (_, t) = try generate(e, prompt, o, isCancelled: { stop.matched != nil || c.clientGone() }) { event in
                for ev in stop.filter(event) { switch ev {
                case .reasoning(let s): if req.stream { c.write(enc.reasoning(s)) } else { reasoning += s }
                case .content(let s): if req.stream { c.write(enc.text(s)) } else { content += s }
                case .toolCall(let tc): if req.stream { c.write(enc.toolUse(tc)) }; calls.append(tc)
                case .finished(let f, _): finish = f
                default: break
                } }
            }
            if finish == .cancelled && t.generatedTokens == 0 { return }   // the client left before the reply began
            recordCompletion(t, toolCalls: calls)
            if !calls.isEmpty && finish == .eos { finish = .toolCalls }
            let reason = AnthropicAPI.stopReason(finish)
            if req.stream {
                c.write(enc.finish(stopReason: reason, stopSequence: stop.matched, outputTokens: t.generatedTokens, cachedTokens: t.cachedPrefixTokens))
            } else {
                c.respond(200, json: AnthropicAPI.message(id: id, model: model, reasoning: reasoning, text: content,
                                                          toolCalls: calls, stopReason: reason, stopSequence: stop.matched,
                                                          inputTokens: t.promptTokens, outputTokens: t.generatedTokens,
                                                          cachedTokens: t.cachedPrefixTokens))
            }
        } catch {
            if req.stream { c.write(AnthropicAPI.sse("error", AnthropicAPI.error("api_error", "\(error)"))) }
            else { c.respond(500, json: AnthropicAPI.error("api_error", "\(error)")) }
        }
    }

    private func countTokens(_ r: HTTPRequest, _ c: HTTPConnection) {
        do {
            let req = try AnthropicAPI.parseRequest(r.body, defaultEffort: requestConfig.defaultEffort)
            guard let (e, _) = engine(for: c), let tok = e.tokenizer else {
                c.respond(503, json: AnthropicAPI.error("api_error", "model not loaded")); return
            }
            if req.hasImages && !e.supportsVision { throw VisionImageError.visionUnsupported }
            c.respond(200, json: ["input_tokens": try req.multimodalPrompt(tok, config: e.config).tokens.count])
        } catch {
            c.respond(400, json: AnthropicAPI.error("invalid_request_error", "\(error)"))
        }
    }

    private func transcribe(_ r: HTTPRequest, _ c: HTTPConnection) {
        guard let onTranscribe else {
            c.respond(400, json: OpenAIAPI.error("This server can't transcribe audio. Use the server in the Chatporteur app.")); return
        }
        countActive(1)
        defer { countActive(-1) }
        do {
            let request = try TranscriptionRequest.parse(r.body, contentType: r.headers["content-type"] ?? "")
            let file = FileManager.default.temporaryDirectory.appendingPathComponent("transcription-\(UUID().uuidString)")
                .appendingPathExtension(request.fileExtension.isEmpty ? "audio" : request.fileExtension)
            defer { try? FileManager.default.removeItem(at: file) }
            guard FileManager.default.createFile(atPath: file.path, contents: request.audio, attributes: [.posixPermissions: 0o600]) else {
                c.respond(500, json: OpenAIAPI.error("could not save the audio", type: "server_error")); return
            }
            let text = try onTranscribe(file) { c.clientGone() }
            if request.plainText { c.respond(200, text: text + "\n") } else { c.respond(200, json: ["text": text]) }
        } catch {
            c.respond(400, json: OpenAIAPI.error((error as? LocalizedError)?.errorDescription ?? "\(error)"))
        }
    }

    // MARK: Logging

    public func log(_ s: String) {
        guard config.logToStderr else { return }
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        FileHandle.standardError.write(Data("[\(f.string(from: Date()))] \(s)\n".utf8))
    }

    private func logTurn(_ t: TelemetrySnapshot, toolCalls: [ToolCall]) {
        guard config.logToStderr else { return }
        for c in toolCalls { log("  tool_call \(c.name) \(c.argumentsJSON)") }
        log(String(format: "  prompt %d (cached %d, %@) prefill %.0f ms | %d tok %.1f tok/s | accept %.0f%%",
                   t.promptTokens, t.cachedPrefixTokens, t.prefixCacheSource.isEmpty ? "cold" : t.prefixCacheSource,
                   t.prefillSeconds * 1000, t.generatedTokens, t.decodeTokensPerSecond,
                   t.speculativeAcceptanceRate * 100))
    }
}
