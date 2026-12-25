import Foundation
import XCTest
@testable import ChatporteurAppCore
@testable import ChatporteurCore

/// `POST /v1/audio/transcriptions`, and what the chat formats say about audio.
final class TranscriptionAPITests: XCTestCase {
    private let dir = FileManager.default.temporaryDirectory.appendingPathComponent("transcription-tests-\(UUID().uuidString)")

    override func setUp() async throws { try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
    override func tearDown() async throws { try? FileManager.default.removeItem(at: dir) }

    private static let type = "multipart/form-data; boundary=\"x-1\""
    private func form(_ parts: [(head: String, data: Data)], closed: Bool = true) -> Data {
        var d = Data("preamble\r\n".utf8)
        for p in parts { d += Data("--x-1\r\n\(p.head)\r\n\r\n".utf8) + p.data + Data("\r\n".utf8) }
        return closed ? d + Data("--x-1--\r\n".utf8) : d
    }
    private func field(_ name: String, _ value: String) -> (String, Data) { ("Content-Disposition: form-data; name=\"\(name)\"", Data(value.utf8)) }
    private func file(_ name: String, _ data: Data) -> (String, Data) {
        ("content-disposition: form-data; name=\"file\"; filename=\"\(name)\"\r\nContent-Type: audio/wav", data)
    }

    func testReadsUploads() throws {
        // Audio may contain anything, line breaks and dashes included.
        let audio = Data([0, 13, 10, 45, 45, 120, 13, 10, 13, 10, 255])
        let r = try TranscriptionRequest.parse(form([field("model", "whisper-1"), field("prompt", ""), file("a;\\\"b.WAV", audio)]), contentType: Self.type)
        XCTAssertEqual(r, TranscriptionRequest(audio: audio, fileExtension: "wav", plainText: false))
        let text = try TranscriptionRequest.parse(form([file("../../x.sh/../y", audio), field("response_format", "text"), field("stream", "false")]), contentType: Self.type)
        XCTAssertTrue(text.plainText)
        XCTAssertEqual(text.fileExtension, "")

        func rejected(_ body: Data, _ word: String, type: String = Self.type, line: UInt = #line) {
            XCTAssertThrowsError(try TranscriptionRequest.parse(body, contentType: type), line: line) { XCTAssertTrue("\($0)".contains(word), "\($0)", line: line) }
        }
        rejected(form([field("model", "x")]), "file")
        rejected(form([file("a.wav", Data())]), "file")
        rejected(form([file("a.wav", audio), field("response_format", "srt")]), "response_format")
        rejected(form([file("a.wav", audio), field("stream", "true")]), "stream")
        rejected(form([file("a.wav", audio)], closed: false), "malformed")
        rejected(Data(), "malformed")
        rejected(Data("--x-1".utf8), "malformed")
        rejected(Data("{}".utf8), "multipart", type: "application/json")
    }

    func testChatRequestsWithAudioGetAnError() throws {
        for type in ["input_audio", "file"] {
            let body = try JSONSerialization.data(withJSONObject: ["messages": [["role": "user", "content": [
                ["type": "text", "text": "What is said here?"], ["type": type, type: ["data": "AAAA", "format": "wav"]]]]], "max_tokens": 5])
            for parse in [{ _ = try OpenAIAPI.parseRequest($0) }, { _ = try AnthropicAPI.parseRequest($0) }] as [(Data) throws -> Void] {
                XCTAssertThrowsError(try parse(body)) {
                    XCTAssertTrue("\($0)".contains(type == "file" ? "isn't supported" : "/v1/audio/transcriptions"), "\($0)")
                }
            }
        }
    }

    private func post(_ port: Int, _ body: Data, method: String = "POST") async throws -> (Int, String) {
        var r = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/audio/transcriptions")!)
        r.httpMethod = method
        r.setValue(Self.type, forHTTPHeaderField: "Content-Type")
        if method == "POST" { r.httpBody = body }
        let (data, response) = try await URLSession.shared.data(for: r)
        return ((response as! HTTPURLResponse).statusCode, String(decoding: data, as: UTF8.self))
    }

    func testTheServerTranscribes() async throws {
        let server = try LocalHTTPServer(config: LocalServerConfig(port: 0))
        server.start()
        defer { server.stop() }
        let upload = form([file("a.wav", Data("hello".utf8))])
        let refused = try await post(server.boundPort, upload)
        XCTAssertEqual(refused.0, 400)
        XCTAssertTrue(refused.1.contains("Chatporteur app"), refused.1)

        final class Seen: @unchecked Sendable { var url: URL?; var active = 0 }
        let seen = Seen()
        server.onTranscribe = { [unowned server] url, gone in
            seen.url = url; seen.active = server.activeRequests
            XCTAssertFalse(gone())
            let audio = try String(contentsOf: url, encoding: .utf8)
            if audio == "bad" { throw VoxtralError.audio("not a recording") }
            return "heard \(audio)"
        }
        let json = try await post(server.boundPort, upload)
        XCTAssertEqual(json.0, 200)
        XCTAssertEqual(try JSONSerialization.jsonObject(with: Data(json.1.utf8)) as? [String: String], ["text": "heard hello"])
        XCTAssertEqual(seen.url?.pathExtension, "wav")
        XCTAssertFalse(FileManager.default.fileExists(atPath: seen.url!.path), "the recording doesn't stay on the disk")
        XCTAssertEqual(seen.active, 1)
        let text = try await post(server.boundPort, form([file("a.wav", Data("hello".utf8)), field("response_format", "text")]))
        XCTAssertEqual(text.1, "heard hello\n")
        let bad = try await post(server.boundPort, form([file("a", Data("bad".utf8))]))
        XCTAssertEqual(bad.0, 400)
        XCTAssertTrue(bad.1.contains("not a recording"), bad.1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: seen.url!.path))
        let get = try await post(server.boundPort, Data(), method: "GET")
        XCTAssertEqual(get.0, 405)
        XCTAssertEqual(server.activeRequests, 0)
    }

    // MARK: Voxtral

    private final class Scripted: SpeechTranscriber {
        var pieces: [Int] = []
        func feed(_ samples: [Float]) throws -> String { pieces.append(samples.count); return " w\(pieces.count)" }
        func finish() throws -> String { "." }
    }

    private final class FakeWeights: SpeechModel {
        let weightBytes = 1
        func stream(delay: Int) throws -> any SpeechTranscriber { Scripted() }
    }

    private func wav(seconds: Double) throws -> URL {
        let pcm = Data(count: Int(seconds * 16_000) * 2)
        func le<T: FixedWidthInteger>(_ v: T) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
        var d = Data("RIFF".utf8) + le(UInt32(36 + pcm.count)) + Data("WAVEfmt ".utf8) + le(UInt32(16)) + le(UInt16(1)) + le(UInt16(1))
        d += le(UInt32(16_000)) + le(UInt32(32_000)) + le(UInt16(2)) + le(UInt16(16)) + Data("data".utf8) + le(UInt32(pcm.count)) + pcm
        let url = dir.appendingPathComponent("\(seconds).wav")
        try d.write(to: url)
        return url
    }

    func testFilesAreTranscribedInShortTurns() throws {
        let host = SpeechHost(), voxtral = Scripted()
        XCTAssertEqual(try host.transcribe(file: wav(seconds: 5), isCancelled: { false }) { voxtral }, "w1 w2 w3.")
        XCTAssertEqual(voxtral.pieces, [32_000, 32_000, 16_000])

        var asked = 0
        let stopped = Scripted()
        XCTAssertThrowsError(try host.transcribe(file: wav(seconds: 20), isCancelled: { asked += 1; return asked > 2 }) { stopped }) {
            XCTAssertTrue($0 is CancellationError)
        }
        XCTAssertEqual(stopped.pieces.count, 2, "it stops soon after the client hangs up")
        XCTAssertThrowsError(try host.transcribe(file: wav(seconds: 0), isCancelled: { false }) { voxtral })
        let note = dir.appendingPathComponent("note.wav")
        try Data("not audio".utf8).write(to: note)
        XCTAssertThrowsError(try host.transcribe(file: note, isCancelled: { false }) { voxtral })
        XCTAssertThrowsError(try host.transcribe(file: wav(seconds: 1), isCancelled: { false }) { throw VoxtralError.checkpoint("gone") })
    }

    func testChatLoadEvictsIdleSpeechWeightsAndKeepsThemOutUntilAttached() async throws {
        let host = SpeechHost(), file = try wav(seconds: 1)
        weak var cached: FakeWeights?
        func transcribe(cancelled: () -> Bool) throws -> String {
            try host.transcribe(file: file, isCancelled: cancelled) {
                try host.transcriber(model: dir) { _ in
                    let model = FakeWeights()
                    cached = model
                    return model
                }
            }
        }
        XCTAssertEqual(try transcribe { false }, "w1.")
        XCTAssertNotNil(cached, "a second recording can reuse the weights while chat is idle")
        try await host.beginChatLoad()
        XCTAssertNil(cached, "the chat model needs the memory before it starts loading")
        var polls = 0
        XCTAssertThrowsError(try transcribe { polls += 1; return polls > 1 }) {
            XCTAssertTrue($0 is CancellationError)
        }
        XCTAssertNil(cached, "a recording waiting for the load must not allocate speech weights")
        host.endChatLoad()
        XCTAssertEqual(try transcribe { false }, "w1.")
    }
}
