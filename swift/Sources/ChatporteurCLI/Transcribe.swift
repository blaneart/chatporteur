import ChatporteurCore
import Foundation

private let flagsWithValues = ["--delay", "--chunk"]

/// `transcribe <model_dir> <audio>... [--delay MS] [--chunk SECONDS] [--json]`
func transcribe(_ directory: String, _ args: [String]) throws {
    var files: [String] = [], i = 0
    while i < args.count {
        if flagsWithValues.contains(args[i]) { i += 2; continue }
        if !args[i].hasPrefix("--") { files.append(args[i]) }
        i += 1
    }
    guard !files.isEmpty else { fail("transcribe <model_dir> <audio file>...") }
    // Nobody waits for the words of a file, so let the model hear more before it writes them.
    let delay = flagValue(args, "--delay").flatMap(Int.init) ?? 2400
    guard (80...2400).contains(delay) else { fail("--delay must be between 80 and 2400 ms") }
    let chunk = flagValue(args, "--chunk").flatMap(Double.init).map { max(1, Int($0 * Double(VoxtralConfig.sampleRate))) }
    let json = args.contains("--json")

    let start = Date()
    let engine = try VoxtralEngine(directory: directory)
    note(String(format: "loaded %.2f GiB in %.1f s", Double(engine.weightBytes) / Double(1 << 30), Date().timeIntervalSince(start)))
    for file in files {
        let samples = try AudioFileReader.samples(path: file)
        let begin = Date()
        let stream = try VoxtralStream(engine: engine, delayMilliseconds: delay)
        var text = ""
        func emit(_ s: String) {
            text += s
            if !json && !s.isEmpty { FileHandle.standardOutput.write(Data(s.utf8)) }
        }
        let step = chunk ?? max(1, samples.count)
        for at in stride(from: 0, to: samples.count, by: step) {
            emit(try stream.feed(Array(samples[at..<min(at + step, samples.count)])))
        }
        emit(try stream.finish())
        let s = stream.stats, seconds = Date().timeIntervalSince(begin)
        if json {
            let row: [String: Any] = ["file": file, "text": text.trimmingCharacters(in: .whitespacesAndNewlines),
                                      "audioSeconds": s.audioSeconds, "seconds": seconds, "encodeSeconds": s.encodeSeconds,
                                      "decodeSeconds": s.decodeSeconds, "tokens": s.tokens, "delay": delay]
            print(String(decoding: try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys, .withoutEscapingSlashes]),
                         as: UTF8.self))
        } else {
            print()
        }
        note(String(format: "%.1f s of audio in %.1f s (encoder %.1f s, decoder %.1f ms per token)", s.audioSeconds, seconds,
                    s.encodeSeconds, s.decodeSeconds / Double(max(1, s.tokens)) * 1000))
    }
}

/// `convert-voxtral <mistral_dir> <output_dir>`
func convertVoxtral(_ source: String, _ destination: String, _ args: [String]) throws {
    func bits(_ flag: String, _ standard: Int) -> Int { flagValue(args, flag).flatMap(Int.init) ?? standard }
    let standard = VoxtralConverter.Bits()
    let chosen = VoxtralConverter.Bits(encoder: bits("--encoder-bits", standard.encoder), decoder: bits("--decoder-bits", standard.decoder),
                                       embedding: bits("--embedding-bits", standard.embedding))
    let start = Date()
    var shown = -1
    try VoxtralConverter.convert(from: source, to: destination, bits: chosen) { done in
        let percent = Int(done * 100)
        if percent / 10 != shown { shown = percent / 10; note("\(percent)%") }
    }
    note(String(format: "converted in %.1f s", Date().timeIntervalSince(start)))
}

private func note(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }
