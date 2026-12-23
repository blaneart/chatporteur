import Foundation

/// Transcribes one recording as its audio arrives. Not thread-safe: use a stream from one thread at a time.
public final class VoxtralStream {
    /// Silence before the audio, in tokens. The decoder's prompt covers it.
    static let leadingTokens = 32
    static let maxDelayTokens = 30
    static let maxPromptTokens = 1 + leadingTokens + maxDelayTokens

    public struct Stats: Sendable {
        public var audioSeconds = 0.0, encodeSeconds = 0.0, decodeSeconds = 0.0
        public var tokens = 0
    }

    public private(set) var stats = Stats()
    let engine: VoxtralEngine
    let encoderCache, decoderCache: VoxtralCache
    let melInput, convInput, delayScale: BufferRef
    var encoderPosition = 0, decoderPosition = 0

    private let delayTokens: Int
    private var mel: VoxtralMel
    private var frames: [Float] = []         // mel frames not encoded yet
    private var audio: [Float] = []          // encoded rows the decoder hasn't used yet
    private var samples = 0
    private var last = VoxtralTokenizer.streamingPad
    private var text = UTF8Assembler()
    private var finished = false

    /// - Parameter delayMilliseconds: how far the text runs behind the audio, in steps of 80 up to 2,400. Mistral
    ///   recommends 480 for live use. A longer delay lets the model hear more before it commits to a word.
    public init(engine: VoxtralEngine, delayMilliseconds: Int = 480) throws {
        self.engine = engine
        delayTokens = min(Self.maxDelayTokens, max(1, delayMilliseconds / 80))
        let c = engine.config, ctx = engine.context
        mel = VoxtralMel(leadingSilence: Self.leadingTokens * VoxtralConfig.samplesPerToken, melBins: c.melBins)
        encoderCache = try VoxtralCache(c.encoder, rows: VoxtralEngine.maxChunkTokens * c.downsample, context: ctx)
        decoderCache = try VoxtralCache(c.decoder, rows: Self.maxPromptTokens, initial: 1024, context: ctx)
        let frames = VoxtralEngine.maxChunkTokens * VoxtralConfig.melPerToken
        melInput = BufferRef(try ctx.makeBuffer(length: (2 + frames) * c.melBins * 4, label: "voxtral.mel"))
        convInput = BufferRef(try ctx.makeBuffer(length: (1 + frames) * c.encoder.dim * 4, label: "voxtral.conv"))
        for b in [melInput, convInput] { memset(b.buffer.contents(), 0, b.buffer.length) }
        delayScale = try engine.delayScales(delayTokens: delayTokens)
    }

    /// Adds 16 kHz mono samples and returns the text they completed.
    public func feed(_ new: [Float]) throws -> String {
        precondition(!finished, "the recording has ended")
        samples += new.count
        stats.audioSeconds = Double(samples) / Double(VoxtralConfig.sampleRate)
        return try advance(new, ending: false)
    }

    /// Ends the recording and returns the rest of its text.
    public func finish() throws -> String {
        guard !finished else { return "" }
        finished = true
        // Fill up the last token, then add enough silence for the delayed text and the end marker.
        let unit = VoxtralConfig.samplesPerToken
        let fill = (unit - samples % unit) % unit + (delayTokens + 1 + 10) * unit
        // The last frame's window also reaches half a window past the end.
        let out = try advance([Float](repeating: 0, count: fill + VoxtralMel.window / 2 - 1), ending: true)
        return out + text.finish()
    }

    private func advance(_ new: [Float], ending: Bool) throws -> String {
        frames += mel.push(new)
        let width = engine.config.melBins * VoxtralConfig.melPerToken, dim = engine.config.decoder.dim
        var ready = frames.count / width, used = 0
        while ready > 0 {
            let n = min(ready, VoxtralEngine.maxChunkTokens), t = DispatchTime.now().uptimeNanoseconds
            audio += try engine.encodeAudio(Array(frames[used * width..<(used + n) * width]), self)
            stats.encodeSeconds += Double(DispatchTime.now().uptimeNanoseconds - t) / 1e9
            used += n; ready -= n
        }
        frames.removeFirst(used * width)

        var out = "", row = 0
        let rows = audio.count / dim, t = DispatchTime.now().uptimeNanoseconds
        defer {
            audio.removeFirst(row * dim)
            stats.decodeSeconds += Double(DispatchTime.now().uptimeNanoseconds - t) / 1e9
        }
        if decoderPosition == 0 {
            let prompt = [VoxtralTokenizer.bos]
                + [Int](repeating: VoxtralTokenizer.streamingPad, count: Self.leadingTokens + delayTokens)
            guard rows >= prompt.count else { return "" }
            last = try engine.decode(prompt, audio: audio[0..<prompt.count * dim], self)
            row = prompt.count
            out += accept()
        }
        while row < rows {
            if last == VoxtralTokenizer.eos {
                // The end marker belongs in the closing silence. Anywhere else, keep listening.
                if ending { row = rows; break }
                last = VoxtralTokenizer.streamingPad
            }
            last = try engine.decode([last], audio: audio[row * dim..<(row + 1) * dim], self)
            row += 1
            out += accept()
        }
        return out
    }

    private func accept() -> String {
        stats.tokens += 1
        let bytes = engine.tokenizer.bytes(last)
        return bytes.isEmpty ? "" : text.push(bytes)
    }
}
