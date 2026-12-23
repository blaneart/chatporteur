import Foundation

/// Reads the text of token IDs from `tekken.json`. Voxtral never needs to encode text.
public struct VoxtralTokenizer: Sendable {
    static let bos = 1, eos = 2, streamingPad = 32
    private let specialCount: Int
    private let pieces: [[UInt8]]

    public init(path: String) throws {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let config = root["config"] as? [String: Any], let vocab = root["vocab"] as? [[String: Any]],
              let special = config["default_num_special_tokens"] as? Int, let size = config["default_vocab_size"] as? Int,
              special > Self.streamingPad, size > special, vocab.count >= size - special else {
            throw VoxtralError.checkpoint("\(path) is missing or unreadable")
        }
        specialCount = special
        pieces = try vocab.prefix(size - special).map {
            guard let s = $0["token_bytes"] as? String, let d = Data(base64Encoded: s) else {
                throw VoxtralError.checkpoint("bad token in \(path)")
            }
            return [UInt8](d)
        }
    }

    /// The bytes of a text token. Control tokens such as the streaming pad have none.
    func bytes(_ id: Int) -> [UInt8] {
        let i = id - specialCount
        return i >= 0 && i < pieces.count ? pieces[i] : []
    }
}

/// Joins token bytes into text and holds back a character whose bytes haven't all arrived.
struct UTF8Assembler {
    private var held: [UInt8] = []

    mutating func push(_ bytes: [UInt8]) -> String {
        held += bytes
        // An unfinished character is at most 3 bytes: a lead byte and fewer continuation bytes than it announces.
        var keep = 0
        for back in 1...3 where back <= held.count {
            let b = held[held.count - back]
            if b & 0xC0 == 0x80 { continue }
            let length = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1
            if length > back { keep = back }
            break
        }
        let text = String(decoding: held.dropLast(keep), as: UTF8.self)
        held = Array(held.suffix(keep))
        return text
    }

    mutating func finish() -> String {
        defer { held = [] }
        return String(decoding: held, as: UTF8.self)
    }
}
