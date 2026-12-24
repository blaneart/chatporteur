/// How many tokens a reply may use, and how many of them for reasoning. Nano can reason without end, checking a finished
/// solution over and over in new words, which the loop breaker doesn't see. So the rest is kept for the answer.
public struct ReplyLimit: Sendable, Equatable {
    public let total: Int
    public let reasoning: Int

    /// The limit for an effort, in a context of `context` tokens.
    public init(for effort: ReasoningEffortLevel, context: Int) {
        let (total, reasoning) = switch effort {
        case .low: (8_192, 4_096)
        case .high: (16_384, 12_288)
        case .max: (40_960, 32_768)
        }
        self = total <= context ? .init(total: total, reasoning: reasoning) : .init(total: context)
    }

    /// A limit the user chose. A quarter of it, up to 8,192 tokens, is for the answer.
    public init(total: Int) {
        self.init(total: total, reasoning: total - min(total / 4, 8_192))
    }

    private init(total: Int, reasoning: Int) {
        self.total = total
        self.reasoning = reasoning
    }
}
