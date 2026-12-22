/// One piece of a prompt. Control tokens come only from `.control`, so text from a user, file or tool can't close its
/// own block or open a system prompt by spelling out `[/INST]` or `</s>`.
public enum PromptSegment: Sendable, Equatable {
    /// Template text written by this app. Control tokens in it are recognized.
    case control(String)
    /// Message, tool or reasoning text. Always encoded as ordinary characters.
    case text(String)
    case image(ImageInput)

    /// Readable form. Images have none.
    public var string: String {
        switch self {
        case .control(let s), .text(let s): return s
        case .image: return ""
        }
    }
}
