/// Ends a reply at the first stop sequence. Text that could be the start of one is held back until the next piece
/// settles it, so a client never sees part of a stop sequence. Reasoning and tool calls are not searched.
struct StopSequenceFilter {
    private let stops: [[UInt8]]
    private var held: [UInt8] = []
    private(set) var matched: String?

    init(_ sequences: [String]) { stops = sequences.filter { !$0.isEmpty }.map { Array($0.utf8) } }

    /// The events to forward in place of `event`. After a match, only `.finished` and telemetry pass.
    mutating func filter(_ event: GenerationEvent) -> [GenerationEvent] {
        guard !stops.isEmpty else { return [event] }
        switch event {
        case .content(let text):
            let visible = push(text)
            return visible.isEmpty ? [] : [.content(visible)]
        case .reasoning, .toolCall, .incompleteToolCall:
            if matched != nil { return [] }
            return flush() + [event]
        case .finished:
            return flush() + [event]
        case .token, .telemetry, .promptProgress, .promptProcessed:
            return [event]
        }
    }

    // Works on UTF-8 bytes: `Character` comparison would miss "\n" inside "\r\n". Both sides are valid UTF-8, so a match
    // always starts and ends on a character boundary.
    private mutating func push(_ text: String) -> String {
        guard matched == nil else { return "" }
        held += Array(text.utf8)
        for start in held.indices {
            guard let stop = stops.first(where: { held[start...].starts(with: $0) }) else { continue }
            matched = String(decoding: stop, as: UTF8.self)
            defer { held = [] }
            return String(decoding: held[..<start], as: UTF8.self)
        }
        let keepFrom = held.indices.first { start in stops.contains { $0.starts(with: held[start...]) } } ?? held.endIndex
        defer { held.removeFirst(keepFrom) }
        return String(decoding: held[..<keepFrom], as: UTF8.self)
    }

    private mutating func flush() -> [GenerationEvent] {
        guard matched == nil, !held.isEmpty else { return [] }
        defer { held = [] }
        return [.content(String(decoding: held, as: UTF8.self))]
    }
}
