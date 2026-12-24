import Synchronization

/// Lets someone who has waited long enough end the reasoning of a running reply. The model then starts its answer.
public final class ReasoningStop: Sendable {
    private let requested = Atomic(false)

    public init() {}

    public var isRequested: Bool { requested.load(ordering: .relaxed) }
    public func request() { requested.store(true, ordering: .relaxed) }
}
