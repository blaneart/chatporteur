import ChatporteurCore
import Foundation
import Observation

/// Turns one recording into text. `VoxtralStream` does it in the app, a script in tests.
public protocol SpeechTranscriber: AnyObject {
    func feed(_ samples: [Float]) throws -> String
    func finish() throws -> String
}

extension VoxtralStream: SpeechTranscriber {}

/// Runs a piece of Voxtral's work, first waiting for the chat model if both don't fit on the GPU at once.
public typealias GPUTurn = @Sendable (() -> Void) -> Void

/// Records speech and hands over its text while the user talks.
@MainActor @Observable
public final class Dictation {
    public enum Phase: Equatable, Sendable { case idle, starting, listening, finishing }

    public private(set) var phase = Phase.idle
    public var isActive: Bool { phase != .idle }

    @ObservationIgnored private let source: any DictationAudioSource
    @ObservationIgnored private let makeTranscriber: @Sendable (URL) throws -> any SpeechTranscriber
    @ObservationIgnored private var worker: DictationWorker?
    @ObservationIgnored private var starting: Task<Void, Never>?

    /// Text spoken since the last call, on the main actor.
    @ObservationIgnored var onText: (String) -> Void = { _ in }
    /// The dictation ended, with what went wrong if anything did.
    @ObservationIgnored var onEnd: (_ error: String?) -> Void = { _ in }

    init(source: any DictationAudioSource, makeTranscriber: @escaping @Sendable (URL) throws -> any SpeechTranscriber) {
        self.source = source
        self.makeTranscriber = makeTranscriber
    }

    /// Starts recording at once. The model loads meanwhile and catches up.
    func start(model: URL, turn: @escaping GPUTurn) {
        guard phase == .idle else { return }
        phase = .starting
        let make = makeTranscriber
        let worker = DictationWorker(turn: turn, make: { try make(model) },
                                     onText: { [weak self] text in Task { @MainActor in self?.onText(text) } },
                                     onEnd: { [weak self] error in Task { @MainActor in self?.ended(error) } })
        self.worker = worker
        starting = Task { [weak self, source] in
            do {
                try await source.start(onSamples: { worker.push($0) }, onInterruption: { [weak self] in self?.stop() })
                guard let self, self.worker === worker, !Task.isCancelled else { return source.stop() }
                self.phase = .listening
            } catch {
                guard let self, self.worker === worker else { return }
                self.ended(error is CancellationError ? nil : error.localizedDescription)
            }
        }
    }

    /// Stops recording. The rest of the text still arrives.
    public func stop() {
        switch phase {
        case .starting: ended(nil)
        case .listening:
            source.stop()
            phase = .finishing
            worker?.finish()
        case .idle, .finishing: break
        }
    }

    /// Stops recording and drops the text that hasn't arrived yet.
    func cancel() { if isActive { ended(nil) } }

    private func ended(_ error: String?) {
        guard isActive else { return }
        starting?.cancel()
        starting = nil
        source.stop()
        worker?.cancel()
        worker = nil
        phase = .idle
        onEnd(error)
    }
}

/// Feeds audio to the transcriber on its own queue, so waiting for the GPU never blocks the app or the microphone.
final class DictationWorker: @unchecked Sendable {
    /// Audio per turn on the GPU. After a long wait the backlog is worked off in pieces, so the chat model can get in between.
    static let samplesPerTurn = 2 * VoxtralConfig.sampleRate

    private let queue = DispatchQueue(label: "chatporteur.dictation", qos: .userInitiated)
    private let turn: GPUTurn
    private let make: @Sendable () throws -> any SpeechTranscriber
    private let onText: @Sendable (String) -> Void
    private let onEnd: @Sendable (String?) -> Void

    private let lock = NSLock()
    private var pending: [Float] = []
    private var scheduled = false, ending = false, over = false
    /// Used on `queue` only.
    private var transcriber: (any SpeechTranscriber)?

    init(turn: @escaping GPUTurn, make: @escaping @Sendable () throws -> any SpeechTranscriber,
         onText: @escaping @Sendable (String) -> Void, onEnd: @escaping @Sendable (String?) -> Void) {
        self.turn = turn; self.make = make; self.onText = onText; self.onEnd = onEnd
    }

    func push(_ samples: [Float]) { schedule { pending += samples } }
    func finish() { schedule { ending = true } }
    func cancel() { lock.withLock { over = true; pending = [] } }

    private func schedule(_ change: () -> Void) {
        let start = lock.withLock {
            guard !over, !ending else { return false }
            change()
            defer { scheduled = true }
            return !scheduled
        }
        if start { queue.async { [self] in work() } }
    }

    private func work() {
        while true {
            // (nil, false): nothing left for now. (nil, true): the recording has ended and all of it was fed.
            let (samples, last): ([Float]?, Bool) = lock.withLock {
                if over || (pending.isEmpty && !ending) { scheduled = false; return (nil, false) }
                if pending.isEmpty { over = true; return (nil, true) }
                let n = min(pending.count, Self.samplesPerTurn)
                defer { pending.removeFirst(n) }
                return (Array(pending[..<n]), false)
            }
            guard samples != nil || last else { return }
            var result = Result<String, any Error>.success("")
            turn {
                // Cancelled while it waited for its turn.
                if !last, lock.withLock({ over }) { return }
                result = Result {
                    if transcriber == nil { transcriber = try make() }
                    return try samples.map { try transcriber!.feed($0) } ?? transcriber!.finish()
                }
            }
            switch result {
            case .success(let text):
                if !text.isEmpty { onText(text) }
                if last { transcriber = nil; return onEnd(nil) }
            case .failure(let error):
                cancel()
                transcriber = nil
                return onEnd("Dictation failed: \(error.localizedDescription)")
            }
        }
    }
}
