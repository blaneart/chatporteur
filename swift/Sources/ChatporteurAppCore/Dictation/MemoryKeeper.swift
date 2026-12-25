import ChatporteurCore
import Foundation

/// Keeps the chat model in memory while somebody is using it.
///
/// macOS stops protecting the model a few seconds after the GPU last used it. If something else then needs room, such as
/// Voxtral, macOS compresses the model and writes parts of it to the SSD. On a 48 GB Mac, Nano's first reply after a
/// dictation took 19 to 136 seconds that way, and 0.9 seconds with this.
final class MemoryKeeper: @unchecked Sendable {
    /// How long after a reply or a dictation the model stays protected. Later, other apps can have the memory.
    static let holdSeconds = 180.0
    /// Protection ends about 3 seconds after the last use, so this leaves room for a delay.
    static let interval = 0.5

    private let lock = NSLock()
    private weak var engine: MistralEngine?
    private var dictating = false
    private var dictationEnded = -Double.infinity
    private let queue = DispatchQueue(label: "chatporteur.memory-keeper", qos: .utility)
    private let timer: DispatchSourceTimer

    init() {
        timer = DispatchSource.makeTimerSource(queue: queue)
        timer.setEventHandler { [weak self] in self?.tick() }
        timer.schedule(deadline: .now() + Self.interval, repeating: Self.interval, leeway: .milliseconds(100))
        timer.resume()
    }

    deinit { timer.cancel() }

    func setEngine(_ engine: MistralEngine?) { lock.withLock { self.engine = engine } }

    var isDictating: Bool { lock.withLock { dictating } }

    func setDictating(_ on: Bool) {
        lock.withLock {
            if dictating && !on { dictationEnded = ProcessInfo.processInfo.systemUptime }
            dictating = on
        }
    }

    /// Undo `makeRoom` once Voxtral's last work has ended, unless the next dictation has already begun.
    func protectWholeModel() {
        queue.async { [weak self] in
            guard let self, let engine = lock.withLock({ self.engine }) else { return }
            engine.withExclusiveGPU { if !self.lock.withLock({ self.dictating }) { engine.takeBackRoom() } }
        }
    }

    private func tick() {
        let (engine, dictating, ended) = lock.withLock { (engine, dictating, dictationEnded) }
        guard let engine, Self.protects(dictating: dictating, lastUse: max(ended, engine.lastUse),
                                        now: ProcessInfo.processInfo.systemUptime) else { return }
        engine.keepInMemory()
    }

    static func protects(dictating: Bool, lastUse: Double, now: Double) -> Bool { dictating || now - lastUse < holdSeconds }
}
