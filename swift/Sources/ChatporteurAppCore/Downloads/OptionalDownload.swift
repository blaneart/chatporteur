import Foundation
import Observation

/// The state of an optional download, for its card in the download window. Subclasses say what is installed.
@MainActor @Observable
public class OptionalDownload {
    public private(set) var progress: DownloadProgress?
    public private(set) var error: String?
    public private(set) var isActive = false
    public private(set) var isPausing = false
    public internal(set) var isInstalled = false
    public internal(set) var canResume = false
    @ObservationIgnored private var task: Task<Void, Never>?

    public func refresh() {}

    func run(_ install: @escaping @Sendable (@escaping @Sendable (DownloadProgress) -> Void) async throws -> Void) {
        guard !isActive else { return }
        error = nil
        isActive = true
        let report: @Sendable (DownloadProgress) -> Void = { update in
            Task { @MainActor in if self.isActive { self.progress = update } }
        }
        task = Task {
            var failure: String?
            do {
                // The conversion is heavy work, so it must not run on the main actor.
                try await Task.detached { try await install(report) }.cancellableValue
            } catch {
                if !Task.isCancelled {
                    failure = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
                }
            }
            self.error = failure
            isActive = false; isPausing = false; progress = nil; task = nil
            refresh()
        }
    }

    public func pause() {
        guard isActive, let task else { return }
        isPausing = true
        task.cancel()
    }

    func remove(_ url: URL) {
        do { try FileManager.default.removeItem(at: url); error = nil }
        catch { self.error = error.localizedDescription }
        refresh()
    }
}

private extension Task where Failure == Error {
    /// The task's value. Cancelling the caller cancels the task too.
    var cancellableValue: Success {
        get async throws {
            try await withTaskCancellationHandler { try await value } onCancel: { cancel() }
        }
    }
}
