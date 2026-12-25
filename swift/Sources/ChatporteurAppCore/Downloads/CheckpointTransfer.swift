import CryptoKit
import Foundation
import Synchronization

struct InstallError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

extension URL {
    var byteCount: Int {
        // URL resource values may cache the size seen before the last append.
        (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int) ?? 0
    }
}

/// One serial delegate per file. Write straight to disk so a multi-GB response
/// never has to fit in memory or be copied out of URLSession's temp directory.
final class CheckpointTransfer: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let file: CheckpointFile
    private let output: FileHandle
    private let progress: @Sendable (Int) -> Void
    // Accessed only by the serial delegate queue after the task starts.
    private var offset: Int
    private var failure: Error?
    private var continuation: CheckedContinuation<Void, Error>?
    private var lastUpdate = ContinuousClock.now

    private init(file: CheckpointFile, output: FileHandle, offset: Int, progress: @escaping @Sendable (Int) -> Void) {
        self.file = file
        self.output = output
        self.offset = offset
        self.progress = progress
    }

    static func fetch(_ file: CheckpointFile, to destination: URL,
                      configuration: URLSessionConfiguration = .ephemeral,
                      progress: @escaping @Sendable (Int) -> Void) async throws {
        let fm = FileManager.default
        let partial = destination.appendingPathExtension("part")
        if !fm.fileExists(atPath: partial.path) {
            guard fm.createFile(atPath: partial.path, contents: nil) else {
                throw InstallError("Could not create \(partial.lastPathComponent). Check disk space and permissions.")
            }
        }
        let offset = partial.byteCount
        if offset < file.size {
            let output = try FileHandle(forWritingTo: partial)
            defer { try? output.close() }
            let delegate = CheckpointTransfer(file: file, output: output, offset: offset, progress: progress)
            var request = URLRequest(url: file.url, cachePolicy: .reloadIgnoringLocalCacheData)
            request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
            if let range = file.range(after: offset) { request.setValue(range, forHTTPHeaderField: "Range") }
            configuration.urlCache = nil
            let session = URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
            defer { session.finishTasksAndInvalidate() }
            let running = Mutex<URLSessionDataTask?>(nil)
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                    delegate.continuation = continuation
                    let task = session.dataTask(with: request)
                    running.withLock { $0 = task }
                    task.resume()
                    if Task.isCancelled { task.cancel() }
                }
            } onCancel: {
                running.withLock { $0?.cancel() }
            }
            try output.synchronize()
        }
        try Task.checkCancellation()
        guard partial.byteCount == file.size, try digest(partial) == file.sha256 else {
            try fm.removeItem(at: partial)
            throw InstallError("Verification failed for \(file.name). Resume to download this file again.")
        }
        // A damaged file from before. The new one has just been verified.
        if fm.fileExists(atPath: destination.path) { try fm.removeItem(at: destination) }
        try fm.moveItem(at: partial, to: destination)
    }

    static func digest(_ url: URL) throws -> String {
        let input = try FileHandle(forReadingFrom: url)
        defer { try? input.close() }
        var hash = SHA256()
        while let chunk = try input.read(upToCount: 4 << 20), !chunk.isEmpty {
            try Task.checkCancellation()
            hash.update(data: chunk)
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        do {
            guard let http = response as? HTTPURLResponse, http.url?.scheme == "https" else {
                throw InstallError("Expected an HTTPS response from Hugging Face.")
            }
            switch http.statusCode {
            case 200 where file.wholeSize == nil:
                // A server can ignore Range. Never append a full response to a partial file.
                try output.truncate(atOffset: 0)
                offset = 0
            case 206:
                guard http.value(forHTTPHeaderField: "Content-Range") == file.contentRange(after: offset) else {
                    throw InstallError("Unexpected resume range for \(file.name). Try again.")
                }
            default:
                throw InstallError("Hugging Face returned HTTP \(http.statusCode) for \(file.name). Try again later.")
            }
            try output.seek(toOffset: UInt64(offset))
            progress(offset)
            completionHandler(.allow)
        } catch {
            failure = error
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard failure == nil else { return }
        do {
            guard data.count <= file.size - offset else { throw InstallError("Unexpected file size for \(file.name).") }
            try output.write(contentsOf: data)
            offset += data.count
            if lastUpdate.duration(to: .now) >= .milliseconds(200) || offset == file.size {
                lastUpdate = .now
                progress(offset)
            }
        } catch {
            failure = error
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error = failure ?? error {
            continuation?.resume(throwing: error)
        } else if offset < file.size {
            continuation?.resume(throwing: InstallError("Incomplete transfer. Resume to continue downloading \(file.name)."))
        } else {
            continuation?.resume()
        }
        continuation = nil
    }
}
