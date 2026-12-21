import Foundation

enum AppStoragePaths {
    static let root: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        return root(in: base)
    }()

    /// Keep chats and large packed expert caches in place for users upgrading from v0.1.0.
    static func root(in base: URL) -> URL {
        let current = base.appendingPathComponent("Chatporteur", isDirectory: true)
        let legacy = base.appendingPathComponent("MistralFast", isDirectory: true)
        let fm = FileManager.default
        if !fm.fileExists(atPath: current.path), fm.fileExists(atPath: legacy.path) {
            return legacy
        }
        return current
    }
}
