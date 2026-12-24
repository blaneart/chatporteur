import Foundation

/// Until 0.3.0 the app was called `com.mistralfast.mac`. macOS files settings under that ID, so the app copies them once.
public enum LegacySettings {
    static let legacyID = "com.mistralfast.mac"
    static let doneKey = "copiedLegacySettings"

    public static func copyIfNeeded() {
        // Not for the CLI or tests, whose settings live elsewhere.
        guard Bundle.main.bundleIdentifier == "io.github.blaneart.chatporteur" else { return }
        copyIfNeeded(UserDefaults.standard.persistentDomain(forName: legacyID) ?? [:], to: .standard)
    }

    /// Settings that already exist under the new ID win.
    static func copyIfNeeded(_ legacy: [String: Any], to defaults: UserDefaults) {
        guard !defaults.bool(forKey: doneKey) else { return }
        for (key, value) in legacy where defaults.object(forKey: key) == nil { defaults.set(value, forKey: key) }
        defaults.set(true, forKey: doneKey)
    }
}
