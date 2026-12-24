import AppKit
import ChatporteurAppCore
import SwiftUI

/// The tabby in the menu bar. It wears the equipped adapter's costume, has a dot while it answers API requests and
/// is faded while the server isn't running.
struct MenuBarLabel: View {
    let state: AppState

    var body: some View {
        Image(nsImage: Self.icon(costume: state.activeTabbyCostume.sprite, busy: state.activeAPIRequests > 0 || state.loadState.isLoading,
                                 running: state.apiServerStatus.isRunning))
            .accessibilityLabel("Chatporteur: \(state.apiServerSummary)")
    }

    /// A template image, so macOS colors it to match the menu bar. One art pixel is one point.
    static func icon(costume: Tabby.Costume, busy: Bool, running: Bool) -> NSImage {
        let art = Tabby.menuBarIcon(costume: costume, busy: busy)
        let image = NSImage(size: NSSize(width: art.width, height: art.height), flipped: false) { rect in
            guard let context = NSGraphicsContext.current?.cgContext else { return false }
            context.interpolationQuality = .none
            context.setAlpha(running ? 1 : 0.45)
            context.draw(art, in: rect)
            return true
        }
        image.isTemplate = true
        return image
    }
}

struct MenuBarMenu: View {
    @Bindable var state: AppState
    let openWindow: () -> Void

    var body: some View {
        Text(state.apiServerSummary)
        if case .failed(let why) = state.apiServerStatus { Text(why) }
        if let adapter = state.activeAdapter { Text("Adapter: \(adapter.name)") }
        if state.apiServerStatus.requests > 0 { Text("Requests answered: \(state.apiServerStatus.requests)") }
        Divider()
        if let command = state.claudeCodeCommand, let url = state.openAIBaseURL {
            Button("Copy Claude Code Command") { copy(command) }
            Button("Copy OpenAI Base URL") { copy(url) }
            Divider()
        }
        Toggle("API Server", isOn: $state.apiServerEnabled)
        if state.loadState.isReady {
            Button("Unload Model") { state.unload() }
        } else {
            Button("Load Model") { state.load() }.disabled(state.loadState.isLoading)
        }
        Divider()
        Button("Open Chatporteur", action: openWindow)
        Button("Quit Chatporteur") { NSApp.terminate(nil) }
    }

    private func copy(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }
}
