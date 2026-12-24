import AppKit
import ChatporteurAppCore
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    /// Lives here and not in a view, so it exists before the first window opens and after the last one closes.
    let state: AppState = {
        LegacySettings.copyIfNeeded()
        return AppState()
    }()
    private var signalSources: [DispatchSourceSignal] = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate()
        state.pruneDiskSessionCache()
        state.loadLastUsedModel()
        // SIGTERM / SIGINT (e.g. `kill`, Ctrl-C from Terminal) skip applicationWillTerminate: stop the API server too.
        for sig in [SIGTERM, SIGINT] {
            signal(sig, SIG_IGN)
            let src = DispatchSource.makeSignalSource(signal: sig, queue: .main)
            src.setEventHandler { [weak self] in
                self?.state.shutdown()
                exit(0)
            }
            src.resume()
            signalSources.append(src)
        }
    }

    /// While the API server is enabled the app keeps running. It moves from the Dock to the menu bar, or stays in the
    /// Dock if the menu bar icon is hidden.
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        state.composerDidDisappear()
        guard !state.quitsWithLastWindow else { return true }
        if state.showsMenuBarIcon {
            state.runsInMenuBar = true
            NSApp.setActivationPolicy(.accessory)
        }
        return false
    }

    /// Opening the app again from Finder, Spotlight or the Dock.
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        returnToDock()
        return true
    }

    func returnToDock() {
        state.runsInMenuBar = false
        if NSApp.activationPolicy() != .regular { NSApp.setActivationPolicy(.regular) }
    }

    func applicationWillTerminate(_ notification: Notification) {
        state.shutdown()
    }
}

@main
struct ChatporteurApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    private var state: AppState { delegate.state }
    @AppStorage(AppearanceMode.storageKey) private var appearanceModeRaw = AppearanceMode.system.rawValue

    @Environment(\.openWindow) private var openWindow

    private var menuBarIconVisible: Binding<Bool> {
        Binding { state.isMenuBarIconVisible } set: { visible in
            // The user dragged the icon out of the menu bar. Without it, only the Dock leads back to the app.
            guard !visible, state.isMenuBarIconVisible else { return }
            state.showsMenuBarIcon = false
            delegate.returnToDock()
        }
    }

    private func showWindow() {
        delegate.returnToDock()
        if let window = NSApp.windows.first(where: { $0.canBecomeMain && ($0.isVisible || $0.isMiniaturized) }) {
            window.deminiaturize(nil)
            window.makeKeyAndOrderFront(nil)
        } else {
            openWindow(id: "main")
        }
        NSApp.activate()
    }

    private var appearanceMode: AppearanceMode {
        AppearanceMode(rawValue: appearanceModeRaw) ?? .system
    }

    var body: some Scene {
        WindowGroup("Chatporteur", id: "main") {
            RootView()
                .environment(state)
                .frame(minWidth: 1008, minHeight: 620)
                .onAppear {
                    delegate.returnToDock()
                    appearanceMode.apply()
                }
                .onChange(of: appearanceModeRaw) { _, _ in
                    appearanceMode.apply()
                }
                .tint(Theme.ember)
        }
        .defaultSize(width: 1280, height: 820)
        .windowStyle(.hiddenTitleBar)
        .windowToolbarStyle(.unified)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Chat") { state.newConversation() }
                    .keyboardShortcut("n", modifiers: .command)
            }
            CommandGroup(after: .sidebar) {
                Button(state.isSidebarVisible ? "Hide Sidebar" : "Show Sidebar") { state.isSidebarVisible.toggle() }
                    .keyboardShortcut("\\", modifiers: .command)
                Button(state.isInspectorVisible ? "Hide Inspector" : "Show Inspector") { state.isInspectorVisible.toggle() }
                    .keyboardShortcut("i", modifiers: .command)
                Divider()
            }
            CommandMenu("Chat") {
                Button("Attach Image…") { ImageAttachmentActions.pickImages(into: state) }
                    .keyboardShortcut("a", modifiers: [.command, .shift])
                Button("Paste Image") { ImageAttachmentActions.pasteImageIfPresent(into: state, explicit: true) }
                    .keyboardShortcut("v", modifiers: [.command, .option])
                Button(state.dictation.isActive ? "Stop Dictation" : "Start Dictation") {
                    guard state.dictation.isActive || NSApp.keyWindow != nil else { return }
                    state.toggleDictation()
                }
                    .keyboardShortcut("d", modifiers: .command)
                    .disabled(!state.showsMicrophone || state.dictation.phase == .finishing)
                Divider()
                Button("Stop Generation") { state.stop() }
                    .keyboardShortcut(".", modifiers: .command)
                    .disabled(!state.isGenerating)
                Button("Regenerate Response") { state.regenerate() }
                    .keyboardShortcut("r", modifiers: .command)
                    .disabled(!state.canRegenerate)
                Divider()
                Button("Download Models…") { state.downloads.isPresented = true }
                Button("LoRA Adapters") { state.openWardrobe() }
                Button(state.loadState.isReady ? "Reload Model" : "Load Model") { state.load() }
                    .keyboardShortcut("l", modifiers: [.command, .shift])
                Button("Unload Model") { state.unload() }
                    .disabled(!state.loadState.isReady)
            }
        }

        MenuBarExtra(isInserted: menuBarIconVisible) {
            MenuBarMenu(state: state, openWindow: showWindow)
        } label: {
            MenuBarLabel(state: state)
        }
    }
}
