import AppKit
import SwiftUI

extension View {
    /// A popover that looks like the app's other cards. Apple's own keeps its material, border and arrow.
    /// It closes on Escape and on a click or scroll anywhere else. The content doesn't inherit the environment.
    func card(isPresented: Binding<Bool>, edge: VerticalEdge = .bottom, @ViewBuilder content: @escaping () -> some View) -> some View {
        background(PopupAnchor(isPresented: isPresented, edge: edge, isTip: false) {
            AnyView(content()
                .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12))
                .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.separator)))
        })
    }

    /// `help` in the app's colors. An empty text shows nothing.
    func tip(_ text: String, edge: VerticalEdge = .top) -> some View { modifier(Tip(text: text, edge: edge)) }
}

private struct Tip: ViewModifier {
    let text: String
    let edge: VerticalEdge
    @State private var isShown = false
    @State private var waiting: Task<Void, Never>?

    func body(content: Content) -> some View {
        content
            .onHover { inside in
                waiting?.cancel()
                isShown = false
                guard inside else { return }
                waiting = Task {
                    try? await Task.sleep(for: .milliseconds(600))
                    if !Task.isCancelled { isShown = true }
                }
            }
            .onDisappear { waiting?.cancel() }
            .background(PopupAnchor(isPresented: Binding(get: { isShown && !text.isEmpty }, set: { isShown = $0 }), edge: edge, isTip: true) {
                AnyView(Text(text)
                    .font(.system(size: 11.5)).monospacedDigit().foregroundStyle(Theme.ink)
                    .padding(.horizontal, 9).padding(.vertical, 6)
                    .background(Theme.surface, in: RoundedRectangle(cornerRadius: 7))
                    .overlay(RoundedRectangle(cornerRadius: 7).strokeBorder(Theme.separator)))
            })
    }
}

/// Sits behind the control and shows the popup in a window of its own, so the main window's edges don't cut it off.
private struct PopupAnchor: NSViewRepresentable {
    @Binding var isPresented: Bool
    let edge: VerticalEdge
    let isTip: Bool
    let content: () -> AnyView

    func makeCoordinator() -> PopupController { PopupController() }
    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        context.coordinator.anchor = view
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {
        let popup = context.coordinator
        popup.dismiss = { isPresented = false }
        if isPresented { popup.show(content(), edge: edge, isTip: isTip) } else { popup.close() }
    }

    static func dismantleNSView(_ view: NSView, coordinator: PopupController) { coordinator.close() }
}

@MainActor
private final class PopupController {
    weak var anchor: NSView?
    var dismiss: () -> Void = {}
    private var panel: PopupPanel?
    private var hosting: NSHostingView<AnyView>?
    private var edge = VerticalEdge.bottom
    private var monitor: Any?
    private var observers: [NSObjectProtocol] = []
    /// One press of Escape closes one card, also when a card was opened from another.
    private static var handledEscape: TimeInterval = 0

    func show(_ content: AnyView, edge: VerticalEdge, isTip: Bool) {
        self.edge = edge
        let sized = AnyView(content.tint(Theme.ember).fixedSize()
            .onGeometryChange(for: CGSize.self) { $0.size } action: { [weak self] in self?.place($0) })
        if let hosting { hosting.rootView = sized; return }
        guard let parent = anchor?.window else { return }
        let hosting = PopupHostingView(rootView: sized)
        hosting.sizingOptions = []
        let panel = PopupPanel(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.takesKeys = !isTip
        panel.ignoresMouseEvents = isTip
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.isReleasedWhenClosed = false
        panel.animationBehavior = .none
        panel.contentView = hosting
        self.hosting = hosting
        self.panel = panel
        place(hosting.fittingSize)
        parent.addChildWindow(panel, ordered: .above)
        if !isTip { panel.makeKey() }
        watch(parent, isTip: isTip)
    }

    func close() {
        guard let panel else { return }
        self.panel = nil
        hosting = nil
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
        observers.forEach(NotificationCenter.default.removeObserver)
        observers = []
        let parent = panel.parent, wasKey = panel.isKeyWindow
        parent?.removeChildWindow(panel)
        panel.orderOut(nil)
        if wasKey { parent?.makeKey() }
    }

    /// On the preferred side if there is room, otherwise on the other one, and never outside the window's left and right edges.
    private func place(_ size: CGSize) {
        guard let panel, let anchor, let parent = anchor.window, size.width > 0, size.height > 0 else { return }
        let from = parent.convertToScreen(anchor.convert(anchor.bounds, to: nil))
        let screen = (parent.screen ?? NSScreen.main)?.visibleFrame ?? parent.frame
        let gap = 6.0, above = from.maxY + gap, below = from.minY - gap - size.height
        var y = edge == .top ? above : below
        if y < screen.minY { y = above } else if y + size.height > screen.maxY { y = below }
        let sides = parent.frame.width >= size.width + 16 ? parent.frame.insetBy(dx: 8, dy: 0) : screen
        let x = min(max(from.midX - size.width / 2, sides.minX), sides.maxX - size.width)
        panel.setFrame(NSRect(x: x.rounded(), y: y.rounded(), width: size.width.rounded(.up), height: size.height.rounded(.up)), display: true)
        panel.invalidateShadow()
    }

    private func watch(_ parent: NSWindow, isTip: Bool) {
        monitor = NSEvent.addLocalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel, .keyDown]) { [weak self] event in
            guard let self, let panel else { return event }
            if event.type == .keyDown {
                if isTip { dismiss(); return event }
                guard event.keyCode == 53 else { return event }
                if event.timestamp == Self.handledEscape { return nil }
                guard panel.childWindows?.isEmpty ?? true else { return event }
                Self.handledEscape = event.timestamp
                dismiss()
                return nil
            }
            var window = event.window
            while let w = window { if w === panel { return event }; window = w.parent }
            // A click on the control toggles the card itself.
            if !isTip, event.type != .scrollWheel, event.window === anchor?.window, let anchor,
               anchor.bounds.contains(anchor.convert(event.locationInWindow, from: nil)) { return event }
            dismiss()
            return event
        }
        for (name, object) in [(NSApplication.didResignActiveNotification, NSApp as AnyObject), (NSWindow.didResizeNotification, parent),
                               (NSWindow.willCloseNotification, parent)] {
            observers.append(NotificationCenter.default.addObserver(forName: name, object: object, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.dismiss() }
            })
        }
    }
}

private final class PopupPanel: NSPanel {
    var takesKeys = false
    override var canBecomeKey: Bool { takesKeys }
}

/// Takes the first click, whichever window is active.
private final class PopupHostingView: NSHostingView<AnyView> {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}
