import AppKit
import ChatporteurAppCore
import SwiftUI

extension TabbyCostume {
    var sprite: Tabby.Costume {
        switch self {
        case .none: return .none
        case .wizard: return .wizard
        case .nurse: return .nurse
        case .scholar: return .scholar
        case .shades: return .shades
        case .bandana: return .bandana
        case .hardhat: return .hardhat
        case .beret: return .beret
        }
    }
}

struct TabbyView: View {
    enum Placement { case picker, avatar, welcome, composer, gallery }
    let model: ChatModel
    let placement: Placement
    var thinking = false
    var costume: Tabby.Costume = .none
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        sprite
            .accessibilityHidden(true)
            .allowsHitTesting(false)
    }

    @ViewBuilder private var sprite: some View {
        switch placement {
        case .avatar:
            // Every reply has one and it never moves, so it is a plain image.
            let width: CGFloat = model == .nano ? 24 : 30
            Image(decorative: Tabby.portraits(costume: costume)[0], scale: 1)
                .interpolation(.none).resizable()
                .frame(width: width, height: width * 19 / 21)
                .frame(width: 34, height: 28)
        case .picker:
            let width: CGFloat = model == .nano ? 20 : 25
            player(.blink)
                .frame(width: width, height: width * 19 / 21)
                .frame(width: 28, height: 23)
        case .gallery:
            player(thinking ? .think : .idle)
                .frame(width: 132, height: 120)
                .frame(width: 148, height: 132, alignment: .bottom)
        case .welcome, .composer:
            let zoom: CGFloat = placement == .welcome ? 2 : 1
            let pixel: CGFloat = (model == .nano ? 1.5 : 2) * zoom
            player(thinking ? .think : .idle)
                .frame(width: 33 * pixel, height: 30 * pixel)
                .offset(y: 18 * zoom - 12 * pixel)
                .frame(width: 100 * zoom, height: 60 * zoom)
        }
    }

    private func player(_ motion: TabbyPlayer.Motion) -> TabbyPlayer {
        TabbyPlayer(motion: motion, costume: costume, isMoving: !reduceMotion && scenePhase == .active)
    }
}

/// Plays a tabby's frames in a layer of its own. As a SwiftUI image, every new frame made SwiftUI lay out the whole window
/// again, which kept 20 to 40% of a core busy while the app was idle.
private struct TabbyPlayer: NSViewRepresentable {
    enum Motion { case blink, idle, think }
    let motion: Motion
    let costume: Tabby.Costume
    /// False shows the resting pose.
    let isMoving: Bool

    func makeNSView(context: Context) -> TabbyLayerView { TabbyLayerView() }

    func updateNSView(_ view: TabbyLayerView, context: Context) {
        view.play(motion, costume: costume, isMoving: isMoving)
    }
}

private final class TabbyLayerView: NSView {
    private var motion: TabbyPlayer.Motion?
    private var costume = Tabby.Costume.none
    private var isMoving = false
    private var frames: [CGImage] = []
    private var tick = 0

    init() {
        super.init(frame: .zero)
        let layer = CALayer()
        layer.magnificationFilter = .nearest
        layer.minificationFilter = .nearest
        layer.actions = ["contents": NSNull(), "bounds": NSNull(), "position": NSNull()]   // no fading between frames
        self.layer = layer
        wantsLayer = true
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    /// Clicks belong to the button or card around the tabby.
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateClock()
    }

    func play(_ motion: TabbyPlayer.Motion, costume: Tabby.Costume, isMoving: Bool) {
        guard motion != self.motion || costume != self.costume || isMoving != self.isMoving else { return }
        if motion != self.motion || isMoving != self.isMoving { tick = 0 }
        self.motion = motion
        self.costume = costume
        self.isMoving = isMoving
        switch motion {
        case .blink:
            // A quarter of a second every five seconds.
            let portraits = Tabby.portraits(costume: costume)
            frames = Array(repeating: portraits[0], count: 57) + Array(repeating: portraits[2], count: 3)
        case .idle: frames = Tabby.idle(costume: costume)
        case .think: frames = Tabby.thinking(costume: costume)
        }
        showFrame()
        updateClock()
    }

    func advance() {
        tick += 1
        showFrame()
    }

    private func showFrame() {
        let frame = frames[tick % frames.count]
        if (layer?.contents as AnyObject?) !== frame { layer?.contents = frame }
    }

    private func updateClock() {
        if isMoving && window != nil { TabbyClock.add(self) } else { TabbyClock.remove(self) }
    }
}

/// Moves every tabby on screen with a single timer, which stops when there is none.
@MainActor private enum TabbyClock {
    private static let views = NSHashTable<TabbyLayerView>.weakObjects()
    private static var timer: Timer?

    static func add(_ view: TabbyLayerView) {
        views.add(view)
        guard timer == nil else { return }
        let timer = Timer(timeInterval: 1.0 / 12, repeats: true) { _ in MainActor.assumeIsolated { tick() } }
        timer.tolerance = 0.01
        RunLoop.main.add(timer, forMode: .common)   // also while a menu is open or a list scrolls
        self.timer = timer
    }

    static func remove(_ view: TabbyLayerView) { views.remove(view) }

    private static func tick() {
        let moving = views.allObjects
        if moving.isEmpty {
            timer?.invalidate()
            timer = nil
        }
        for view in moving { view.advance() }
    }
}
