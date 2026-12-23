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
    enum Placement { case picker, avatar, welcome, composer, stage, gallery }
    let model: ChatModel
    let placement: Placement
    var thinking = false
    var costume: Tabby.Costume = .none
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    @State private var start = Date()

    var body: some View {
        Group {
            if reduceMotion || scenePhase != .active || placement == .avatar {
                frame(at: 0)
            } else {
                TimelineView(.periodic(from: start, by: placement == .picker ? 0.25 : 1.0 / 12)) { clock in
                    frame(at: max(0, Int(clock.date.timeIntervalSince(start) * 12)))
                }
            }
        }
        .onChange(of: thinking) { start = Date() }
        .accessibilityHidden(true)
        .allowsHitTesting(false)
    }

    @ViewBuilder private func frame(at tick: Int) -> some View {
        if placement == .picker || placement == .avatar {
            let width: CGFloat = (model == .nano ? 20 : 25) * (placement == .avatar ? 1.2 : 1)
            let blink = tick % 60 >= 57
            let frames = Tabby.portraits(costume: costume)
            Image(decorative: frames[blink ? 2 : 0], scale: 1)
                .interpolation(.none).resizable()
                .frame(width: width, height: width * 19 / 21)
                .frame(width: placement == .avatar ? 34 : 28, height: placement == .avatar ? 28 : 23)
        } else if placement == .stage {
            let frames = thinking ? Tabby.thinking(costume: costume) : Tabby.idle(costume: costume)
            let pixel: CGFloat = 3
            Image(decorative: frames[tick % frames.count], scale: 1)
                .interpolation(.none).resizable()
                .frame(width: 33 * pixel, height: 30 * pixel)
                .frame(width: 110, height: 96, alignment: .bottom)
        } else if placement == .gallery {
            let frames = thinking ? Tabby.thinking(costume: costume) : Tabby.idle(costume: costume)
            let sprite = frames[tick % frames.count]
            Canvas { context, size in
                context.withCGContext { cg in
                    cg.interpolationQuality = .none
                    cg.translateBy(x: 0, y: size.height)
                    cg.scaleBy(x: 1, y: -1)
                    cg.draw(sprite, in: CGRect(origin: .zero, size: size))
                }
            }
            .frame(width: 132, height: 120)
            .frame(width: 148, height: 132, alignment: .bottom)
        } else {
            let frames = thinking ? Tabby.thinking(costume: costume) : Tabby.idle(costume: costume)
            let zoom: CGFloat = placement == .welcome ? 2 : 1
            let pixel: CGFloat = (model == .nano ? 1.5 : 2) * zoom
            Image(decorative: frames[tick % frames.count], scale: 1)
                .interpolation(.none).resizable()
                .frame(width: 33 * pixel, height: 30 * pixel)
                .offset(y: 18 * zoom - 12 * pixel)
                .frame(width: 100 * zoom, height: 60 * zoom)
        }
    }
}
