import MistralFastAppCore
import SwiftUI

struct TabbyView: View {
    enum Placement { case picker, avatar, welcome, composer }
    let model: ChatModel
    let placement: Placement
    var thinking = false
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
            Image(decorative: Tabby.portraits[blink ? 2 : 0], scale: 1)
                .interpolation(.none).resizable()
                .frame(width: width, height: width * 15 / 21)
                .frame(width: placement == .avatar ? 34 : 28, height: placement == .avatar ? 26 : 21)
        } else {
            let frames = thinking ? Tabby.thinking : Tabby.idle
            let zoom: CGFloat = placement == .welcome ? 2 : 1
            let pixel: CGFloat = (model == .nano ? 1.5 : 2) * zoom
            Image(decorative: frames[tick % frames.count], scale: 1)
                .interpolation(.none).resizable()
                .frame(width: 33 * pixel, height: 26 * pixel)
                .offset(y: 18 * zoom - 10 * pixel)
                .frame(width: 100 * zoom, height: 56 * zoom)
        }
    }
}
