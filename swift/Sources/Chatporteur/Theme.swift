import AppKit
import ChatporteurAppCore
import SwiftUI

enum Theme {
    static let paper = adaptive(0xFFFCF7, 0x1D191B)
    static let rail = adaptive(0xF6F2EB, 0x272124)
    static let surface = adaptive(0xFFFFFF, 0x262625)
    static let ink = adaptive(0x2D2125, 0xFFF6E8)
    static let soft = adaptive(0xECE5DA, 0x3C3033)
    static let selection = adaptive(0xFFE3CC, 0x4F3026)
    static let separator = adaptive(0xE2DCD2, 0x493C3E)
    static let accentText = adaptive(0xAE3D16, 0xFFAD71)
    static let ember = Color(red: 1, green: 0.44, blue: 0.16)
    static let gold = Color(red: 1, green: 0.75, blue: 0.09)
    static let readingWidth: CGFloat = 740

    static func contextFill(for fraction: Double) -> Color {
        if fraction >= 0.85 { return adaptive(0xB7453E, 0xE35D54) }
        if fraction >= 0.60 { return adaptive(0xD47A17, 0xF5A524) }
        return adaptive(0x6E5D61, 0xCBBDB3)
    }

    private static func adaptive(_ light: Int, _ dark: Int) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            let hex = appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua ? dark : light
            return NSColor(srgbRed: CGFloat(hex >> 16) / 255, green: CGFloat((hex >> 8) & 255) / 255,
                           blue: CGFloat(hex & 255) / 255, alpha: 1)
        })
    }
}

enum AppearanceMode: String, CaseIterable, Identifiable {
    case system
    case light
    case dark

    static let storageKey = "appearanceMode"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .system: return "System"
        case .light: return "Light"
        case .dark: return "Dark"
        }
    }

    var symbol: String {
        switch self {
        case .system: return "circle.lefthalf.filled"
        case .light: return "sun.max"
        case .dark: return "moon"
        }
    }

    var nsAppearance: NSAppearance? {
        switch self {
        case .system: return nil
        case .light: return NSAppearance(named: .aqua)
        case .dark: return NSAppearance(named: .darkAqua)
        }
    }

    @MainActor
    func apply() {
        NSApp.appearance = nsAppearance
    }
}

/// Vertical 1pt hairline.
struct VRule: View {
    var body: some View { Theme.separator.frame(width: 1) }
}

/// Plain borderless icon button used in the chrome row.
struct ChromeButton: View {
    let symbol: String
    let help: String
    var active = false
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 14, weight: .medium))
                .foregroundStyle(active ? Theme.ember : .secondary)
                .frame(width: 30, height: 28)
                .background(RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(Color.primary.opacity(hovering ? 0.07 : 0)))
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(help)
        .onHover { hovering = $0 }
    }
}

extension LoadState {
    var dotColor: Color {
        switch self {
        case .idle: return .gray
        case .loading: return Theme.gold
        case .ready: return .green
        case .failed: return .red
        }
    }
}

/// Pulsing status dot.
struct StatusDot: View {
    let color: Color
    let pulsing: Bool

    var body: some View {
        ZStack {
            if pulsing {
                Circle().fill(color.opacity(0.35))
                    .phaseAnimator([false, true]) { c, on in c.scaleEffect(on ? 2.1 : 1).opacity(on ? 0 : 0.9) }
                    animation: { _ in .easeOut(duration: 1.1) }
            }
            Circle().fill(color)
        }
        .frame(width: 8, height: 8)
    }
}

enum Format {
    static func num(_ v: Double, _ digits: Int = 1) -> String { String(format: "%.\(digits)f", v) }
    /// Decimal GB (disk convention), e.g. `4.0 GB`, `38 GB`.
    static func gb(_ bytes: Int64) -> String {
        let g = Double(bytes) / 1e9
        return g >= 10 ? String(format: "%.0f GB", g) : String(format: "%.1f GB", g)
    }
    /// Binary RAM size, e.g. `724 MiB`, `1.4 GiB`.
    static func mem(_ bytes: Int) -> String {
        let gib = Double(bytes) / Double(1 << 30)
        if gib >= 1 { return String(format: "%.2f GiB", gib) }
        return "\(Int((Double(bytes) / Double(1 << 20)).rounded())) MiB"
    }
    /// Compact token count label, e.g. `32k`, `128k`, `4096`.
    static func contextTokens(_ tokens: Int) -> String {
        tokens >= 1024 && tokens % 1024 == 0 ? "\(tokens / 1024)k" : "\(tokens)"
    }
    /// Grouped integer token count, e.g. `4,520`, `32,768`.
    static func tokens(_ count: Int) -> String {
        count.formatted(.number.grouping(.automatic))
    }
    /// Context usage percentage label (`0%`, `<1%`, `14%`, `104%`).
    static func contextPercent(used: Int, limit: Int) -> String {
        guard used > 0, limit > 0 else { return "0%" }
        let pct = Double(used) / Double(limit) * 100
        return pct < 1 ? "<1%" : "\(Int(pct.rounded()))%"
    }
}
