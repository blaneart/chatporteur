import CoreGraphics
import Foundation

/// Shared pixel art for the chat window and the .icns generator. Each letter is one pixel.
enum Tabby {
    enum Costume: String, CaseIterable, Hashable {
        case none
        case wizard
        case nurse
        case scholar
        case shades
        case bandana
        case hardhat
        case beret
    }

    private static let palette: [Character: UInt32] = [
        // Base tabby
        "k": 0x572916FF, "b": 0x321C18FF, "o": 0xFF8D24FF, "g": 0xFFB846FF,
        "r": 0xDD5314FF, "h": 0xF46C12FF, "w": 0xFFF3D4FF, "c": 0xFFD598FF,
        "p": 0xFF9670FF, "a": 0xF47275FF, "z": 0x9F653132,
        // Costumes
        "n": 0x1F1B4DFF, "i": 0x4338CAFF, "v": 0x7C6FF7FF, "y": 0xFACC15FF, // wizard / scholar
        "d": 0x262633FF, "W": 0xFFFFFFFF, "s": 0xCBD5E1FF, "x": 0xE11D48FF, // nurse / glasses / frames
        "q": 0x181822FF,                                                   // shades lens
        "m": 0x134E4AFF, "t": 0x0D9488FF, "u": 0x2DD4BFFF,                 // explorer bandana
        "L": 0xFEF08AFF, "A": 0xFACC15FF, "B": 0xD97706FF,                 // builder hardhat
        "C": 0xBE123CFF, "E": 0xF43F5EFF,                                  // artist beret
    ]

    private static func mirror(_ half: String) -> String {
        half + String(half.dropLast().reversed())
    }

    private static let head = [
        "..kk.......", "..kok......", "..kgok.kkkk", "..kppkkooro", ".kogogororo",
        ".kgogoorooo", "kgooooooooo", "krooooooooo", "koooooooooo", "krrooooooww",
        "koogooowwwk", ".kogwwwwwbw", "..kowwwwwww", "....khccccc", ".....kkkkkk"
    ].map(mirror)
    private static let body = [
        "....koogwww", "...koogwwwc", "..koogwwwww", "..kroogwwww", ".kroogwwwww",
        ".kgogwwwwww", "kroogwwwwwc", "kroogwccccc", ".khhoohhhhh", "..kkkkkkkkk"
    ].map(mirror)
    private static let tails = [
        ["..kkk...", "..kwwk..", ".kwwwk..", ".koogk..", ".krrok..", ".koookk.", "..khrrkk", "...koooo", "....kkkk"],
        [".kkk....", "kwwwk...", "kwwwk...", "kgoook..", ".krrhk..", ".koookk.", "..khrrkk", "...koooo", "....kkkk"],
        ["........", ".kkk....", "kwwwk...", "kwwwk...", "kgoogk..", ".krrhkk.", "..koohkk", "...khroo", "....kkkk"],
        ["........", "........", ".kkk....", "kwwwk...", "kwwwk...", "kgoookk.", ".kkrrhkk", "...khooo", "....kkkk"]
    ]
    private static let paws = [
        ["..ooo..", "..ooo..", ".koook.", ".koook.", ".koook.", ".kwwwk.", "kwwcwwk", ".kkkkk."],
        ["..ooo..", "..ooo..", ".koook.", ".koook.", ".kwwwk.", ".kwcwk.", "..kkk.."],
        ["..ooo..", ".koook.", ".koook.", ".kwwwk.", ".kwcwk.", "..kkk.."],
        ["..ooo..", ".koook.", ".kwwwk.", ".kwcwk.", "..kkk.."]
    ]

    private struct Bitmap {
        let width, height: Int
        var pixels: [UInt32]

        init(_ width: Int, _ height: Int) {
            self.width = width
            self.height = height
            pixels = .init(repeating: 0, count: width * height)
        }

        mutating func draw(_ rows: [String], _ x: Int, _ y: Int) {
            for (j, row) in rows.enumerated() {
                let py = y + j
                guard py >= 0 && py < height else { continue }
                for (i, key) in row.enumerated() where key != "." {
                    let px = x + i
                    guard px >= 0 && px < width, let color = palette[key] else { continue }
                    pixels[py * width + px] = color.bigEndian
                }
            }
        }

        func image() -> CGImage {
            let data = pixels.withUnsafeBytes { Data($0) }
            return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                           bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                           bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                           provider: CGDataProvider(data: data as CFData)!, decode: nil,
                           shouldInterpolate: false, intent: .defaultIntent)!
        }
    }

    private static func face(lid: Int, ear: Int = 0) -> [String] {
        var rows = head.map { Array($0) }
        for x in [5, 14] {
            for i in lid..<3 { rows[7 + i][x] = "b"; rows[7 + i][x + 1] = "b" }
        }
        if ear != 0 {
            for (i, row) in [".......", "..kk...", "..kgkk.", ".koppkk"].enumerated() {
                if ear == 1 { rows[i].replaceSubrange(0..<7, with: row) }
                else { rows[i].replaceSubrange(14..<21, with: row.reversed()) }
            }
        }
        return rows.map { String($0) }
    }

    private static func drawBodyCostume(_ costume: Costume, into bitmap: inout Bitmap, bodyX: Int, bodyY: Int) {
        let outfit: [String]
        switch costume {
        case .none:
            return
        case .wizard:
            outfit = [
                "....nnnnnnynnnnnn....",
                "...niiiviiyiiiivin...",
                "..niiiiviiyiiiiivin..",
                "..niiyiiiiyiiiiiiin..",
                ".niiiiiiiiyiiiiviiin.",
                ".niiiiiiiiviiiiyiiin.",
                "niiiviiiiiyiiiiiiiivn",
                "niiiiyiiiiyiiiiviiiin",
                ".nyyyyyyyyyyyyyyyyyn.",
                "..nnnnnnnnnnnnnnnnn.."
            ]
        case .nurse:
            outfit = [
                "....dddttWWWttddd....",
                "...dWWtWWWWWWWtWWd...",
                "..dWWWtWWWxWWWtWWWd..",
                "..dWWWWWWxxxWWWWWWd..",
                ".dWWWWWWWWxWWWWWWWWd.",
                ".dWWWWWWWWWWWWWWWWWd.",
                "dWWWWWssssWssssWWWWWd",
                "dssssWWWWWWWWWWWssssd",
                ".dsssssssssssssssssd.",
                "..ddddddddddddddddd.."
            ]
        case .scholar:
            outfit = [
                "....nnnnnWWWnnnnn....",
                "...niyyinWWWniyyin...",
                "..niiyyiiWWWiiyyiin..",
                "..niiyyiiiiiiiyyiin..",
                ".niiiyyiiiiiiiyyiiin.",
                ".niiiyyiiiiiiiyyiiin.",
                "niiiiyyiiiiiiiyyiiiin",
                "niiiiyyiiiiiiiyyiiiin",
                ".nnnnnnnnnnnnnnnnnnn.",
                "..ddddddddddddddddd.."
            ]
        case .shades:
            outfit = [
                "....ddddxxxxxdddd....",
                "...dqqqddxxxddqqqd...",
                "..dqqqqqdxsxdqqqqqd..",
                "..dqqqqqqdsdqqqqqqd..",
                ".dqqqqqqqdsdqqqqqqqd.",
                ".dqqqddqqdsdqqddqqqd.",
                "dqqqqqqqqdsdqqqqqqqqd",
                "dqqddqqqqdsdqqqqddqqd",
                ".dddddddddsddddddddd.",
                "..qqqqqqqqqqqqqqqqq.."
            ]
        case .bandana:
            outfit = [
                "....mmmmtWWWtmmmm....",
                "...mttutWWWWWtuttm...",
                "..mttutttWWWtttuttm..",
                "..mtttutttWtttutttm..",
                ".mttutttttWtttttuttm.",
                ".mttttttttWttttttttm.",
                "mkkkkkkkkkykkkkkkkkkm",
                "mkkkkkkkkyyykkkkkkkkm",
                ".mmmmmmmmmmmmmmmmmmm.",
                "..ddddddddddddddddd.."
            ]
        case .hardhat:
            outfit = [
                "....ddddAAAAAdddd....",
                "...dAAALAAAAALAAAd...",
                "..dWWWWWAAAAAWWWWWd..",
                "..dsssssAAAAAsssssd..",
                ".dBAAAAWAAAAAWAAAABd.",
                ".dBWWWWWWWWWWWWWWWBd.",
                "dBBssssssWWWssssssBBd",
                "dBBBBdddssyssdddBBBBd",
                ".dBBBBBBBBBBBBBBBBBd.",
                "..ddddddddddddddddd.."
            ]
        case .beret:
            outfit = [
                "....ddddCCCCCdddd....",
                "...dWWWWdCECdWWWWd...",
                "..dnnnnnndCdnnnnnnd..",
                "..dWWWWWWWWWWWWWWWd..",
                ".dnnnnnnnnnnnnnnnnnd.",
                ".dWWWWWWWWWWWWWWWWWd.",
                "dnnnnnnnnnnnnnnnnnnnd",
                "dWWWWWWWWWWWWWWWWWWWd",
                ".nnnnnnnnnnnnnnnnnnn.",
                "..ddddddddddddddddd.."
            ]
        }
        bitmap.draw(outfit, bodyX, bodyY)
    }

    private static func drawHeadCostume(_ costume: Costume, into bitmap: inout Bitmap, headX: Int, headY: Int) {
        switch costume {
        case .none:
            return
        case .wizard:
            let hat = [
                "..........n..........",
                ".........nin.........",
                "........nivin........",
                ".......niiviin.......",
                "......niviyivin......",
                ".....niiiiiiiiiin....",
                "....nyyyyyyyyyyyyn...",
                "...nnnnnnnnnnnnnnnn.."
            ]
            bitmap.draw(hat, headX, headY - 4)
        case .nurse:
            let cap = [
                "......ddddddddd......",
                ".....dWWWWxWWWWd.....",
                ".....dWWWxxxWWWd.....",
                ".....dWWWWxWWWWd.....",
                ".....dsssssssssd.....",
                "......ddddddddd......"
            ]
            bitmap.draw(cap, headX, headY - 3)
        case .scholar:
            let mortarboard = [
                "......ddddddddd......",
                "...dddiiiiiiiiiddd...",
                "..diiiiiiiiiiiiiiid..",
                "...dddiiiiiiyyiddd...",
                "......dddddd..y......",
                "..............y......"
            ]
            let glasses = [
                "....dddd.....dddd....",
                "...d....ddddd....d...",
                "...d....d...d....d...",
                "....dddd.....dddd...."
            ]
            bitmap.draw(mortarboard, headX, headY - 3)
            bitmap.draw(glasses, headX, headY + 6)
        case .shades:
            let shades = [
                "...ddddddddddddddd...",
                "...dqqWqqdddqqWqqd...",
                "...dqqqqqd.dqqqqqd...",
                "....ddddd...ddddd...."
            ]
            bitmap.draw(shades, headX, headY + 6)
        case .bandana:
            let bandana = [
                "..mmmmmmmmmmmmmmmmm..",
                "..mttutttutttuttttm..",
                "..mmmmmmmmmmmmmmmmro.",
                "..................rr."
            ]
            bitmap.draw(bandana, headX, headY + 3)
        case .hardhat:
            let hat = [
                ".......ddddddd.......",
                ".....ddLLAAABBdd.....",
                "....dLLLAAAAABBBd....",
                "....dLLAAAAAABBBd....",
                "...dAAAAAAAAAAAAAd...",
                "..ddddddddddddddddd.."
            ]
            bitmap.draw(hat, headX, headY - 3)
        case .beret:
            let beret = [
                ".........ddd.........",
                "......dddECEddd......",
                "....ddEEEEECCCCdd....",
                "...dEEEEEEEECCCCCd...",
                "...dCCCCCCCCCCCCd....",
                "....dddddddddddd....."
            ]
            bitmap.draw(beret, headX, headY - 3)
        }
    }

    // Backwards-compatible base sprites (used by SwiftPM icon generator `generate_icon.swift`).
    static let portraits = (0...2).map { lid in
        var bitmap = Bitmap(21, 15)
        bitmap.draw(face(lid: lid), 0, 0)
        return bitmap.image()
    }

    /// One-color head for the menu bar, as alpha only: the face and the edges of a costume are cut out, the rest is solid.
    /// A busy tabby has a dot in the corner.
    static func menuBarIcon(costume: Costume, busy: Bool) -> CGImage {
        var bitmap = Bitmap(21, 19)
        bitmap.draw(face(lid: 0), 0, 4)
        drawHeadCostume(costume, into: &bitmap, headX: 0, headY: 4)
        let cutOut = Set("bndqmx".compactMap { palette[$0]?.bigEndian })
        for i in bitmap.pixels.indices where bitmap.pixels[i] != 0 {
            bitmap.pixels[i] = cutOut.contains(bitmap.pixels[i]) ? 0 : UInt32(0x000000FF).bigEndian
        }
        bitmap.pixels[14 * 21 + 10] = 0   // the nose has the same color as the outline
        if busy {
            for (j, row) in ["..___.", "._###_", "_#####", "_#####", "_#####", "._###_"].enumerated() {
                for (i, key) in row.enumerated() where key != "." {
                    bitmap.pixels[(13 + j) * 21 + 15 + i] = key == "#" ? UInt32(0x000000FF).bigEndian : 0
                }
            }
        }
        return bitmap.image()
    }

    static let idle = (0..<120).map { frame($0, knead: false, costume: .none, headroom: 0) }
    static let thinking = (0..<48).map { frame($0, knead: true, costume: .none, headroom: 0) }

    // Costume-aware cached sprite sets with 4px vertical headroom so hats never clip or shift the face.
    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var portraitCache: [Costume: [CGImage]] = [:]
    nonisolated(unsafe) private static var idleCache: [Costume: [CGImage]] = [:]
    nonisolated(unsafe) private static var thinkingCache: [Costume: [CGImage]] = [:]

    static func portraits(costume: Costume) -> [CGImage] {
        cacheLock.lock(); defer { cacheLock.unlock() }
        if let cached = portraitCache[costume] { return cached }
        let frames = (0...2).map { lid in
            var bitmap = Bitmap(21, 19)
            bitmap.draw(face(lid: lid), 0, 4)
            drawHeadCostume(costume, into: &bitmap, headX: 0, headY: 4)
            return bitmap.image()
        }
        portraitCache[costume] = frames
        return frames
    }

    static func idle(costume: Costume) -> [CGImage] {
        cacheLock.lock(); defer { cacheLock.unlock() }
        if let cached = idleCache[costume] { return cached }
        let frames = (0..<120).map { frame($0, knead: false, costume: costume, headroom: 4) }
        idleCache[costume] = frames
        return frames
    }

    static func thinking(costume: Costume) -> [CGImage] {
        cacheLock.lock(); defer { cacheLock.unlock() }
        if let cached = thinkingCache[costume] { return cached }
        let frames = (0..<48).map { frame($0, knead: true, costume: costume, headroom: 4) }
        thinkingCache[costume] = frames
        return frames
    }

    private static func frame(_ tick: Int, knead: Bool, costume: Costume, headroom: Int) -> CGImage {
        var bitmap = Bitmap(33, 26 + headroom)
        let washing = !knead && (27...51).contains(tick)
        let t = washing ? tick - 27 : tick
        let licking = washing && (4...20).contains(t)
        let dip = licking ? [0,1,2,2,1,0,0,0][(t - 4) % 8] : 0
        let nod = knead ? [1,1,0,0,0,0,0,1][t % 8] : 0
        let blink = [16,19,88,91].contains(t) ? 1 : [17,18,89,90].contains(t) ? 2 : 0
        let ear = knead || washing ? 0 : (12...13).contains(t) ? 1 : (82...83).contains(t) ? 2 : 0
        let flick = (t / (knead ? 2 : 3)) % 24
        let tail = flick < 8 ? [0,0,1,2,3,3,2,1][flick] : 0
        let hyOff = headroom
        bitmap.draw([String(repeating: "z", count: 23)], 3, 23 + hyOff)
        bitmap.draw([String(repeating: "z", count: 15)], 8, 24 + hyOff)
        bitmap.draw(tails[tail], 1, 14 + hyOff)
        bitmap.draw(body, 6, 13 + hyOff)
        if costume != .none {
            drawBodyCostume(costume, into: &bitmap, bodyX: 6, bodyY: 13 + hyOff)
        }
        let lifts = [0,1,2,3,3,2,1,0,0,0,0,0,0,0,0,0]
        for side in [-1, 1] where side == -1 || !washing {
            let lift = knead ? lifts[(t + (side == 1 ? 8 : 0)) % 16] : 0
            bitmap.draw(paws[lift], 13 + side * (lift == 3 ? 3 : 4), 15 + hyOff)
        }
        let x = licking ? 17 : 16
        let y = 1 + nod + dip + (!knead && (52...61).contains(tick) ? 1 : 0) + hyOff
        let headX = x - 10
        bitmap.draw(face(lid: licking ? 2 : blink, ear: ear), headX, y)
        bitmap.draw(["kkkk..................kkk", ".........................", ".kkk..................kk."], x - 12, y + 9)
        if costume != .none {
            drawHeadCostume(costume, into: &bitmap, headX: headX, headY: y)
        }
        if washing {
            let lift = min(4, t, 24 - t)
            if lift == 0 { bitmap.draw(paws[0], 17, 15 + hyOff) }
            else {
                bitmap.draw(["..kook.", "..koook", "..khook", "...kkk."], 17, 17 + hyOff)
                bitmap.draw(["..kkk..", ".kwwwk.", "kwwwwwk", "kcwcwck", ".kooohk", "..kook."],
                            18 - lift / 2, 18 - Int((Double(lift) * 1.25).rounded()) + hyOff)
                if dip > 0 { bitmap.draw(["a", dip == 2 ? "aaa" : "aa"], 17, y + 11) }
            }
        }
        return bitmap.image()
    }
}
