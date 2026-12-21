import CoreGraphics
import Foundation

/// Shared pixel art for the chat window and the .icns generator. Each letter is one pixel.
enum Tabby {
    private static let palette: [Character: UInt32] = [
        "k": 0x572916FF, "b": 0x321C18FF, "o": 0xFF8D24FF, "g": 0xFFB846FF,
        "r": 0xDD5314FF, "h": 0xF46C12FF, "w": 0xFFF3D4FF, "c": 0xFFD598FF,
        "p": 0xFF9670FF, "a": 0xF47275FF, "z": 0x9F653132,
        // Beret, scarf, leather satchel and brass clasp.
        "n": 0x1C244AFF, "u": 0x2F499CFF, "v": 0x486CE0FF, "i": 0x88BCFFFF,
        "d": 0x911F2FFF, "s": 0xF33137FF, "f": 0xFF7861FF,
        "l": 0xA94C22FF, "t": 0xD97A32FF, "y": 0xFFDA5EFF, "e": 0xFFFFFFFF
    ]

    private static func mirror(_ half: String) -> String {
        half + String(half.dropLast().reversed())
    }

    private static let head = [
        "..kk.......", "..kok......", "..kgok.kkkk", "..kppkkooro", ".kogogororo",
        ".kgogoorooo", "kgooooooooo", "krooooooooo", "koooooooooo", "krrooooooww",
        "koogooowwwk", ".kogwwwwwbw", "..kowwwwwww", "....khccccc", ".....kkkkkk"
    ].map(mirror)
    private static let beret = [
        "....nn.......",
        "...nunnnnn...",
        ".nnvvvvvvunn.",
        "nviivvvvvvuun",
        "nvivvvvuuuuun",
        "nvvuuuuunnnn.",
        ".nuunnnnnnk..",
        "..nn........."
    ]
    private static let scarf = [
        ".dddddddddddd.",
        ".ssffffsssssdd",
        ".dssssssssssd.",
        ".dsfdddddddd..",
        "dsfd..........",
        "dsd...........",
        "dd............"
    ]
    private static let mailbag = [
        "...kkkkkkk..",
        "..kecceecek.",
        "..keeccceek.",
        ".kkkkkkkkkk.",
        "ktttttttttlk",
        "kltttttttllk",
        "klllkyyklllk",
        "ktllkyykltlk",
        "ktttkkktttlk",
        "kllllllllllk",
        ".kkkkkkkkkk."
    ]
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
        let width, height, topInset: Int
        var pixels: [UInt32]

        init(_ width: Int, _ height: Int, topInset: Int = 0) {
            self.topInset = topInset
            self.width = width
            self.height = height
            pixels = .init(repeating: 0, count: width * height)
        }

        mutating func draw(_ rows: [String], _ x: Int, _ y: Int) {
            for (j, row) in rows.enumerated() {
                for (i, key) in row.enumerated() where key != "." {
                    pixels[(y + j + topInset) * width + x + i] = palette[key]!.bigEndian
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

    // A hand-pixeled Finder glyph keeps both eyes and ears at 16 points.
    static let smallPortrait: CGImage = {
        var bitmap = Bitmap(12, 12)
        bitmap.draw([
            "....nnn.....", ".k.nvvvun.k.", ".konnnnnnok.", ".kgoororogk.",
            "kooooooooook", "kroboooobork", "koobowwobook", "krowwwwwwork",
            ".kowwkkwwok.", "..kwwwwwwk..", "...kssssk...", "....dddd...."
        ], 0, 0)
        return bitmap.image()
    }()

    static let portraits = (0...2).map { lid in
        var bitmap = Bitmap(21, 19)
        bitmap.draw(face(lid: lid), 0, 4)
        bitmap.draw(beret, 4, 0)
        return bitmap.image()
    }

    static let idle = (0..<120).map { frame($0, knead: false) }
    static let thinking = (0..<48).map { frame($0, knead: true) }

    private static func frame(_ tick: Int, knead: Bool) -> CGImage {
        var bitmap = Bitmap(33, 30, topInset: 4)
        let washing = !knead && (27...51).contains(tick)
        let t = washing ? tick - 27 : tick
        let licking = washing && (4...20).contains(t)
        let dip = licking ? [0,1,2,2,1,0,0,0][(t - 4) % 8] : 0
        let nod = knead ? [1,1,0,0,0,0,0,1][t % 8] : 0
        let blink = [16,19,88,91].contains(t) ? 1 : [17,18,89,90].contains(t) ? 2 : 0
        let ear = knead || washing ? 0 : (12...13).contains(t) ? 1 : (82...83).contains(t) ? 2 : 0
        let flick = (t / (knead ? 2 : 3)) % 24
        let tail = flick < 8 ? [0,0,1,2,3,3,2,1][flick] : 0
        bitmap.draw([String(repeating: "z", count: 23)], 3, 23)
        bitmap.draw([String(repeating: "z", count: 15)], 8, 24)
        bitmap.draw(tails[tail], 1, 14)
        bitmap.draw(body, 6, 13)
        let lifts = [0,1,2,3,3,2,1,0,0,0,0,0,0,0,0,0]
        for side in [-1, 1] where side == -1 || !washing {
            let lift = knead ? lifts[(t + (side == 1 ? 8 : 0)) % 16] : 0
            bitmap.draw(paws[lift], 13 + side * (lift == 3 ? 3 : 4), 15)
        }
        let x = licking ? 17 : 16
        let y = 1 + nod + dip + (!knead && (52...61).contains(tick) ? 1 : 0)
        bitmap.draw(scarf, 9, 14)
        bitmap.draw(face(lid: licking ? 2 : blink, ear: ear), x - 10, y)
        bitmap.draw(beret, x - 6, y - 4)
        bitmap.draw(["kkkk..................kkk", ".........................", ".kkk..................kk."], x - 12, y + 9)
        bitmap.draw(mailbag, 21, 12)
        if washing {
            let lift = min(4, t, 24 - t)
            if lift == 0 { bitmap.draw(paws[0], 17, 15) }
            else {
                bitmap.draw(["..kook.", "..koook", "..khook", "...kkk."], 17, 17)
                bitmap.draw(["..kkk..", ".kwwwk.", "kwwwwwk", "kcwcwck", ".kooohk", "..kook."],
                            18 - lift / 2, 18 - Int((Double(lift) * 1.25).rounded()))
                if dip > 0 { bitmap.draw(["a", dip == 2 ? "aaa" : "aa"], 17, y + 11) }
            }
        }
        return bitmap.image()
    }
}
