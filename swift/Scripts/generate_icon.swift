// Compiled with the native pixel art in Tabby.swift by build_app.sh.
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

func rgb(_ hex: UInt32, _ a: CGFloat = 1) -> CGColor {
    CGColor(srgbRed: CGFloat((hex >> 16) & 0xFF) / 255, green: CGFloat((hex >> 8) & 0xFF) / 255,
            blue: CGFloat(hex & 0xFF) / 255, alpha: a)
}

/// Draw the icon into a `size`×`size` context (design space is 1024).
func drawIcon(_ ctx: CGContext, size: CGFloat) {
    let scale = size / 1024
    ctx.scaleBy(x: scale, y: scale)
    let tile = CGPath(roundedRect: CGRect(x: 100, y: 100, width: 824, height: 824),
                      cornerWidth: 185, cornerHeight: 185, transform: nil)
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -15 * scale), blur: 32 * scale, color: rgb(0x371409, 0.28))
    ctx.addPath(tile)
    ctx.setFillColor(rgb(0xFFF6E7))
    ctx.fillPath()
    ctx.restoreGState()
    ctx.addPath(tile)
    ctx.setLineWidth(4)
    ctx.setStrokeColor(rgb(0x572916, 0.12))
    ctx.strokePath()
    ctx.interpolationQuality = .none
    // Use a tighter portrait at Finder sizes, where the satchel would be only a few pixels.
    if size == 16 {
        ctx.draw(Tabby.smallPortrait, in: CGRect(x: 128, y: 128, width: 768, height: 768))
        return
    }
    let sprite = size <= 64 ? Tabby.portraits[0] : Tabby.idle[0]
    let pixel: CGFloat = size <= 64 ? 31 : 21
    let width = CGFloat(sprite.width) * pixel, height = CGFloat(sprite.height) * pixel
    ctx.draw(sprite, in: CGRect(x: (1024 - width) / 2, y: (1024 - height) / 2, width: width, height: height))
}

func renderPNG(pixels: Int, to url: URL) throws {
    let space = CGColorSpace(name: CGColorSpace.sRGB)!
    guard let ctx = CGContext(data: nil, width: pixels, height: pixels, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else {
        throw NSError(domain: "icon", code: 1)
    }
    ctx.interpolationQuality = .high
    ctx.setAllowsAntialiasing(true)
    drawIcon(ctx, size: CGFloat(pixels))
    guard let img = ctx.makeImage(),
          let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw NSError(domain: "icon", code: 2)
    }
    CGImageDestinationAddImage(dest, img, nil)
    guard CGImageDestinationFinalize(dest) else { throw NSError(domain: "icon", code: 3) }
}

let args = CommandLine.arguments
let outDir = URL(fileURLWithPath: args.count > 1 ? args[1] : FileManager.default.currentDirectoryPath)
let iconset = outDir.appendingPathComponent("AppIcon.iconset")
try? FileManager.default.removeItem(at: iconset)
try FileManager.default.createDirectory(at: iconset, withIntermediateDirectories: true)

for base in [16, 32, 128, 256, 512] {
    try renderPNG(pixels: base, to: iconset.appendingPathComponent("icon_\(base)x\(base).png"))
    try renderPNG(pixels: base * 2, to: iconset.appendingPathComponent("icon_\(base)x\(base)@2x.png"))
}
try renderPNG(pixels: 1024, to: outDir.appendingPathComponent("AppIcon-1024.png"))

let p = Process()
p.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
p.arguments = ["-c", "icns", iconset.path, "-o", outDir.appendingPathComponent("AppIcon.icns").path]
try p.run()
p.waitUntilExit()
guard p.terminationStatus == 0 else { FileHandle.standardError.write(Data("iconutil failed\n".utf8)); exit(1) }
try? FileManager.default.removeItem(at: iconset)
print("wrote \(outDir.appendingPathComponent("AppIcon.icns").path)")
