import Foundation
import XCTest
@testable import ChatporteurCore

final class FlashVisionConverterTests: XCTestCase {
    private let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    private let small = FlashVisionConverter.Layout(hidden: 16, inter: 24, text: 12, heads: 2, layers: 11, patch: 2)

    override func setUp() async throws { try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
    override func tearDown() async throws { try? FileManager.default.removeItem(at: dir) }

    /// Each value is its own position in its part.
    private func writeParts(_ layout: FlashVisionConverter.Layout) throws -> [URL] {
        try layout.parts.enumerated().map { i, tensors in
            let values = (0..<tensors.reduce(0) { $0 + $1.byteCount } / 2).map { UInt16(truncatingIfNeeded: $0) }
            let url = dir.appendingPathComponent("part-\(i)")
            try values.withUnsafeBytes { Data($0) }.write(to: url)
            return url
        }
    }

    func testRowsMoveToWhereTheEngineExpectsThem() throws {
        let out = dir.appendingPathComponent("vision.safetensors")
        try FlashVisionConverter.convert(parts: writeParts(small), to: out, layout: small)
        let reader = try SafetensorsReader(path: out.path, skipVision: false)
        func values(_ name: String) throws -> [Int] {
            let t = try reader.info(name)
            var v = [UInt16](repeating: 0, count: t.byteCount / 2)
            try v.withUnsafeMutableBytes { try reader.readBytes(name, offset: 0, count: t.byteCount, into: $0.baseAddress!) }
            return v.map(Int.init)
        }
        XCTAssertEqual(reader.tensorNames.count, 6 + 11 * 9)
        XCTAssertEqual(try reader.info("vision_tower.ln_pre.weight").fileOffset % 4096, small.parts[0].reduce(0) { $0 + $1.byteCount } % 4096)
        // ln_pre holds 0..<16, then comes the patch convolution, stored as [out, channel, y, x].
        let conv = try values("vision_tower.patch_conv.weight")
        XCTAssertEqual(Array(conv[0..<6]), [16, 20, 24, 17, 21, 25], "the three channels of each pixel lie together")
        XCTAssertEqual(Array(conv[12..<15]), [28, 32, 36])
        // Layer 0 starts with the keys: 16 rows of 16, 8 rows to a head.
        let start = 16 + 16 * 12, k = try values("vision_tower.transformer.layers.0.attention.k_proj.weight")
        let rows = stride(from: 0, to: 256, by: 16).map { (k[$0] - start) / 16 }
        XCTAssertEqual(rows, [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15])
        XCTAssertEqual(Array(k[16..<32]), Array((start + 32)..<(start + 48)), "a row stays whole")
        let o = try values("vision_tower.transformer.layers.0.attention.o_proj.weight")
        XCTAssertEqual(o, Array((start + 256)..<(start + 512)), "the others stay as they are")
        // Layer 10 follows layer 1.
        let perLayer = 4 * 256 + 2 * 16 + 3 * 16 * 24
        XCTAssertEqual(try values("vision_tower.transformer.layers.10.attention.o_proj.weight")[0], start + 2 * perLayer + 256)
    }

    func testPartsOfTheWrongLengthAreRejected() throws {
        let parts = try writeParts(small), out = dir.appendingPathComponent("out")
        let whole = try Data(contentsOf: parts[1])
        for data in [whole.dropLast(2), whole + Data([0, 0])] {
            try data.write(to: parts[1])
            XCTAssertThrowsError(try FlashVisionConverter.convert(parts: parts, to: out, layout: small))
        }
    }

    func testTheLayoutIsMistralsFile() throws {
        let parts = FlashVisionConverter.Layout().parts
        XCTAssertEqual(parts.map { $0.reduce(0) { $0 + $1.byteCount } }, [33_558_528, 3_360_722_944])
        XCTAssertEqual(parts.flatMap { $0 }.count, 276)
        // The file made by scripts/download_flash_vision.py, if this Mac has it.
        let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("models/nemochonk-flash-oqh2")
        guard let file = try? FileHandle(forReadingFrom: folder.appendingPathComponent("vision.safetensors")) else {
            throw XCTSkip("Flash's vision weights are not here")
        }
        let header = FlashVisionConverter.header(parts.flatMap { $0 })
        XCTAssertEqual(try file.read(upToCount: header.count), header)
        XCTAssertEqual(try Data(contentsOf: folder.appendingPathComponent("vision_config.json")), FlashVisionConverter.config)
    }
}
