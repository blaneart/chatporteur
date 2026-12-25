import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import ChatporteurCore

/// Create an in-memory PNG of size `(width, height)` filled with a deterministic pattern seeded by `seed`.
func makeTestPNG(width: Int, height: Int, seed: UInt8 = 0) -> Data {
    var rgba = [UInt8](repeating: 255, count: width * height * 4)
    for y in 0..<height {
        for x in 0..<width {
            let i = (y * width + x) * 4
            rgba[i]     = UInt8((x * 7 &+ Int(seed) * 53) & 0xFF)
            rgba[i + 1] = UInt8((y * 11 &+ Int(seed) * 97) & 0xFF)
            rgba[i + 2] = UInt8(((x + y) * 5 &+ Int(seed) * 19) & 0xFF)
            rgba[i + 3] = 255
        }
    }
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctx = CGContext(data: &rgba, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                        space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    let cg = ctx.makeImage()!
    let data = NSMutableData()
    let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, cg, nil)
    XCTAssertTrue(CGImageDestinationFinalize(dest))
    return data as Data
}

final class VisionTests: XCTestCase {
    // MARK: - Config & Preprocessor

    func testRealVisionConfigAndHeaders() throws {
        guard FileManager.default.fileExists(atPath: realModelDir + "/config.json") else {
            throw XCTSkip("real Nano checkpoint not present")
        }
        let cfg = try MistralModelConfig.load(path: realModelDir)
        let vc = try XCTUnwrap(cfg.vision)
        XCTAssertEqual(vc.modelType, "pixtral")
        XCTAssertEqual(vc.hiddenSize, 2048)
        XCTAssertEqual(vc.intermediateSize, 6144)
        XCTAssertEqual(vc.numHiddenLayers, 30)
        XCTAssertEqual(vc.numAttentionHeads, 16)
        XCTAssertEqual(vc.headDim, 128)
        XCTAssertEqual(vc.patchSize, 14)
        XCTAssertEqual(vc.imageSize, 1540)
        XCTAssertEqual(cfg.spatialMergeSize, 2)
        XCTAssertEqual(cfg.imageTokenId, 10)
        XCTAssertEqual(cfg.imageBreakTokenId, 12)
        XCTAssertEqual(cfg.imageEndTokenId, 13)
        XCTAssertTrue(cfg.projectorGeluTanhApproximate)
        XCTAssertTrue(cfg.addPreMMProjectorLayerNorm)

        let reader = try SafetensorsReader(path: realModelDir)
        XCTAssertEqual(reader.skippedTensorCount, 276)
        XCTAssertTrue(reader.hasVisionTensors)
        XCTAssertNotNil(reader.visionInfo("vision_tower.patch_conv.weight"))
        XCTAssertNotNil(reader.visionInfo("multi_modal_projector.linear_2.weight"))
    }

    func testPixtralResizeGridMath() throws {
        // 56x56 -> exact multiple of 28 -> 2x2 merged, 4x4 patches
        let g1 = PixtralImageProcessor.targetGrid(width: 56, height: 56, patchSize: 14, spatialMergeSize: 2, longestEdge: 1540)
        XCTAssertEqual(g1.resizedW, 56)
        XCTAssertEqual(g1.resizedH, 56)
        XCTAssertEqual(g1.patchW, 4)
        XCTAssertEqual(g1.patchH, 4)
        XCTAssertEqual(g1.mergedW, 2)
        XCTAssertEqual(g1.mergedH, 2)

        // 100x50 -> ceil to 112x56 (4x2 merged)
        let g2 = PixtralImageProcessor.targetGrid(width: 100, height: 50, patchSize: 14, spatialMergeSize: 2, longestEdge: 1540)
        XCTAssertEqual(g2.resizedW, 112)
        XCTAssertEqual(g2.resizedH, 56)
        XCTAssertEqual(g2.mergedW, 4)
        XCTAssertEqual(g2.mergedH, 2)

        // Oversized 3080x1540 -> scaled by 0.5 to 1540x770 -> 1540x784 (55x28 merged), always <= 1540
        let g3 = PixtralImageProcessor.targetGrid(width: 3080, height: 1540, patchSize: 14, spatialMergeSize: 2, longestEdge: 1540)
        XCTAssertEqual(g3.resizedW, 1540)
        XCTAssertEqual(g3.resizedH, 784)
        XCTAssertLessThanOrEqual(g3.resizedW, 1540)
        XCTAssertLessThanOrEqual(g3.resizedH, 1540)
    }

    func testPixtralImageDecodeAndSSRFGuard() throws {
        let png = makeTestPNG(width: 40, height: 30, seed: 3)
        let b64 = png.base64EncodedString()
        let img1 = try ImageFetcher.decodeBase64(b64, mediaType: "image/png")
        let img2 = try ImageFetcher.load(urlString: "data:image/png;base64,\(b64)")
        XCTAssertEqual(img1.sha256Hex, img2.sha256Hex)
        let sz = try img1.pixelSize()
        XCTAssertEqual(sz.width, 40)
        XCTAssertEqual(sz.height, 30)

        var cfg = MistralModelConfig()
        cfg.vision = VisionConfig()
        let processed = try PixtralImageProcessor.process(img1, config: cfg)
        XCTAssertEqual(processed.resizedWidth, 56)
        XCTAssertEqual(processed.resizedHeight, 56)
        XCTAssertEqual(processed.numPatches, 16)
        XCTAssertEqual(processed.numMergedTokens, 4)
        XCTAssertEqual(processed.paddedPatchDim, 608)
        XCTAssertTrue(processed.patches.allSatisfy(\.isFinite))

        // SSRF protection: reject loopback, RFC1918, link-local, metadata, IPv6 loopback, non-http schemes
        for bad in [
            "http://127.0.0.1/secret.png",
            "http://localhost:8080/a.png",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/a.png",
            "http://172.16.0.1/a.png",
            "http://192.168.1.1/a.png",
            "http://[::1]/a.png",
            "file:///etc/passwd",
        ] {
            XCTAssertThrowsError(try ImageFetcher.load(urlString: bad), "expected SSRF rejection for \(bad)")
        }
    }

    func testIPv6AddressesThatLeadToPrivateIPv4AreRejected() {
        func isPublic(_ address: String) -> Bool {
            var a = in6_addr()
            XCTAssertEqual(inet_pton(AF_INET6, address, &a), 1, address)
            return ImageFetcher.isPublicIPv6(withUnsafeBytes(of: a) { Array($0) })
        }
        for bad in ["::", "::1", "::10.0.0.1", "::ffff:127.0.0.1", "64:ff9b::192.168.1.1", "64:ff9b::7f00:1", "64:ff9b:1::1",
                    "2002:a00:1::1", "2002:7f00:1::", "2001::1", "100::1", "fd00::1", "fe80::1", "ff02::1", "2001:db8::1"] {
            XCTAssertFalse(isPublic(bad), bad)
        }
        // On a network without IPv4, every IPv4-only site has a 64:ff9b:: address.
        for good in ["64:ff9b::8.8.8.8", "2002:808:808::1", "2606:4700::6810:85e5", "2001:4860:4860::8888", "::ffff:8.8.8.8"] {
            XCTAssertTrue(isPublic(good), good)
        }
    }

    func testHugeDimensionsAreRejectedBeforeDecoding() throws {
        // An all-black 30000x30000 1-bit PNG is ~100 KB and would decode to 3.6 GB.
        func blank(_ w: UInt32, _ h: UInt32) throws -> Data {
            func be(_ v: UInt32) -> [UInt8] { withUnsafeBytes(of: v.bigEndian) { Array($0) } }
            func chunk(_ type: String, _ body: [UInt8]) -> [UInt8] {
                let tagged = Array(type.utf8) + body
                var crc: UInt32 = 0xFFFF_FFFF
                for b in tagged {
                    crc ^= UInt32(b)
                    for _ in 0..<8 { crc = (crc >> 1) ^ ((crc & 1) != 0 ? 0xEDB8_8320 : 0) }
                }
                return be(UInt32(body.count)) + tagged + be(~crc)
            }
            let raw = Int(h) * (Int(w + 7) / 8 + 1)
            let deflated = try (Data(count: raw) as NSData).compressed(using: .zlib) as Data
            let adler = UInt32(raw % 65_521) << 16 | 1
            return Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A] + chunk("IHDR", be(w) + be(h) + [1, 0, 0, 0, 0])
                        + chunk("IDAT", [0x78, 0x9C] + [UInt8](deflated) + be(adler)) + chunk("IEND", []))
        }
        for (w, h) in [(30_000, 30_000), (40_000, 10), (10, 40_000)] as [(UInt32, UInt32)] {
            let png = try blank(w, h)
            XCTAssertLessThan(png.count, 200_000)
            XCTAssertThrowsError(try ImageFetcher.decodeBase64(png.base64EncodedString())) {
                XCTAssertEqual($0 as? VisionImageError, .tooManyPixels(width: Int(w), height: Int(h)))
            }
        }
        // A 48 MP photo and a 63 MP panorama stay allowed
        XCTAssertEqual(try ImageInput(data: blank(8064, 6048)).pixelSize().width, 8064)
        XCTAssertEqual(try ImageInput(data: blank(16_382, 3_840)).pixelSize().width, 16_382)
    }

    func testRemoteImagesConnectToTheValidatedAddress() throws {
        let png = makeTestPNG(width: 40, height: 30, seed: 3)
        // `rebind.test` never resolves in DNS, so reaching the server proves the validated address was used as is.
        let ok = try OneShotHTTPServer(replies: [.init(status: "200 OK", headers: ["Content-Type": "image/png"], body: png)])
        let img = try ImageFetcher.fetchRemote(url: URL(string: "http://rebind.test:\(ok.port)/a.png?x=1")!) { _ in ["127.0.0.1"] }
        XCTAssertEqual(img.data, png)
        XCTAssertEqual(ok.requests.count, 1)
        XCTAssertTrue(ok.requests[0].hasPrefix("GET /a.png?x=1 "))
        XCTAssertTrue(ok.requests[0].contains("\r\nHost: rebind.test:\(ok.port)\r\n"), ok.requests[0])

        // An unreachable address falls through to the next one
        let second = try OneShotHTTPServer(replies: [.init(status: "200 OK", headers: [:], body: png)])
        XCTAssertEqual(try ImageFetcher.fetchRemote(url: URL(string: "http://rebind.test:\(second.port)/")!) { _ in
            ["::1", "127.0.0.1"] }.data, png)

        // Relative redirects keep the original host; every hop is resolved and checked again
        let hop = try OneShotHTTPServer(replies: [.init(status: "302 Found", headers: ["Location": "/b.png"], body: Data()),
                                                  .init(status: "200 OK", headers: [:], body: png)])
        var hosts: [String] = []
        _ = try ImageFetcher.fetchRemote(url: URL(string: "http://rebind.test:\(hop.port)/a")!) { hosts.append($0.host!); return ["127.0.0.1"] }
        XCTAssertEqual(hosts, ["rebind.test", "rebind.test"])
        XCTAssertTrue(hop.requests[1].hasPrefix("GET /b.png "))

        // A redirect to a private address is blocked before any request reaches it
        let inner = try OneShotHTTPServer(replies: [.init(status: "200 OK", headers: [:], body: png)])
        let outer = try OneShotHTTPServer(replies: [.init(status: "302 Found", headers: ["Location": "http://127.0.0.1:\(inner.port)/"], body: Data())])
        XCTAssertThrowsError(try ImageFetcher.fetchRemote(url: URL(string: "http://rebind.test:\(outer.port)/")!) {
            $0.host == "rebind.test" ? ["127.0.0.1"] : try ImageFetcher.publicAddresses($0)
        }) { guard case .blockedURL? = $0 as? VisionImageError else { return XCTFail("\($0)") } }
        XCTAssertTrue(inner.requests.isEmpty)

        // HTTP errors are reported, not retried against other addresses
        let missing = try OneShotHTTPServer(replies: [.init(status: "404 Not Found", headers: [:], body: Data("no".utf8))])
        XCTAssertThrowsError(try ImageFetcher.fetchRemote(url: URL(string: "http://rebind.test:\(missing.port)/")!) { _ in
            ["127.0.0.1", "127.0.0.1"] }) { XCTAssertEqual($0 as? VisionImageError, .fetchFailed("HTTP 404")) }
        XCTAssertEqual(missing.requests.count, 1)
    }

    func testPinnedRequestKeepsHostHeader() throws {
        let v6 = try ImageFetcher.pinnedRequest(URL(string: "http://example.com/a b.png".replacingOccurrences(of: " ", with: "%20"))!, address: "2606:4700::1")
        XCTAssertEqual(v6.url?.absoluteString, "http://[2606:4700::1]/a%20b.png")
        XCTAssertEqual(v6.value(forHTTPHeaderField: "Host"), "example.com")
        XCTAssertEqual(try ImageFetcher.publicAddresses(URL(string: "http://1.1.1.1/")!), ["1.1.1.1"])
    }

    // MARK: - Metal Vision Kernel Parity vs CPU Reference

    func testVisionMetalKernelsParity() throws {
        let ctx = try MetalContext.shared()
        var rng = SplitMix64(seed: 12345)
        func randFloats(_ n: Int, amp: Float = 0.5) -> [Float] {
            (0..<n).map { _ in Float(rng.uniform() * 2 - 1) * amp }
        }

        // 1. 2D Axial RoPE
        do {
            let ph = 3, pw = 5, N = ph * pw, H = 4, D = 64
            let (cosTab, sinTab) = PixtralVisionEncoder.buildRoPETables(patchH: ph, patchW: pw, headDim: D, theta: 10000)
            let qIn = randFloats(N * H * D)
            let kIn = randFloats(N * H * D)
            let qBuf = try ctx.makeBuffer(array: qIn)
            let kBuf = try ctx.makeBuffer(array: kIn)
            let cBuf = try ctx.makeBuffer(array: cosTab)
            let sBuf = try ctx.makeBuffer(array: sinTab)
            _ = try ctx.run { e in
                try e.visionRoPE2D(q: BufferRef(qBuf), k: BufferRef(kBuf), cosTab: BufferRef(cBuf), sinTab: BufferRef(sBuf),
                                   seqLen: N, nHeads: H, headDim: D)
            }
            let qGot = Array(UnsafeBufferPointer(start: qBuf.contents().assumingMemoryBound(to: Float.self), count: qIn.count))
            let kGot = Array(UnsafeBufferPointer(start: kBuf.contents().assumingMemoryBound(to: Float.self), count: kIn.count))
            let half = D / 2
            var maxDiff: Float = 0
            for row in 0..<N {
                for h in 0..<H {
                    let base = row * H * D + h * D
                    for j in 0..<half {
                        let c = cosTab[row * half + j], s = sinTab[row * half + j]
                        let q0 = qIn[base + j], q1 = qIn[base + j + half]
                        maxDiff = max(maxDiff, abs(qGot[base + j] - (q0 * c - q1 * s)))
                        maxDiff = max(maxDiff, abs(qGot[base + j + half] - (q1 * c + q0 * s)))
                        let k0 = kIn[base + j], k1 = kIn[base + j + half]
                        maxDiff = max(maxDiff, abs(kGot[base + j] - (k0 * c - k1 * s)))
                        maxDiff = max(maxDiff, abs(kGot[base + j + half] - (k1 * c + k0 * s)))
                    }
                }
            }
            XCTAssertLessThan(maxDiff, 1e-5, "visionRoPE2D maxDiff=\(maxDiff)")
        }

        // 2. Bidirectional attention: every head size, lengths that aren't multiples of 8, several key blocks and threadgroups
        for (N, H, D) in [(19, 4, 128), (133, 2, 128), (70, 2, 96), (65, 2, 64), (77, 2, 32)] {
            let scale = 1.0 / sqrtf(Float(D))
            let q = randFloats(N * H * D, amp: 0.4)
            let k = randFloats(N * H * D, amp: 0.4)
            let v = randFloats(N * H * D, amp: 0.4)
            let qB = try ctx.makeBuffer(array: q)
            let kB = try ctx.makeBuffer(array: k)
            let vB = try ctx.makeBuffer(array: v)
            let oB = try ctx.makeBuffer(length: N * H * D * 4)
            _ = try ctx.run { e in
                try e.visionSDPABidirectional(q: BufferRef(qB), k: BufferRef(kB), v: BufferRef(vB), out: BufferRef(oB),
                                              seqLen: N, nHeads: H, headDim: D, scale: scale)
            }
            let got = Array(UnsafeBufferPointer(start: oB.contents().assumingMemoryBound(to: Float.self), count: N * H * D))
            var maxDiff: Float = 0
            for h in 0..<H {
                for qi in 0..<N {
                    var scores = [Float](repeating: 0, count: N)
                    var mx: Float = -.infinity
                    for ki in 0..<N {
                        var dot: Float = 0
                        for d in 0..<D { dot += q[(qi * H + h) * D + d] * k[(ki * H + h) * D + d] }
                        let s = dot * scale
                        scores[ki] = s
                        mx = max(mx, s)
                    }
                    var sum: Float = 0
                    for ki in 0..<N { scores[ki] = expf(scores[ki] - mx); sum += scores[ki] }
                    for d in 0..<D {
                        var ref: Float = 0
                        for ki in 0..<N { ref += (scores[ki] / sum) * v[(ki * H + h) * D + d] }
                        maxDiff = max(maxDiff, abs(got[(qi * H + h) * D + d] - ref))
                    }
                }
            }
            XCTAssertLessThan(maxDiff, 1e-5, "visionSDPABidirectional N=\(N) D=\(D) maxDiff=\(maxDiff)")
        }

        // 3. SiLU * Up & GELU (tanh + erf)
        do {
            let n = 513
            let g = randFloats(n, amp: 2.0), u = randFloats(n, amp: 1.0)
            let gB = try ctx.makeBuffer(array: g), uB = try ctx.makeBuffer(array: u)
            let sB = try ctx.makeBuffer(length: n * 4), gtB = try ctx.makeBuffer(length: n * 4), geB = try ctx.makeBuffer(length: n * 4)
            _ = try ctx.run { e in
                try e.siluMul(gate: BufferRef(gB), up: BufferRef(uB), out: BufferRef(sB), count: n)
                try e.gelu(x: BufferRef(gB), out: BufferRef(gtB), count: n, tanhApproximate: true)
                try e.gelu(x: BufferRef(gB), out: BufferRef(geB), count: n, tanhApproximate: false)
            }
            let sGot = Array(UnsafeBufferPointer(start: sB.contents().assumingMemoryBound(to: Float.self), count: n))
            let gtGot = Array(UnsafeBufferPointer(start: gtB.contents().assumingMemoryBound(to: Float.self), count: n))
            let geGot = Array(UnsafeBufferPointer(start: geB.contents().assumingMemoryBound(to: Float.self), count: n))
            for i in 0..<n {
                let x = g[i]
                XCTAssertEqual(sGot[i], (x / (1 + expf(-x))) * u[i], accuracy: 1e-5)
                let gtRef = 0.5 * x * (1 + tanhf(sqrtf(2 / .pi) * (x + 0.044715 * x * x * x)))
                XCTAssertEqual(gtGot[i], gtRef, accuracy: 1e-5)
                let geRef = 0.5 * x * (1 + erff(x / sqrtf(2)))
                XCTAssertEqual(geGot[i], geRef, accuracy: 2e-5)
            }
        }

        // 4. PatchMerger unfold in (c, dy, dx) order + scatterVisionEmbeds
        do {
            let ph = 4, pw = 6, D = 32, s = 2
            let src = (0..<(ph * pw * D)).map(Float.init)
            let sB = try ctx.makeBuffer(array: src)
            let dB = try ctx.makeBuffer(length: (ph / s) * (pw / s) * D * s * s * 4)
            _ = try ctx.run { e in
                try e.visionPatchMergeUnfold(src: BufferRef(sB), dst: BufferRef(dB), patchH: ph, patchW: pw, dim: D, mergeSize: s)
            }
            let got = Array(UnsafeBufferPointer(start: dB.contents().assumingMemoryBound(to: Float.self),
                                                count: (ph / s) * (pw / s) * D * s * s))
            for mh in 0..<(ph / s) {
                for mw in 0..<(pw / s) {
                    let row = mh * (pw / s) + mw
                    for c in 0..<D {
                        for dy in 0..<s {
                            for dx in 0..<s {
                                let expected = Float(((mh * s + dy) * pw + (mw * s + dx)) * D + c)
                                let actual = got[row * (D * s * s) + c * (s * s) + dy * s + dx]
                                XCTAssertEqual(actual, expected)
                            }
                        }
                    }
                }
            }

            // scatterVisionEmbeds
            let rows = 5, dim = 32
            let hInit = [Float](repeating: -1, count: rows * dim)
            let vEmbs = (0..<(2 * dim)).map { Float($0 + 100) }
            let rowMap: [Int32] = [-1, 0, -1, 1, -1]
            let hB = try ctx.makeBuffer(array: hInit)
            let vB = try ctx.makeBuffer(array: vEmbs)
            let mB = try ctx.makeBuffer(array: rowMap)
            _ = try ctx.run { e in
                try e.scatterVisionEmbeds(h: BufferRef(hB), visionEmbeds: BufferRef(vB), rowMap: BufferRef(mB), rows: rows, dim: dim)
            }
            let hOut = Array(UnsafeBufferPointer(start: hB.contents().assumingMemoryBound(to: Float.self), count: rows * dim))
            for r in 0..<rows {
                for c in 0..<dim {
                    let exp: Float = rowMap[r] >= 0 ? vEmbs[Int(rowMap[r]) * dim + c] : -1
                    XCTAssertEqual(hOut[r * dim + c], exp)
                }
            }
        }
    }

    // MARK: - Synthetic End-to-End Multimodal + HotSession Media Isolation

    func testSyntheticMultimodalEngineAndPrefixCacheMediaIsolation() throws {
        let ctx = try MetalContext.shared()
        var cfg = MistralModelConfig.synthetic(pattern: "M-M*E", hidden: 256, vocab: 512, experts: 64, topK: 4, withMTP: true)
        cfg.vision = VisionConfig(hiddenSize: 64, intermediateSize: 128, numHiddenLayers: 2,
                                  numAttentionHeads: 2, headDim: 32, numChannels: 3, imageSize: 56, patchSize: 14)
        cfg.visionPreprocess = VisionPreprocessConfig(longestEdge: 56)
        cfg.spatialMergeSize = 2
        cfg.imageTokenId = 10
        cfg.imageBreakTokenId = 12
        cfg.imageEndTokenId = 13

        let store = try SyntheticCheckpoint.build(config: cfg, context: ctx, seed: 7)
        try SyntheticCheckpoint.addVision(to: store, config: cfg)

        var eo = EngineOptions()
        eo.maxContext = 512
        eo.prefillChunkRows = 32
        eo.contextGrowthStep = 128
        let engine = try MistralEngine(config: cfg, weights: store, options: eo, context: ctx)
        XCTAssertTrue(engine.supportsVision)

        // Two DIFFERENT 56x56 images that expand to the EXACT SAME token IDs!
        let imgA = ImageInput(data: makeTestPNG(width: 56, height: 56, seed: 1), mimeType: "image/png")
        let imgB = ImageInput(data: makeTestPNG(width: 56, height: 56, seed: 9), mimeType: "image/png")
        XCTAssertNotEqual(imgA.digest64, imgB.digest64)

        // Prompt: [1, 3, IMG, IMG, IMG_BREAK, IMG, IMG, IMG_END, 20, 21, 4]
        let baseTokens = [1, 3, 10, 10, 12, 10, 10, 13, 20, 21, 4]
        let imgPos = [2, 3, 5, 6]
        let promptA = MultimodalPrompt(tokens: baseTokens,
                                       images: [ScheduledImage(image: imgA, span: MediaSpan(position: 2, count: 6, digest: imgA.digest64),
                                                               mergedRows: 2, mergedCols: 2, tokenPositions: imgPos)])
        let promptB = MultimodalPrompt(tokens: baseTokens,
                                       images: [ScheduledImage(image: imgB, span: MediaSpan(position: 2, count: 6, digest: imgB.digest64),
                                                               mergedRows: 2, mergedCols: 2, tokenPositions: imgPos)])

        var opts = GenerationOptions(maxTokens: 6, temperature: 0, useMTP: true, stopOnEOS: false)
        opts.usePrefixCache = true

        // 1. Run with Image A
        let (toksA, telA) = try engine.generateTokens(prompt: promptA, options: opts)
        XCTAssertEqual(telA.imageCount, 1)
        XCTAssertEqual(telA.cachedPrefixTokens, 0)
        XCTAssertGreaterThan(telA.visionEncodeSeconds, 0)

        // 2. Follow-up turn with SAME Image A -> MUST hit live prefix cache and skip vision encode!
        let promptA2 = MultimodalPrompt(tokens: baseTokens + toksA + [3, 40, 41, 4], images: promptA.images)
        let (toksA2Hot, telA2Hot) = try engine.generateTokens(prompt: promptA2, options: opts)
        XCTAssertGreaterThan(telA2Hot.cachedPrefixTokens, 0)
        XCTAssertEqual(telA2Hot.prefixCacheSource, "live")
        XCTAssertEqual(telA2Hot.visionEncodeSeconds, 0, "cached image should not re-run vision encoder")

        // Verify hot follow-up matches cold follow-up bit-for-bit
        var coldOpts = opts
        coldOpts.usePrefixCache = false
        let (toksA2Cold, _) = try engine.generateTokens(prompt: promptA2, options: coldOpts)
        XCTAssertEqual(toksA2Hot, toksA2Cold, "cached multimodal prefix must match cold prefill exactly")

        // 3. Switch to DIFFERENT Image B with IDENTICAL token IDs -> MUST NOT cache-hit Image A!
        let (toksB, telB) = try engine.generateTokens(prompt: promptB, options: opts)
        XCTAssertEqual(telB.cachedPrefixTokens, 0, "different image with same token IDs must miss prefix cache")
        XCTAssertNotEqual(toksA, toksB, "different images must influence model output")

        // 4. `.m5session` v2 round-trip preserves mediaSpans
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("vision_test_\(UUID().uuidString).m5session").path
        defer { try? FileManager.default.removeItem(atPath: tmp) }
        try engine.saveSession(to: tmp)
        engine.reset()
        _ = try engine.loadSession(from: tmp)
        XCTAssertEqual(engine.liveMediaSpans, promptB.mediaSpans)

        // 5. Cancel while reading a prompt whose image ends before (offset 2) or crosses (offset 30) the first chunk
        for offset in [2, 30] {
            func prompt(_ image: ImageInput) -> MultimodalPrompt {
                let text = (0..<80).map { 20 + $0 * 7 % 400 }
                let span = MediaSpan(position: offset, count: 6, digest: image.digest64)
                return MultimodalPrompt(
                    tokens: Array(text[..<offset]) + baseTokens[2..<8] + text[offset...],
                    images: [ScheduledImage(image: image, span: span, mergedRows: 2, mergedCols: 2,
                                            tokenPositions: imgPos.map { $0 - 2 + offset })])
            }
            func cancelAfterOneChunk() throws -> Int {
                engine.reset()
                engine.sessionPool.removeAll()
                _ = try engine.generateTokens(prompt: prompt(imgA), options: opts, isCancelled: { engine.position >= 32 })
                return engine.liveTokens.count
            }
            XCTAssertEqual(try cancelAfterOneChunk(), 32, "half an image is kept too")
            XCTAssertEqual(engine.liveMediaSpans, prompt(imgA).mediaSpans)
            let (resumed, telResumed) = try engine.generateTokens(prompt: prompt(imgA), options: opts)
            XCTAssertEqual(telResumed.cachedPrefixTokens, 32)
            XCTAssertEqual(resumed, try engine.generateTokens(prompt: prompt(imgA), options: coldOpts).tokens)
            _ = try cancelAfterOneChunk()
            let (_, telOther) = try engine.generateTokens(prompt: prompt(imgB), options: opts)
            XCTAssertEqual(telOther.cachedPrefixTokens, 0, "another image can't reuse it")
        }

        // Stopped while an image is encoded: the state before it stays, and the same image goes on where it was
        let encoder = try XCTUnwrap(engine.visionEncoder)
        for (next, layers) in [(imgA, 1), (imgB, 2)] {
            engine.reset()
            engine.sessionPool.removeAll()
            encoder.clearCache()
            _ = try engine.generateTokens(prompt: baseTokens[..<2] + [30, 31], options: opts)
            let before = engine.liveTokens, rest = [10, 10, 12, 10, 10, 13, 20, 21, 4]
            func prompt(_ image: ImageInput) -> MultimodalPrompt {
                MultimodalPrompt(tokens: before + rest,
                                 images: [ScheduledImage(image: image, span: MediaSpan(position: before.count, count: 6, digest: image.digest64),
                                                         mergedRows: 2, mergedCols: 2, tokenPositions: [0, 1, 3, 4].map { $0 + before.count })])
            }
            let start = encoder.layersRun
            let (none, stopped) = try engine.generateTokens(prompt: prompt(imgA), options: opts, isCancelled: { encoder.layersRun > start })
            XCTAssertEqual(none, [])
            XCTAssertEqual(encoder.layersRun, start + 1)
            XCTAssertEqual(stopped.cachedPrefixTokens, before.count)
            XCTAssertEqual(engine.liveTokens, before)
            let (tokens, t) = try engine.generateTokens(prompt: prompt(next), options: opts)
            XCTAssertEqual(t.cachedPrefixTokens, before.count)
            XCTAssertEqual(encoder.layersRun, start + 1 + layers, "only the same image can go on")
            encoder.clearCache()
            XCTAssertEqual(tokens, try engine.generateTokens(prompt: prompt(next), options: coldOpts).tokens)
        }

        // 6. A long conversation makes room for the encoder and continues as if nothing happened
        func turns(limited: Bool) throws -> [Int] {
            engine.reset()
            engine.sessionPool.removeAll()
            engine.visionEncoder?.clearCache()
            engine.gpuMemoryLimit = .max
            let text = (0..<340).map { 20 + $0 * 7 % 400 }
            let first = try engine.generateTokens(prompt: text, options: opts).tokens
            XCTAssertGreaterThan(engine.contextCapacity, 128)
            let start = text.count + first.count
            let next = MultimodalPrompt(tokens: text + first + baseTokens[2...],
                                        images: [ScheduledImage(image: imgA, span: MediaSpan(position: start, count: 6, digest: imgA.digest64),
                                                                mergedRows: 2, mergedCols: 2, tokenPositions: imgPos.map { $0 - 2 + start })])
            // The caches fit beside the reserve for replies, but the encoder needs more than that.
            if limited { engine.gpuMemoryLimit = ctx.device.currentAllocatedSize + (384 << 20) }
            var smallest = Int.max
            let (tokens, t) = try engine.generateTokens(prompt: next, options: opts, isCancelled: {
                smallest = min(smallest, engine.contextCapacity)
                return false
            })
            XCTAssertEqual(smallest, limited ? 128 : engine.contextCapacity)
            XCTAssertGreaterThan(t.visionEncodeSeconds, 0)
            XCTAssertGreaterThanOrEqual(t.cachedPrefixTokens, start - 1)
            XCTAssertEqual(engine.liveTokens.count, next.tokens.count + tokens.count - 1)
            engine.gpuMemoryLimit = .max
            return tokens
        }
        XCTAssertEqual(try turns(limited: true), try turns(limited: false))
    }

    /// Needs the real vision weights, but not the language model.
    func testTheEncoderStaysWithinItsEstimate() throws {
        guard FileManager.default.fileExists(atPath: realModelDir + "/config.json") else {
            throw XCTSkip("real Nano checkpoint not present")
        }
        let ctx = try MetalContext.shared(), cfg = try MistralModelConfig.load(path: realModelDir)
        let enc = try XCTUnwrap(PixtralVisionEncoder(config: cfg, source: .safetensors(try SafetensorsReader(path: realModelDir)), context: ctx))
        final class Peak: @unchecked Sendable { var bytes = 0, done = false }
        let device = ctx.device
        _ = try enc.encode(image: ImageInput(data: makeTestPNG(width: 28, height: 28), mimeType: "image/png"))   // compiles the kernels
        for (width, height) in [(28, 28), (448, 448), (1000, 640), (1540, 1540)] {
            let image = ImageInput(data: makeTestPNG(width: width, height: height, seed: 1), mimeType: "image/png")
            let before = device.currentAllocatedSize, peak = Peak()
            let sampler = Thread { while !peak.done { peak.bytes = max(peak.bytes, device.currentAllocatedSize); usleep(500) } }
            sampler.start()
            defer { peak.done = true }
            let out = try enc.encode(image: image)
            let used = peak.bytes - before, left = device.currentAllocatedSize - before, estimate = enc.workingBytes(tokens: out.tokenCount)
            print(String(format: "%dx%d: %.2f s, peak %.3f GiB, estimate %.3f GiB", width, height, out.encodeSeconds,
                         Double(used) / 1_073_741_824, Double(estimate) / 1_073_741_824))
            XCTAssertLessThanOrEqual(used, estimate, "\(width)x\(height)")
            XCTAssertGreaterThan(used, estimate / 2, "\(width)x\(height)")
            XCTAssertLessThan(left, 1 << 20, "\(width)x\(height): the engine counts on this memory for the next image")
        }
    }

    /// The engine makes room for the largest image only, so each one has to free its buffers before the next.
    func testEachImageFreesItsBuffers() throws {
        let ctx = try MetalContext.shared()
        var cfg = MistralModelConfig.synthetic(pattern: "M-", hidden: 256, vocab: 512, experts: 64, topK: 4)
        cfg.vision = VisionConfig(hiddenSize: 64, intermediateSize: 128, numHiddenLayers: 2,
                                  numAttentionHeads: 2, headDim: 32, numChannels: 3, imageSize: 560, patchSize: 14)
        cfg.visionPreprocess = VisionPreprocessConfig(longestEdge: 560)
        cfg.spatialMergeSize = 2
        let store = try SyntheticCheckpoint.build(config: cfg, context: ctx, seed: 7)
        try SyntheticCheckpoint.addVision(to: store, config: cfg)
        let enc = try XCTUnwrap(PixtralVisionEncoder(config: cfg, source: .store(store), context: ctx))
        func encode(_ seed: UInt8) throws {
            _ = try enc.encode(image: ImageInput(data: makeTestPNG(width: 560, height: 560, seed: seed), mimeType: "image/png"))
        }
        try encode(0)
        let before = ctx.device.currentAllocatedSize
        for seed in 1...4 { try encode(UInt8(seed)) }
        XCTAssertLessThan(ctx.device.currentAllocatedSize - before, 1 << 20)
    }

    // MARK: - Real Nano Pixtral Numerical Parity vs MLX Reference

    func testRealNanoVisionMatchesMLXReference() throws {
        guard FileManager.default.fileExists(atPath: realModelDir + "/config.json") else {
            throw XCTSkip("real Nano checkpoint not present")
        }
        // Ground-truth first 6 values of row 0 produced by MLX on the exact 56x56 normalized ramp
        let expectedRow0First6: [Float] = [
            -0.03624, 0.08485, -0.12563, -0.09899, -0.06281, -0.06439,
        ]
        let ctx = try MetalContext.shared()
        let cfg = try MistralModelConfig.load(path: realModelDir)
        let reader = try SafetensorsReader(path: realModelDir)
        let enc = try XCTUnwrap(PixtralVisionEncoder(config: cfg, source: .safetensors(reader), context: ctx))

        // Deterministic 56x56 normalized ramp (4x4 patches -> 2x2 = 4 merged tokens)
        let H = 56, W = 56
        let mean: [Float] = [0.48145466, 0.4578275, 0.40821073]
        let std: [Float] = [0.26862954, 0.26130258, 0.27577711]
        var hwc = [Float](repeating: 0, count: H * W * 3)
        for y in 0..<H {
            for x in 0..<W {
                let fx = Float(x) / Float(W), fy = Float(y) / Float(H)
                let i = (y * W + x) * 3
                hwc[i]     = (fx - mean[0]) / std[0]
                hwc[i + 1] = (fy - mean[1]) / std[1]
                hwc[i + 2] = (0.5 * (fx + fy) - mean[2]) / std[2]
            }
        }
        let proc = PixtralImageProcessor.packPreNormalized(hwc: hwc, height: H, width: W,
                                                           patchSize: cfg.vision!.patchSize,
                                                           spatialMergeSize: cfg.spatialMergeSize)
        let out = try enc.encode(processed: proc)
        XCTAssertEqual(out.mergedRows, 2)
        XCTAssertEqual(out.mergedCols, 2)
        XCTAssertEqual(out.embeddings.count, 4 * 3072)
        for i in 0..<expectedRow0First6.count {
            XCTAssertEqual(out.embeddings[i], expectedRow0First6[i], accuracy: 1e-4, "row0[\(i)] mismatch")
        }
        let sum = out.embeddings.reduce(0.0) { $0 + Double($1) }
        let meanVal = sum / Double(out.embeddings.count)
        let variance = out.embeddings.reduce(0.0) { $0 + pow(Double($1) - meanVal, 2) } / Double(out.embeddings.count)
        XCTAssertEqual(meanVal, -0.00389, accuracy: 1e-4)
        XCTAssertEqual(sqrt(variance), 0.09327, accuracy: 1e-4)
    }

    func testSidecarVisionLoadingAndZeroIdleMmap() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("sidecar_vision_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        func writeMinimalSafetensors(_ url: URL, tensorName: String, values: [UInt16], shape: [Int]) throws {
            let nbytes = values.count * 2
            let hdrObj: [String: Any] = [
                tensorName: ["dtype": "BF16", "shape": shape, "data_offsets": [0, nbytes]],
            ]
            let hdrBytes = try JSONSerialization.data(withJSONObject: hdrObj)
            var out = Data()
            var hlen = UInt64(hdrBytes.count).littleEndian
            withUnsafeBytes(of: &hlen) { out.append(contentsOf: $0) }
            out.append(hdrBytes)
            values.withUnsafeBytes { out.append(contentsOf: $0) }
            try out.write(to: url)
        }

        // 1. Flat text-only checkpoint (like Flash oQh2 before attaching vision)
        let cfgJSON = """
        {"model_type":"mistral_large5","hidden_size":5632,"num_hidden_layers":2,"hybrid_layer_pattern":"M-M-"}
        """
        try Data(cfgJSON.utf8).write(to: dir.appendingPathComponent("config.json"))
        try writeMinimalSafetensors(dir.appendingPathComponent("trunk-01.safetensors"),
                                    tensorName: "model.norm.weight", values: [UInt16](repeating: 0x3F80, count: 4), shape: [4])
        let idxJSON = """
        {"metadata":{"total_size":8},"weight_map":{"model.norm.weight":"trunk-01.safetensors"}}
        """
        try Data(idxJSON.utf8).write(to: dir.appendingPathComponent("model.safetensors.index.json"))

        XCTAssertFalse(MistralModelConfig.directorySupportsVision(dir.path))
        let cfgBefore = try MistralModelConfig.load(path: dir.path)
        XCTAssertNil(cfgBefore.vision)
        let readerBefore = try SafetensorsReader(path: dir.path)
        XCTAssertTrue(readerBefore.visionTensors.isEmpty)

        // 2. Drop sidecar `vision_config.json` + `vision.safetensors` alongside untouched `config.json` / index
        let vCfgJSON = """
        {
          "vision_config": {
            "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 30,
            "num_attention_heads": 16, "head_dim": 128, "image_size": 1540, "patch_size": 14, "rope_theta": 10000.0
          },
          "spatial_merge_size": 2, "image_token_index": 10, "image_break_token_id": 12, "image_end_token_id": 13,
          "projector_gelu_tanh_approximate": true, "add_pre_mm_projector_layer_norm": true, "adapter_bias": false
        }
        """
        try Data(vCfgJSON.utf8).write(to: dir.appendingPathComponent("vision_config.json"))
        try writeMinimalSafetensors(dir.appendingPathComponent("vision.safetensors"),
                                    tensorName: "vision_tower.ln_pre.weight", values: [UInt16](repeating: 0x3F80, count: 8), shape: [8])

        XCTAssertTrue(MistralModelConfig.directorySupportsVision(dir.path))
        let cfgAfter = try MistralModelConfig.load(path: dir.path)
        XCTAssertEqual(cfgAfter.vision?.hiddenSize, 2048)
        XCTAssertEqual(cfgAfter.vision?.numHiddenLayers, 30)
        XCTAssertEqual(cfgAfter.hiddenSize, 5632)

        let readerAfter = try SafetensorsReader(path: dir.path)
        XCTAssertNotNil(readerAfter.visionInfo("vision_tower.ln_pre.weight"))
        XCTAssertNil(readerAfter.shards["vision.safetensors"], "sidecar vision file must not remain mmapped at idle")
        let vals = try readerAfter.readVisionFloats("vision_tower.ln_pre.weight")
        XCTAssertEqual(vals, [Float](repeating: 1.0, count: 8))
    }
}

/// Minimal loopback HTTP/1.1 server: answers one connection per reply, in order, and records the raw request heads.
private final class OneShotHTTPServer: @unchecked Sendable {
    struct Reply { var status: String; var headers: [String: String]; var body: Data }
    let port: Int
    private let fd: Int32
    private let lock = NSLock()
    private var heads: [String] = []
    var requests: [String] { lock.withLock { heads } }

    init(replies: [Reply]) throws {
        let s = socket(AF_INET, SOCK_STREAM, 0)
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let ok = withUnsafeMutablePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { p in
                bind(s, p, len) == 0 && listen(s, 8) == 0 && getsockname(s, p, &len) == 0
            }
        }
        guard s >= 0, ok else { throw VisionImageError.fetchFailed("test server: \(String(cString: strerror(errno)))") }
        fd = s
        port = Int(UInt16(bigEndian: addr.sin_port))
        Thread.detachNewThread { [weak self] in
            for r in replies {
                let c = accept(s, nil, nil)
                guard c >= 0 else { return }
                var head = Data(), buf = [UInt8](repeating: 0, count: 4096)
                while head.range(of: Data("\r\n\r\n".utf8)) == nil {
                    let n = read(c, &buf, buf.count)
                    guard n > 0 else { break }
                    head.append(contentsOf: buf[0..<n])
                }
                self?.lock.withLock { self?.heads.append(String(decoding: head, as: UTF8.self)) }
                let fields = r.headers.map { "\($0): \($1)\r\n" }.joined()
                let out = Data("HTTP/1.1 \(r.status)\r\n\(fields)Content-Length: \(r.body.count)\r\nConnection: close\r\n\r\n".utf8) + r.body
                out.withUnsafeBytes { _ = write(c, $0.baseAddress!, $0.count) }
                close(c)
            }
        }
    }

    deinit { shutdown(fd, SHUT_RDWR); close(fd) }
}
