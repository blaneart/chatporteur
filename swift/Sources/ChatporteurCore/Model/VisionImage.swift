import CoreGraphics
import CryptoKit
import Darwin
import Foundation
import ImageIO

// MARK: - Vision image errors

public enum VisionImageError: Error, LocalizedError, CustomStringConvertible, Equatable {
    case invalidData(String)
    case unsupportedSource(String)
    case blockedURL(String)
    case fetchFailed(String)
    case tooLarge(Int)
    case tooManyPixels(width: Int, height: Int)
    case visionUnsupported

    public var description: String {
        switch self {
        case .invalidData(let s): return "invalid image: \(s)"
        case .unsupportedSource(let s): return "unsupported image source: \(s)"
        case .blockedURL(let s): return "blocked image URL: \(s)"
        case .fetchFailed(let s): return "failed to fetch image: \(s)"
        case .tooLarge(let n): return "image exceeds size limit (\(n) bytes)"
        case .tooManyPixels(let w, let h):
            return "image dimensions are too large (\(w)x\(h); the limit is \(ImageInput.maxPixels / 1_000_000) megapixels "
                + "and \(ImageInput.maxEdge) pixels per side)"
        case .visionUnsupported: return "the loaded model does not support image inputs"
        }
    }

    public var errorDescription: String? { description }
}

// MARK: - Image input

/// A raw encoded image (PNG, JPEG, WebP, HEIC, GIF, TIFF) with content-addressed digest for caching.
public struct ImageInput: Sendable, Equatable, Hashable {
    public let data: Data
    public let mimeType: String?
    public let sha256Hex: String
    public let digest64: UInt64

    public init(data: Data, mimeType: String? = nil) {
        self.data = data
        self.mimeType = mimeType
        let hash = SHA256.hash(data: data)
        var hex = ""
        hex.reserveCapacity(64)
        var d64: UInt64 = 0
        for (idx, b) in hash.enumerated() {
            let hi = b >> 4, lo = b & 0xF
            hex.append(Self.hexChars[Int(hi)])
            hex.append(Self.hexChars[Int(lo)])
            if idx < 8 { d64 = (d64 << 8) | UInt64(b) }
        }
        self.sha256Hex = hex
        self.digest64 = d64
    }

    public init(filePath: String) throws {
        let url = URL(fileURLWithPath: filePath)
        let data = try Data(contentsOf: url)
        self.init(data: data, mimeType: Self.mimeType(forPathExtension: url.pathExtension))
    }

    private static let hexChars: [Character] = Array("0123456789abcdef")

    public static func mimeType(forPathExtension ext: String) -> String? {
        switch ext.lowercased() {
        case "png": return "image/png"
        case "jpg", "jpeg": return "image/jpeg"
        case "webp": return "image/webp"
        case "gif": return "image/gif"
        case "heic", "heif": return "image/heic"
        case "tif", "tiff": return "image/tiff"
        case "bmp": return "image/bmp"
        default: return nil
        }
    }

    public static func mimeType(forImageData data: Data) -> String {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil),
              let uti = CGImageSourceGetType(src) as String? else {
            return "image/png"
        }
        switch uti {
        case "public.png": return "image/png"
        case "public.jpeg": return "image/jpeg"
        case "org.webmproject.webp": return "image/webp"
        case "com.compuserve.gif": return "image/gif"
        case "public.heic", "public.heif": return "image/heic"
        case "public.tiff": return "image/tiff"
        default: return "image/png"
        }
    }

    /// Decoding holds the whole image as RGBA before resizing it, and a tiny file can declare huge dimensions.
    public static let maxPixels = 100_000_000
    public static let maxEdge = 32_768

    static func checkDimensions(width: Int, height: Int) throws {
        guard width <= maxEdge, height <= maxEdge, width * height <= maxPixels else {
            throw VisionImageError.tooManyPixels(width: width, height: height)
        }
    }

    /// Fast header-only oriented pixel dimensions (does not decode pixel data). Throws for images too large to decode.
    public func pixelSize() throws -> (width: Int, height: Int) {
        guard !data.isEmpty else { throw VisionImageError.invalidData("empty image data") }
        guard let src = CGImageSourceCreateWithData(data as CFData, nil) else {
            throw VisionImageError.invalidData("unrecognized image format")
        }
        if let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
           let w = props[kCGImagePropertyPixelWidth] as? Int,
           let h = props[kCGImagePropertyPixelHeight] as? Int,
           w > 0, h > 0 {
            try Self.checkDimensions(width: w, height: h)
            let orient = (props[kCGImagePropertyOrientation] as? Int) ?? 1
            // EXIF orientations 5..8 transpose width and height.
            if (5...8).contains(orient) { return (h, w) }
            return (w, h)
        }
        guard let cg = CGImageSourceCreateImageAtIndex(src, 0, nil), cg.width > 0, cg.height > 0 else {
            throw VisionImageError.invalidData("could not decode image dimensions")
        }
        try Self.checkDimensions(width: cg.width, height: cg.height)
        return (cg.width, cg.height)
    }

    public static func == (lhs: ImageInput, rhs: ImageInput) -> Bool {
        lhs.sha256Hex == rhs.sha256Hex && lhs.data.count == rhs.data.count
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(sha256Hex)
        hasher.combine(data.count)
    }
}

// MARK: - Hardened data-URI / URL image fetcher

/// Decodes base64 / data URIs and fetches remote `http(s)://` images with SSRF protection
/// (blocks loopback, private RFC1918, link-local, CGNAT, ULA, and multicast targets across redirects).
public enum ImageFetcher {
    public static let maxImageBytes = 20 * 1024 * 1024 // 20 MiB
    public static let timeoutSeconds: TimeInterval = 15

    /// Decode an OpenAI `image_url` string (`data:image/...;base64,...` or `https://...` / `http://...`).
    public static func load(urlString: String) throws -> ImageInput {
        let trimmed = urlString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw VisionImageError.invalidData("empty image URL") }
        if trimmed.lowercased().hasPrefix("data:") {
            return try decodeDataURI(trimmed)
        }
        guard let url = URL(string: trimmed),
              let scheme = url.scheme?.lowercased(),
              scheme == "https" || scheme == "http" else {
            throw VisionImageError.unsupportedSource("expected data: URI or http(s):// URL")
        }
        return try fetchRemote(url: url)
    }

    /// Decode raw base64 payload (Anthropic `source.type == "base64"`).
    public static func decodeBase64(_ base64: String, mediaType: String? = nil) throws -> ImageInput {
        let cleaned = base64.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { throw VisionImageError.invalidData("empty base64 image payload") }
        // Quick upper-bound check before allocating decoded bytes
        if cleaned.utf8.count > (maxImageBytes * 4 / 3) + 1024 {
            throw VisionImageError.tooLarge(cleaned.utf8.count * 3 / 4)
        }
        guard let data = Data(base64Encoded: cleaned, options: .ignoreUnknownCharacters), !data.isEmpty else {
            throw VisionImageError.invalidData("malformed base64 image data")
        }
        guard data.count <= maxImageBytes else { throw VisionImageError.tooLarge(data.count) }
        let input = ImageInput(data: data, mimeType: mediaType)
        _ = try input.pixelSize()
        return input
    }

    public static func decodeDataURI(_ uri: String) throws -> ImageInput {
        // Format: data:[<mediatype>][;base64],<data>
        guard let comma = uri.firstIndex(of: ",") else {
            throw VisionImageError.invalidData("malformed data URI (missing comma)")
        }
        let meta = String(uri[uri.index(uri.startIndex, offsetBy: 5)..<comma])
        let payload = String(uri[uri.index(after: comma)...])
        let parts = meta.split(separator: ";").map { String($0).trimmingCharacters(in: .whitespaces).lowercased() }
        guard parts.contains("base64") else {
            throw VisionImageError.unsupportedSource("only base64 data URIs are supported")
        }
        let mime = parts.first.flatMap { $0.contains("/") ? $0 : nil }
        return try decodeBase64(payload, mediaType: mime)
    }

    /// Validate that every DNS address for `url.host` is a globally routable public IP (SSRF guard).
    public static func validatePublicHost(_ url: URL) throws { _ = try publicAddresses(url) }

    /// Numeric addresses of `url.host`, IPv4 first. Throws unless every one is a globally routable public IP.
    static func publicAddresses(_ url: URL) throws -> [String] {
        guard let scheme = url.scheme?.lowercased(), scheme == "https" || scheme == "http" else {
            throw VisionImageError.blockedURL("unsupported scheme")
        }
        guard let host = url.host?.trimmingCharacters(in: .whitespacesAndNewlines), !host.isEmpty else {
            throw VisionImageError.blockedURL("missing host")
        }
        let lower = host.lowercased()
        if lower == "localhost" || lower.hasSuffix(".localhost") || lower.hasSuffix(".local") || lower.hasSuffix(".internal") {
            throw VisionImageError.blockedURL("local host \(host) is not allowed")
        }
        var hints = addrinfo()
        hints.ai_socktype = SOCK_STREAM
        hints.ai_family = AF_UNSPEC
        var res: UnsafeMutablePointer<addrinfo>?
        let rc = getaddrinfo(host, nil, &hints, &res)
        guard rc == 0, let head = res else {
            throw VisionImageError.fetchFailed("DNS lookup failed for \(host)")
        }
        defer { freeaddrinfo(head) }
        var cur: UnsafeMutablePointer<addrinfo>? = head
        var v4: [String] = [], v6: [String] = []
        while let node = cur {
            if let sa = node.pointee.ai_addr {
                if !isPublicAddress(sa) {
                    throw VisionImageError.blockedURL("host \(host) resolves to a non-public IP address")
                }
                var name = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                if getnameinfo(sa, node.pointee.ai_addrlen, &name, socklen_t(name.count), nil, 0, NI_NUMERICHOST) == 0 {
                    let address = String(cString: name)
                    if node.pointee.ai_family == AF_INET { v4.append(address) } else { v6.append(address) }
                }
            }
            cur = node.pointee.ai_next
        }
        guard !(v4 + v6).isEmpty else { throw VisionImageError.fetchFailed("no addresses resolved for \(host)") }
        return v4 + v6
    }

    /// True iff `sa` is a public routable IPv4 or IPv6 address (rejects loopback, RFC1918, link-local, CGNAT, ULA, multicast).
    static func isPublicAddress(_ sa: UnsafePointer<sockaddr>) -> Bool {
        switch Int32(sa.pointee.sa_family) {
        case AF_INET:
            let sin = sa.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee }
            return isPublicIPv4(UInt32(bigEndian: sin.sin_addr.s_addr))
        case AF_INET6:
            let sin6 = sa.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { $0.pointee }
            let bytes = withUnsafeBytes(of: sin6.sin6_addr) { Array($0) }
            guard bytes.count == 16 else { return false }
            return isPublicIPv6(bytes)
        default:
            return false
        }
    }

    static func isPublicIPv4(_ ip: UInt32) -> Bool {
        let a = (ip >> 24) & 0xFF
        let b = (ip >> 16) & 0xFF
        let c = (ip >> 8) & 0xFF
        if a == 0 { return false }                             // 0.0.0.0/8 unspecified
        if a == 10 { return false }                            // 10.0.0.0/8 RFC1918
        if a == 100 && (b >= 64 && b <= 127) { return false }  // 100.64.0.0/10 CGNAT
        if a == 127 { return false }                           // 127.0.0.0/8 loopback
        if a == 169 && b == 254 { return false }               // 169.254.0.0/16 link-local / cloud metadata
        if a == 172 && (b >= 16 && b <= 31) { return false }   // 172.16.0.0/12 RFC1918
        if a == 192 && b == 0 && c == 0 { return false }       // 192.0.0.0/24 IETF protocol
        if a == 192 && b == 0 && c == 2 { return false }       // 192.0.2.0/24 TEST-NET-1
        if a == 192 && b == 168 { return false }               // 192.168.0.0/16 RFC1918
        if a == 198 && (b == 18 || b == 19) { return false }   // 198.18.0.0/15 benchmark
        if a == 198 && b == 51 && c == 100 { return false }    // 198.51.100.0/24 TEST-NET-2
        if a == 203 && b == 0 && c == 113 { return false }     // 203.0.113.0/24 TEST-NET-3
        if a >= 224 { return false }                           // 224.0.0.0/4 multicast + reserved + broadcast
        return true
    }

    static func isPublicIPv6(_ b: [UInt8]) -> Bool {
        if b.allSatisfy({ $0 == 0 }) { return false }                                      // :: unspecified
        if b[0..<15].allSatisfy({ $0 == 0 }) && b[15] == 1 { return false }                // ::1 loopback
        // IPv4-mapped ::ffff:a.b.c.d
        if b[0..<10].allSatisfy({ $0 == 0 }) && b[10] == 0xFF && b[11] == 0xFF {
            let v4 = (UInt32(b[12]) << 24) | (UInt32(b[13]) << 16) | (UInt32(b[14]) << 8) | UInt32(b[15])
            return isPublicIPv4(v4)
        }
        // Networks without IPv4 reach it through these, so judge the IPv4 address inside: NAT64 64:ff9b::/96 and 6to4 2002::/16.
        if b[0..<12].elementsEqual([0x00, 0x64, 0xFF, 0x9B, 0, 0, 0, 0, 0, 0, 0, 0]) {
            return isPublicIPv4(b[12..<16].reduce(0) { $0 << 8 | UInt32($1) })
        }
        if b[0] == 0x20 && b[1] == 0x02 { return isPublicIPv4(b[2..<6].reduce(0) { $0 << 8 | UInt32($1) }) }
        if b[0..<12].allSatisfy({ $0 == 0 }) { return false }                              // ::/96 deprecated IPv4-compatible
        if b[0..<6].elementsEqual([0x00, 0x64, 0xFF, 0x9B, 0x00, 0x01]) { return false }   // 64:ff9b:1::/48 local NAT64
        if b[0..<8].elementsEqual([0x01, 0, 0, 0, 0, 0, 0, 0]) { return false }            // 100::/64 discard-only
        if b[0..<4].elementsEqual([0x20, 0x01, 0, 0]) { return false }                     // 2001::/32 Teredo
        if (b[0] & 0xFE) == 0xFC { return false }                                          // fc00::/7 ULA
        if b[0] == 0xFE && (b[1] & 0xC0) == 0x80 { return false }                          // fe80::/10 link-local
        if b[0] == 0xFE && (b[1] & 0xC0) == 0xC0 { return false }                          // fec0::/10 deprecated site-local
        if b[0] == 0xFF { return false }                                                   // ff00::/8 multicast
        if b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x0D && b[3] == 0xB8 { return false }   // 2001:db8::/32 documentation
        return true
    }

    private final class SafeFetchDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        let maxBytes: Int
        let sema = DispatchSemaphore(value: 0)
        var data = Data()
        var mimeType: String?
        /// `Location` of a redirect response. Never followed here: `fetchRemote` validates each hop first.
        var redirect: String?
        var fetchError: Error?
        var responded = false

        init(maxBytes: Int) { self.maxBytes = maxBytes }

        func urlSession(_ session: URLSession, task: URLSessionTask,
                        willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest,
                        completionHandler: @escaping (URLRequest?) -> Void) {
            completionHandler(nil)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask,
                        didReceive response: URLResponse,
                        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
            responded = true
            if let http = response as? HTTPURLResponse {
                mimeType = http.mimeType
                if (300..<400).contains(http.statusCode), let location = http.value(forHTTPHeaderField: "Location") {
                    redirect = location
                    completionHandler(.cancel)
                    return
                }
                if http.statusCode < 200 || http.statusCode >= 300 {
                    fetchError = VisionImageError.fetchFailed("HTTP \(http.statusCode)")
                    completionHandler(.cancel)
                    return
                }
                if http.expectedContentLength > Int64(maxBytes) {
                    fetchError = VisionImageError.tooLarge(Int(http.expectedContentLength))
                    completionHandler(.cancel)
                    return
                }
            }
            completionHandler(.allow)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive chunk: Data) {
            if data.count + chunk.count > maxBytes {
                fetchError = VisionImageError.tooLarge(data.count + chunk.count)
                dataTask.cancel()
                return
            }
            data.append(chunk)
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            if fetchError == nil, redirect == nil, let error {
                fetchError = VisionImageError.fetchFailed(error.localizedDescription)
            }
            sema.signal()
        }
    }

    static let maxRedirects = 5
    static let attemptSeconds: TimeInterval = 4

    /// Fetch an image, validating every hop. `resolve` returns the checked addresses of a host (replaced only by tests).
    static func fetchRemote(url: URL, resolve: (URL) throws -> [String] = publicAddresses) throws -> ImageInput {
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        var current = url
        for _ in 0...maxRedirects {
            let response = try get(current, addresses: try resolve(current), deadline: deadline)
            if let location = response.redirect {
                guard let next = URL(string: location, relativeTo: current)?.absoluteURL else {
                    throw VisionImageError.blockedURL("invalid redirect target")
                }
                current = next
                continue
            }
            guard !response.data.isEmpty else { throw VisionImageError.invalidData("empty response body") }
            let input = ImageInput(data: response.data, mimeType: response.mimeType)
            _ = try input.pixelSize()
            return input
        }
        throw VisionImageError.fetchFailed("too many redirects")
    }

    /// One request, no redirects. Plain `http` connects to the validated address itself: `URLSession` would otherwise
    /// look the host up again, and a hostile DNS server could then answer with a private address. `https` keeps the host
    /// name, because a server at a rebound address can't present a certificate for it.
    private static func get(_ url: URL, addresses: [String], deadline: Date) throws -> SafeFetchDelegate {
        guard url.scheme?.lowercased() == "http" else { return try send(URLRequest(url: url), deadline: deadline) }
        var failure: Error = VisionImageError.fetchFailed("no addresses resolved for \(url.host ?? "host")")
        for (i, address) in addresses.enumerated() {
            // Leave time for the host's other addresses when this one doesn't answer.
            let cutoff = i == addresses.count - 1 ? deadline : min(deadline, Date().addingTimeInterval(attemptSeconds))
            do {
                return try send(try pinnedRequest(url, address: address), deadline: cutoff)
            } catch let e as ConnectionFailure {
                failure = e.underlying
            }
        }
        throw failure
    }

    /// `url` with its host replaced by `address`, and the original host in the `Host` header.
    static func pinnedRequest(_ url: URL, address: String) throws -> URLRequest {
        guard var parts = URLComponents(url: url, resolvingAgainstBaseURL: true), let host = parts.percentEncodedHost else {
            throw VisionImageError.blockedURL("missing host")
        }
        parts.percentEncodedHost = address.contains(":") ? "[\(address)]" : address
        guard let pinned = parts.url else { throw VisionImageError.blockedURL("invalid address") }
        var req = URLRequest(url: pinned)
        req.setValue(parts.port.map { "\(host):\($0)" } ?? host, forHTTPHeaderField: "Host")
        return req
    }

    private struct ConnectionFailure: Error { let underlying: Error }

    private static func send(_ request: URLRequest, deadline: Date) throws -> SafeFetchDelegate {
        let remaining = deadline.timeIntervalSinceNow
        guard remaining > 0 else { throw VisionImageError.fetchFailed("timed out") }
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = remaining
        cfg.timeoutIntervalForResource = remaining
        cfg.httpShouldSetCookies = false
        cfg.urlCredentialStorage = nil
        cfg.urlCache = nil
        let delegate = SafeFetchDelegate(maxBytes: maxImageBytes)
        let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }

        var req = request
        req.httpMethod = "GET"
        req.setValue("image/*", forHTTPHeaderField: "Accept")
        session.dataTask(with: req).resume()
        delegate.sema.wait()

        if let err = delegate.fetchError {
            if !delegate.responded && request.url?.scheme?.lowercased() == "http" { throw ConnectionFailure(underlying: err) }
            throw err
        }
        return delegate
    }
}

// MARK: - Pixtral image preprocessing

/// Preprocessed image ready for `PixtralVisionEncoder`: NHWC normalized patch vectors `[numPatches, patchDimPadded]`.
public struct ProcessedVisionImage: Sendable {
    public let resizedHeight: Int
    public let resizedWidth: Int
    public let patchRows: Int
    public let patchCols: Int
    public let mergedRows: Int
    public let mergedCols: Int
    /// Raw flattened patch dimension (`patchSize * patchSize * 3`, e.g. 588).
    public let patchDim: Int
    /// Padded patch dimension (multiple of 32, e.g. 608) for AMX `dense_qmm_bf16_sg`.
    public let paddedPatchDim: Int
    /// Row-major FP32 patches `[patchRows * patchCols, paddedPatchDim]` (tail padded with 0).
    public let patches: [Float]

    public var numPatches: Int { patchRows * patchCols }
    public var numMergedTokens: Int { mergedRows * mergedCols }
    /// Total prompt tokens emitted for this image (`[IMG]` + `[IMG_BREAK]` + `[IMG_END]`).
    public var totalPromptTokens: Int { mergedRows * (mergedCols + 1) }
}

/// Exact Pixtral / Mistral 3 image preprocessor:
/// - EXIF-aware sRGB decoding via `ImageIO` / `CoreGraphics`
/// - Resize longest edge to `longest_edge` (1540), rounding up to `patch_size * spatial_merge_size` (28)
/// - Separable Catmull-Rom bicubic interpolation (`a = -0.5`, matching PIL/torchvision `BICUBIC`)
/// - Rescale (`1/255`) and CLIP channel normalization
public enum PixtralImageProcessor {
    /// Compute resized `(height, width)`, patch grid `(patchRows, patchCols)`, and merged token grid `(mergedRows, mergedCols)`.
    /// Mirrors HuggingFace `PixtralProcessor._process_images` + `get_resize_output_image_size`.
    public static func targetGrid(width: Int, height: Int, patchSize: Int, spatialMergeSize: Int,
                                  longestEdge: Int) -> (resizedH: Int, resizedW: Int, patchH: Int, patchW: Int, mergedH: Int, mergedW: Int) {
        let effPatch = max(1, patchSize * spatialMergeSize)
        var h = max(1, height)
        var w = max(1, width)
        let maxEdge = max(effPatch, longestEdge)
        let ratio = max(Double(h) / Double(maxEdge), Double(w) / Double(maxEdge))
        if ratio > 1.0 {
            h = max(1, Int(floor(Double(h) / ratio)))
            w = max(1, Int(floor(Double(w) / ratio)))
        }
        let mergedH = max(1, (h - 1) / effPatch + 1)
        let mergedW = max(1, (w - 1) / effPatch + 1)
        let resizedH = mergedH * effPatch
        let resizedW = mergedW * effPatch
        return (resizedH, resizedW, resizedH / patchSize, resizedW / patchSize, mergedH, mergedW)
    }

    /// Estimate merged token grid from an `ImageInput` without decoding pixels.
    public static func mergedGrid(for image: ImageInput, config: MistralModelConfig) throws -> (rows: Int, cols: Int) {
        guard let vc = config.vision else { throw VisionImageError.visionUnsupported }
        let (w, h) = try image.pixelSize()
        let g = targetGrid(width: w, height: h, patchSize: vc.patchSize, spatialMergeSize: config.spatialMergeSize,
                           longestEdge: config.visionPreprocess.longestEdge)
        return (g.mergedH, g.mergedW)
    }

    /// Decode, EXIF-orient, bicubic-resize, normalize, and pack into NHWC patches padded to multiple of 32.
    public static func process(_ image: ImageInput, config: MistralModelConfig) throws -> ProcessedVisionImage {
        guard let vc = config.vision else { throw VisionImageError.visionUnsupported }
        let (rgba, srcW, srcH) = try decodeRGBA(image.data)
        let pp = config.visionPreprocess
        let g = targetGrid(width: srcW, height: srcH, patchSize: vc.patchSize,
                           spatialMergeSize: config.spatialMergeSize, longestEdge: pp.longestEdge)
        let resized = (srcW == g.resizedW && srcH == g.resizedH)
            ? rgbaToFloatRGB(rgba, width: srcW, height: srcH)
            : bicubicResizeRGB(rgba, srcW: srcW, srcH: srcH, dstW: g.resizedW, dstH: g.resizedH)
        return packNormalizedPatches(rgb01: resized, height: g.resizedH, width: g.resizedW,
                                     patchSize: vc.patchSize, spatialMergeSize: config.spatialMergeSize,
                                     mean: pp.imageMean, std: pp.imageStd)
    }

    /// Pack an already-normalized FP32 HWC `[height, width, 3]` image into NHWC patches (used by reference parity tests).
    public static func packPreNormalized(hwc: [Float], height: Int, width: Int,
                                         patchSize: Int, spatialMergeSize: Int) -> ProcessedVisionImage {
        let patchH = height / patchSize
        let patchW = width / patchSize
        let mergedH = patchH / spatialMergeSize
        let mergedW = patchW / spatialMergeSize
        let patchDim = patchSize * patchSize * 3
        let paddedDim = ((patchDim + 31) / 32) * 32
        let numPatches = patchH * patchW
        var patches = [Float](repeating: 0, count: numPatches * paddedDim)
        for ph in 0..<patchH {
            for pw in 0..<patchW {
                let dstBase = (ph * patchW + pw) * paddedDim
                var o = dstBase
                for kh in 0..<patchSize {
                    let y = ph * patchSize + kh
                    let rowBase = (y * width + pw * patchSize) * 3
                    for kw in 0..<patchSize {
                        let s = rowBase + kw * 3
                        patches[o] = hwc[s]
                        patches[o + 1] = hwc[s + 1]
                        patches[o + 2] = hwc[s + 2]
                        o += 3
                    }
                }
            }
        }
        return ProcessedVisionImage(resizedHeight: height, resizedWidth: width, patchRows: patchH, patchCols: patchW,
                                    mergedRows: mergedH, mergedCols: mergedW, patchDim: patchDim,
                                    paddedPatchDim: paddedDim, patches: patches)
    }

    private static func packNormalizedPatches(rgb01: [Float], height: Int, width: Int, patchSize: Int,
                                              spatialMergeSize: Int, mean: [Float], std: [Float]) -> ProcessedVisionImage {
        let m0 = mean[0], m1 = mean[1], m2 = mean[2]
        let inv0 = 1.0 / std[0], inv1 = 1.0 / std[1], inv2 = 1.0 / std[2]
        let patchH = height / patchSize
        let patchW = width / patchSize
        let mergedH = patchH / spatialMergeSize
        let mergedW = patchW / spatialMergeSize
        let patchDim = patchSize * patchSize * 3
        let paddedDim = ((patchDim + 31) / 32) * 32
        let numPatches = patchH * patchW
        var patches = [Float](repeating: 0, count: numPatches * paddedDim)
        for ph in 0..<patchH {
            for pw in 0..<patchW {
                var o = (ph * patchW + pw) * paddedDim
                for kh in 0..<patchSize {
                    let y = ph * patchSize + kh
                    let rowBase = (y * width + pw * patchSize) * 3
                    for kw in 0..<patchSize {
                        let s = rowBase + kw * 3
                        patches[o]     = (rgb01[s]     - m0) * inv0
                        patches[o + 1] = (rgb01[s + 1] - m1) * inv1
                        patches[o + 2] = (rgb01[s + 2] - m2) * inv2
                        o += 3
                    }
                }
            }
        }
        return ProcessedVisionImage(resizedHeight: height, resizedWidth: width, patchRows: patchH, patchCols: patchW,
                                    mergedRows: mergedH, mergedCols: mergedW, patchDim: patchDim,
                                    paddedPatchDim: paddedDim, patches: patches)
    }

    /// Decode any ImageIO-supported format to 8-bit sRGB RGBA (alpha-composited over white, EXIF-oriented).
    private static func decodeRGBA(_ data: Data) throws -> ([UInt8], Int, Int) {
        guard let src = CGImageSourceCreateWithData(data as CFData, nil) else {
            throw VisionImageError.invalidData("unrecognized image format")
        }
        let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any]
        let orient = (props?[kCGImagePropertyOrientation] as? Int) ?? 1
        guard let cg = CGImageSourceCreateImageAtIndex(src, 0, nil), cg.width > 0, cg.height > 0 else {
            throw VisionImageError.invalidData("could not decode image pixels")
        }
        try ImageInput.checkDimensions(width: cg.width, height: cg.height)
        let rawW = cg.width, rawH = cg.height
        let transposed = (5...8).contains(orient)
        let outW = transposed ? rawH : rawW
        let outH = transposed ? rawW : rawH
        guard let cs = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw VisionImageError.invalidData("sRGB colorspace unavailable")
        }
        var buf = [UInt8](repeating: 255, count: outW * outH * 4)
        let ok = buf.withUnsafeMutableBytes { ptr -> Bool in
            guard let ctx = CGContext(data: ptr.baseAddress, width: outW, height: outH, bitsPerComponent: 8,
                                      bytesPerRow: outW * 4, space: cs,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            // White background so transparent PNGs/stickers render cleanly without black fringes.
            ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
            ctx.fill(CGRect(x: 0, y: 0, width: outW, height: outH))
            ctx.concatenate(exifTransform(orient: orient, width: outW, height: outH))
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: rawW, height: rawH))
            return true
        }
        guard ok else { throw VisionImageError.invalidData("failed to rasterize image to sRGB") }
        return (buf, outW, outH)
    }

    /// CoreGraphics transform mapping EXIF orientation `1...8` to upright top-left coordinates.
    private static func exifTransform(orient: Int, width: Int, height: Int) -> CGAffineTransform {
        let w = CGFloat(width), h = CGFloat(height)
        switch orient {
        case 2: return CGAffineTransform(translationX: w, y: 0).scaledBy(x: -1, y: 1)
        case 3: return CGAffineTransform(translationX: w, y: h).rotated(by: .pi)
        case 4: return CGAffineTransform(translationX: 0, y: h).scaledBy(x: 1, y: -1)
        case 5: return CGAffineTransform(translationX: w, y: h).rotated(by: -.pi / 2).scaledBy(x: 1, y: -1)
        case 6: return CGAffineTransform(translationX: 0, y: h).rotated(by: -.pi / 2)
        case 7: return CGAffineTransform(translationX: 0, y: 0).rotated(by: .pi / 2).scaledBy(x: 1, y: -1)
        case 8: return CGAffineTransform(translationX: w, y: 0).rotated(by: .pi / 2)
        default: return .identity
        }
    }

    private static func rgbaToFloatRGB(_ rgba: [UInt8], width: Int, height: Int) -> [Float] {
        let n = width * height
        var out = [Float](repeating: 0, count: n * 3)
        let scale: Float = 1.0 / 255.0
        for i in 0..<n {
            out[i * 3]     = Float(rgba[i * 4]) * scale
            out[i * 3 + 1] = Float(rgba[i * 4 + 1]) * scale
            out[i * 3 + 2] = Float(rgba[i * 4 + 2]) * scale
        }
        return out
    }

    /// Separable Catmull-Rom bicubic (`a = -0.5`, anti-aliased when downsampling, matching PIL `Image.BICUBIC`).
    /// Returns `[dstH * dstW * 3]` floats clamped to `[0, 1]`.
    private static func bicubicResizeRGB(_ rgba: [UInt8], srcW: Int, srcH: Int, dstW: Int, dstH: Int) -> [Float] {
        @inline(__always) func cubicWeight(_ x: Float) -> Float {
            let ax = abs(x)
            if ax < 1.0 { return ((1.5 * ax - 2.5) * ax) * ax + 1.0 }
            if ax < 2.0 { return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0 }
            return 0.0
        }

        struct AxisTable {
            let starts: [Int]
            let counts: [Int]
            let weights: [Float]
            let maxTaps: Int
        }

        func makeTable(srcLen: Int, dstLen: Int) -> AxisTable {
            let scale = Double(srcLen) / Double(dstLen)
            let filterScale = max(1.0, scale)
            let support = 2.0 * filterScale
            let maxTaps = Int(ceil(support * 2.0)) + 2
            var starts = [Int](repeating: 0, count: dstLen)
            var counts = [Int](repeating: 0, count: dstLen)
            var weights = [Float](repeating: 0, count: dstLen * maxTaps)
            for i in 0..<dstLen {
                let center = (Double(i) + 0.5) * scale - 0.5
                let lo = max(0, Int(floor(center - support)))
                let hi = min(srcLen - 1, Int(ceil(center + support)))
                starts[i] = lo
                let cnt = max(1, hi - lo + 1)
                counts[i] = cnt
                var sum: Float = 0
                for t in 0..<cnt {
                    let w = cubicWeight(Float((Double(lo + t) - center) / filterScale))
                    weights[i * maxTaps + t] = w
                    sum += w
                }
                if sum != 0 {
                    let inv = 1.0 / sum
                    for t in 0..<cnt { weights[i * maxTaps + t] *= inv }
                } else {
                    weights[i * maxTaps] = 1.0
                }
            }
            return AxisTable(starts: starts, counts: counts, weights: weights, maxTaps: maxTaps)
        }

        let tx = makeTable(srcLen: srcW, dstLen: dstW)
        let ty = makeTable(srcLen: srcH, dstLen: dstH)
        let scale255: Float = 1.0 / 255.0

        // Horizontal pass: [srcH, dstW, 3]
        var horiz = [Float](repeating: 0, count: srcH * dstW * 3)
        rgba.withUnsafeBufferPointer { srcP in
            horiz.withUnsafeMutableBufferPointer { hP in
                for y in 0..<srcH {
                    let sRow = y * srcW * 4
                    let hRow = y * dstW * 3
                    for x in 0..<dstW {
                        let st = tx.starts[x]
                        let cnt = tx.counts[x]
                        let wBase = x * tx.maxTaps
                        var r: Float = 0, g: Float = 0, b: Float = 0
                        for t in 0..<cnt {
                            let w = tx.weights[wBase + t]
                            let p = sRow + (st + t) * 4
                            r += Float(srcP[p]) * w
                            g += Float(srcP[p + 1]) * w
                            b += Float(srcP[p + 2]) * w
                        }
                        let o = hRow + x * 3
                        hP[o]     = r * scale255
                        hP[o + 1] = g * scale255
                        hP[o + 2] = b * scale255
                    }
                }
            }
        }

        // Vertical pass: [dstH, dstW, 3]
        var out = [Float](repeating: 0, count: dstH * dstW * 3)
        horiz.withUnsafeBufferPointer { hP in
            out.withUnsafeMutableBufferPointer { oP in
                let rowStride = dstW * 3
                for y in 0..<dstH {
                    let st = ty.starts[y]
                    let cnt = ty.counts[y]
                    let wBase = y * ty.maxTaps
                    let oRow = y * rowStride
                    for x in 0..<dstW {
                        var r: Float = 0, g: Float = 0, b: Float = 0
                        let x3 = x * 3
                        for t in 0..<cnt {
                            let w = ty.weights[wBase + t]
                            let p = (st + t) * rowStride + x3
                            r += hP[p] * w
                            g += hP[p + 1] * w
                            b += hP[p + 2] * w
                        }
                        let o = oRow + x3
                        oP[o]     = min(1.0, max(0.0, r))
                        oP[o + 1] = min(1.0, max(0.0, g))
                        oP[o + 2] = min(1.0, max(0.0, b))
                    }
                }
            }
        }
        return out
    }
}
