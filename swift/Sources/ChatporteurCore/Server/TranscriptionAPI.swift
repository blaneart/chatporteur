import Foundation

/// OpenAI's `POST /v1/audio/transcriptions`: a `multipart/form-data` upload with the recording in `file`.
public struct TranscriptionRequest: Sendable, Equatable {
    public var audio: Data
    /// The end of the uploaded file's name. macOS needs it to recognize some formats.
    public var fileExtension: String
    /// Answer with the bare text instead of JSON.
    public var plainText: Bool

    public static func parse(_ body: Data, contentType: String) throws -> TranscriptionRequest {
        let fields = try MultipartForm.parse(body, contentType: contentType)
        func text(_ name: String) -> String? {
            fields.last { $0.name == name }.map { String(decoding: $0.data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines) }
        }
        guard let file = fields.last(where: { $0.name == "file" }), !file.data.isEmpty else {
            throw APIRequestError("file: expected an audio file")
        }
        let format = text("response_format") ?? "json"
        guard ["json", "text"].contains(format) else {
            throw APIRequestError("response_format: \"\(format)\" isn't supported. Use json or text")
        }
        if text("stream")?.lowercased() == "true" { throw APIRequestError("stream: not supported for transcriptions") }
        let ext = ((file.filename ?? "") as NSString).pathExtension.lowercased()
        return TranscriptionRequest(audio: file.data,
                                    fileExtension: ext.count <= 5 && ext.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber) } ? ext : "",
                                    plainText: format == "text")
    }
}

enum MultipartForm {
    struct Field: Equatable {
        var name: String
        var filename: String?
        var data: Data
    }

    static func parse(_ body: Data, contentType: String) throws -> [Field] {
        let type = parameters(contentType)
        guard type.value.lowercased() == "multipart/form-data", let boundary = type.parameters["boundary"], !boundary.isEmpty else {
            throw APIRequestError("expected a multipart/form-data upload")
        }
        let dashes = Data("--\(boundary)".utf8), next = Data("\r\n--\(boundary)".utf8), blank = Data("\r\n\r\n".utf8)
        guard var at = body.range(of: dashes)?.upperBound else { throw APIRequestError("malformed multipart body") }
        var fields: [Field] = []
        while !body[at...].starts(with: Data("--".utf8)) {
            guard let head = body.range(of: blank, in: at..<body.endIndex),
                  // An empty field's closing boundary begins with the line break that ends its headers.
                  let end = body.range(of: next, in: head.upperBound - 2..<body.endIndex) else {
                throw APIRequestError("malformed multipart body")
            }
            for line in String(decoding: body[at..<head.lowerBound], as: UTF8.self).components(separatedBy: "\r\n") {
                guard let colon = line.firstIndex(of: ":"), line[..<colon].lowercased() == "content-disposition" else { continue }
                let p = parameters(String(line[line.index(after: colon)...])).parameters
                guard let name = p["name"] else { continue }
                fields.append(Field(name: name, filename: p["filename"], data: Data(body[head.upperBound..<max(head.upperBound, end.lowerBound)])))
            }
            at = end.upperBound
        }
        return fields
    }

    /// `form-data; name="file"; filename="a;b.wav"` as its value and parameters.
    private static func parameters(_ header: String) -> (value: String, parameters: [String: String]) {
        var parts = [""], quoted = false, escaped = false
        for c in header {
            if escaped { parts[parts.count - 1].append(c); escaped = false; continue }
            switch c {
            case "\\" where quoted: escaped = true
            case "\"": quoted.toggle()
            case ";" where !quoted: parts.append("")
            default: parts[parts.count - 1].append(c)
            }
        }
        var found: [String: String] = [:]
        for p in parts.dropFirst() {
            guard let eq = p.firstIndex(of: "=") else { continue }
            found[p[..<eq].trimmingCharacters(in: .whitespaces).lowercased()] = p[p.index(after: eq)...].trimmingCharacters(in: .whitespaces)
        }
        return (parts[0].trimmingCharacters(in: .whitespaces), found)
    }
}
