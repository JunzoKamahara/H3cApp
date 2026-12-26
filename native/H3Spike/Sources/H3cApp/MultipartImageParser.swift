import CryptoKit
import Foundation

// POST /api/uploads takes one file in a multipart/form-data body (RFC 7578)
// and nothing else: one part, named "file", between the opening and the
// closing boundary. The body is first written to a file as it arrives; the
// part is then found by scanning that file in fixed-size pieces (never the
// whole body as a string), and only the file's own bytes are copied out -
// the CRLF that ends a part belongs to the delimiter, any CRLF before it is
// the file's.

enum MultipartError: Error, Equatable {
    /// Not multipart/form-data (415).
    case notMultipart
    /// Anything else malformed (400), with the reason.
    case malformed(String)
    /// A second part after the file (400).
    case extraPart
    /// The file is larger than allowed (413).
    case tooLarge
    /// The file has no bytes (400).
    case empty
    /// Reading the body or writing the file failed (500, or 507 when the disk is full).
    case io(Int32)

    var response: HTTPResponse {
        switch self {
        case .notMultipart:
            return .error(415, "send the image as multipart/form-data with one part named \"file\"", code: "not_multipart")
        case .malformed(let reason):
            return .error(400, "malformed multipart body: \(reason)", code: "malformed_multipart")
        case .extraPart:
            return .error(400, "send one part only, named \"file\"", code: "multiple_parts")
        case .tooLarge:
            return .error(413, "the image is larger than the limit (GET /api/capabilities, uploads.max_bytes)", code: "upload_too_large")
        case .empty:
            return .error(400, "the file is empty", code: "empty_file")
        case .io(let code):
            return code == ENOSPC ? .error(507, "the disk is full", code: "disk_full")
                                  : UploadStoreError.io("writing the upload: \(String(cString: strerror(code)))").response
        }
    }
}

/// The file part, once copied out: its size, its SHA-256 (lowercase hex)
/// and the Content-Type its part header gave, if any (lowercased, without
/// parameters).
struct MultipartFilePart: Equatable {
    let bytes: Int
    let sha256: String
    let declaredType: String?
}

enum MultipartForm {
    /// The largest part header taken.
    static let maxPartHeaderBytes = 16 << 10

    /// The boundary a `multipart/form-data` Content-Type names: the media
    /// type matched without regard to case, its parameters read with quoted
    /// strings, exactly one `boundary` of 1 to 70 characters RFC 2046 allows
    /// (kept as it is: case matters in a boundary).
    static func boundary(ofContentType value: String) throws -> String {
        let semicolon = value.firstIndex(of: ";") ?? value.endIndex
        let mediaType = value[..<semicolon].trimmingCharacters(in: .whitespaces).lowercased()
        guard mediaType == "multipart/form-data" else { throw MultipartError.notMultipart }
        guard let parameters = parseParameters(String(value[semicolon...])) else {
            throw MultipartError.malformed("the Content-Type's parameters cannot be read")
        }
        let boundaries = parameters.filter { $0.name == "boundary" }
        guard boundaries.count == 1, let boundary = boundaries.first?.value else {
            throw MultipartError.malformed("the Content-Type must have one boundary")
        }
        let allowed = Set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'()+_,-./:=? ".utf8)
        guard (1 ... 70).contains(boundary.utf8.count), boundary.utf8.allSatisfy(allowed.contains),
              boundary.last != " " else {
            throw MultipartError.malformed("the boundary must be 1 to 70 of the characters RFC 2046 allows")
        }
        return boundary
    }

    /// `; name=value; name="quoted \"value\""`, names lowercased; nil when
    /// they cannot be read.
    static func parseParameters(_ text: String) -> [(name: String, value: String)]? {
        let bytes = Array(text.utf8)
        var index = 0
        var result: [(name: String, value: String)] = []
        func skipSpace() { while index < bytes.count, bytes[index] == 0x20 || bytes[index] == 0x09 { index += 1 } }
        func isToken(_ byte: UInt8) -> Bool {
            switch byte {
            case 0x30 ... 0x39, 0x41 ... 0x5A, 0x61 ... 0x7A: return true
            default: return Array("!#$%&'*+-.^_`|~".utf8).contains(byte)
            }
        }
        while true {
            skipSpace()
            guard index < bytes.count else { return result }
            guard bytes[index] == UInt8(ascii: ";") else { return nil }
            index += 1
            skipSpace()
            guard index < bytes.count else { return result }
            let nameStart = index
            while index < bytes.count, isToken(bytes[index]) { index += 1 }
            guard index > nameStart, index < bytes.count, bytes[index] == UInt8(ascii: "=") else { return nil }
            let name = String(decoding: bytes[nameStart ..< index], as: UTF8.self).lowercased()
            index += 1
            var value: [UInt8] = []
            if index < bytes.count, bytes[index] == UInt8(ascii: "\"") {
                index += 1
                var closed = false
                while index < bytes.count {
                    let byte = bytes[index]
                    if byte == UInt8(ascii: "\\") {
                        guard index + 1 < bytes.count else { return nil }
                        value.append(bytes[index + 1])
                        index += 2
                    } else if byte == UInt8(ascii: "\"") {
                        index += 1
                        closed = true
                        break
                    } else {
                        value.append(byte)
                        index += 1
                    }
                }
                guard closed else { return nil }
            } else {
                let valueStart = index
                while index < bytes.count, isToken(bytes[index]) { index += 1 }
                guard index > valueStart else { return nil }
                value = Array(bytes[valueStart ..< index])
            }
            result.append((name, String(decoding: value, as: UTF8.self)))
        }
    }

    /// Finds the one file part in the body at `raw` and writes its bytes to
    /// `output`, hashing them as they go. Refuses a preamble, a part not
    /// named `field`, a part with a Content-Transfer-Encoding, a second
    /// part, a missing closing boundary and anything after it but a CRLF.
    static func extractSingleFile(from raw: URL, boundary: String, field: String,
                                  to output: FileHandle, maxBytes: Int) throws -> MultipartFilePart {
        let input: FileHandle
        do {
            input = try FileHandle(forReadingFrom: raw)
        } catch {
            throw MultipartError.io(posixCode(of: error))
        }
        defer { try? input.close() }
        var window = Data()
        var atEnd = false
        func fill() throws {
            guard !atEnd else { return }
            let piece: Data
            do {
                piece = try input.read(upToCount: 64 << 10) ?? Data()
            } catch {
                throw MultipartError.io(posixCode(of: error))
            }
            if piece.isEmpty { atEnd = true } else { window.append(piece) }
        }
        func dropFront(_ count: Int) { window = Data(window.dropFirst(count)) }

        // The opening boundary, at the very start.
        let opening = Data("--\(boundary)\r\n".utf8)
        while window.count < opening.count, !atEnd { try fill() }
        guard window.starts(with: opening) else {
            throw MultipartError.malformed("the body must start with the boundary")
        }
        dropFront(opening.count)

        // The part's header, up to its blank line.
        let blank = Data("\r\n\r\n".utf8)
        var headerEnd: Range<Data.Index>?
        while true {
            headerEnd = window.range(of: blank)
            if headerEnd != nil || window.count > maxPartHeaderBytes || atEnd { break }
            try fill()
        }
        guard let end = headerEnd, end.upperBound <= maxPartHeaderBytes else {
            throw MultipartError.malformed(atEnd && headerEnd == nil ? "the part's header does not end"
                                                                    : "the part's header is too large")
        }
        let declaredType = try checkPartHeader(window[..<end.lowerBound], field: field)
        dropFront(end.upperBound)

        // The file, up to the delimiter.
        var hasher = SHA256()
        var written = 0
        func emit(_ bytes: Data) throws {
            guard !bytes.isEmpty else { return }
            written += bytes.count
            guard written <= maxBytes else { throw MultipartError.tooLarge }
            hasher.update(data: bytes)
            do {
                try output.write(contentsOf: bytes)
            } catch {
                throw MultipartError.io(posixCode(of: error))
            }
        }
        let delimiter = Data("\r\n--\(boundary)".utf8)
        var searchFrom = 0
        scanning: while true {
            if let found = window.range(of: delimiter, in: searchFrom ..< window.count) {
                while window.count < found.upperBound + 2, !atEnd { try fill() }
                guard window.count >= found.upperBound + 2 else {
                    throw MultipartError.malformed("the body ends before the closing boundary")
                }
                let next = window[found.upperBound ..< found.upperBound + 2]
                if next == Data("--".utf8) {
                    try emit(window[..<found.lowerBound])
                    // After the closing boundary: nothing, or one CRLF.
                    var rest = Data(window[(found.upperBound + 2)...])
                    while rest.count <= 2, !atEnd {
                        try fill()
                        rest = Data(window[(found.upperBound + 2)...])
                    }
                    guard rest.isEmpty || rest == Data("\r\n".utf8) else {
                        throw MultipartError.malformed("nothing may follow the closing boundary")
                    }
                    break scanning
                }
                if next == Data("\r\n".utf8) || next.first == 0x20 || next.first == 0x09 {
                    throw MultipartError.extraPart
                }
                // Only bytes that look like a boundary: the file's own.
                searchFrom = found.lowerBound + 1
                continue
            }
            guard !atEnd else { throw MultipartError.malformed("the closing boundary is missing") }
            // Keep what could be the start of a delimiter; the rest is the file's.
            let keep = min(window.count, delimiter.count - 1)
            try emit(window[..<(window.count - keep)])
            dropFront(window.count - keep)
            searchFrom = 0
            try fill()
        }
        guard written > 0 else { throw MultipartError.empty }
        return MultipartFilePart(bytes: written,
                                 sha256: hasher.finalize().map { String(format: "%02x", $0) }.joined(),
                                 declaredType: declaredType)
    }

    /// Checks a part header (its lines, without the blank line) and returns
    /// its Content-Type, if any.
    private static func checkPartHeader(_ data: Data, field: String) throws -> String? {
        let header = try partHeader(data)
        guard header.names == [field] else {
            throw MultipartError.malformed("the part must be named \"\(field)\"")
        }
        return header.contentType
    }

    /// A part header (its lines, without the blank line): the names its
    /// Content-Disposition gives and its Content-Type, if any (lowercased,
    /// without parameters). Refuses lines without a colon, a header given
    /// twice, a Content-Transfer-Encoding and a disposition that is not
    /// form-data. The file name, if given, is not used for anything.
    static func partHeader(_ data: Data) throws -> (names: [String], contentType: String?) {
        guard let text = String(data: data, encoding: .utf8) else {
            throw MultipartError.malformed("the part's header is not UTF-8")
        }
        var headers: [String: String] = [:]
        for line in text.components(separatedBy: "\r\n") where !line.isEmpty {
            guard let colon = line.firstIndex(of: ":") else {
                throw MultipartError.malformed("a part header line has no colon")
            }
            let name = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            guard headers[name] == nil else { throw MultipartError.malformed("the part's \(name) appears twice") }
            headers[name] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        guard headers["content-transfer-encoding"] == nil else {
            throw MultipartError.malformed("a part's Content-Transfer-Encoding is not taken; send the file's bytes as they are")
        }
        guard let disposition = headers["content-disposition"] else {
            throw MultipartError.malformed("the part needs a Content-Disposition")
        }
        let semicolon = disposition.firstIndex(of: ";") ?? disposition.endIndex
        guard disposition[..<semicolon].trimmingCharacters(in: .whitespaces).lowercased() == "form-data",
              let parameters = parseParameters(String(disposition[semicolon...])) else {
            throw MultipartError.malformed("the part's Content-Disposition must be form-data")
        }
        let names = parameters.filter { $0.name == "name" }.map(\.value)
        let contentType = headers["content-type"].map {
            ($0.split(separator: ";", maxSplits: 1).first.map(String.init) ?? $0)
                .trimmingCharacters(in: .whitespaces).lowercased()
        }
        return (names, contentType)
    }
}

/// The POSIX error code behind a Foundation file error (ENOSPC for a full
/// disk), EIO when there is none.
func posixCode(of error: Error) -> Int32 {
    let error = error as NSError
    if error.domain == NSPOSIXErrorDomain { return Int32(error.code) }
    if let underlying = error.userInfo[NSUnderlyingErrorKey] as? NSError, underlying.domain == NSPOSIXErrorDomain {
        return Int32(underlying.code)
    }
    if error.domain == NSCocoaErrorDomain, error.code == NSFileWriteOutOfSpaceError { return ENOSPC }
    return EIO
}
