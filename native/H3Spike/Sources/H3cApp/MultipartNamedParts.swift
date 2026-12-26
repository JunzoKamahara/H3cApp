import Darwin
import Foundation

// A multipart/form-data body (RFC 7578) held in memory, made of parts named
// in advance, each at most once: POST /api/generate with its text
// conditioning (GitHub issue #19), whose body is bounded (about 21 MiB), and
// POST /api/decode with latents (at most about 42 MiB). The
// framing rules are those of the image upload (MultipartImageParser.swift):
// the body starts with the boundary, no Content-Transfer-Encoding, a part
// header of at most 16 KiB, nothing after the closing boundary but one CRLF.
// The CRLF before a delimiter belongs to the delimiter. File names are not
// read.

/// What a part may be: its name, whether it must be there, its largest size
/// and the Content-Types it may declare (lowercased, without parameters; a
/// part without one is refused).
struct MultipartPartSpec: Sendable {
    let name: String
    let required: Bool
    let maxBytes: Int
    let contentTypes: Set<String>
}

/// A part, as found: its bytes and the Content-Type it declared.
struct MultipartNamedPart: Sendable {
    let data: Data
    let contentType: String
}

/// Why the named parts were refused, beyond the framing (MultipartError).
enum MultipartPartError: Error, Equatable {
    case unknown(String)
    case duplicate(String)
    case missing(String)
    case unnamed
    case empty(String)
    case tooLarge(String, Int)
    case unsupportedType(String, String?, [String])

    var response: HTTPResponse {
        switch self {
        case .unknown(let name):
            return .error(400, "the part \"\(name)\" is not taken", code: "unknown_part")
        case .duplicate(let name):
            return .error(400, "the part \"\(name)\" appears more than once", code: "duplicate_part")
        case .missing(let name):
            return .error(400, "the part \"\(name)\" is missing", code: "missing_part")
        case .unnamed:
            return .error(400, "every part needs one name in its Content-Disposition", code: "malformed_multipart")
        case .empty(let name):
            return .error(400, "the part \"\(name)\" is empty", code: "empty_part")
        case .tooLarge(let name, let max):
            return .error(413, "the part \"\(name)\" may be at most \(max) bytes", code: "part_too_large")
        case .unsupportedType(let name, let type, let allowed):
            let given = type.map { "\"\($0)\"" } ?? "no Content-Type"
            return .error(415, "the part \"\(name)\" has \(given); send it as \(allowed.joined(separator: " or "))",
                          code: "unsupported_part_type")
        }
    }
}

extension MultipartForm {
    /// The parts of `body`, by name. Throws MultipartError for the framing
    /// and MultipartPartError for a part that is unknown, repeated, missing,
    /// empty, too large or of a type not allowed.
    static func namedParts(in body: Data, boundary: String,
                           specs: [MultipartPartSpec]) throws -> [String: MultipartNamedPart] {
        let byName = Dictionary(uniqueKeysWithValues: specs.map { ($0.name, $0) })
        var parts: [String: MultipartNamedPart] = [:]
        try body.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let count = raw.count
            func find(_ needle: Data, from start: Int, limit: Int? = nil) -> Int? {
                let end = min(limit ?? count, count)
                guard start <= end, end - start >= needle.count, let base = raw.baseAddress else { return nil }
                return needle.withUnsafeBytes { n -> Int? in
                    guard let found = memmem(base + start, end - start, n.baseAddress, n.count) else { return nil }
                    return base.distance(to: UnsafeRawPointer(found))
                }
            }
            func bytes(_ range: Range<Int>) -> Data { Data(raw[range]) }
            func starts(with needle: Data, at index: Int) -> Bool {
                guard index + needle.count <= count else { return false }
                return bytes(index ..< index + needle.count) == needle
            }

            let opening = Data("--\(boundary)\r\n".utf8)
            guard starts(with: opening, at: 0) else {
                throw MultipartError.malformed("the body must start with the boundary")
            }
            let blank = Data("\r\n\r\n".utf8)
            let delimiter = Data("\r\n--\(boundary)".utf8)
            var index = opening.count
            while true {
                // The part's header, up to its blank line.
                guard let headerEnd = find(blank, from: index, limit: index + maxPartHeaderBytes + blank.count) else {
                    throw MultipartError.malformed(count - index > maxPartHeaderBytes ? "the part's header is too large"
                                                                                       : "the part's header does not end")
                }
                let header = try partHeader(bytes(index ..< headerEnd))
                guard header.names.count == 1, let name = header.names.first else { throw MultipartPartError.unnamed }
                guard let spec = byName[name] else { throw MultipartPartError.unknown(name) }
                guard parts[name] == nil else { throw MultipartPartError.duplicate(name) }
                guard let type = header.contentType, spec.contentTypes.contains(type) else {
                    throw MultipartPartError.unsupportedType(name, header.contentType, spec.contentTypes.sorted())
                }
                let contentStart = headerEnd + blank.count

                // The content, up to a delimiter followed by "--" (the end),
                // a CRLF (another part) or padding then a CRLF; a delimiter
                // followed by anything else is content.
                var searchFrom = contentStart
                var contentEnd = 0
                var last = false
                scanning: while true {
                    guard let found = find(delimiter, from: searchFrom) else {
                        throw MultipartError.malformed("the closing boundary is missing")
                    }
                    var after = found + delimiter.count
                    if starts(with: Data("--".utf8), at: after) {
                        contentEnd = found
                        last = true
                        after += 2
                        let rest = count - after
                        guard rest == 0 || (rest == 2 && starts(with: Data("\r\n".utf8), at: after)) else {
                            throw MultipartError.malformed("nothing may follow the closing boundary")
                        }
                        index = count
                        break scanning
                    }
                    var padded = after
                    while padded < count, raw[padded] == 0x20 || raw[padded] == 0x09 { padded += 1 }
                    if starts(with: Data("\r\n".utf8), at: padded) {
                        contentEnd = found
                        index = padded + 2
                        break scanning
                    }
                    if padded > after {
                        throw MultipartError.malformed("a boundary line has something after it")
                    }
                    guard after < count else { throw MultipartError.malformed("the body ends before the closing boundary") }
                    searchFrom = found + 1
                }
                let size = contentEnd - contentStart
                guard size <= spec.maxBytes else { throw MultipartPartError.tooLarge(name, spec.maxBytes) }
                guard size > 0 else { throw MultipartPartError.empty(name) }
                parts[name] = MultipartNamedPart(data: bytes(contentStart ..< contentEnd), contentType: type)
                if last { break }
            }
        }
        for spec in specs where spec.required && parts[spec.name] == nil {
            throw MultipartPartError.missing(spec.name)
        }
        return parts
    }
}
