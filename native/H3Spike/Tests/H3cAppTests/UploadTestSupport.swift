import CoreGraphics
import CryptoKit
import Darwin
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
import H3UploadDecoding
import H3UploadWire
@testable import H3cApp

/// The decoder of the tests: the decoding the isolated service does, run
/// in this process.
struct InProcessDecoder: UploadPixelSource {
    func decode(imageAt url: URL, declaredType: String?, maxPixels: Int, allowWebP: Bool) throws -> DecodedPixels {
        try UploadImageDecoder.decode(Data(contentsOf: url), declaredType: declaredType, maxPixels: maxPixels,
                                      allowWebP: allowWebP)
    }
}

/// Pictures, multipart bodies and a raw socket client for the upload tests.
enum UploadTestSupport {
    static func image(width: Int, height: Int) -> CGImage {
        let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.setFillColor(red: 0.9, green: 0.2, blue: 0.1, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.setFillColor(red: 0.1, green: 0.3, blue: 0.9, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width / 2, height: height / 3))
        return context.makeImage()!
    }

    static func encode(_ images: [CGImage], as type: UTType, frame: [CFString: Any] = [:],
                       file: [CFString: Any] = [:]) -> Data {
        let data = NSMutableData()
        let destination = CGImageDestinationCreateWithData(data, type.identifier as CFString, images.count, nil)!
        CGImageDestinationSetProperties(destination, file as CFDictionary)
        for image in images { CGImageDestinationAddImage(destination, image, frame as CFDictionary) }
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return data as Data
    }

    static func png(width: Int = 48, height: Int = 32) -> Data {
        encode([image(width: width, height: height)], as: .png)
    }

    static func jpeg(width: Int = 48, height: Int = 32, orientation: Int = 1) -> Data {
        encode([image(width: width, height: height)], as: .jpeg, frame: [kCGImagePropertyOrientation: orientation])
    }

    static func multipart(_ file: Data, boundary: String = "h3c-test-boundary", name: String = "file",
                          filename: String? = "picture.png", type: String? = "image/png",
                          extraHeaders: [String] = [], after: String = "--\r\n") -> Data {
        var head = "--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\""
        if let filename { head += "; filename=\"\(filename)\"" }
        head += "\r\n"
        if let type { head += "Content-Type: \(type)\r\n" }
        for line in extraHeaders { head += line + "\r\n" }
        head += "\r\n"
        var body = Data(head.utf8)
        body.append(file)
        body.append(Data("\r\n--\(boundary)\(after)".utf8))
        return body
    }

    static func sha256(_ data: Data) -> String {
        var hasher = CryptoKitSHA256()
        hasher.update(data)
        return hasher.hex
    }

    /// Stores `file` in `store` as a received upload is: decoded (in this
    /// process - the app itself never does), normalized and published.
    static func storeUpload(_ file: Data, in store: APIUploadStore) throws -> APIUploadRecord {
        let reservation = try store.reserve(bodyBytes: file.count + 200)
        defer { store.finish(reservation) }
        let staging = try store.makeStaging(for: reservation)
        let upload = try normalize(file, into: staging, maxBytes: store.limits.maxStoredBytes)
        return try store.publish(reservation, upload)
    }

    /// The still WebP files in Fixtures/webp (made by its make.sh), and the
    /// animated one apart.
    static let stillWebPs = ["lossy.webp", "lossless.webp", "lossy-alpha.webp", "lossy-alpha-raw.webp",
                             "lossless-alpha.webp", "lossless-alpha-exact.webp", "exif6.webp", "exif8-lossless.webp",
                             "p3.webp", "p3-alpha.webp"]

    static func fixture(_ name: String) throws -> Data {
        try Data(contentsOf: URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/webp").appendingPathComponent(name))
    }

    /// `file` decoded and kept as the normalized PNG "stored.png" in `folder`.
    static func normalize(_ file: Data, into folder: URL, maxBytes: Int = 160 << 20) throws -> NormalizedUpload {
        let decoded = try UploadImageDecoder.decode(file, declaredType: nil, maxPixels: 1 << 25, allowWebP: true)
        let source = FileFacts(mime: decoded.kind.contentType, bytes: file.count, sha256: sha256(file))
        return try UploadNormalizer.normalize(decoded, source: source, to: folder.appendingPathComponent("stored.png"),
                                              maxBytes: maxBytes)
    }

    /// The size of `file` once normalized.
    static func normalizedSize(_ file: Data) throws -> Int {
        let folder = try temporaryDirectory("normalized-size")
        defer { try? FileManager.default.removeItem(at: folder) }
        return try normalize(file, into: folder).stored.bytes
    }

    static func temporaryDirectory(_ name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(name)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
}

/// CryptoKit's SHA256 behind a small wrapper.
struct CryptoKitSHA256 {
    private var hasher = SHA256()
    mutating func update(_ data: Data) { hasher.update(data: data) }
    var hex: String { hasher.finalize().map { String(format: "%02x", $0) }.joined() }
}

/// A connection to the test server that sends exactly the bytes it is
/// given and reads what comes back.
final class RawHTTPClient {
    let fd: Int32

    init(port: UInt16) throws {
        fd = socket(AF_INET, SOCK_STREAM, 0)
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = port.bigEndian
        address.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        let result = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
        }
        guard result == 0 else { throw POSIXError(.ECONNREFUSED) }
        var timeout = timeval(tv_sec: 15, tv_usec: 0)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        var noSigPipe: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
    }

    deinit { close(fd) }

    /// Whether all of it was sent (false: the server closed first).
    @discardableResult
    func send(_ data: Data) -> Bool {
        data.withUnsafeBytes { raw in
            var offset = 0
            while offset < raw.count {
                let n = Darwin.send(fd, raw.baseAddress! + offset, raw.count - offset, 0)
                guard n > 0 else { return false }
                offset += n
            }
            return true
        }
    }

    @discardableResult
    func send(_ text: String) -> Bool { send(Data(text.utf8)) }

    /// No more to send (the server sees the end of the body).
    func finishSending() { shutdown(fd, SHUT_WR) }

    /// Reads until `marker` has arrived (or the server closed).
    func read(until marker: String) -> Data {
        var data = Data()
        var chunk = [UInt8](repeating: 0, count: 65536)
        while data.range(of: Data(marker.utf8)) == nil {
            let n = recv(fd, &chunk, chunk.count, 0)
            guard n > 0 else { break }
            data.append(contentsOf: chunk[0 ..< n])
        }
        return data
    }

    /// Reads until the server closes.
    func readToEnd() -> Data {
        var data = Data()
        var chunk = [UInt8](repeating: 0, count: 65536)
        while true {
            let n = recv(fd, &chunk, chunk.count, 0)
            guard n > 0 else { break }
            data.append(contentsOf: chunk[0 ..< n])
        }
        return data
    }
}

/// A response as read off the wire.
struct RawResponse {
    let status: Int
    let headers: [String: String]
    let body: Data
    let raw: Data

    init(_ data: Data) {
        raw = data
        guard let end = data.range(of: Data("\r\n\r\n".utf8)),
              let head = String(data: data[..<end.lowerBound], encoding: .utf8) else {
            status = 0; headers = [:]; body = Data(); return
        }
        let lines = head.components(separatedBy: "\r\n")
        status = Int(lines[0].split(separator: " ")[1]) ?? 0
        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            guard let colon = line.firstIndex(of: ":") else { continue }
            headers[line[..<colon].lowercased()] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        self.headers = headers
        body = Data(data[end.upperBound...])
    }

    var json: [String: Any] { ((try? JSONSerialization.jsonObject(with: body)) as? [String: Any]) ?? [:] }
}
