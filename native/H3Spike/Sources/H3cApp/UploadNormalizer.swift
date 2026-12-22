import CoreGraphics
import CryptoKit
import Darwin
import Foundation
import H3UploadWire
import ImageIO
import UniformTypeIdentifiers
import zlib

// What an upload is kept as (GitHub issue #18, v1.1 rev. 3, 3.2 and 4.1): a
// new PNG the app encodes itself from the decoded pixels - always RGBA8
// (alpha 255 where the image has none), sRGB, and nothing else: exactly
// IHDR, one sRGB, the IDATs and an empty IEND, nothing after. ImageIO's own
// eXIf goes, a missing sRGB is put in, anything unknown that matters fails.
// The PNG is written as it is made, at most 160 MiB (413 beyond), and only a
// NormalizedUpload - made here and nowhere else - can be kept.

/// An image decoded and kept as a normalized PNG in a staging folder, ready
/// to publish. Only this file makes one.
struct NormalizedUpload: Sendable {
    /// The image as the client sent it.
    let source: FileFacts
    /// The PNG at `stagedOutput`.
    let stored: FileFacts
    let width: Int
    let height: Int
    let stagedOutput: URL

    fileprivate init(source: FileFacts, stored: FileFacts, width: Int, height: Int, stagedOutput: URL) {
        self.source = source
        self.stored = stored
        self.width = width
        self.height = height
        self.stagedOutput = stagedOutput
    }
}

/// Decodes an uploaded original into pixels, away from the app: the
/// isolated decoder service (UploadDecoderClient); the tests' own.
protocol UploadPixelSource: Sendable {
    /// The image at `url` (in the staging folder, opened read-only and passed
    /// on as a descriptor) as pixels, or an UploadDecodeFailure, or another
    /// error when the decoder itself failed.
    func decode(imageAt url: URL, declaredType: String?, maxPixels: Int, allowWebP: Bool) throws -> DecodedPixels
}

enum UploadNormalizeError: Error, Equatable {
    /// The PNG would be over the limit (413).
    case tooLarge
    /// The disk filled up (507).
    case diskFull
    /// The encoder or what it wrote was not as it must be (500; the detail
    /// goes to the log only).
    case failed(String)

    var response: HTTPResponse {
        switch self {
        case .tooLarge:
            return .error(413, "the image is too large once kept as a PNG (GET /api/capabilities, uploads.max_stored_bytes)",
                          code: "normalized_too_large")
        case .diskFull:
            return .error(507, "there is not enough free disk space for the upload", code: "disk_full")
        case .failed(let detail):
            APIUploadStore.log.error("normalizing an upload: \(detail, privacy: .public)")
            return .error(500, "the image could not be kept", code: "normalize_failed")
        }
    }
}

/// The decoder itself failing, as opposed to the image (UploadDecodeFailure).
enum UploadDecoderError: Error, Equatable {
    /// It did not finish in time (and was stopped) (503).
    case timedOut
    /// It is not there or could not be started, or stopped answering (503).
    case unavailable
    /// What it sent back was not what was asked for (503; the detail goes
    /// to the log only).
    case failed(String)

    var response: HTTPResponse {
        switch self {
        case .timedOut:
            return .error(503, "the image took too long to decode", code: "decode_timeout")
        case .unavailable:
            return .error(503, "the image decoder is not available; try again shortly", code: "decoder_unavailable")
        case .failed(let detail):
            APIUploadStore.log.error("image decoder: \(detail, privacy: .public)")
            return .error(503, "the image decoder failed; try again shortly", code: "decoder_unavailable")
        }
    }
}

extension UploadDecodeFailure {
    var response: HTTPResponse {
        switch self {
        case .unsupported:
            return .error(415, "the file is not an image type taken here (GET /api/capabilities, uploads.allowed_content_types)",
                          code: "unsupported_type")
        case .animated:
            return .error(415, "animated images are not taken; send a still PNG, JPEG or WebP", code: "animated_image")
        case .typeMismatch(let declared, let actual):
            return .error(415, "the part says \(Self.shown(declared)) but the file is \(actual)", code: "type_mismatch")
        case .tooManyPixels(let width, let height):
            return .error(413, "\(width)x\(height) is more pixels than the limit (GET /api/capabilities, uploads.max_pixels)",
                          code: "too_many_pixels")
        case .unreadable:
            return .error(415, "the file cannot be read as an image", code: "unreadable_image")
        }
    }

    /// A declared type as the client sent it, short and printable.
    private static func shown(_ type: String) -> String {
        String(type.unicodeScalars.filter { $0.isASCII && $0.value >= 0x20 && $0 != "\"" }.prefix(80))
    }
}

enum UploadNormalizer {
    /// The profile an upload normalized here is kept under.
    static let profile = APIUploadRecord.profile

    /// Encodes `decoded` as the normalized PNG at `output` (a new file, the
    /// owner's only), at most `maxBytes`. The file is gone when it throws.
    static func normalize(_ decoded: DecodedPixels, source: FileFacts, to output: URL,
                          maxBytes: Int) throws -> NormalizedUpload {
        let width = decoded.width, height = decoded.height
        guard width > 0, height > 0, width <= H3R1.maxPixels / height,
              decoded.pixels.count == H3R1.pixelBytes(width: width, height: height) else {
            throw UploadNormalizeError.failed("the pixels are not the size they say")
        }
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let provider = CGDataProvider(data: decoded.pixels as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                                  bytesPerRow: width * 4, space: space,
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue
                                      | CGBitmapInfo.byteOrder32Big.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false,
                                  intent: .defaultIntent) else {
            throw UploadNormalizeError.failed("no image from the pixels")
        }
        let fd = open(output.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else {
            throw errno == ENOSPC ? UploadNormalizeError.diskFull
                : UploadNormalizeError.failed("cannot make the PNG: \(String(cString: strerror(errno)))")
        }
        var kept = false
        defer {
            close(fd)
            if !kept { unlink(output.path) }
        }
        let sink = BoundedFileSink(fd: fd, limit: maxBytes)
        let filter = PNGChunkFilter(width: width, height: height, sink: sink)
        try encode(image, into: filter)
        try sink.flush()
        guard fsync(fd) == 0 else {
            throw errno == ENOSPC ? UploadNormalizeError.diskFull
                : UploadNormalizeError.failed("cannot write the PNG: \(String(cString: strerror(errno)))")
        }
        let stored = FileFacts(mime: "image/png", bytes: sink.written, sha256: sink.digest())
        kept = true
        return NormalizedUpload(source: source, stored: stored, width: width, height: height, stagedOutput: output)
    }

    /// ImageIO's PNG encoder, its output going through `filter` as it comes.
    private static func encode(_ image: CGImage, into filter: PNGChunkFilter) throws {
        var callbacks = CGDataConsumerCallbacks(
            putBytes: { info, bytes, count in
                let filter = Unmanaged<PNGChunkFilter>.fromOpaque(info!).takeUnretainedValue()
                return filter.feed(UnsafeRawBufferPointer(start: bytes, count: count)) ? count : 0
            },
            releaseConsumer: nil)
        let info = Unmanaged.passUnretained(filter).toOpaque()
        let finished: Bool = withExtendedLifetime(filter) {
            guard let consumer = CGDataConsumer(info: info, cbks: &callbacks),
                  let destination = CGImageDestinationCreateWithDataConsumer(consumer, UTType.png.identifier as CFString,
                                                                             1, nil) else { return false }
            // No properties: nothing of the original, and nothing asked for.
            CGImageDestinationAddImage(destination, image, nil)
            return CGImageDestinationFinalize(destination)
        }
        if let error = filter.error { throw error }
        guard finished else { throw UploadNormalizeError.failed("the PNG encoder failed") }
        try filter.finish()
    }
}

/// Writes to a descriptor through a buffer, never past `limit` bytes in all:
/// a write that would go over is not made (count > limit - written).
final class BoundedFileSink {
    private let fd: Int32
    let limit: Int
    private(set) var written = 0
    private var buffer: [UInt8] = []
    private var hasher = SHA256()
    private static let bufferBytes = 1 << 20

    init(fd: Int32, limit: Int) {
        self.fd = fd
        self.limit = limit
        buffer.reserveCapacity(Self.bufferBytes)
    }

    func write(_ bytes: UnsafeRawBufferPointer) throws {
        guard bytes.count <= limit - written else { throw UploadNormalizeError.tooLarge }
        written += bytes.count
        hasher.update(bufferPointer: bytes)
        if buffer.count + bytes.count > Self.bufferBytes { try flush() }
        if bytes.count >= Self.bufferBytes {
            try writeOut(bytes)
        } else {
            buffer.append(contentsOf: bytes)
        }
    }

    func write(_ bytes: [UInt8]) throws {
        try bytes.withUnsafeBytes { try write($0) }
    }

    func flush() throws {
        guard !buffer.isEmpty else { return }
        try buffer.withUnsafeBytes { try writeOut($0) }
        buffer.removeAll(keepingCapacity: true)
    }

    func digest() -> String {
        hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private func writeOut(_ bytes: UnsafeRawBufferPointer) throws {
        var offset = 0
        while offset < bytes.count {
            let n = Darwin.write(fd, bytes.baseAddress! + offset, bytes.count - offset)
            if n < 0 {
                if errno == EINTR { continue }
                throw errno == ENOSPC || errno == EDQUOT ? UploadNormalizeError.diskFull
                    : UploadNormalizeError.failed("cannot write the PNG: \(String(cString: strerror(errno)))")
            }
            offset += n
        }
    }
}

/// Checks a PNG as it streams by and passes on only: the signature, IHDR
/// (RGBA8 of the expected size, not interlaced), one sRGB made here, the
/// IDATs - one run of them - and an empty IEND, with nothing after. Every
/// chunk's CRC is checked. Ancillary chunks (eXIf, gAMA, iCCP, text...) are
/// left out; any other critical chunk, or a structure out of order, fails.
final class PNGChunkFilter {
    static let signature: [UInt8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
    /// The standard sRGB chunk this filter writes after IHDR (perceptual).
    static let sRGBChunk: [UInt8] = chunk("sRGB", [0])

    private enum Stage { case signature, header, data, crc, done }

    private let width: Int
    private let height: Int
    private let sink: BoundedFileSink
    private(set) var error: Error?

    private var stage = Stage.signature
    private var pending: [UInt8] = []   // the signature, a chunk header, a CRC
    private var type = ""
    private var remaining = 0           // data bytes left in the chunk
    private var crc: uLong = 0
    private var small: [UInt8] = []     // the data of IHDR and sRGB
    private var sawHeader = false
    private var sawSRGB = false
    private var idatState = 0           // 0 none yet, 1 in the run, 2 after it

    init(width: Int, height: Int, sink: BoundedFileSink) {
        self.width = width
        self.height = height
        self.sink = sink
    }

    static func chunk(_ type: String, _ data: [UInt8]) -> [UInt8] {
        let typeBytes = Array(type.utf8)
        var out = withUnsafeBytes(of: UInt32(data.count).bigEndian) { Array($0) } + typeBytes + data
        let crc = (typeBytes + data).withUnsafeBufferPointer { crc32(0, $0.baseAddress, uInt($0.count)) }
        out += withUnsafeBytes(of: UInt32(crc).bigEndian) { Array($0) }
        return out
    }

    /// Takes the next bytes; false (with `error` set) once something is wrong.
    func feed(_ bytes: UnsafeRawBufferPointer) -> Bool {
        guard error == nil else { return false }
        do {
            var input = bytes[...]
            while !input.isEmpty { input = try step(input) }
            return true
        } catch {
            self.error = error
            return false
        }
    }

    /// After the encoder has finished: whether the PNG was whole.
    func finish() throws {
        if let error { throw error }
        guard stage == .done else { throw UploadNormalizeError.failed("the PNG ended early") }
        try sink.flush()
    }

    private func fail(_ why: String) -> UploadNormalizeError { .failed("PNG: \(why)") }

    /// Consumes what it can of `input` for the current stage.
    private func step(_ input: Slice<UnsafeRawBufferPointer>) throws -> Slice<UnsafeRawBufferPointer> {
        switch stage {
        case .signature, .header, .crc:
            let need = (stage == .signature ? 8 : stage == .header ? 8 : 4) - pending.count
            let take = min(need, input.count)
            pending.append(contentsOf: input.prefix(take))
            if pending.count == (stage == .signature ? 8 : stage == .header ? 8 : 4) {
                let bytes = pending
                pending.removeAll(keepingCapacity: true)
                switch stage {
                case .signature: try signatureDone(bytes)
                case .header: try headerDone(bytes)
                default: try crcDone(bytes)
                }
            }
            return input.dropFirst(take)
        case .data:
            let take = min(remaining, input.count)
            let part = UnsafeRawBufferPointer(rebasing: input.prefix(take))
            crc = crc32(crc, part.baseAddress?.assumingMemoryBound(to: Bytef.self), uInt(take))
            if type == "IDAT" {
                try sink.write(part)
            } else if type == "IHDR" || type == "sRGB" {
                small.append(contentsOf: part)
            }
            remaining -= take
            if remaining == 0 { stage = .crc }
            return input.dropFirst(take)
        case .done:
            throw fail("bytes after IEND")
        }
    }

    private func signatureDone(_ bytes: [UInt8]) throws {
        guard bytes == Self.signature else { throw fail("no PNG signature") }
        try sink.write(bytes)
        stage = .header
    }

    private func headerDone(_ bytes: [UInt8]) throws {
        let length = bytes.prefix(4).reduce(0) { $0 << 8 | Int($1) }
        let typeBytes = Array(bytes.suffix(4))
        guard length <= 0x7FFF_FFFF,
              typeBytes.allSatisfy({ (0x41 ... 0x5A).contains($0) || (0x61 ... 0x7A).contains($0) }) else {
            throw fail("a malformed chunk header")
        }
        type = String(decoding: typeBytes, as: UTF8.self)
        remaining = length
        crc = typeBytes.withUnsafeBufferPointer { crc32(0, $0.baseAddress, uInt($0.count)) }
        small.removeAll(keepingCapacity: true)
        let critical = typeBytes[0] & 0x20 == 0
        switch type {
        case "IHDR":
            guard !sawHeader, length == 13 else { throw fail("IHDR again or of the wrong length") }
        case "sRGB":
            guard sawHeader, !sawSRGB, idatState == 0, length == 1 else { throw fail("sRGB out of place") }
        case "IDAT":
            guard sawHeader, idatState != 2 else { throw fail("IDAT out of place") }
            if idatState == 0 {
                try sink.write(Self.sRGBChunk) // the one sRGB, before the image data
                idatState = 1
            }
            try sink.write(bytes)
        case "IEND":
            guard idatState != 0, length == 0 else { throw fail("IEND early or not empty") }
        default:
            guard sawHeader else { throw fail("a chunk before IHDR") }
            guard !critical else { throw fail("an unknown critical chunk \(type)") }
            // Ancillary: left out. The IDATs stay one run.
            if idatState == 1 { idatState = 2 }
        }
        stage = remaining == 0 ? .crc : .data
    }

    private func crcDone(_ bytes: [UInt8]) throws {
        let expected = bytes.reduce(UInt32(0)) { $0 << 8 | UInt32($1) }
        guard uLong(expected) == crc else { throw fail("a bad CRC in \(type)") }
        switch type {
        case "IHDR":
            try checkHeader(small)
            try sink.write(Self.chunk("IHDR", small))
            sawHeader = true
        case "sRGB":
            guard let intent = small.first, intent <= 3 else { throw fail("a malformed sRGB") }
            sawSRGB = true
        case "IDAT":
            try sink.write(bytes)
        case "IEND":
            try sink.write(Self.chunk("IEND", []))
            stage = .done
            return
        default:
            break
        }
        stage = .header
    }

    /// RGBA8 of the expected size, deflate, the standard filters, no interlace.
    private func checkHeader(_ data: [UInt8]) throws {
        let w = data.prefix(4).reduce(0) { $0 << 8 | Int($1) }
        let h = data.dropFirst(4).prefix(4).reduce(0) { $0 << 8 | Int($1) }
        guard w == width, h == height else { throw fail("IHDR says \(w)x\(h), not \(width)x\(height)") }
        guard data[8] == 8, data[9] == 6 else { throw fail("not RGBA8 (depth \(data[8]), colour type \(data[9]))") }
        guard data[10] == 0, data[11] == 0, data[12] == 0 else { throw fail("an unexpected compression, filter or interlace") }
    }
}

/// The shape of a kept PNG, read from its chunk headers alone (no image
/// decoding, no CRC): what a publish checks again before keeping it.
enum PNGLayout {
    static func isNormalized(fileAt path: String, width: Int, height: Int, bytes: Int) -> Bool {
        guard let handle = FileHandle(forReadingAtPath: path) else { return false }
        defer { try? handle.close() }
        func read(_ count: Int) -> [UInt8]? {
            guard let data = try? handle.read(upToCount: count), data.count == count else { return nil }
            return [UInt8](data)
        }
        guard read(8) == PNGChunkFilter.signature else { return false }
        var offset = 8
        var types: [String] = []
        while offset < bytes {
            guard let header = read(8) else { return false }
            let length = header.prefix(4).reduce(0) { $0 << 8 | Int($1) }
            let type = String(decoding: header.suffix(4), as: UTF8.self)
            if type == "IHDR" {
                guard length == 13, let data = read(13) else { return false }
                let w = data.prefix(4).reduce(0) { $0 << 8 | Int($1) }
                let h = data.dropFirst(4).prefix(4).reduce(0) { $0 << 8 | Int($1) }
                guard w == width, h == height, data[8] == 8, data[9] == 6, data[12] == 0 else { return false }
                try? handle.seek(toOffset: UInt64(offset + 8 + 13 + 4))
            } else {
                try? handle.seek(toOffset: UInt64(offset + 8 + length + 4))
            }
            types.append(type)
            offset += 12 + length
        }
        guard offset == bytes, types.count >= 4, types[0] == "IHDR", types[1] == "sRGB", types.last == "IEND",
              types.dropFirst(2).dropLast().allSatisfy({ $0 == "IDAT" }) else { return false }
        return true
    }
}
