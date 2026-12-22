import Foundation

// What the image decoder (an XPC service of its own, H3cAppImageDecoder)
// and the app say to each other about an uploaded image (GitHub issue #18,
// v1.1 rev. 3, 4.1-4.2). The app never opens an original as an image: it
// hands the decoder a read-only descriptor and reads back pixels - a 16-byte
// H3R1 header, then width x height premultiplied sRGB RGBA8 pixels, rows top
// first, no padding - which it encodes as a new PNG itself. No ImageIO here.

/// The real format of an uploaded image, from its own bytes.
public enum UploadSourceKind: UInt32, Sendable, CaseIterable {
    case png = 1
    case jpeg = 2
    case webp = 3

    public var contentType: String {
        switch self {
        case .png: return "image/png"
        case .jpeg: return "image/jpeg"
        case .webp: return "image/webp"
        }
    }
}

/// Why an image was not decoded.
public enum UploadDecodeFailure: Error, Equatable, Sendable {
    /// Not a PNG or a JPEG (or WebP where taken).
    case unsupported
    /// An animated image: APNG, an animated WebP, several frames.
    case animated
    /// The declared type is an image type other than the real one.
    case typeMismatch(declared: String, actual: String)
    /// Width x height over the limit.
    case tooManyPixels(width: Int, height: Int)
    /// Its format but not readable as an image (broken, cut short).
    case unreadable

    /// As a number, for the decoder's reply.
    public var code: Int {
        switch self {
        case .unsupported: return 1
        case .animated: return 2
        case .typeMismatch: return 3
        case .tooManyPixels: return 4
        case .unreadable: return 5
        }
    }

    /// From the decoder's reply; nil for a code that is none of these.
    public init?(code: Int, declared: String = "", actual: String = "", width: Int = 0, height: Int = 0) {
        switch code {
        case 1: self = .unsupported
        case 2: self = .animated
        case 3: self = .typeMismatch(declared: declared, actual: actual)
        case 4: self = .tooManyPixels(width: width, height: height)
        case 5: self = .unreadable
        default: return nil
        }
    }
}

/// An image decoded as the app's reader decodes it (N1): upright, full
/// size, premultiplied sRGB RGBA8, rows top first without padding. Fully
/// transparent pixels are 0 in every channel.
public struct DecodedPixels: Sendable {
    public let kind: UploadSourceKind
    public let width: Int
    public let height: Int
    public let pixels: Data

    public init(kind: UploadSourceKind, width: Int, height: Int, pixels: Data) {
        self.kind = kind
        self.width = width
        self.height = height
        self.pixels = pixels
    }
}

/// The 16-byte header before the pixels: "H3R1", then the kind, the width
/// and the height as little-endian UInt32.
public enum H3R1 {
    public static let headerBytes = 16
    /// The most pixels an upload may have (33,554,432): 128 MiB of RGBA8.
    public static let maxPixels = 32 << 20
    private static let magic: [UInt8] = Array("H3R1".utf8)

    public static func header(kind: UploadSourceKind, width: Int, height: Int) -> Data {
        var data = Data(magic)
        for value in [kind.rawValue, UInt32(width), UInt32(height)] {
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }
        return data
    }

    /// The header's kind and size, or nil when it is not one or names a
    /// size of no pixels or over `maxPixels` - checked before any
    /// multiplication, so nothing is allocated for a header that lies.
    public static func parse(_ data: Data, maxPixels: Int = H3R1.maxPixels)
        -> (kind: UploadSourceKind, width: Int, height: Int)? {
        guard data.count == headerBytes, Array(data.prefix(4)) == magic else { return nil }
        func word(_ offset: Int) -> Int {
            data.dropFirst(offset).prefix(4).reversed().reduce(0) { $0 << 8 | Int($1) }
        }
        guard let kind = UploadSourceKind(rawValue: UInt32(word(4))) else { return nil }
        let width = word(8), height = word(12)
        guard width > 0, height > 0, width <= maxPixels / height else { return nil }
        return (kind, width, height)
    }

    /// The pixels' byte count for a size `parse` accepted.
    public static func pixelBytes(width: Int, height: Int) -> Int { width * height * 4 }
}
