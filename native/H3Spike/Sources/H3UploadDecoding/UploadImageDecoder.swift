import CoreGraphics
import Foundation
import H3UploadWire
import ImageIO
import UniformTypeIdentifiers

// The one place an uploaded original is opened as an image (GitHub issue
// #18, v1.1 rev. 3, 4.1): linked into the isolated decoder service and the
// tests, never into the app. It decodes exactly as the app's reader does
// (h3_copy_oriented_image in src/io/h3_av_reader.m): a thumbnail of index 0,
// always made from the image itself, with its orientation applied and its
// largest side the image's own; then draws it 1:1 into premultiplied sRGB
// RGBA8. Nothing of the original - its properties, EXIF, ICC profile,
// embedded thumbnail or trailing data - goes on.

public enum UploadImageDecoder {
    /// Decodes `data`, checking in this order: its real format, whether it is
    /// animated, its declared type against the real one, its size and pixel
    /// count, and that it decodes to the size it says.
    public static func decode(_ data: Data, declaredType: String?, maxPixels: Int,
                              allowWebP: Bool) throws -> DecodedPixels {
        let kind = try sniff(data, allowWebP: allowWebP)
        if let declared = declaredType.map(normalizedType), !declared.isEmpty, declared != "application/octet-stream",
           declared != kind.contentType {
            throw UploadDecodeFailure.typeMismatch(declared: declared, actual: kind.contentType)
        }
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let type = CGImageSourceGetType(source) as String?, type == uti(of: kind).identifier else {
            throw UploadDecodeFailure.unreadable
        }
        guard CGImageSourceGetCount(source) == 1 else { throw UploadDecodeFailure.animated }
        // As the reader asks: no options.
        guard let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = (properties[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
              let height = (properties[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue,
              width > 0, height > 0 else {
            throw UploadDecodeFailure.unreadable
        }
        guard width <= maxPixels / height else { throw UploadDecodeFailure.tooManyPixels(width: width, height: height) }
        let orientation = (properties[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1
        let turned = (5 ... 8).contains(orientation)
        let uprightWidth = turned ? height : width, uprightHeight = turned ? width : height

        // h3_copy_oriented_image's call, option for option.
        let options = [kCGImageSourceCreateThumbnailWithTransform: true,
                       kCGImageSourceCreateThumbnailFromImageAlways: true,
                       kCGImageSourceThumbnailMaxPixelSize: max(width, height)] as CFDictionary
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options),
              image.width == uprightWidth, image.height == uprightHeight else {
            throw UploadDecodeFailure.unreadable
        }
        return DecodedPixels(kind: kind, width: uprightWidth, height: uprightHeight,
                             pixels: try render(image, width: uprightWidth, height: uprightHeight))
    }

    /// The image drawn 1:1 into premultiplied sRGB RGBA8, rows top first.
    private static func render(_ image: CGImage, width: Int, height: Int) throws -> Data {
        let bytesPerRow = width * 4
        var pixels = Data(count: bytesPerRow * height)
        let drawn = pixels.withUnsafeMutableBytes { buffer -> Bool in
            guard let space = CGColorSpace(name: CGColorSpace.sRGB),
                  let context = CGContext(data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: bytesPerRow, space: space,
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                                              | CGBitmapInfo.byteOrder32Big.rawValue) else { return false }
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw UploadDecodeFailure.unreadable }
        return pixels
    }

    /// image/jpg and image/pjpeg are other names for image/jpeg.
    public static func normalizedType(_ type: String) -> String {
        let lowered = type.trimmingCharacters(in: .whitespaces).lowercased()
        return ["image/jpg", "image/pjpeg"].contains(lowered) ? "image/jpeg" : lowered
    }

    private static func uti(of kind: UploadSourceKind) -> UTType {
        switch kind {
        case .png: return .png
        case .jpeg: return .jpeg
        case .webp: return .webP
        }
    }

    /// The format from the first bytes; an animated PNG or WebP is found
    /// from its chunks.
    static func sniff(_ data: Data, allowWebP: Bool) throws -> UploadSourceKind {
        let bytes = [UInt8](data.prefix(16))
        if bytes.starts(with: [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) {
            if try pngIsAnimated(data) { throw UploadDecodeFailure.animated }
            return .png
        }
        if bytes.starts(with: [0xFF, 0xD8, 0xFF]) { return .jpeg }
        if bytes.count >= 12, bytes.starts(with: Array("RIFF".utf8)), Array(bytes[8 ..< 12]) == Array("WEBP".utf8) {
            guard allowWebP else { throw UploadDecodeFailure.unsupported }
            if try webPIsAnimated(data) { throw UploadDecodeFailure.animated }
            return .webp
        }
        throw UploadDecodeFailure.unsupported
    }

    private static func word(_ data: Data, at offset: Int, bigEndian: Bool) -> Int {
        let slice = data[data.startIndex + offset ..< data.startIndex + offset + 4]
        return (bigEndian ? Array(slice) : slice.reversed()).reduce(0) { $0 << 8 | Int($1) }
    }

    /// Whether a PNG has an acTL chunk (an APNG) before its image data,
    /// walking the chunks by their lengths.
    private static func pngIsAnimated(_ data: Data) throws -> Bool {
        var offset = 8
        for _ in 0 ..< 10_000 {
            guard offset + 8 <= data.count else { throw UploadDecodeFailure.unreadable }
            let length = word(data, at: offset, bigEndian: true)
            let type = String(decoding: data[data.startIndex + offset + 4 ..< data.startIndex + offset + 8], as: UTF8.self)
            if type == "acTL" { return true }
            if type == "IDAT" || type == "IEND" { return false }
            offset += 12 + length
        }
        throw UploadDecodeFailure.unreadable
    }

    /// Whether a WebP is animated: the ANIM flag of its VP8X chunk, or an
    /// ANIM or ANMF chunk, walking the RIFF chunks by their lengths.
    private static func webPIsAnimated(_ data: Data) throws -> Bool {
        var offset = 12
        for _ in 0 ..< 10_000 {
            guard offset + 8 <= data.count else { return false }
            let type = String(decoding: data[data.startIndex + offset ..< data.startIndex + offset + 4], as: UTF8.self)
            let length = word(data, at: offset + 4, bigEndian: false)
            if type == "ANIM" || type == "ANMF" { return true }
            if type == "VP8X" {
                guard offset + 9 <= data.count else { throw UploadDecodeFailure.unreadable }
                if data[data.startIndex + offset + 8] & 0x02 != 0 { return true }
            }
            offset += 8 + length + (length & 1)
        }
        throw UploadDecodeFailure.unreadable
    }
}
