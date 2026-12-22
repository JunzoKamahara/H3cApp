import CoreGraphics
import Foundation
import H3UploadWire
import ImageIO
import UniformTypeIdentifiers
import zlib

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
    /// The pixels are drawn into a buffer of their own, freed with the
    /// returned Data: drawn into a Data(count:) buffer instead, as an earlier
    /// version did, each picture this size left about its decoded size
    /// (160 MB at 8192 x 4096) in the decoder service for as long as it
    /// ran (C4, docs/plans/ISSUE18_UPLOADS.ja.md 8.5).
    private static func render(_ image: CGImage, width: Int, height: Int) throws -> Data {
        let bytesPerRow = width * 4
        let count = bytesPerRow * height
        guard let buffer = calloc(1, count) else { throw UploadDecodeFailure.unreadable }
        let drawn: Bool = {
            guard let space = CGColorSpace(name: CGColorSpace.sRGB),
                  let context = CGContext(data: buffer, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: bytesPerRow, space: space,
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                                              | CGBitmapInfo.byteOrder32Big.rawValue) else { return false }
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }()
        guard drawn else {
            free(buffer)
            throw UploadDecodeFailure.unreadable
        }
        return Data(bytesNoCopy: buffer, count: count, deallocator: .free)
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
    /// from its chunks. A file cut short is refused here (ImageIO would draw
    /// what there is and leave the rest blank): a PNG must reach IEND with
    /// every chunk whole and its CRC right, a JPEG must end its image data
    /// with EOI.
    static func sniff(_ data: Data, allowWebP: Bool) throws -> UploadSourceKind {
        let bytes = [UInt8](data.prefix(16))
        if bytes.starts(with: [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) {
            if try pngIsAnimated(data) { throw UploadDecodeFailure.animated }
            return .png
        }
        if bytes.starts(with: [0xFF, 0xD8, 0xFF]) {
            guard jpegIsWhole(data) else { throw UploadDecodeFailure.unreadable }
            return .jpeg
        }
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

    /// Whether a PNG has an acTL chunk (an APNG), walking every chunk by its
    /// length to IEND; a chunk cut short, a wrong CRC or no IEND is
    /// unreadable. What follows IEND is ignored (ImageIO stops there too).
    private static func pngIsAnimated(_ data: Data) throws -> Bool {
        var offset = 8
        var animated = false
        while true {
            guard offset + 12 <= data.count else { throw UploadDecodeFailure.unreadable }
            let length = word(data, at: offset, bigEndian: true)
            guard length <= 0x7FFF_FFFF, length <= data.count - offset - 12 else { throw UploadDecodeFailure.unreadable }
            let typeAndData = data.startIndex + offset + 4 ..< data.startIndex + offset + 8 + length
            let crc = data[typeAndData].withUnsafeBytes { raw -> UInt32 in
                UInt32(truncatingIfNeeded: crc32(0, raw.bindMemory(to: Bytef.self).baseAddress, uInt(raw.count)))
            }
            guard crc == UInt32(word(data, at: offset + 8 + length, bigEndian: true)) else {
                throw UploadDecodeFailure.unreadable
            }
            let type = String(decoding: data[data.startIndex + offset + 4 ..< data.startIndex + offset + 8], as: UTF8.self)
            if type == "acTL" { animated = true }
            if type == "IEND" { return animated }
            offset += 12 + length
        }
    }

    /// Whether a JPEG's segments are whole up to its first scan and EOI
    /// follows it (an embedded thumbnail's EOI is inside its APP segment,
    /// which is skipped by its length; in the scan data 0xFF is followed by
    /// 0x00, RST or a marker, and EOI ends it). Bytes after EOI are ignored.
    private static func jpegIsWhole(_ data: Data) -> Bool {
        let bytes = [UInt8](data)
        var offset = 2
        while true {
            while offset < bytes.count, bytes[offset] == 0xFF, offset + 1 < bytes.count, bytes[offset + 1] == 0xFF {
                offset += 1 // fill bytes
            }
            guard offset + 4 <= bytes.count, bytes[offset] == 0xFF else { return false }
            let marker = bytes[offset + 1]
            if marker == 0xD9 || marker == 0x00 || (0xD0 ... 0xD8).contains(marker) { return false }
            let length = Int(bytes[offset + 2]) << 8 | Int(bytes[offset + 3])
            guard length >= 2, offset + 2 + length <= bytes.count else { return false }
            offset += 2 + length
            if marker == 0xDA { break }
        }
        var i = offset
        while i + 1 < bytes.count {
            if bytes[i] == 0xFF, bytes[i + 1] == 0xD9 { return true }
            i += 1
        }
        return false
    }

    /// Whether a still WebP's container holds together, read as libwebp's
    /// demuxer reads it, and whether the WebP is animated (the ANIM flag of
    /// its VP8X chunk, or an ANIM or ANMF chunk). Unreadable: a RIFF size
    /// the file does not reach (a file cut short), or that its chunks do
    /// not fill exactly; a chunk running past it; a layout the format does
    /// not have - no image or two, a second VP8X, ICCP, EXIF or XMP, ICCP
    /// after the image, ALPH anywhere but right before a lossy image, an
    /// ICC flag its chunks contradict, anything besides the image in the
    /// simple format; a canvas other than the image's own size; an image
    /// header that is not a shown key frame's (VP8) or not version 0
    /// (VP8L), or whose first partition runs past its chunk; an alpha
    /// header libwebp refuses, or raw alpha shorter than the image. Bytes
    /// after the RIFF are ignored (libwebp and ImageIO stop there too). The
    /// image data itself is not decoded here: data cut short inside a
    /// whole chunk is drawn as far as it goes, as a PNG's within whole
    /// IDAT chunks and a JPEG's before its EOI are.
    private static func webPIsAnimated(_ data: Data) throws -> Bool {
        let bytes = [UInt8](data)
        let unreadable = UploadDecodeFailure.unreadable
        func le32(_ at: Int) -> Int { Int(bytes[at]) | Int(bytes[at + 1]) << 8 | Int(bytes[at + 2]) << 16 | Int(bytes[at + 3]) << 24 }
        func le24(_ at: Int) -> Int { Int(bytes[at]) | Int(bytes[at + 1]) << 8 | Int(bytes[at + 2]) << 16 }
        guard bytes.count >= 12 else { throw unreadable }
        let riffSize = le32(4)
        guard riffSize >= 12, riffSize & 1 == 0, riffSize <= bytes.count - 8 else { throw unreadable }
        let end = 8 + riffSize
        struct Chunk { let type: String; let start: Int; let length: Int }
        var chunks: [Chunk] = []
        var offset = 12
        while offset < end {
            guard end - offset >= 8, chunks.count < 1024 else { throw unreadable }
            let length = le32(offset + 4)
            guard length <= end - offset - 8 - (length & 1) else { throw unreadable }
            chunks.append(Chunk(type: String(decoding: bytes[offset ..< offset + 4], as: UTF8.self),
                                start: offset + 8, length: length))
            offset += 8 + length + (length & 1)
        }
        // The image's size from its header.
        func imageSize(_ chunk: Chunk) throws -> (width: Int, height: Int) {
            let at = chunk.start
            if chunk.type == "VP8 " {
                guard chunk.length >= 10 else { throw unreadable }
                let tag = Int(bytes[at]) | Int(bytes[at + 1]) << 8 | Int(bytes[at + 2]) << 16
                guard tag & 1 == 0, (tag >> 1) & 7 <= 3, (tag >> 4) & 1 == 1, tag >> 5 <= chunk.length - 10,
                      bytes[at + 3] == 0x9D, bytes[at + 4] == 0x01, bytes[at + 5] == 0x2A else { throw unreadable }
                let width = (Int(bytes[at + 6]) | Int(bytes[at + 7]) << 8) & 0x3FFF
                let height = (Int(bytes[at + 8]) | Int(bytes[at + 9]) << 8) & 0x3FFF
                guard width > 0, height > 0 else { throw unreadable }
                return (width, height)
            }
            guard chunk.length >= 5, bytes[at] == 0x2F else { throw unreadable }
            let bits = le32(at + 1)
            guard bits >> 29 == 0 else { throw unreadable }
            return ((bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1)
        }
        guard let first = chunks.first else { throw unreadable }
        if first.type == "VP8 " || first.type == "VP8L" {
            guard chunks.count == 1 else { throw unreadable }
            _ = try imageSize(first)
            return false
        }
        guard first.type == "VP8X", first.length == 10 else { throw unreadable }
        let flags = bytes[first.start]
        if flags & 0x02 != 0 { return true }
        var image: Int?, alpha: Int?, profile: Int?, exif: Int?, xmp: Int?
        for (index, chunk) in chunks.enumerated().dropFirst() {
            switch chunk.type {
            case "ANIM", "ANMF":
                return true
            case "VP8X":
                throw unreadable
            case "ICCP":
                guard image == nil, alpha == nil, profile == nil else { throw unreadable }
                profile = index
            case "ALPH":
                guard image == nil, alpha == nil else { throw unreadable }
                alpha = index
            case "VP8 ", "VP8L":
                guard image == nil else { throw unreadable }
                image = index
            case "EXIF":
                guard exif == nil else { throw unreadable }
                exif = index
            case "XMP ":
                guard xmp == nil else { throw unreadable }
                xmp = index
            default:
                break // unknown chunks are skipped, as the format says
            }
        }
        guard let image, (flags & 0x20 != 0) == (profile != nil) else { throw unreadable }
        let size = try imageSize(chunks[image])
        guard size.width == le24(first.start + 4) + 1, size.height == le24(first.start + 7) + 1 else { throw unreadable }
        if let alpha {
            let chunk = chunks[alpha]
            guard alpha == image - 1, chunks[image].type == "VP8 ", chunk.length >= 1 else { throw unreadable }
            let header = Int(bytes[chunk.start])
            let method = header & 3, preprocessing = header >> 4 & 3
            guard method <= 1, preprocessing <= 1, header >> 6 == 0 else { throw unreadable }
            if method == 0 { guard chunk.length - 1 >= size.width * size.height else { throw unreadable } }
        }
        return false
    }
}
