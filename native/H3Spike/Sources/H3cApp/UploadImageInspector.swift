import Foundation
import ImageIO
import UniformTypeIdentifiers

/// What an uploaded image turned out to be: its real format (from its own
/// bytes, never from the name or the declared type), the extension it is
/// kept under, and its size as shown - after the EXIF orientation.
struct UploadImageInfo: Equatable, Sendable {
    let contentType: String
    let fileExtension: String
    let width: Int
    let height: Int
}

enum UploadImageError: Error, Equatable {
    /// Not a PNG or a JPEG (or WebP where taken) (415).
    case unsupported
    /// An animated image: APNG, an animated WebP, several frames (415).
    case animated
    /// The declared type is an image type other than the real one (415).
    case typeMismatch(declared: String, actual: String)
    /// Width x height over the limit (413).
    case tooManyPixels(width: Int, height: Int)
    /// Its format but not readable as an image (415).
    case unreadable

    var response: HTTPResponse {
        switch self {
        case .unsupported:
            return .error(415, "the file is not an image type taken here (GET /api/capabilities, uploads.allowed_content_types)",
                          code: "unsupported_type")
        case .animated:
            return .error(415, "animated images are not taken; send a still PNG or JPEG", code: "animated_image")
        case .typeMismatch(let declared, let actual):
            return .error(415, "the part says \(declared) but the file is \(actual)", code: "type_mismatch")
        case .tooManyPixels(let width, let height):
            return .error(413, "\(width)x\(height) is more pixels than the limit (GET /api/capabilities, uploads.max_pixels)",
                          code: "too_many_pixels")
        case .unreadable:
            return .error(415, "the file cannot be read as an image", code: "unreadable_image")
        }
    }
}

enum UploadImageInspector {
    /// Checks the image at `url`, in this order: its real format, whether
    /// it is animated, its declared type against the real one, its size and
    /// pixel count, and whether it decodes at all.
    static func inspect(_ url: URL, declaredType: String?, maxPixels: Int, allowWebP: Bool) throws -> UploadImageInfo {
        let format = try sniff(url, allowWebP: allowWebP)
        if let declared = declaredType.map(normalized), !declared.isEmpty, declared != "application/octet-stream",
           declared != format.contentType {
            throw UploadImageError.typeMismatch(declared: declared, actual: format.contentType)
        }
        let options = [kCGImageSourceShouldCache: false] as CFDictionary
        guard let source = CGImageSourceCreateWithURL(url as CFURL, options),
              let type = CGImageSourceGetType(source) as String?, type == format.uti.identifier else {
            throw UploadImageError.unreadable
        }
        guard CGImageSourceGetCount(source) == 1 else { throw UploadImageError.animated }
        guard let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, options) as? [CFString: Any],
              let width = (properties[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
              let height = (properties[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue,
              width > 0, height > 0 else {
            throw UploadImageError.unreadable
        }
        guard width <= maxPixels / height else { throw UploadImageError.tooManyPixels(width: width, height: height) }
        // Metadata can be readable while the picture is not: decode it, small.
        let thumbnailOptions = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                kCGImageSourceThumbnailMaxPixelSize: 64,
                                kCGImageSourceShouldCacheImmediately: true] as CFDictionary
        guard CGImageSourceCreateThumbnailAtIndex(source, 0, thumbnailOptions) != nil else {
            throw UploadImageError.unreadable
        }
        let orientation = (properties[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1
        let turned = (5 ... 8).contains(orientation)
        return UploadImageInfo(contentType: format.contentType, fileExtension: format.fileExtension,
                               width: turned ? height : width, height: turned ? width : height)
    }

    /// image/jpg and image/pjpeg are other names for image/jpeg.
    static func normalized(_ type: String) -> String {
        let lowered = type.trimmingCharacters(in: .whitespaces).lowercased()
        return ["image/jpg", "image/pjpeg"].contains(lowered) ? "image/jpeg" : lowered
    }

    private struct Format {
        let contentType: String
        let fileExtension: String
        let uti: UTType
    }

    /// The format from the file's first bytes; an animated PNG or WebP is
    /// found from its chunks.
    private static func sniff(_ url: URL, allowWebP: Bool) throws -> Format {
        guard let handle = try? FileHandle(forReadingFrom: url) else { throw UploadImageError.unreadable }
        defer { try? handle.close() }
        let head = (try? handle.read(upToCount: 16)) ?? Data()
        if head.starts(with: [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) {
            if try pngIsAnimated(handle) { throw UploadImageError.animated }
            return Format(contentType: "image/png", fileExtension: "png", uti: .png)
        }
        if head.starts(with: [0xFF, 0xD8, 0xFF]) {
            return Format(contentType: "image/jpeg", fileExtension: "jpg", uti: .jpeg)
        }
        if head.count >= 12, head.starts(with: Array("RIFF".utf8)), head[8 ..< 12] == Data("WEBP".utf8) {
            guard allowWebP else { throw UploadImageError.unsupported }
            if try webPIsAnimated(handle) { throw UploadImageError.animated }
            return Format(contentType: "image/webp", fileExtension: "webp", uti: .webP)
        }
        throw UploadImageError.unsupported
    }

    /// Whether a PNG has an acTL chunk (an APNG) before its image data,
    /// walking the chunks by their lengths.
    private static func pngIsAnimated(_ handle: FileHandle) throws -> Bool {
        var offset: UInt64 = 8
        let size = (try? handle.seekToEnd()) ?? 0
        for _ in 0 ..< 10_000 {
            guard offset + 8 <= size else { throw UploadImageError.unreadable }
            try? handle.seek(toOffset: offset)
            guard let header = try? handle.read(upToCount: 8), header.count == 8 else { throw UploadImageError.unreadable }
            let length = header.prefix(4).reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
            let type = String(decoding: header.suffix(4), as: UTF8.self)
            if type == "acTL" { return true }
            if type == "IDAT" || type == "IEND" { return false }
            offset += 12 + length
        }
        throw UploadImageError.unreadable
    }

    /// Whether a WebP is animated: the ANIM flag of its VP8X chunk, or an
    /// ANIM or ANMF chunk, walking the RIFF chunks by their lengths.
    private static func webPIsAnimated(_ handle: FileHandle) throws -> Bool {
        var offset: UInt64 = 12
        let size = (try? handle.seekToEnd()) ?? 0
        for _ in 0 ..< 10_000 {
            guard offset + 8 <= size else { return false }
            try? handle.seek(toOffset: offset)
            guard let header = try? handle.read(upToCount: 8), header.count == 8 else { throw UploadImageError.unreadable }
            let type = String(decoding: header.prefix(4), as: UTF8.self)
            let length = header.suffix(4).reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
            if type == "ANIM" || type == "ANMF" { return true }
            if type == "VP8X" {
                guard let flags = try? handle.read(upToCount: 1), let byte = flags.first else { throw UploadImageError.unreadable }
                if byte & 0x02 != 0 { return true }
            }
            offset += 8 + length + (length & 1)
        }
        throw UploadImageError.unreadable
    }
}
