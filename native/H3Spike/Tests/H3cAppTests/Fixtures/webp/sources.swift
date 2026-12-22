// The pictures the WebP fixtures are made from (make.sh): a crop of the
// teapot photo, opaque and with an alpha ramp, a smaller crop, a pattern
// whose fully transparent pixels still hold colour, and EXIF blocks with
// orientation 6 and 8 as a WebP EXIF chunk holds them (TIFF, no "Exif" prefix).
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

let photo = CommandLine.arguments[1], out = URL(fileURLWithPath: CommandLine.arguments[2])
let srgb = CGColorSpace(name: CGColorSpace.sRGB)!

func save(_ image: CGImage, _ name: String) {
    let destination = CGImageDestinationCreateWithURL(out.appendingPathComponent(name) as CFURL,
                                                      UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(destination, image, nil)
    precondition(CGImageDestinationFinalize(destination))
}

/// RGBA8, not premultiplied, top row first, from `pixel(x, y)`.
func picture(_ width: Int, _ height: Int, _ pixel: (Int, Int) -> (UInt8, UInt8, UInt8, UInt8)) -> CGImage {
    var bytes = [UInt8](repeating: 0, count: width * height * 4)
    for y in 0 ..< height {
        for x in 0 ..< width {
            let (r, g, b, a) = pixel(x, y)
            bytes.replaceSubrange((y * width + x) * 4 ..< (y * width + x) * 4 + 4, with: [r, g, b, a])
        }
    }
    let provider = CGDataProvider(data: Data(bytes) as CFData)!
    return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                   space: srgb, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                   provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
}

/// The photo scaled to `width` across and cropped to `height` in the middle,
/// as RGBA8 samples.
func crop(_ width: Int, _ height: Int) -> [UInt8] {
    let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: photo) as CFURL, nil)!
    let image = CGImageSourceCreateImageAtIndex(source, 0, nil)!
    let scaled = width * image.height / image.width
    let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                            space: srgb, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    context.interpolationQuality = .high
    context.draw(image, in: CGRect(x: 0, y: (height - scaled) / 2, width: width, height: scaled))
    return [UInt8](UnsafeBufferPointer(start: context.data!.assumingMemoryBound(to: UInt8.self), count: width * height * 4))
}

let big = crop(384, 256), small = crop(192, 128)
save(picture(384, 256) { x, y in let i = (y * 384 + x) * 4; return (big[i], big[i + 1], big[i + 2], 255) }, "photo.png")
save(picture(192, 128) { x, y in let i = (y * 192 + x) * 4; return (small[i], small[i + 1], small[i + 2], 255) }, "small.png")
save(picture(384, 256) { x, y in
    let i = (y * 384 + x) * 4
    return (big[i], big[i + 1], big[i + 2], UInt8(255 * (0.8 * Double(x) / 383 + 0.2 * Double(y) / 255)))
}, "photo-alpha.png")
save(picture(240, 160) { x, y in
    let alpha: UInt8 = y < 80 ? UInt8(255 * x / 239) : ((x / 20 + y / 20) % 2 == 1 ? 255 : 0)
    return (UInt8(x * 7 % 256), UInt8(y * 5 % 256), UInt8((x + y) * 3 % 256), alpha)
}, "pattern-alpha.png")
for orientation: UInt16 in [6, 8] {
    var tiff: [UInt8] = Array("II*\0".utf8) + [8, 0, 0, 0] + [1, 0]
    tiff += [0x12, 0x01, 3, 0, 1, 0, 0, 0, UInt8(orientation), 0, 0, 0] + [0, 0, 0, 0]
    try! Data(tiff).write(to: out.appendingPathComponent("exif\(orientation).bin"))
}
