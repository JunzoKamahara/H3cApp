import CH3
import CoreGraphics
import Darwin
import Foundation
import H3UploadDecoding
import H3UploadWire
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import H3cApp

/// How an upload is kept (GitHub issue #18, v1.1 rev. 3, 4.1, N01-N03): a
/// new RGBA8 PNG of the decoded pixels with exactly IHDR, sRGB, IDATs and
/// IEND; and - the point of it - one the app's own reader turns into the same
/// model input, bit for bit, as the original (h3_av_read_image_f32, at the
/// sizes and crops generation uses).
final class UploadNormalizerTests: XCTestCase {
    private var folder: URL!

    override func setUpWithError() throws {
        folder = try UploadTestSupport.temporaryDirectory("upload-normalizer")
    }

    override func tearDown() {
        if let folder { try? FileManager.default.removeItem(at: folder) }
    }

    // MARK: Pictures

    /// A photo-like pattern: gradients, noise, thin lines and hard edges,
    /// optionally gray, with a soft round alpha, 8 or 16 bits.
    static func pattern(width: Int, height: Int, space: CGColorSpace, bits: Int = 8, alpha: Bool = false,
                        gray: Bool = false) -> CGImage {
        var rng: UInt32 = 12345
        let colours = gray ? 1 : 3
        let channels = colours + (alpha ? 1 : 0)
        let bytesPerRow = width * channels * bits / 8
        var buffer = [UInt8](repeating: 0, count: bytesPerRow * height)
        buffer.withUnsafeMutableBytes { raw in
            for y in 0 ..< height {
                for x in 0 ..< width {
                    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5
                    let noise = (Double(rng & 0xFF) / 255 - 0.5) * 0.25
                    var v = [Double(x) / Double(width), Double(y) / Double(height),
                             0.5 + 0.5 * sin(Double(x) * 0.05 + Double(y) * 0.03)]
                    for c in 0 ..< 3 {
                        v[c] += noise
                        if (x / 7) % 9 == 0 || y % 41 == 0 { v[c] = 1 - v[c] }
                        v[c] = min(1, max(0, v[c]))
                    }
                    if gray { v[0] = (v[0] + v[1] + v[2]) / 3 }
                    var a = 1.0
                    if alpha {
                        let r = hypot(Double(x) - Double(width) / 2, Double(y) - Double(height) / 2)
                            / (0.5 * Double(min(width, height)))
                        a = r < 0.7 ? 1 : r > 1 ? 0 : (1 - r) / 0.3
                    }
                    for c in 0 ..< channels {
                        let value = alpha && c == colours ? a : v[c]
                        let index = y * bytesPerRow + (x * channels + c) * bits / 8
                        if bits == 8 {
                            raw[index] = UInt8((value * 255).rounded())
                        } else {
                            let word = UInt16((value * 65535).rounded())
                            raw[index] = UInt8(word & 0xFF)
                            raw[index + 1] = UInt8(word >> 8)
                        }
                    }
                }
            }
        }
        var info = alpha ? CGImageAlphaInfo.last.rawValue : CGImageAlphaInfo.none.rawValue
        if bits == 16 { info |= CGBitmapInfo.byteOrder16Little.rawValue }
        let provider = CGDataProvider(data: Data(buffer) as CFData)!
        return CGImage(width: width, height: height, bitsPerComponent: bits, bitsPerPixel: bits * channels,
                       bytesPerRow: bytesPerRow, space: space, bitmapInfo: CGBitmapInfo(rawValue: info),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    }

    /// The 17 synthetic cases (file name, bytes) and the photographs in
    /// docs/assets/image, made once.
    static func cases() throws -> [(name: String, data: Data)] { try made.get() }
    private static let made = Result { try makeCases() }

    private static func makeCases() throws -> [(name: String, data: Data)] {
        let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
        let p3 = CGColorSpace(name: CGColorSpace.displayP3)!
        let adobe = CGColorSpace(name: CGColorSpace.adobeRGB1998)!
        let device = CGColorSpaceCreateDeviceRGB()
        let gray = CGColorSpace(name: CGColorSpace.genericGrayGamma2_2)!
        let quality: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: 0.9]
        func jpeg(_ image: CGImage, orientation: Int? = nil) -> Data {
            var frame = quality
            if let orientation { frame[kCGImagePropertyOrientation] = orientation }
            return UploadTestSupport.encode([image], as: .jpeg, frame: frame)
        }
        func png(_ image: CGImage) -> Data { UploadTestSupport.encode([image], as: .png) }
        let rgb = pattern(width: 1536, height: 1024, space: srgb)
        let cmykContext = CGContext(data: nil, width: 1536, height: 1024, bitsPerComponent: 8, bytesPerRow: 1536 * 4,
                                    space: CGColorSpace(name: CGColorSpace.genericCMYK)!,
                                    bitmapInfo: CGImageAlphaInfo.none.rawValue)!
        cmykContext.draw(rgb, in: CGRect(x: 0, y: 0, width: 1536, height: 1024))
        var list: [(String, Data)] = [
            ("srgb.jpg", jpeg(rgb)),
            ("untagged.jpg", jpeg(pattern(width: 1536, height: 1024, space: device))),
            ("exif6.jpg", jpeg(rgb, orientation: 6)),
            ("exif8.jpg", jpeg(rgb, orientation: 8)),
            ("exif2.jpg", jpeg(rgb, orientation: 2)),
            ("srgb.png", png(rgb)),
            ("alpha.png", png(pattern(width: 1200, height: 900, space: srgb, alpha: true))),
            ("gray.png", png(pattern(width: 1200, height: 900, space: gray, gray: true))),
            ("gray.jpg", jpeg(pattern(width: 1200, height: 900, space: gray, gray: true))),
            ("p3.jpg", jpeg(pattern(width: 1536, height: 1024, space: p3))),
            ("rgb16.png", png(pattern(width: 1200, height: 900, space: srgb, bits: 16))),
            ("adobe.jpg", jpeg(pattern(width: 1536, height: 1024, space: adobe))),
            ("grayalpha.png", png(pattern(width: 1200, height: 900, space: gray, alpha: true, gray: true))),
            ("rgba16.png", png(pattern(width: 1200, height: 900, space: srgb, bits: 16, alpha: true))),
            ("small.jpg", jpeg(pattern(width: 300, height: 200, space: srgb))),
            ("smallalpha.png", png(pattern(width: 300, height: 200, space: srgb, alpha: true))),
            ("cmyk.jpg", jpeg(cmykContext.makeImage()!)),
        ]
        let photos = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../../../docs/assets/image").standardizedFileURL
        for name in ["teapot.jpg", "fisherman-crop.jpg"] {
            list.append((name, try Data(contentsOf: photos.appendingPathComponent(name))))
        }
        for name in UploadTestSupport.stillWebPs {
            list.append((name, try UploadTestSupport.fixture(name)))
        }
        return list
    }

    // MARK: Reading a PNG back

    private func chunks(_ png: Data) -> [(type: String, data: Data)] {
        var result: [(String, Data)] = []
        var offset = 8
        let bytes = [UInt8](png)
        while offset + 12 <= bytes.count {
            let length = bytes[offset ..< offset + 4].reduce(0) { $0 << 8 | Int($1) }
            let type = String(decoding: bytes[offset + 4 ..< offset + 8], as: UTF8.self)
            result.append((type, Data(bytes[offset + 8 ..< offset + 8 + length])))
            offset += 12 + length
        }
        return result
    }

    private func layout(_ png: Data) -> [String] {
        var types: [String] = []
        for chunk in chunks(png) where types.last != chunk.type || chunk.type != "IDAT" { types.append(chunk.type) }
        return types
    }

    /// The PNG's own samples: RGBA, not premultiplied.
    private func samples(_ png: Data) throws -> (width: Int, height: Int, bytes: [UInt8]) {
        let source = try XCTUnwrap(CGImageSourceCreateWithData(png as CFData, nil))
        let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        XCTAssertEqual(image.alphaInfo, .last)
        XCTAssertEqual(image.bitsPerComponent, 8)
        XCTAssertEqual(image.bitsPerPixel, 32)
        let data = try XCTUnwrap(image.dataProvider?.data) as Data
        var bytes: [UInt8] = []
        bytes.reserveCapacity(image.width * image.height * 4)
        for row in 0 ..< image.height {
            bytes += data[row * image.bytesPerRow ..< row * image.bytesPerRow + image.width * 4]
        }
        return (image.width, image.height, bytes)
    }

    // MARK: N01: what is kept

    func testEveryImageIsKeptAsRGBA8WithExactlyTheAllowedChunks() throws {
        let opaque = ["srgb.jpg", "untagged.jpg", "exif6.jpg", "srgb.png", "gray.png", "gray.jpg", "p3.jpg",
                      "rgb16.png", "cmyk.jpg", "teapot.jpg",
                      "lossy.webp", "lossless.webp", "exif6.webp", "exif8-lossless.webp", "p3.webp"]
        let transparent = ["alpha.png", "grayalpha.png", "rgba16.png", "smallalpha.png",
                           "lossy-alpha.webp", "lossy-alpha-raw.webp", "lossless-alpha.webp",
                           "lossless-alpha-exact.webp", "p3-alpha.webp"]
        let all = Dictionary(uniqueKeysWithValues: try Self.cases().map { ($0.name, $0.data) })
        for name in opaque + transparent {
            let out = folder.appendingPathComponent(name, isDirectory: true)
            try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
            let upload = try UploadTestSupport.normalize(try XCTUnwrap(all[name]), into: out)
            let png = try Data(contentsOf: upload.stagedOutput)
            XCTAssertEqual(upload.stored.bytes, png.count, name)
            XCTAssertEqual(upload.stored.sha256, UploadTestSupport.sha256(png), name)
            XCTAssertEqual(upload.stored.mime, "image/png")
            XCTAssertEqual(layout(png), ["IHDR", "sRGB", "IDAT", "IEND"], name)
            let header = [UInt8](chunks(png)[0].data)
            XCTAssertEqual(header[8], 8, "\(name): bit depth")
            XCTAssertEqual(header[9], 6, "\(name): colour type")
            XCTAssertEqual(header[12], 0, "\(name): interlace")
            XCTAssertEqual([UInt8](chunks(png)[1].data), [0], "\(name): sRGB")
            XCTAssertTrue(PNGLayout.isNormalized(fileAt: upload.stagedOutput.path, width: upload.width,
                                                 height: upload.height, bytes: png.count), name)
            let read = try samples(png)
            XCTAssertEqual([read.width, read.height], [upload.width, upload.height], name)
            let alphas = stride(from: 3, to: read.bytes.count, by: 4).map { read.bytes[$0] }
            if opaque.contains(name) {
                XCTAssertTrue(alphas.allSatisfy { $0 == 255 }, "\(name): an opaque image keeps alpha 255")
            } else {
                XCTAssertTrue(alphas.contains { $0 < 255 }, "\(name): its alpha is kept")
                for pixel in stride(from: 0, to: read.bytes.count, by: 4) where read.bytes[pixel + 3] == 0 {
                    XCTAssertEqual(read.bytes[pixel ..< pixel + 3].max(), 0, "\(name): fully transparent is black")
                    break
                }
            }
        }
        // The size as shown: EXIF 6 turns 1536x1024 into 1024x1536.
        let turned = try UploadTestSupport.normalize(try XCTUnwrap(all["exif6.jpg"]),
                                                     into: try UploadTestSupport.temporaryDirectory("turned"))
        XCTAssertEqual([turned.width, turned.height], [1024, 1536])
        // A WebP's EXIF orientation is applied too, as the app's reader does.
        for name in ["exif6.webp", "exif8-lossless.webp"] {
            let upright = try UploadTestSupport.normalize(try XCTUnwrap(all[name]),
                                                          into: try UploadTestSupport.temporaryDirectory("turned"))
            XCTAssertEqual([upright.width, upright.height], [128, 192], name)
        }
    }

    // MARK: The chunk filter

    private func filtered(_ png: Data, width: Int, height: Int, limit: Int = 1 << 30,
                          byteByByte: Bool = false) throws -> Data {
        let url = folder.appendingPathComponent("filtered-\(UUID().uuidString).png")
        let fd = open(url.path, O_WRONLY | O_CREAT | O_EXCL, 0o600)
        XCTAssertGreaterThanOrEqual(fd, 0)
        defer { close(fd) }
        let sink = BoundedFileSink(fd: fd, limit: limit)
        let filter = PNGChunkFilter(width: width, height: height, sink: sink)
        try png.withUnsafeBytes { raw in
            if byteByByte {
                for i in 0 ..< raw.count where !filter.feed(UnsafeRawBufferPointer(rebasing: raw[i ..< i + 1])) {
                    throw filter.error!
                }
            } else if !filter.feed(raw) {
                throw filter.error!
            }
        }
        try filter.finish()
        return try Data(contentsOf: url)
    }

    private func rebuilt(_ list: [(String, [UInt8])], badCRC: String? = nil, trailing: [UInt8] = []) -> Data {
        var bytes = PNGChunkFilter.signature
        for (type, data) in list {
            var chunk = PNGChunkFilter.chunk(type, data)
            if type == badCRC { chunk[chunk.count - 1] ^= 1 }
            bytes += chunk
        }
        return Data(bytes + trailing)
    }

    /// ImageIO's own PNG of a small picture, as chunks.
    private func encoderOutput() -> (width: Int, height: Int, chunks: [(String, [UInt8])]) {
        let png = UploadTestSupport.encode([UploadTestSupport.image(width: 24, height: 16)], as: .png)
        return (24, 16, chunks(png).map { ($0.type, [UInt8]($0.data)) })
    }

    func testTheFilterKeepsOnlyWhatIsAllowed() throws {
        let (w, h, list) = encoderOutput()
        let header = list.first { $0.0 == "IHDR" }!
        let idat = list.filter { $0.0 == "IDAT" }
        let expected = rebuilt([header, ("sRGB", [0])] + idat + [("IEND", [])])
        // eXIf (which ImageIO writes itself), text, a second IDAT split
        // apart, gAMA: what is kept is the same either way.
        let noisy = rebuilt([header, ("eXIf", [1, 2, 3]), ("gAMA", [0, 0, 0xB1, 0x8F]), ("sRGB", [2])] + idat
                            + [("tEXt", Array("Comment\u{0}hello".utf8)), ("IEND", [])])
        XCTAssertEqual(try filtered(noisy, width: w, height: h), expected)
        // No sRGB at all: one is put in.
        XCTAssertEqual(try filtered(rebuilt([header] + idat + [("IEND", [])]), width: w, height: h), expected)
        // However the bytes arrive.
        XCTAssertEqual(try filtered(noisy, width: w, height: h, byteByByte: true), expected)
        // What the encoder itself wrote.
        XCTAssertEqual(try filtered(rebuilt(list), width: w, height: h), expected)
    }

    func testTheFilterRefusesWhatIsWrong() throws {
        let (w, h, list) = encoderOutput()
        let header = list.first { $0.0 == "IHDR" }!
        let idat = list.filter { $0.0 == "IDAT" }
        let end = ("IEND", [UInt8]())
        var rgbHeader = header.1
        rgbHeader[9] = 2
        var interlaced = header.1
        interlaced[12] = 1
        let wrong: [(String, Data)] = [
            ("bad CRC", rebuilt([header] + idat + [end], badCRC: "IDAT")),
            ("bad CRC in an ancillary chunk", rebuilt([header, ("tEXt", [65, 0, 66])] + idat + [end], badCRC: "tEXt")),
            ("trailing bytes", rebuilt([header] + idat + [end], trailing: [0])),
            ("two sRGB", rebuilt([header, ("sRGB", [0]), ("sRGB", [0])] + idat + [end])),
            ("sRGB after IDAT", rebuilt([header] + idat + [("sRGB", [0]), end])),
            ("a bad sRGB", rebuilt([header, ("sRGB", [9])] + idat + [end])),
            ("IDATs not in one run", rebuilt([header] + idat + [("tEXt", [65, 0, 66])] + idat + [end])),
            ("an unknown critical chunk", rebuilt([header, ("ZZZZ", [1])] + idat + [end])),
            ("PLTE", rebuilt([header, ("PLTE", [0, 0, 0])] + idat + [end])),
            ("no IDAT", rebuilt([header, end])),
            ("IEND not empty", rebuilt([header] + idat + [("IEND", [0])])),
            ("no IEND", rebuilt([header] + idat)),
            ("a chunk before IHDR", rebuilt([("tEXt", [65, 0, 66]), header] + idat + [end])),
            ("two IHDR", rebuilt([header, header] + idat + [end])),
            ("RGB, not RGBA", rebuilt([("IHDR", rgbHeader)] + idat + [end])),
            ("interlaced", rebuilt([("IHDR", interlaced)] + idat + [end])),
            ("no signature", Data(rebuilt([header] + idat + [end]).dropFirst(1))),
        ]
        for (why, png) in wrong {
            XCTAssertThrowsError(try filtered(png, width: w, height: h), why)
        }
        XCTAssertThrowsError(try filtered(rebuilt([header] + idat + [end]), width: w + 1, height: h), "another size")
    }

    /// S03 on the output alone: exactly the limit is written, a byte less is
    /// refused before the write that would go over.
    func testTheOutputIsBounded() throws {
        let (w, h, list) = encoderOutput()
        let png = rebuilt(list)
        let size = try filtered(png, width: w, height: h).count
        XCTAssertEqual(try filtered(png, width: w, height: h, limit: size).count, size)
        XCTAssertThrowsError(try filtered(png, width: w, height: h, limit: size - 1)) {
            XCTAssertEqual($0 as? UploadNormalizeError, .tooLarge)
        }
        // Through the normalizer: no file is left.
        let decoded = try UploadImageDecoder.decode(UploadTestSupport.png(width: w, height: h), declaredType: nil,
                                                    maxPixels: 1 << 25, allowWebP: false)
        let out = folder.appendingPathComponent("tight.png")
        let facts = FileFacts(mime: "image/png", bytes: 1, sha256: "")
        XCTAssertThrowsError(try UploadNormalizer.normalize(decoded, source: facts, to: out, maxBytes: 100)) {
            XCTAssertEqual($0 as? UploadNormalizeError, .tooLarge)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: out.path))
        // Pixels that are not the size they say.
        let short = DecodedPixels(kind: .png, width: w, height: h, pixels: decoded.pixels.dropLast(4))
        XCTAssertThrowsError(try UploadNormalizer.normalize(short, source: facts, to: out, maxBytes: 1 << 20))
    }

    // MARK: N02: the same model input as the original

    private static let sizes: [(width: Int, height: Int, fit: h3_image_fit)] = [
        (0, 0, H3_IMAGE_FIT_COVER), (832, 480, H3_IMAGE_FIT_COVER), (480, 832, H3_IMAGE_FIT_COVER),
        (1024, 1024, H3_IMAGE_FIT_COVER), (512, 512, H3_IMAGE_FIT_STRETCH), (448, 336, H3_IMAGE_FIT_STRETCH),
    ]

    /// What the engine reads from `path` at that size: FP32 CHW.
    private func engineInput(_ path: String, width: Int, height: Int, fit: h3_image_fit) throws -> Data {
        var pixels: UnsafeMutablePointer<Float>?
        var error = [CChar](repeating: 0, count: 256)
        guard h3_av_read_image_f32(path, Int32(width), Int32(height), fit, &pixels, &error, error.count) != 0,
              let pixels else {
            throw NSError(domain: "h3_av_read_image_f32", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: String(cString: error)])
        }
        defer { free(pixels) }
        return Data(bytes: pixels, count: width * height * 3 * MemoryLayout<Float>.size)
    }

    /// The sizes at which `a` and `b` give the engine other input, with how
    /// many values differ.
    private func differences(_ a: String, _ b: String, width: Int, height: Int) throws -> [String] {
        var found: [String] = []
        for size in Self.sizes {
            let w = size.width == 0 ? width : size.width, h = size.width == 0 ? height : size.height
            let x = try engineInput(a, width: w, height: h, fit: size.fit)
            let y = try engineInput(b, width: w, height: h, fit: size.fit)
            guard x != y else { continue }
            let count = x.withUnsafeBytes { p in y.withUnsafeBytes { q in
                zip(p.bindMemory(to: UInt32.self), q.bindMemory(to: UInt32.self)).filter { $0 != $1 }.count
            } }
            found.append("\(w)x\(h)\(size.fit == H3_IMAGE_FIT_STRETCH ? " stretch" : ""): \(count) of \(w * h * 3)")
        }
        return found
    }

    func testTheKeptPNGGivesTheEngineTheSameInputAsTheOriginal() throws {
        var compared = 0
        var report: [String] = []
        for (name, data) in try Self.cases() {
            let original = folder.appendingPathComponent("original-" + name)
            try data.write(to: original)
            let out = folder.appendingPathComponent("kept-" + name, isDirectory: true)
            try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
            let upload = try UploadTestSupport.normalize(data, into: out)
            let found = try differences(original.path, upload.stagedOutput.path, width: upload.width, height: upload.height)
            XCTAssertEqual(found, [], name)
            compared += Self.sizes.count
            report.append("\(name) \(upload.width)x\(upload.height) \(upload.source.bytes) B -> \(upload.stored.bytes) B: "
                          + (found.isEmpty ? "identical at all 6 sizes" : found.joined(separator: "; ")))
        }
        XCTAssertEqual(compared, 29 * 6)
        print("N02 " + report.joined(separator: "\nN02 "))
    }

    /// N02 on the real path: originals and the PNGs the packaged app kept for
    /// them (through its decoder service), given as
    /// H3_UPLOAD_PAIRS="original=kept;original=kept".
    func testPNGsKeptByThePackagedAppGiveTheSameInput() throws {
        let pairs = (ProcessInfo.processInfo.environment["H3_UPLOAD_PAIRS"] ?? "")
            .split(separator: ";").map { $0.split(separator: "=", maxSplits: 1).map(String.init) }
        try XCTSkipIf(pairs.isEmpty, "set H3_UPLOAD_PAIRS to compare what the packaged app kept")
        for pair in pairs {
            XCTAssertEqual(pair.count, 2)
            let source = try XCTUnwrap(CGImageSourceCreateWithURL(URL(fileURLWithPath: pair[1]) as CFURL, nil))
            let properties = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any])
            let width = try XCTUnwrap(properties[kCGImagePropertyPixelWidth] as? Int)
            let height = try XCTUnwrap(properties[kCGImagePropertyPixelHeight] as? Int)
            let found = try differences(pair[0], pair[1], width: width, height: height)
            XCTAssertEqual(found, [], pair[0])
            print("N02-app \((pair[0] as NSString).lastPathComponent) \(width)x\(height): "
                  + (found.isEmpty ? "identical at all 6 sizes" : found.joined(separator: "; ")))
        }
    }

    /// The comparison sees a difference of one in one pixel.
    func testTheComparisonSeesOnePixelChanged() throws {
        let (name, data) = try XCTUnwrap(Self.cases().first { $0.name == "srgb.jpg" })
        let original = folder.appendingPathComponent(name)
        try data.write(to: original)
        let decoded = try UploadImageDecoder.decode(data, declaredType: nil, maxPixels: 1 << 25, allowWebP: false)
        var pixels = decoded.pixels
        let at = (decoded.height / 2 * decoded.width + decoded.width / 2) * 4
        pixels[at] ^= 1
        let changed = DecodedPixels(kind: decoded.kind, width: decoded.width, height: decoded.height, pixels: pixels)
        let out = folder.appendingPathComponent("negative.png")
        let upload = try UploadNormalizer.normalize(changed, source: FileFacts(mime: "image/jpeg", bytes: data.count,
                                                                               sha256: ""),
                                                    to: out, maxBytes: 160 << 20)
        let found = try differences(original.path, upload.stagedOutput.path, width: decoded.width, height: decoded.height)
        XCTAssertTrue(found.first?.hasPrefix("\(decoded.width)x\(decoded.height): 1 of") == true, "\(found)")
    }

    // MARK: N03: the largest image (H3_UPLOAD_MEASURE=1)

    func testTheLargestImageFitsAndIsMeasured() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["H3_UPLOAD_MEASURE"] == "1",
                          "set H3_UPLOAD_MEASURE=1 to measure the largest image (about 1 GB of memory)")
        let width = 8192, height = 4096
        XCTAssertEqual(width * height, H3R1.maxPixels)
        for opaque in [true, false] {
            var rng: UInt64 = 0x9E37_79B9_7F4A_7C15
            var pixels = Data(count: width * height * 4)
            pixels.withUnsafeMutableBytes { raw in
                let words = raw.bindMemory(to: UInt64.self)
                for i in 0 ..< words.count {
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17
                    words[i] = rng
                }
                // Premultiplied: no colour above its alpha.
                let bytes = raw.bindMemory(to: UInt8.self)
                for p in stride(from: 0, to: bytes.count, by: 4) {
                    if opaque { bytes[p + 3] = 255 } else {
                        let a = bytes[p + 3]
                        bytes[p] = min(bytes[p], a); bytes[p + 1] = min(bytes[p + 1], a); bytes[p + 2] = min(bytes[p + 2], a)
                    }
                }
            }
            let decoded = DecodedPixels(kind: .png, width: width, height: height, pixels: pixels)
            let out = folder.appendingPathComponent(opaque ? "max-opaque.png" : "max-alpha.png")
            let start = Date()
            let upload = try UploadNormalizer.normalize(decoded, source: FileFacts(mime: "image/png", bytes: 0, sha256: ""),
                                                        to: out, maxBytes: 160 << 20)
            let seconds = Date().timeIntervalSince(start)
            XCTAssertLessThanOrEqual(upload.stored.bytes, 160 << 20)
            XCTAssertTrue(PNGLayout.isNormalized(fileAt: out.path, width: width, height: height, bytes: upload.stored.bytes))
            print(String(format: "N03 %@ 8192x4096 noise: %.1f MiB PNG in %.2f s", opaque ? "opaque" : "RGBA",
                         Double(upload.stored.bytes) / 1_048_576, seconds))
            try? FileManager.default.removeItem(at: out)
        }
    }
}

/// One conversion at a time: the next waits, then gives up.
final class UploadDecodeSlotTests: XCTestCase {
    func testTheSlotIsTakenOneAtATime() {
        let slot = UploadDecodeSlot()
        XCTAssertTrue(slot.acquire(waitSeconds: 0))
        let start = Date()
        XCTAssertFalse(slot.acquire(waitSeconds: 0.2))
        XCTAssertGreaterThanOrEqual(Date().timeIntervalSince(start), 0.19)
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.1) { slot.release() }
        XCTAssertTrue(slot.acquire(waitSeconds: 2))
        slot.release()
        // Held (a decoder not seen to stop): nothing starts until resumed.
        slot.hold()
        XCTAssertFalse(slot.acquire(waitSeconds: 0.1))
        slot.resume()
        XCTAssertTrue(slot.acquire(waitSeconds: 0))
        slot.release()
    }
}
