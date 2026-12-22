import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
import H3UploadDecoding
import H3UploadWire
@testable import H3cApp

/// The multipart body of an upload (one part, named "file") and the image
/// in it (one still PNG, JPEG or WebP, its format from its own bytes).
final class UploadParsingTests: XCTestCase {
    private var folder: URL!

    override func setUpWithError() throws {
        folder = try UploadTestSupport.temporaryDirectory("upload-parsing")
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: folder)
    }

    // MARK: Content-Type

    func testTheBoundaryIsReadFromTheContentType() throws {
        XCTAssertEqual(try MultipartForm.boundary(ofContentType: "multipart/form-data; boundary=abc123"), "abc123")
        XCTAssertEqual(try MultipartForm.boundary(ofContentType: "Multipart/Form-Data;boundary=\"a b:c\""), "a b:c")
        XCTAssertEqual(try MultipartForm.boundary(ofContentType: "multipart/form-data; charset=utf-8; boundary=\"q\\=x\""), "q=x")
        XCTAssertEqual(try MultipartForm.boundary(ofContentType: "multipart/form-data; boundary=CaseMatters"), "CaseMatters")
        XCTAssertThrowsError(try MultipartForm.boundary(ofContentType: "application/json")) {
            XCTAssertEqual($0 as? MultipartError, .notMultipart)
        }
        for bad in ["multipart/form-data", "multipart/form-data; boundary=a; boundary=b",
                    "multipart/form-data; boundary=\"" + String(repeating: "x", count: 71) + "\"",
                    "multipart/form-data; boundary=\"ends with space \"", "multipart/form-data; boundary=\"a\u{e9}\"",
                    "multipart/form-data; boundary=\"open", "multipart/form-data; boundary=",
                    "multipart/form-data; boundary=\"q\\\"x\""] {
            XCTAssertThrowsError(try MultipartForm.boundary(ofContentType: bad), bad)
        }
    }

    // MARK: The part

    private func extract(_ body: Data, boundary: String = "h3c-test-boundary", maxBytes: Int = 1 << 20) throws -> (MultipartFilePart, Data) {
        let raw = folder.appendingPathComponent("raw-\(UUID().uuidString)")
        try body.write(to: raw)
        let out = folder.appendingPathComponent("out-\(UUID().uuidString)")
        let handle = try APIUploadStore.createPrivate(out)
        let part = try MultipartForm.extractSingleFile(from: raw, boundary: boundary, field: "file", to: handle, maxBytes: maxBytes)
        try handle.close()
        return (part, try Data(contentsOf: out))
    }

    private func refusal(_ body: Data, maxBytes: Int = 1 << 20) -> MultipartError? {
        do {
            _ = try extract(body, maxBytes: maxBytes)
            return nil
        } catch {
            return error as? MultipartError
        }
    }

    func testTheFileIsCopiedOutWhole() throws {
        // Ends in CRLF of its own, holds bytes that look like the boundary.
        let file = Data("PNG?\r\n--h3c-test-boundaryX not one\r\n--h3c-test-boundar\r\n".utf8)
        let (part, copied) = try extract(UploadTestSupport.multipart(file, type: "Image/PNG; x=1"))
        XCTAssertEqual(copied, file)
        XCTAssertEqual(part.bytes, file.count)
        XCTAssertEqual(part.sha256, UploadTestSupport.sha256(file))
        XCTAssertEqual(part.declaredType, "image/png")
        // A CRLF after the closing boundary is taken; no Content-Type is too.
        XCTAssertEqual(try extract(UploadTestSupport.multipart(file, type: nil, after: "--\r\n")).0.declaredType, nil)
        XCTAssertEqual(try extract(UploadTestSupport.multipart(file, filename: nil, after: "--")).1, file)
    }

    /// The delimiter split across the 64 KiB pieces the file is read in, at
    /// every offset around the seam.
    func testADelimiterAcrossReadsIsFound() throws {
        let prefixLength = UploadTestSupport.multipart(Data(), after: "").count - "\r\n--h3c-test-boundary".utf8.count
        for shift in -24 ... 4 {
            let size = (64 << 10) - prefixLength + shift
            let file = Data((0 ..< size).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ 7) })
            let (_, copied) = try extract(UploadTestSupport.multipart(file))
            XCTAssertEqual(copied, file, "shift \(shift)")
        }
    }

    func testAnythingButOneFilePartIsRefused() {
        let file = Data("image bytes".utf8)
        var two = UploadTestSupport.multipart(file, after: "\r\n")
        two.append(Data("Content-Disposition: form-data; name=\"other\"\r\n\r\nx\r\n--h3c-test-boundary--\r\n".utf8))
        XCTAssertEqual(refusal(two), .extraPart)
        XCTAssertEqual(refusal(Data("preamble\r\n".utf8) + UploadTestSupport.multipart(file)),
                       .malformed("the body must start with the boundary"))
        XCTAssertEqual(refusal(UploadTestSupport.multipart(file, after: "--\r\nepilogue")),
                       .malformed("nothing may follow the closing boundary"))
        XCTAssertEqual(refusal(UploadTestSupport.multipart(file).dropLast(4)), .malformed("the body ends before the closing boundary"))
        XCTAssertEqual(refusal(UploadTestSupport.multipart(file, after: "")),
                       .malformed("the body ends before the closing boundary"))
        XCTAssertEqual(refusal(UploadTestSupport.multipart(file).prefix(60)), .malformed("the part's header does not end"))
        XCTAssertEqual(refusal(UploadTestSupport.multipart(file, extraHeaders: ["Content-Transfer-Encoding: base64"])),
                       .malformed("a part's Content-Transfer-Encoding is not taken; send the file's bytes as they are"))
        XCTAssertEqual(refusal(UploadTestSupport.multipart(file, name: "image")), .malformed("the part must be named \"file\""))
        XCTAssertEqual(refusal(UploadTestSupport.multipart(Data())), .empty)
        XCTAssertEqual(refusal(UploadTestSupport.multipart(Data(count: 2000)), maxBytes: 1999), .tooLarge)
        XCTAssertNil(refusal(UploadTestSupport.multipart(Data(count: 2000)), maxBytes: 2000))
    }

    // MARK: The image

    private func write(_ data: Data) throws -> URL {
        let url = folder.appendingPathComponent("image-\(UUID().uuidString)")
        try data.write(to: url)
        return url
    }

    private func inspect(_ data: Data, declared: String? = nil, maxPixels: Int = 1 << 25) throws -> DecodedPixels {
        try UploadImageDecoder.decode(data, declaredType: declared, maxPixels: maxPixels, allowWebP: false)
    }

    private func inspectionError(_ data: Data, declared: String? = nil, maxPixels: Int = 1 << 25) -> UploadDecodeFailure? {
        do {
            _ = try inspect(data, declared: declared, maxPixels: maxPixels)
            return nil
        } catch {
            return error as? UploadDecodeFailure
        }
    }

    func testStillPNGAndJPEGAreTaken() throws {
        let png = try inspect(UploadTestSupport.png(width: 30, height: 20))
        XCTAssertEqual(png.kind, .png)
        XCTAssertEqual([png.width, png.height], [30, 20])
        XCTAssertEqual(png.pixels.count, 30 * 20 * 4)
        let jpeg = try inspect(UploadTestSupport.jpeg(width: 30, height: 20), declared: "image/jpg")
        XCTAssertEqual(jpeg.kind, .jpeg)
        XCTAssertEqual([jpeg.width, jpeg.height], [30, 20])
        XCTAssertEqual(try inspect(UploadTestSupport.png(), declared: "application/octet-stream").kind, .png)
        // Turned by its EXIF orientation: the size as shown, the pixels upright.
        let turned = try inspect(UploadTestSupport.jpeg(width: 30, height: 20, orientation: 6))
        XCTAssertEqual([turned.width, turned.height], [20, 30])
        XCTAssertEqual(turned.pixels.count, 20 * 30 * 4)
    }

    func testOtherFilesAreRefused() {
        XCTAssertEqual(inspectionError(Data("hello".utf8)), .unsupported)
        let gif = UploadTestSupport.encode([UploadTestSupport.image(width: 8, height: 8)], as: .gif)
        XCTAssertEqual(inspectionError(gif), .unsupported)
        let webP = Data("RIFF\u{0}\u{0}\u{0}\u{0}WEBPVP8 ".utf8)
        XCTAssertEqual(inspectionError(webP), .unsupported)
        XCTAssertEqual(inspectionError(UploadTestSupport.png(), declared: "image/jpeg"),
                       .typeMismatch(declared: "image/jpeg", actual: "image/png"))
        var broken = UploadTestSupport.png()
        broken.replaceSubrange(40 ..< broken.count, with: Data(repeating: 0x55, count: 200))
        XCTAssertNotNil(inspectionError(broken))
        XCTAssertEqual(inspectionError(UploadTestSupport.png(width: 20, height: 20), maxPixels: 399),
                       .tooManyPixels(width: 20, height: 20))
        XCTAssertNil(inspectionError(UploadTestSupport.png(width: 20, height: 20), maxPixels: 400))
    }

    /// A file cut short is not drawn half blank: a PNG needs every chunk
    /// whole with its CRC to IEND, a JPEG its EOI after the image data.
    func testAFileCutShortIsRefused() throws {
        let png = UploadTestSupport.png(width: 64, height: 48)
        for cut in [png.count - 1, png.count - 12, png.count / 2, 40] {
            XCTAssertEqual(inspectionError(png.prefix(cut)), .unreadable, "PNG cut at \(cut) of \(png.count)")
        }
        var badCRC = png
        badCRC[badCRC.count - 13] ^= 1 // the last IDAT's CRC
        XCTAssertEqual(inspectionError(badCRC), .unreadable)
        XCTAssertNoThrow(try inspect(png + Data("after IEND".utf8)))
        let jpeg = UploadTestSupport.jpeg(width: 64, height: 48)
        for cut in [jpeg.count - 2, jpeg.count / 2, 30] {
            XCTAssertEqual(inspectionError(jpeg.prefix(cut)), .unreadable, "JPEG cut at \(cut) of \(jpeg.count)")
        }
        XCTAssertNoThrow(try inspect(jpeg + Data([0, 1, 2, 3])))
        // An EXIF thumbnail (its own EOI inside APP1) does not make a cut
        // file whole.
        let withThumbnail = UploadTestSupport.encode([UploadTestSupport.image(width: 640, height: 480)], as: .jpeg,
                                                     frame: [kCGImageDestinationEmbedThumbnail: true])
        XCTAssertNoThrow(try inspect(withThumbnail))
        XCTAssertEqual(inspectionError(withThumbnail.prefix(withThumbnail.count - 100)), .unreadable)
    }

    func testAnAnimatedPNGIsRefused() {
        let frames = [UploadTestSupport.image(width: 16, height: 16), UploadTestSupport.image(width: 16, height: 16)]
        let apng = UploadTestSupport.encode(frames, as: .png,
                                            frame: [kCGImagePropertyPNGDictionary: [kCGImagePropertyAPNGDelayTime: 0.1]],
                                            file: [kCGImagePropertyPNGDictionary: [kCGImagePropertyAPNGLoopCount: 0]])
        XCTAssertNotNil(apng.range(of: Data("acTL".utf8)), "the test picture is not an APNG")
        XCTAssertEqual(inspectionError(apng), .animated)
    }
}
