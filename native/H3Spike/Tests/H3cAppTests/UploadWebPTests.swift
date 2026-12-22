import Foundation
import XCTest
import H3UploadDecoding
import H3UploadWire
@testable import H3cApp

/// Still WebP uploads (GitHub issue #18, v1.1 rev. 3, C3.5): lossy (VP8),
/// lossless (VP8L) and with alpha (ALPH, or VP8L's own), with EXIF
/// orientation and an ICC profile, are taken; animated ones are refused;
/// a container that does not hold together - a file cut short, sizes that
/// disagree, a layout the format does not have - is refused before ImageIO
/// sees it. That the kept PNG gives the engine the same input as the WebP
/// is in UploadNormalizerTests (N02), with the other formats.
final class UploadWebPTests: XCTestCase {
    private func decode(_ data: Data, declared: String? = nil, allowWebP: Bool = true) throws -> DecodedPixels {
        try UploadImageDecoder.decode(data, declaredType: declared, maxPixels: 1 << 25, allowWebP: allowWebP)
    }

    private func failure(_ data: Data, declared: String? = nil, allowWebP: Bool = true) -> UploadDecodeFailure? {
        do {
            _ = try decode(data, declared: declared, allowWebP: allowWebP)
            return nil
        } catch {
            return error as? UploadDecodeFailure
        }
    }

    // MARK: Building WebP files

    private struct Chunk {
        var type: String
        var data: [UInt8]
    }

    private func chunks(_ webp: Data) -> [Chunk] {
        let bytes = [UInt8](webp)
        var result: [Chunk] = []
        var offset = 12
        while offset + 8 <= bytes.count {
            let length = Int(bytes[offset + 4]) | Int(bytes[offset + 5]) << 8 | Int(bytes[offset + 6]) << 16
                | Int(bytes[offset + 7]) << 24
            result.append(Chunk(type: String(decoding: bytes[offset ..< offset + 4], as: UTF8.self),
                                data: Array(bytes[offset + 8 ..< offset + 8 + length])))
            offset += 8 + length + (length & 1)
        }
        return result
    }

    private func le32(_ value: Int) -> [UInt8] { (0 ..< 4).map { UInt8(truncatingIfNeeded: value >> (8 * $0)) } }

    /// A RIFF of `list`, its size right unless `riffSize` is given.
    private func webp(_ list: [Chunk], riffSize: Int? = nil) -> Data {
        var body = Array("WEBP".utf8)
        for chunk in list {
            body += Array(chunk.type.utf8) + le32(chunk.data.count) + chunk.data
            if chunk.data.count & 1 == 1 { body.append(0) }
        }
        return Data(Array("RIFF".utf8) + le32(riffSize ?? body.count) + body)
    }

    private func fixture(_ name: String) throws -> Data { try UploadTestSupport.fixture(name) }

    // MARK: Taken

    func testEveryKindOfStillWebPIsTaken() throws {
        let sizes = ["lossy.webp": [384, 256], "lossless.webp": [384, 256], "lossy-alpha.webp": [384, 256],
                     "lossy-alpha-raw.webp": [240, 160], "lossless-alpha.webp": [384, 256],
                     "lossless-alpha-exact.webp": [240, 160], "exif6.webp": [128, 192],
                     "exif8-lossless.webp": [128, 192], "p3.webp": [384, 256], "p3-alpha.webp": [384, 256]]
        XCTAssertEqual(Set(sizes.keys), Set(UploadTestSupport.stillWebPs))
        for name in UploadTestSupport.stillWebPs {
            let decoded = try decode(try fixture(name))
            XCTAssertEqual(decoded.kind, .webp, name)
            XCTAssertEqual([decoded.width, decoded.height], sizes[name], name)
            XCTAssertEqual(decoded.pixels.count, decoded.width * decoded.height * 4, name)
            let alphas = stride(from: 3, to: decoded.pixels.count, by: 4).map { decoded.pixels[$0] }
            XCTAssertEqual(alphas.allSatisfy { $0 == 255 }, !name.contains("alpha"), name)
            XCTAssertEqual(try decode(try fixture(name), declared: "image/webp").pixels, decoded.pixels, name)
        }
    }

    /// What the format lets a reader skip: unknown chunks after VP8X, and
    /// bytes after the RIFF.
    func testWhatTheFormatAllowsIsTaken() throws {
        var list = chunks(try fixture("exif6.webp"))
        list.insert(Chunk(type: "ABCD", data: [1, 2, 3]), at: 1)
        list.append(Chunk(type: "XMP ", data: Array("<x/>".utf8)))
        list.append(Chunk(type: "zzzz", data: []))
        XCTAssertNil(failure(webp(list)))
        XCTAssertNil(failure(try fixture("lossy.webp") + Data("trailing".utf8)))
    }

    // MARK: Refused

    func testWebPIsRefusedWhereItIsNotTaken() throws {
        XCTAssertEqual(failure(try fixture("lossy.webp"), allowWebP: false), .unsupported)
        // Turned off on this Mac alone: PNG and JPEG go on.
        let defaults = UserDefaults.standard
        defer { defaults.removeObject(forKey: UploadFeature.webPDisabledKey) }
        XCTAssertTrue(APIUploadLimits().takesWebP)
        defaults.set(true, forKey: UploadFeature.webPDisabledKey)
        XCTAssertFalse(APIUploadLimits().takesWebP)
        XCTAssertEqual(APIUploadLimits().allowedContentTypes, ["image/png", "image/jpeg"])
        var limits = APIUploadLimits()
        defaults.removeObject(forKey: UploadFeature.webPDisabledKey)
        limits.allowsWebP = false
        XCTAssertFalse(limits.takesWebP)
    }

    func testAnimatedWebPIsRefused() throws {
        XCTAssertEqual(failure(try fixture("animated.webp")), .animated)
        // The VP8X flag alone, or an ANIM or ANMF chunk alone.
        var list = chunks(try fixture("lossy-alpha.webp"))
        list[0].data[0] |= 0x02
        XCTAssertEqual(failure(webp(list)), .animated)
        for type in ["ANIM", "ANMF"] {
            var list = chunks(try fixture("lossy-alpha.webp"))
            list.insert(Chunk(type: type, data: [0, 0, 0, 0, 0, 0]), at: 1)
            XCTAssertEqual(failure(webp(list)), .animated, type)
        }
    }

    func testTheDeclaredTypeMustBeWebP() throws {
        XCTAssertEqual(failure(try fixture("lossy.webp"), declared: "image/png"),
                       .typeMismatch(declared: "image/png", actual: "image/webp"))
        XCTAssertEqual(failure(UploadTestSupport.png(), declared: "image/webp"),
                       .typeMismatch(declared: "image/webp", actual: "image/png"))
    }

    /// Cut anywhere - inside the header, a chunk header, the image, the
    /// padding - a file is refused: the RIFF says more than there is.
    func testAFileCutShortIsRefused() throws {
        for name in UploadTestSupport.stillWebPs {
            let data = try fixture(name)
            for cut in Set([12, 16, 20, 31, data.count / 3, data.count / 2, data.count - 2, data.count - 1]) {
                XCTAssertEqual(failure(data.prefix(cut)), .unreadable, "\(name) cut to \(cut) of \(data.count)")
            }
            // Before "WEBP" it is no WebP yet.
            XCTAssertEqual(failure(data.prefix(11)), .unsupported, name)
        }
    }

    func testSizesThatDisagreeAreRefused() throws {
        let list = chunks(try fixture("p3-alpha.webp"))
        let right = webp(list)
        XCTAssertNil(failure(right))
        let size = right.count - 8
        for riffSize in [size + 2, size - 2, size + 1, size - 1, 4, 0, 0x7FFF_FFFF, 0xFFFF_FFFF] {
            XCTAssertEqual(failure(webp(list, riffSize: riffSize)), .unreadable, "RIFF size \(riffSize)")
        }
        // A chunk longer than what is left of the RIFF.
        var bytes = [UInt8](right)
        bytes.replaceSubrange(16 ..< 20, with: le32(1 << 20)) // VP8X's length
        XCTAssertEqual(failure(Data(bytes)), .unreadable)
        // A chunk with an odd length and no pad byte.
        var odd = chunks(try fixture("exif6.webp"))
        odd.append(Chunk(type: "ABCD", data: [1, 2, 3]))
        var unpadded = [UInt8](webp(odd))
        unpadded.removeLast()
        unpadded.replaceSubrange(4 ..< 8, with: le32(unpadded.count - 8))
        XCTAssertEqual(failure(Data(unpadded)), .unreadable)
    }

    func testALayoutTheFormatDoesNotHaveIsRefused() throws {
        let lossy = chunks(try fixture("lossy.webp"))
        let lossless = chunks(try fixture("lossless.webp"))
        let alpha = chunks(try fixture("p3-alpha.webp")) // VP8X ICCP ALPH VP8
        XCTAssertEqual(alpha.map(\.type), ["VP8X", "ICCP", "ALPH", "VP8 "])
        let iccp = alpha[1], alph = alpha[2], vp8 = alpha[3]
        var noICC = alpha[0]
        noICC.data[0] &= ~0x20
        var vp8xOf384 = alpha[0]
        vp8xOf384.data[0] = 0
        let cases: [(String, [Chunk])] = [
            ("nothing", []),
            ("VP8X alone", [alpha[0]]),
            ("VP8X with only ICCP and ALPH", [alpha[0], iccp, alph]),
            ("two images", [vp8xOf384, lossy[0], lossy[0]]),
            ("a simple file with more after it", [lossy[0], Chunk(type: "EXIF", data: [0, 0])]),
            ("a simple file of two images", [lossless[0], lossless[0]]),
            ("an unknown first chunk", [Chunk(type: "ABCD", data: [0, 0])] + lossy),
            ("a second VP8X", [alpha[0], alpha[0], iccp, alph, vp8]),
            ("a short VP8X", [Chunk(type: "VP8X", data: Array(alpha[0].data.prefix(8))), iccp, alph, vp8]),
            ("ICCP after the image", [alpha[0], alph, vp8, iccp]),
            ("ICCP between ALPH and the image", [alpha[0], alph, iccp, vp8]),
            ("two ICCP", [alpha[0], iccp, iccp, alph, vp8]),
            ("ICCP without its flag", [noICC, iccp, alph, vp8]),
            ("the ICC flag without ICCP", [alpha[0], alph, vp8]),
            ("ALPH after the image", [alpha[0], iccp, vp8, alph]),
            ("ALPH apart from the image", [alpha[0], iccp, alph, Chunk(type: "ABCD", data: []), vp8]),
            ("two ALPH", [alpha[0], iccp, alph, alph, vp8]),
            ("ALPH before a lossless image", [vp8xOf384, alph] + lossless),
            ("two EXIF", [vp8xOf384, lossy[0], Chunk(type: "EXIF", data: [0, 0]), Chunk(type: "EXIF", data: [0, 0])]),
            ("two XMP", [vp8xOf384, lossy[0], Chunk(type: "XMP ", data: [0, 0]), Chunk(type: "XMP ", data: [0, 0])]),
        ]
        for (what, list) in cases {
            XCTAssertEqual(failure(webp(list)), .unreadable, what)
        }
        // The pieces put back in order are taken.
        XCTAssertNil(failure(webp([alpha[0], iccp, alph, vp8])))
        XCTAssertNil(failure(webp([vp8xOf384] + lossless)))
    }

    func testACanvasOtherThanTheImageIsRefused() throws {
        let list = chunks(try fixture("lossy-alpha.webp")) // 384x256: 383 = 7F 01 00, 255 = FF 00 00
        XCTAssertEqual(Array(list[0].data[4 ..< 10]), [0x7F, 0x01, 0x00, 0xFF, 0x00, 0x00])
        for (byte, value) in [(4, UInt8(0x7E)), (4, UInt8(0x80)), (5, UInt8(0)), (7, UInt8(0xFE)), (6, UInt8(1)),
                              (9, UInt8(1))] {
            var changed = list
            changed[0].data[byte] = value
            XCTAssertEqual(failure(webp(changed)), .unreadable, "VP8X byte \(byte) = \(value)")
        }
    }

    func testAnImageHeaderThatIsNotOneIsRefused() throws {
        let lossy = chunks(try fixture("lossy.webp"))[0]
        func vp8(_ change: (inout [UInt8]) -> Void) -> Data {
            var chunk = lossy
            change(&chunk.data)
            return webp([chunk])
        }
        XCTAssertEqual(failure(vp8 { $0[0] |= 0x01 }), .unreadable, "not a key frame")
        XCTAssertEqual(failure(vp8 { $0[0] = $0[0] & ~0x0E | 0x08 }), .unreadable, "profile 4")
        XCTAssertEqual(failure(vp8 { $0[0] &= ~0x10 }), .unreadable, "not shown")
        XCTAssertEqual(failure(vp8 { $0[3] = 0x9C }), .unreadable, "start code")
        XCTAssertEqual(failure(vp8 { $0[6] = 0; $0[7] &= 0xC0 }), .unreadable, "width 0")
        XCTAssertEqual(failure(vp8 { $0[2] = 0xFF; $0[1] = 0xFF }), .unreadable, "first partition past the chunk")
        XCTAssertEqual(failure(vp8 { $0 = Array($0.prefix(9)) }), .unreadable, "a header cut short")
        let lossless = chunks(try fixture("lossless.webp"))[0]
        func vp8l(_ change: (inout [UInt8]) -> Void) -> Data {
            var chunk = lossless
            change(&chunk.data)
            return webp([chunk])
        }
        XCTAssertEqual(failure(vp8l { $0[0] = 0x2E }), .unreadable, "signature")
        XCTAssertEqual(failure(vp8l { $0[4] |= 0x20 }), .unreadable, "version 1")
        XCTAssertEqual(failure(vp8l { $0 = Array($0.prefix(4)) }), .unreadable, "a header cut short")
    }

    func testAnAlphaHeaderLibwebpRefusesIsRefused() throws {
        for (fixtureName, header) in [("lossy-alpha.webp", UInt8(0x02)), ("lossy-alpha.webp", UInt8(0x03)),
                                      ("lossy-alpha.webp", UInt8(0x21)), ("lossy-alpha.webp", UInt8(0x41)),
                                      ("lossy-alpha-raw.webp", UInt8(0x80))] {
            var list = chunks(try fixture(fixtureName))
            list[1].data[0] = header
            XCTAssertEqual(failure(webp(list)), .unreadable, "\(fixtureName) ALPH header \(header)")
        }
        // Raw alpha holds a byte for each pixel.
        var raw = chunks(try fixture("lossy-alpha-raw.webp"))
        XCTAssertEqual(raw[1].data[0] & 3, 0)
        XCTAssertEqual(raw[1].data.count, 1 + 240 * 160)
        raw[1].data.removeLast()
        XCTAssertEqual(failure(webp(raw)), .unreadable)
        XCTAssertEqual(failure(webp([raw[0], Chunk(type: "ALPH", data: []), raw[2]])), .unreadable)
    }

    /// Not caught: image data cut short inside chunks whose sizes agree
    /// (made on purpose, not by a transfer cut short). ImageIO draws it as
    /// far as it goes, the same for the upload and for the app reading the
    /// file - as for a PNG's data within whole IDAT chunks or a JPEG's
    /// before its EOI.
    func testImageDataCutInsideAWholeChunkIsDrawnAsFarAsItGoes() throws {
        for name in ["lossy.webp", "lossless.webp"] {
            var list = chunks(try fixture(name))
            list[0].data.removeLast(list[0].data.count / 3)
            let decoded = try decode(webp(list))
            XCTAssertEqual([decoded.width, decoded.height], [384, 256], name)
        }
    }
}
