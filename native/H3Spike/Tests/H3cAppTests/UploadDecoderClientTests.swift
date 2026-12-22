import Darwin
import Foundation
import H3UploadDecoding
import H3UploadWire
import XCTest
@testable import H3cApp

/// The app's side of the isolated decoder (issue #18 v1.1 rev. 3, 4.2, X02):
/// what comes back through the pipe counts only as a valid header, exactly
/// the pixels it names and the end of the pipe, with a reply of the same
/// request id that says the same; too long is 503, and a decoder not seen to
/// stop keeps every other conversion out.
final class UploadDecoderClientTests: XCTestCase {
    private var folder: URL!
    private var original: URL!

    override func setUpWithError() throws {
        folder = try UploadTestSupport.temporaryDirectory("decoder-client")
        original = folder.appendingPathComponent("original")
        try UploadTestSupport.png(width: 6, height: 4).write(to: original)
    }

    override func tearDown() {
        if let folder { try? FileManager.default.removeItem(at: folder) }
    }

    private func exchange(timeout: Double = 5, slot: UploadDecodeSlot = UploadDecodeSlot(),
                          ended: DecoderEnd = DecoderEnd()) -> DecodeExchange {
        DecodeExchange(timeoutSeconds: timeout, slot: slot, ended: ended)
    }

    private func waitUntilOpen(_ slot: UploadDecodeSlot, seconds: Double = 5) {
        let start = Date()
        while slot.isHeld, Date().timeIntervalSince(start) < seconds { usleep(10000) }
    }

    private static func write(_ handle: FileHandle, _ data: Data) {
        try? handle.write(contentsOf: data)
    }

    /// A decoder that writes `bytes` to the pipe, closes it, then replies
    /// (or not) - on its own thread, as the service does.
    private func run(_ exchange: DecodeExchange, maxPixels: Int = 1 << 25, bytes: Data,
                     reply: ((String) -> DecoderReply)?, transportFails: Bool = false) throws -> DecodedPixels {
        try exchange.run(imageAt: original, declaredType: nil, maxPixels: maxPixels, allowWebP: false) {
            id, input, output, send, failed in
            let inputFD = dup(input.fileDescriptor), outputFD = dup(output.fileDescriptor)
            Thread.detachNewThread {
                let out = FileHandle(fileDescriptor: outputFD, closeOnDealloc: true)
                Self.write(out, bytes)
                try? out.close()
                close(inputFD)
                if transportFails { return failed() }
                if let reply { send(reply(id)) }
            }
        }
    }

    private func decoded() throws -> DecodedPixels {
        try UploadImageDecoder.decode(UploadTestSupport.png(width: 6, height: 4), declaredType: nil, maxPixels: 1 << 25,
                                      allowWebP: false)
    }

    private func ok(_ d: DecodedPixels) -> (String) -> DecoderReply {
        { DecoderReply(requestID: $0, status: 0, kind: Int(d.kind.rawValue), width: d.width, height: d.height,
                       declared: nil, actual: nil) }
    }

    private func wire(_ d: DecodedPixels) -> Data {
        H3R1.header(kind: d.kind, width: d.width, height: d.height) + d.pixels
    }

    func testPixelsAndAMatchingReplyAreTaken() throws {
        let d = try decoded()
        let got = try run(exchange(), bytes: wire(d), reply: ok(d))
        XCTAssertEqual([got.width, got.height], [6, 4])
        XCTAssertEqual(got.kind, .png)
        XCTAssertEqual(got.pixels, d.pixels)
    }

    func testAFailureReplyIsTheDecodeFailure() throws {
        XCTAssertThrowsError(try run(exchange(), bytes: Data(), reply: {
            DecoderReply(requestID: $0, status: UploadDecodeFailure.animated.code, kind: 0, width: 0, height: 0,
                         declared: nil, actual: nil)
        })) { XCTAssertEqual(($0 as? UploadDecodeFailure)?.code, UploadDecodeFailure.animated.code) }
        XCTAssertThrowsError(try run(exchange(), bytes: Data(), reply: {
            DecoderReply(requestID: $0, status: 4, kind: 0, width: 9000, height: 9000, declared: nil, actual: nil)
        })) {
            guard case .tooManyPixels(9000, 9000)? = $0 as? UploadDecodeFailure else { return XCTFail("\($0)") }
        }
        // The service outside its sandbox decodes nothing.
        XCTAssertThrowsError(try run(exchange(), bytes: Data(), reply: {
            DecoderReply(requestID: $0, status: DecoderStatus.notSandboxed, kind: 0, width: 0, height: 0,
                         declared: nil, actual: nil)
        })) { XCTAssertTrue($0 is UploadDecoderError) }
    }

    func testWhatIsNotExactlyThePixelsIsRefused() throws {
        let d = try decoded()
        let header = H3R1.header(kind: d.kind, width: d.width, height: d.height)
        var badMagic = wire(d)
        badMagic[0] = UInt8(ascii: "X")
        let cases: [(String, Data, ((String) -> DecoderReply)?)] = [
            ("cut short", header + d.pixels.dropLast(1), ok(d)),
            ("more than the pixels", wire(d) + Data([0]), ok(d)),
            ("half a header", header.prefix(10), ok(d)),
            ("not H3R1", badMagic, ok(d)),
            ("pixels with a failure", wire(d), {
                DecoderReply(requestID: $0, status: 5, kind: 0, width: 0, height: 0, declared: nil, actual: nil)
            }),
            ("a reply of another size", wire(d), {
                DecoderReply(requestID: $0, status: 0, kind: 1, width: 4, height: 6, declared: nil, actual: nil)
            }),
            ("a reply of another kind", wire(d), {
                DecoderReply(requestID: $0, status: 0, kind: 2, width: 6, height: 4, declared: nil, actual: nil)
            }),
            ("success with nothing", Data(), ok(d)),
        ]
        for (why, bytes, reply) in cases {
            XCTAssertThrowsError(try run(exchange(), bytes: bytes, reply: reply), why) {
                guard case .failed? = $0 as? UploadDecoderError else { return XCTFail("\(why): \($0)") }
            }
        }
    }

    /// A header naming more pixels than may be is refused before anything
    /// that size is allocated (here: a size that could not be).
    func testAHeaderOverTheLimitIsRefusedFirst() throws {
        let huge = H3R1.header(kind: .png, width: 1 << 20, height: 1 << 20)
        XCTAssertThrowsError(try run(exchange(), bytes: huge, reply: {
            DecoderReply(requestID: $0, status: 0, kind: 1, width: 1 << 20, height: 1 << 20, declared: nil, actual: nil)
        })) { guard case .failed? = $0 as? UploadDecoderError else { return XCTFail("\($0)") } }
        let d = try decoded()
        XCTAssertThrowsError(try run(exchange(), maxPixels: 23, bytes: wire(d), reply: ok(d)))
        XCTAssertNoThrow(try run(exchange(), maxPixels: 24, bytes: wire(d), reply: ok(d)))
    }

    func testAReplyToAnotherRequestDoesNotCount() throws {
        let d = try decoded()
        let ended = DecoderEnd()
        ended.mark()
        XCTAssertThrowsError(try run(exchange(timeout: 0.5, ended: ended), bytes: wire(d), reply: { _ in
            DecoderReply(requestID: UUID().uuidString, status: 0, kind: 1, width: 6, height: 4, declared: nil, actual: nil)
        })) { XCTAssertEqual($0 as? UploadDecoderError, .timedOut) }
    }

    func testALostConnectionIsUnavailable() throws {
        XCTAssertThrowsError(try run(exchange(), bytes: Data(), reply: nil, transportFails: true)) {
            XCTAssertEqual($0 as? UploadDecoderError, .unavailable)
        }
    }

    /// Too long: 503 at the deadline, and no other conversion until the
    /// decoder is seen to end.
    func testTooLongIs503AndTheSlotWaitsForTheEnd() throws {
        // Already seen to end at the deadline: the slot stays open.
        let slot = UploadDecodeSlot()
        let ended = DecoderEnd()
        var start = Date()
        XCTAssertThrowsError(try exchange(timeout: 0.4, slot: slot, ended: ended)
            .run(imageAt: original, declaredType: nil, maxPixels: 1 << 25, allowWebP: false) { _, _, output, _, _ in
                // Keeps the pipe open and never replies; ends just before
                // the deadline.
                let kept = dup(output.fileDescriptor)
                DispatchQueue.global().asyncAfter(deadline: .now() + 0.3) { ended.mark() }
                DispatchQueue.global().asyncAfter(deadline: .now() + 2) { close(kept) }
            }) { XCTAssertEqual($0 as? UploadDecoderError, .timedOut) }
        XCTAssertLessThan(Date().timeIntervalSince(start), 1)
        XCTAssertFalse(slot.isHeld)

        // Ends a moment after the deadline (as the service does): 503 at
        // the deadline, the slot closed until the end, then open.
        let late = DecoderEnd()
        start = Date()
        XCTAssertThrowsError(try exchange(timeout: 0.3, slot: slot, ended: late)
            .run(imageAt: original, declaredType: nil, maxPixels: 1 << 25, allowWebP: false) { _, _, output, _, _ in
                let kept = dup(output.fileDescriptor)
                DispatchQueue.global().asyncAfter(deadline: .now() + 0.6) {
                    late.mark()
                    close(kept)
                }
            }) { XCTAssertEqual($0 as? UploadDecoderError, .timedOut) }
        XCTAssertLessThan(Date().timeIntervalSince(start), 0.55)
        XCTAssertTrue(slot.isHeld)
        waitUntilOpen(slot)
        XCTAssertFalse(slot.isHeld)

        // Never seen to end: held until it is.
        let stuck = DecoderEnd()
        var kept: Int32 = -1
        XCTAssertThrowsError(try exchange(timeout: 0.3, slot: slot, ended: stuck)
            .run(imageAt: original, declaredType: nil, maxPixels: 1 << 25, allowWebP: false) { _, _, output, _, _ in
                kept = dup(output.fileDescriptor)
            }) { XCTAssertEqual($0 as? UploadDecoderError, .timedOut) }
        XCTAssertTrue(slot.isHeld)
        XCTAssertFalse(slot.acquire(waitSeconds: 0.5))
        XCTAssertTrue(slot.isHeld)
        stuck.mark()
        close(kept)
        waitUntilOpen(slot)
        XCTAssertFalse(slot.isHeld)
        XCTAssertTrue(slot.acquire(waitSeconds: 0))
        slot.release()
    }

    /// The service is given a read-only descriptor of the original.
    func testTheOriginalIsHandedOverReadOnly() throws {
        let d = try decoded()
        var mode: Int32 = -1
        var sameFile = false
        _ = try exchange().run(imageAt: original, declaredType: nil, maxPixels: 1 << 25, allowWebP: false) {
            id, input, output, send, _ in
            mode = fcntl(input.fileDescriptor, F_GETFL) & O_ACCMODE
            var a = stat(), b = stat()
            fstat(input.fileDescriptor, &a)
            stat(self.original.path, &b)
            sameFile = a.st_dev == b.st_dev && a.st_ino == b.st_ino
            Self.write(output, self.wire(d))
            send(self.ok(d)(id))
        }
        XCTAssertEqual(mode, O_RDONLY)
        XCTAssertTrue(sameFile)
        // A link instead of the file is not followed.
        let link = folder.appendingPathComponent("link")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: original)
        XCTAssertThrowsError(try exchange().run(imageAt: link, declaredType: nil, maxPixels: 1 << 25,
                                                allowWebP: false) { _, _, _, _, _ in XCTFail("started") })
    }

    /// Without the service in the app bundle (swift run, the tests) nothing
    /// new is taken (X01; the 503 itself: HTTPServerTests).
    func testWithoutTheBundledServiceThereIsNoDecoder() {
        XCTAssertNil(UploadDecoderClient.bundled)
        XCTAssertNil(UploadFeature.decoder)
        XCTAssertEqual(UploadDecoderClient.serviceName(forApp: "dev.kamahara.h3c-app"),
                       "dev.kamahara.h3c-app.image-decoder")
    }
}
