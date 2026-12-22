import Darwin
import Foundation
import H3UploadWire

/// Whether POST /api/uploads takes new images. Uses of uploads already kept
/// (and deleting them) go on either way.
enum UploadFeature {
    /// `defaults write <bundle id> H3cApp.apiUploadsDisabled -bool YES`
    /// stops new uploads on this Mac (v1.1 5, the way back).
    static let disabledKey = "H3cApp.apiUploadsDisabled"
    /// `defaults write <bundle id> H3cApp.apiUploadsWebPDisabled -bool YES`
    /// stops taking WebP alone (415 unsupported_type, as a GIF); PNG and
    /// JPEG go on.
    static let webPDisabledKey = "H3cApp.apiUploadsWebPDisabled"

    /// The isolated decoder an original is opened by: the XPC service in
    /// the app bundle. Without it (swift run, a bare executable) nothing new
    /// is taken.
    static var decoder: (any UploadPixelSource)? { UploadDecoderClient.bundled }

    /// Why nothing new is taken, or nil when uploads are taken.
    static var unavailableReason: String? {
        if UserDefaults.standard.bool(forKey: disabledKey) { return "uploads are turned off on this Mac" }
        if decoder == nil { return "this build of H3cApp takes no uploads" }
        return nil
    }
}

/// Conversions run at once (one): an image waits for its turn up to a
/// limit. A decoder that could not be seen to stop keeps the slot closed
/// (hold) until it is.
final class UploadDecodeSlot: @unchecked Sendable {
    static let shared = UploadDecodeSlot()

    private let condition = NSCondition()
    private var busy = false
    private var held = false

    /// Takes the slot, waiting up to `seconds`; false when it stayed taken.
    func acquire(waitSeconds seconds: Double) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        let deadline = Date().addingTimeInterval(seconds)
        while busy || held {
            if !condition.wait(until: deadline) { return false }
        }
        busy = true
        return true
    }

    func release() {
        condition.lock()
        busy = false
        condition.broadcast()
        condition.unlock()
    }

    /// Closes the slot to every conversion until `resume`.
    func hold() {
        condition.lock()
        held = true
        condition.unlock()
    }

    func resume() {
        condition.lock()
        held = false
        condition.broadcast()
        condition.unlock()
    }

    var isHeld: Bool {
        condition.lock()
        defer { condition.unlock() }
        return held
    }
}

/// POST /api/uploads, run on the connection's own thread once the head has
/// passed the server's checks (host, origin, token): room is held, the body
/// goes to a private file as it arrives (never whole into memory), the one
/// image part is copied out of it, the isolated decoder turns it into
/// pixels, the app encodes those as a new PNG, and - if the token still
/// holds and the app is not closing - that is kept and described in a 201.
/// Every way out returns the room and removes what was not kept.
struct APIUploadEndpoint: Sendable {
    let store: APIUploadStore
    /// Whether the request's token is (still) the one accepted.
    let isAuthorized: @Sendable (HTTPRequestHead) -> Bool
    /// Why nothing new is taken now (the server stopping, the app getting
    /// ready to update), or nil.
    let refusalReason: @Sendable () -> String?
    /// Why uploads are not taken at all (UploadFeature), or nil.
    var unavailableReason: @Sendable () -> String? = { UploadFeature.unavailableReason }
    /// What opens the original (the isolated decoder service).
    var decoder: (any UploadPixelSource)? = UploadFeature.decoder
    var decodeSlot = UploadDecodeSlot.shared

    var route: HTTPServer.StreamRoute {
        HTTPServer.StreamRoute(method: "POST", path: "/api/uploads", maxHeadBytes: store.limits.maxHeadBytes,
                               handle: { head, body in self.handle(head, body) })
    }

    func handle(_ head: HTTPRequestHead, _ body: HTTPBodyReader) -> HTTPResponse? {
        let limits = store.limits
        if let reason = unavailableReason() { return .error(503, reason, code: "uploads_unavailable") }
        guard let decoder else { return .error(503, "this build of H3cApp takes no uploads", code: "uploads_unavailable") }
        if let reason = refusalReason() { return .error(503, reason, code: "unavailable") }
        let boundary: String
        do {
            boundary = try MultipartForm.boundary(ofContentType: head.headers["content-type"] ?? "")
        } catch let error as MultipartError {
            return error.response
        } catch {
            return .error(400, "malformed Content-Type")
        }
        guard body.length > 0 else { return MultipartError.malformed("the body is empty").response }
        guard body.length <= limits.maxBodyBytes else {
            return .error(413, "an upload's body may be at most \(limits.maxBodyBytes) bytes", code: "upload_too_large")
        }
        let reservation: UploadReservation
        do {
            reservation = try store.reserve(bodyBytes: body.length)
        } catch let error as UploadStoreError {
            return error.response
        } catch {
            return UploadStoreError.io(String(describing: error)).response
        }
        defer { store.finish(reservation) } // also removes the staging folder
        let staging: URL
        do {
            staging = try store.makeStaging(for: reservation)
        } catch let error as UploadStoreError {
            return error.response
        } catch {
            return UploadStoreError.io(String(describing: error)).response
        }

        // The body, as it arrives.
        let rawURL = staging.appendingPathComponent("body")
        do {
            let raw = try APIUploadStore.createPrivate(rawURL)
            defer { try? raw.close() }
            body.sendContinueIfNeeded()
            try body.read(idleTimeout: .seconds(limits.idleTimeoutSeconds),
                          totalTimeout: .seconds(limits.bodyTimeoutSeconds)) { try raw.write(contentsOf: $0) }
        } catch BodyReadFailure.timeout {
            return .error(408, "the upload took too long to arrive", code: "upload_timeout")
        } catch BodyReadFailure.write(let error) {
            return MultipartError.io(posixCode(of: error)).response
        } catch is BodyReadFailure {
            return nil // the client is gone
        } catch {
            return MultipartError.io(posixCode(of: error)).response
        }

        // The image out of it.
        let imageURL = staging.appendingPathComponent("image")
        let part: MultipartFilePart
        do {
            let image = try APIUploadStore.createPrivate(imageURL)
            defer { try? image.close() }
            part = try MultipartForm.extractSingleFile(from: rawURL, boundary: boundary, field: "file",
                                                       to: image, maxBytes: limits.maxBytes)
            try image.synchronize()
        } catch let error as MultipartError {
            return error.response
        } catch {
            return MultipartError.io(posixCode(of: error)).response
        }
        unlink(rawURL.path)

        let normalized: NormalizedUpload
        switch convert(imageURL, part: part, decoder: decoder, into: staging.appendingPathComponent("stored.png")) {
        case .success(let upload): normalized = upload
        case .failure(let refusal): return refusal.response
        }

        // A token replaced or a server stopped meanwhile keeps nothing.
        guard isAuthorized(head) else { return APIToken.unauthorizedResponse() }
        if let reason = refusalReason() { return .error(503, reason, code: "unavailable") }
        do {
            let record = try store.publish(reservation, normalized)
            return .json(201, record.json(now: Date()))
        } catch let error as UploadStoreError {
            return error.response
        } catch {
            return UploadStoreError.io(String(describing: error)).response
        }
    }

    /// The original at `url` decoded by the isolated decoder (one at a time,
    /// waiting up to 30 s: 429), then deleted, and its pixels kept as the
    /// normalized PNG at `output`.
    private func convert(_ url: URL, part: MultipartFilePart, decoder: any UploadPixelSource,
                         into output: URL) -> Result<NormalizedUpload, HTTPRefusal> {
        let limits = store.limits
        guard decodeSlot.acquire(waitSeconds: limits.decodeWaitSeconds) else {
            return .failure(HTTPRefusal(.error(429, "another image is being converted; try again shortly",
                                               code: "decode_busy")))
        }
        defer { decodeSlot.release() }
        let decoded: DecodedPixels
        do {
            decoded = try decoder.decode(imageAt: url, declaredType: part.declaredType, maxPixels: limits.maxPixels,
                                         allowWebP: limits.takesWebP)
        } catch let failure as UploadDecodeFailure {
            return .failure(HTTPRefusal(failure.response))
        } catch let error as UploadDecoderError {
            return .failure(HTTPRefusal(error.response))
        } catch {
            return .failure(HTTPRefusal(UploadDecoderError.failed(String(describing: error)).response))
        }
        unlink(url.path) // the original is done with
        let source = FileFacts(mime: decoded.kind.contentType, bytes: part.bytes, sha256: part.sha256)
        do {
            return .success(try UploadNormalizer.normalize(decoded, source: source, to: output,
                                                           maxBytes: limits.maxStoredBytes))
        } catch let error as UploadNormalizeError {
            return .failure(HTTPRefusal(error.response))
        } catch {
            return .failure(HTTPRefusal(UploadNormalizeError.failed(String(describing: error)).response))
        }
    }
}

/// Runs `body` on the main actor from another thread and waits for it, at
/// most `timeout` seconds (nil when it did not finish in time). For the
/// connection threads, which must not hold up the main actor nor wait on it
/// forever.
func valueOnMainActor<T: Sendable>(timeout: TimeInterval, _ body: @escaping @MainActor @Sendable () -> T) -> T? {
    let box = MainActorValueBox<T>()
    let done = DispatchSemaphore(value: 0)
    DispatchQueue.main.async {
        let value = MainActor.assumeIsolated { body() }
        box.lock.lock()
        box.value = value
        box.lock.unlock()
        done.signal()
    }
    guard done.wait(timeout: .now() + timeout) == .success else { return nil }
    box.lock.lock()
    defer { box.lock.unlock() }
    return box.value
}

private final class MainActorValueBox<T>: @unchecked Sendable {
    let lock = NSLock()
    var value: T?
}
