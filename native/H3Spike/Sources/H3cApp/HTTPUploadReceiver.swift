import Darwin
import Foundation

/// POST /api/uploads, run on the connection's own thread once the head has
/// passed the server's checks (host, origin, token): room is held, the body
/// goes to a private file as it arrives (never whole into memory), the one
/// image part is copied out of it and checked, and - if the token still
/// holds and the app is not closing - it is stored and described in a 201.
/// Every way out returns the room and removes what was not stored.
/// Whether POST /api/uploads takes new images. Uses of uploads already kept
/// (and deleting them) go on either way.
enum UploadFeature {
    /// `defaults write <bundle id> H3cApp.apiUploadsDisabled -bool YES`
    /// stops new uploads on this Mac (v1.1 5, the way back).
    static let disabledKey = "H3cApp.apiUploadsDisabled"

    /// Whether this build can make the normalized image an upload is kept
    /// as. Not yet: until the isolated decoder is in (v1.1 C3) nothing new
    /// is taken.
    static var normalizerAvailable: Bool { false }

    /// Why nothing new is taken, or nil when uploads are taken.
    static var unavailableReason: String? {
        if UserDefaults.standard.bool(forKey: disabledKey) { return "uploads are turned off on this Mac" }
        if !normalizerAvailable { return "this build of H3cApp takes no uploads" }
        return nil
    }
}

struct APIUploadEndpoint: Sendable {
    let store: APIUploadStore
    /// Whether the request's token is (still) the one accepted.
    let isAuthorized: @Sendable (HTTPRequestHead) -> Bool
    /// Why nothing new is taken now (the server stopping, the app getting
    /// ready to update), or nil.
    let refusalReason: @Sendable () -> String?
    /// Why uploads are not taken at all (UploadFeature), or nil.
    var unavailableReason: @Sendable () -> String? = { UploadFeature.unavailableReason }

    var route: HTTPServer.StreamRoute {
        HTTPServer.StreamRoute(method: "POST", path: "/api/uploads", maxHeadBytes: store.limits.maxHeadBytes,
                               handle: { head, body in self.handle(head, body) })
    }

    func handle(_ head: HTTPRequestHead, _ body: HTTPBodyReader) -> HTTPResponse? {
        let limits = store.limits
        if let reason = unavailableReason() { return .error(503, reason, code: "uploads_unavailable") }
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

        let info: UploadImageInfo
        do {
            info = try UploadImageInspector.inspect(imageURL, declaredType: part.declaredType,
                                                    maxPixels: limits.maxPixels, allowWebP: limits.allowsWebP)
        } catch let error as UploadImageError {
            return error.response
        } catch {
            return UploadImageError.unreadable.response
        }

        // A token replaced or a server stopped meanwhile stores nothing.
        guard isAuthorized(head) else { return APIToken.unauthorizedResponse() }
        if let reason = refusalReason() { return .error(503, reason, code: "unavailable") }
        do {
            // Until the normalizer is in (v1.1 C2) the image is kept as it
            // was sent, marked so that it is never taken back as normalized;
            // the shipped app takes no uploads meanwhile (UploadFeature).
            let source = FileFacts(mime: info.contentType, bytes: part.bytes, sha256: part.sha256)
            let record = try store.publish(reservation, imageAt: imageURL, width: info.width, height: info.height,
                                           source: source, stored: source,
                                           profile: APIUploadRecord.unnormalizedProfile)
            return .json(201, record.json(now: Date()))
        } catch let error as UploadStoreError {
            return error.response
        } catch {
            return UploadStoreError.io(String(describing: error)).response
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
