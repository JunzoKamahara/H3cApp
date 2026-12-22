import Foundation
import XCTest
@testable import H3cApp

/// The API server's receiving layer (GitHub issue #18, P0): the head read
/// and checked before any body, the token asked for before a body is taken
/// in, exact Content-Length framing, 100 Continue only once every check has
/// passed, and the upload route's own body with its limits and time-outs.
final class HTTPServerTests: XCTestCase {
    private var server: HTTPServer!
    private var store: APIUploadStore!
    private var folder: URL!
    private var port: UInt16 { server.boundPort }
    private let auth = "Authorization: Bearer good\r\n"

    private func start(limits: APIUploadLimits = APIUploadLimits(), unavailable: String? = nil,
                       slot: UploadDecodeSlot = UploadDecodeSlot()) throws {
        folder = try UploadTestSupport.temporaryDirectory("http-server")
        store = APIUploadStore(directory: folder.appendingPathComponent("uploads"), limits: limits,
                               freeSpace: { _ in 1 << 40 })
        let uploads = APIUploadEndpoint(store: store,
                                        isAuthorized: { $0.headers["authorization"] == "Bearer good" },
                                        refusalReason: { nil }, unavailableReason: { unavailable },
                                        decoder: InProcessDecoder(), decodeSlot: slot)
        server = HTTPServer(port: 0, gate: { head in
            head.headers["authorization"] == "Bearer good" ? nil : .error(401, "missing or wrong API token")
        }, streamRoutes: [uploads.route]) { request in
            if request.method == "DELETE" { return HTTPResponse(status: 204, headers: ["Content-Length": "99"], body: Data("x".utf8)) }
            return .json(200, ["method": request.method, "path": request.path, "query": request.query,
                               "body": String(decoding: request.body, as: UTF8.self), "length": request.body.count])
        }
        try server.start()
    }

    override func tearDown() {
        server?.stop()
        if let folder { try? FileManager.default.removeItem(at: folder) }
    }

    private func exchange(_ text: String) throws -> RawResponse {
        try exchange(Data(text.utf8))
    }

    private func exchange(_ data: Data) throws -> RawResponse {
        let client = try RawHTTPClient(port: port)
        client.send(data)
        return RawResponse(client.readToEnd())
    }

    private func uploadRequest(_ body: Data, expect: Bool = false, authorized: Bool = true,
                               boundary: String = "h3c-test-boundary") -> Data {
        var head = "POST /api/uploads HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n"
        if authorized { head += auth }
        head += "Content-Type: multipart/form-data; boundary=\(boundary)\r\nContent-Length: \(body.count)\r\n"
        if expect { head += "Expect: 100-continue\r\n" }
        head += "\r\n"
        return Data(head.utf8)
    }

    // MARK: Ordinary requests (A01-A04)

    func testAnOrdinaryRequestIsAsBefore() throws {
        try start()
        let get = try exchange("GET /api/jobs?client_request_id=a%20b&limit=5 HTTP/1.1\r\nHost: 127.0.0.1:8420\r\n\(auth)\r\n")
        XCTAssertEqual(get.status, 200)
        XCTAssertEqual(get.json["path"] as? String, "/api/jobs")
        XCTAssertEqual(get.json["query"] as? [String: String], ["client_request_id": "a b", "limit": "5"])
        XCTAssertEqual(get.headers["connection"], "close")

        let body = #"{"prompt":"a fox"}"#
        let post = try exchange("POST /api/generate HTTP/1.1\r\nHost: localhost\r\n\(auth)Content-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\n\r\n\(body)")
        XCTAssertEqual(post.status, 200)
        XCTAssertEqual(post.json["body"] as? String, body)
        XCTAssertEqual(post.headers["content-length"], String(post.body.count))
    }

    /// The token, Host and origin are checked on the head: a refused request
    /// is answered at once, without waiting for (or reading) its body.
    func testRefusalsComeBeforeTheBody() throws {
        try start()
        let started = Date()
        let noToken = try exchange("POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 900000\r\n\r\n")
        XCTAssertEqual(noToken.status, 401)
        XCTAssertLessThan(Date().timeIntervalSince(started), 5)
        XCTAssertEqual(try exchange("POST /api/generate HTTP/1.1\r\nHost: evil.example\r\n\(auth)Content-Length: 900000\r\n\r\n").status, 403)
        XCTAssertEqual(try exchange("POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\n\(auth)Content-Length: 9\r\n\r\n").status, 403)
        XCTAssertEqual(try exchange("GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").status, 401)
    }

    func testFramingThatIsNotPlainIsRefused() throws {
        try start()
        func status(_ headers: String) throws -> Int {
            try exchange("POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\n\(auth)\(headers)\r\n").status
        }
        XCTAssertEqual(try status("Transfer-Encoding: chunked\r\n"), 501)
        XCTAssertEqual(try status("Transfer-Encoding: chunked\r\nContent-Length: 5\r\n"), 400)
        XCTAssertEqual(try status("Content-Length: 5\r\nContent-Length: 5\r\n"), 400)
        for bad in ["-1", "+5", "1e3", "5, 5", "", "99999999999999999999999", "0x10"] {
            XCTAssertEqual(try status("Content-Length: \(bad)\r\n"), 400, bad)
        }
        XCTAssertEqual(try status("Expect: something-else\r\nContent-Length: 2\r\n"), 417)
        XCTAssertEqual(try status("Authorization: Bearer good\r\n"), 400) // a second Authorization
        XCTAssertEqual(try status("Content-Length: \(HTTPServer.maxBodyBytes + 1)\r\n"), 413)
    }

    func testTheBodyIsReadExactlyHoweverItArrives() throws {
        try start()
        let body = String(repeating: "abc", count: 2000)
        let request = "POST /api/x HTTP/1.1\r\nHost: 127.0.0.1\r\n\(auth)Content-Length: \(body.utf8.count)\r\n\r\n\(body)EXTRA"
        let client = try RawHTTPClient(port: port)
        // One byte at a time over the head, then the rest.
        let bytes = Array(request.utf8)
        let headEnd = request.utf8.count - body.utf8.count - 5
        for byte in bytes[..<headEnd] { client.send(Data([byte])) }
        client.send(Data(bytes[headEnd...]))
        let response = RawResponse(client.readToEnd())
        XCTAssertEqual(response.status, 200)
        XCTAssertEqual(response.json["length"] as? Int, body.utf8.count)
        XCTAssertEqual(response.json["body"] as? String, body)
    }

    func testABodyCutShortIsNotARequest() throws {
        try start()
        let client = try RawHTTPClient(port: port)
        client.send("POST /api/x HTTP/1.1\r\nHost: 127.0.0.1\r\n\(auth)Content-Length: 100\r\n\r\nshort")
        client.finishSending()
        XCTAssertEqual(client.readToEnd(), Data())
    }

    /// 100 Continue for a small body only when asked for, and 204 goes out
    /// without a body or a Content-Length whatever the route put in.
    func testContinueAndNoContent() throws {
        try start()
        let client = try RawHTTPClient(port: port)
        client.send("POST /api/x HTTP/1.1\r\nHost: 127.0.0.1\r\n\(auth)Expect: 100-continue\r\nContent-Length: 4\r\n\r\n")
        let interim = client.read(until: "\r\n\r\n")
        XCTAssertEqual(String(decoding: interim, as: UTF8.self), "HTTP/1.1 100 Continue\r\n\r\n")
        client.send("abcd")
        XCTAssertEqual(RawResponse(client.readToEnd()).json["body"] as? String, "abcd")

        let deleted = try exchange("DELETE /api/uploads/x HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n\(auth)\r\n")
        XCTAssertEqual(deleted.status, 204)
        XCTAssertNil(deleted.headers["content-length"])
        XCTAssertEqual(deleted.body, Data())
        XCTAssertTrue(String(decoding: deleted.raw, as: UTF8.self).hasPrefix("HTTP/1.1 204 No Content\r\n"))
    }

    // MARK: Uploads (B01-B03)

    func testAnUploadIsStoredAndDescribed() throws {
        try start()
        let png = UploadTestSupport.png(width: 64, height: 40)
        let body = UploadTestSupport.multipart(png)
        let client = try RawHTTPClient(port: port)
        client.send(uploadRequest(body, expect: true))
        XCTAssertEqual(String(decoding: client.read(until: "\r\n\r\n"), as: UTF8.self), "HTTP/1.1 100 Continue\r\n\r\n")
        client.send(body)
        let response = RawResponse(client.readToEnd())
        XCTAssertEqual(response.status, 201, String(decoding: response.body, as: UTF8.self))
        let json = response.json
        let id = try XCTUnwrap(json["upload_id"] as? String)
        XCTAssertEqual(json["ref"] as? String, "upload:" + id)
        XCTAssertEqual(json["content_type"] as? String, "image/png")
        XCTAssertEqual(json["width"] as? Int, 64)
        XCTAssertEqual(json["height"] as? Int, 40)
        XCTAssertEqual(json["bytes"] as? Int, png.count)
        XCTAssertEqual(json["sha256"] as? String, UploadTestSupport.sha256(png))
        XCTAssertTrue((86_390 ... 86_400).contains(json["expires_in"] as? Int ?? 0))
        // Kept as a new PNG of its pixels, described apart from what was sent.
        let record = try XCTUnwrap(store.record(XCTUnwrap(UUID(uuidString: id))))
        let kept = try Data(contentsOf: URL(fileURLWithPath: store.path(of: record)))
        XCTAssertEqual(json["stored_content_type"] as? String, "image/png")
        XCTAssertEqual(json["stored_bytes"] as? Int, kept.count)
        XCTAssertEqual(json["stored_sha256"] as? String, UploadTestSupport.sha256(kept))
        XCTAssertEqual(json["normalization_profile"] as? String, "png-rgba8-v1")
        XCTAssertTrue(store.path(of: record).hasSuffix(".png"))
        XCTAssertEqual(store.receivingCount, 0)
        let staging = folder.appendingPathComponent("uploads/.staging")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: staging.path), [])
        // Without Expect the same body is taken as it comes.
        XCTAssertEqual(try exchange(uploadRequest(body) + body).status, 201)
        XCTAssertEqual(store.count, 2)
    }

    func testARefusedUploadGetsNoContinue() throws {
        try start()
        let body = UploadTestSupport.multipart(UploadTestSupport.png())
        let client = try RawHTTPClient(port: port)
        client.send(uploadRequest(body, expect: true, authorized: false))
        let response = RawResponse(client.readToEnd())
        XCTAssertEqual(response.status, 401)
        XCTAssertFalse(String(decoding: response.raw, as: UTF8.self).contains("100 Continue"))
        XCTAssertEqual(store.count, 0)

        // No length: 411. A head over 16 KiB: 431. Not multipart: 415.
        XCTAssertEqual(try exchange("POST /api/uploads HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n\(auth)Content-Type: multipart/form-data; boundary=a\r\n\r\n").status, 411)
        let padding = "X-Pad: " + String(repeating: "p", count: 17 << 10) + "\r\n"
        XCTAssertEqual(try exchange("POST /api/uploads HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n\(auth)\(padding)Content-Length: 10\r\n\r\n").status, 431)
        XCTAssertEqual(try exchange("POST /api/uploads HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n\(auth)Content-Type: image/png\r\nContent-Length: 10\r\n\r\n").status, 415)
        let tooLong = "POST /api/uploads HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n\(auth)Content-Type: multipart/form-data; boundary=a\r\nContent-Length: \(APIUploadLimits().maxBodyBytes + 1)\r\n\r\n"
        XCTAssertEqual(try exchange(tooLong).status, 413)
    }

    func testUploadsTurnedOffAreRefusedBeforeTheBody() throws {
        try start(unavailable: "uploads are turned off on this Mac")
        let body = UploadTestSupport.multipart(UploadTestSupport.png())
        let client = try RawHTTPClient(port: port)
        client.send(uploadRequest(body, expect: true))
        let response = RawResponse(client.readToEnd())
        XCTAssertEqual(response.status, 503)
        XCTAssertEqual(response.json["code"] as? String, "uploads_unavailable")
        XCTAssertFalse(String(decoding: response.raw, as: UTF8.self).contains("100 Continue"))
        XCTAssertEqual(store.count, 0)
        XCTAssertEqual(store.receivingCount, 0)
        let staging = store.directory.appendingPathComponent(".staging").path
        XCTAssertEqual((try? FileManager.default.contentsOfDirectory(atPath: staging)) ?? [], [])
    }

    /// One conversion at a time: an upload that waits too long for its turn
    /// is 429 and keeps nothing.
    func testAnUploadThatWaitsTooLongToBeConvertedIs429() throws {
        var limits = APIUploadLimits()
        limits.decodeWaitSeconds = 0.3
        let slot = UploadDecodeSlot()
        try start(limits: limits, slot: slot)
        XCTAssertTrue(slot.acquire(waitSeconds: 0))
        let body = UploadTestSupport.multipart(UploadTestSupport.png())
        let response = try exchange(uploadRequest(body) + body)
        XCTAssertEqual(response.status, 429)
        XCTAssertEqual(response.json["code"] as? String, "decode_busy")
        XCTAssertEqual(store.count, 0)
        XCTAssertEqual(store.receivingCount, 0)
        slot.release()
        XCTAssertEqual(try exchange(uploadRequest(body) + body).status, 201)
    }

    func testWhatIsNotOneStillImageIsRefused() throws {
        try start()
        func status(_ body: Data, boundary: String = "h3c-test-boundary") throws -> (Int, String?) {
            let response = try exchange(uploadRequest(body, boundary: boundary) + body)
            return (response.status, response.json["code"] as? String)
        }
        let png = UploadTestSupport.png()
        var twoParts = UploadTestSupport.multipart(png, after: "\r\n")
        twoParts.append(UploadTestSupport.multipart(png).dropFirst(0))
        XCTAssertEqual(try status(twoParts).0, 400)
        XCTAssertEqual(try status(UploadTestSupport.multipart(Data("not an image".utf8))).1, "unsupported_type")
        XCTAssertEqual(try status(UploadTestSupport.multipart(png, type: "image/jpeg")).1, "type_mismatch")
        XCTAssertEqual(try status(UploadTestSupport.multipart(png, name: "image")).0, 400)
        XCTAssertEqual(store.count, 0)
        XCTAssertEqual(store.receivingCount, 0)
    }

    func testAStalledUploadTimesOutAndLeavesNothing() throws {
        var limits = APIUploadLimits()
        limits.idleTimeoutSeconds = 1
        try start(limits: limits)
        let body = UploadTestSupport.multipart(UploadTestSupport.png())
        let client = try RawHTTPClient(port: port)
        client.send(uploadRequest(body) + body.prefix(body.count / 2))
        let response = RawResponse(client.readToEnd())
        XCTAssertEqual(response.status, 408)
        XCTAssertEqual(store.receivingCount, 0)
        XCTAssertEqual(store.count, 0)
        let staging = folder.appendingPathComponent("uploads/.staging")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: staging.path), [])
    }

    func testAnUploadCutShortLeavesNothing() throws {
        try start()
        let body = UploadTestSupport.multipart(UploadTestSupport.png())
        let client = try RawHTTPClient(port: port)
        client.send(uploadRequest(body) + body.prefix(body.count / 2))
        client.finishSending()
        XCTAssertEqual(client.readToEnd(), Data())
        let deadline = Date().addingTimeInterval(5)
        while store.receivingCount > 0, Date() < deadline { usleep(20_000) }
        XCTAssertEqual(store.receivingCount, 0)
        XCTAssertEqual(store.count, 0)
    }

    /// Two at once by default; one more waits for a free slot (429).
    func testUploadsBeyondTheConcurrentLimitGet429() throws {
        var limits = APIUploadLimits()
        limits.maxConcurrent = 1
        try start(limits: limits)
        let body = UploadTestSupport.multipart(UploadTestSupport.png())
        let first = try RawHTTPClient(port: port)
        first.send(uploadRequest(body) + body.prefix(10))
        let deadline = Date().addingTimeInterval(5)
        while store.receivingCount == 0, Date() < deadline { usleep(20_000) }
        let second = try exchange(uploadRequest(body) + body)
        XCTAssertEqual(second.status, 429)
        XCTAssertEqual(second.json["code"] as? String, "upload_busy")
        first.send(body.dropFirst(10))
        XCTAssertEqual(RawResponse(first.readToEnd()).status, 201)
        XCTAssertEqual(try exchange(uploadRequest(body) + body).status, 201)
    }

    func testAStoppedServerStoresNothing() throws {
        folder = try UploadTestSupport.temporaryDirectory("http-server")
        store = APIUploadStore(directory: folder.appendingPathComponent("uploads"), freeSpace: { _ in 1 << 40 })
        let tokens = APITokenBox()
        tokens.set(APIToken(value: "good"))
        let uploads = APIUploadEndpoint(store: store, isAuthorized: { tokens.authorizes($0.request()) },
                                        refusalReason: { tokens.isRetired ? "stopping" : nil }, unavailableReason: { nil },
                                        decoder: InProcessDecoder())
        let body = UploadTestSupport.multipart(UploadTestSupport.png())
        server = HTTPServer(port: 0, gate: { _ in nil }, streamRoutes: [uploads.route]) { _ in .json(200, [:]) }
        try server.start()
        let client = try RawHTTPClient(port: port)
        client.send(uploadRequest(body) + body.prefix(20))
        let deadline = Date().addingTimeInterval(5)
        while store.receivingCount == 0, Date() < deadline { usleep(20_000) }
        tokens.set(APIToken(value: "replaced"))
        client.send(body.dropFirst(20))
        XCTAssertEqual(RawResponse(client.readToEnd()).status, 401)
        XCTAssertEqual(store.count, 0)
        tokens.retire()
        XCTAssertEqual(try exchange(uploadRequest(body) + body).status, 503)
    }

    // MARK: Closing after a refusal (C4)

    /// A client that sends its whole body before it reads (Python's urllib,
    /// with no Expect: 100-continue) still reads a refusal sent before the
    /// body: the server reads and drops the rest instead of closing on it.
    func testARefusalBeforeTheBodyReachesAClientThatSendsItAll() throws {
        var limits = APIUploadLimits()
        limits.quotaBytes = 1
        try start(limits: limits)
        let big = Data(repeating: 0x41, count: 8 << 20)

        let tooLarge = try RawHTTPClient(port: port)
        tooLarge.send("POST /api/generate HTTP/1.1\r\nHost: 127.0.0.1\r\n\(auth)Content-Type: application/json\r\nContent-Length: \(big.count)\r\n\r\n")
        XCTAssertTrue(tooLarge.send(big), "the server closed before the body was sent")
        XCTAssertEqual(RawResponse(tooLarge.readToEnd()).status, 413)

        let noToken = try RawHTTPClient(port: port)
        noToken.send(uploadRequest(big, authorized: false))
        XCTAssertTrue(noToken.send(big), "the server closed before the body was sent")
        XCTAssertEqual(RawResponse(noToken.readToEnd()).status, 401)

        let quota = try RawHTTPClient(port: port)
        quota.send(uploadRequest(big))
        XCTAssertTrue(quota.send(big), "the server closed before the body was sent")
        let refused = RawResponse(quota.readToEnd())
        XCTAssertEqual(refused.status, 507)
        XCTAssertEqual(refused.json["code"] as? String, "upload_quota")
        XCTAssertEqual(store.count, 0)
    }

    /// After the response the connection is kept only while the client is
    /// still sending: it ends at once when the client closes, after a quiet
    /// spell, and after the most it reads.
    func testTheConnectionIsKeptOnlyWhileTheClientSends() throws {
        func pair() -> (server: Int32, client: Int32) {
            var fds: [Int32] = [0, 0]
            XCTAssertEqual(socketpair(AF_UNIX, SOCK_STREAM, 0, &fds), 0)
            var noSigPipe: Int32 = 1
            setsockopt(fds[1], SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
            return (fds[0], fds[1])
        }
        func timed(_ server: Int32, maxBytes: Int = 1 << 20) -> TimeInterval {
            let started = Date()
            HTTPServer.closeAfterResponse(server, timeout: .seconds(5), idleTimeout: .milliseconds(300), maxBytes: maxBytes)
            return Date().timeIntervalSince(started)
        }

        let closed = pair()
        close(closed.client)
        XCTAssertLessThan(timed(closed.server), 0.25)

        let quiet = pair()
        let waited = timed(quiet.server)
        XCTAssertGreaterThanOrEqual(waited, 0.25)
        XCTAssertLessThan(waited, 2)
        var byte: UInt8 = 0
        XCTAssertEqual(recv(quiet.client, &byte, 1, 0), 0, "the client sees the end of the response")
        close(quiet.client)

        let flood = pair()
        let sender = Thread {
            var chunk = [UInt8](repeating: 1, count: 64 << 10)
            while Darwin.send(flood.client, &chunk, chunk.count, 0) > 0 {}
        }
        sender.start()
        XCTAssertLessThan(timed(flood.server, maxBytes: 4 << 20), 2)
        close(flood.client)
    }
}
