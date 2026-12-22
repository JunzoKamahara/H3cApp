import Foundation
import XCTest
@testable import H3cApp

/// The API's Host rule. Every endpoint takes the names and ports registered
/// on this Mac, exactly. POST /api/uploads and DELETE /api/uploads/{id}
/// (GitHub issue #18, v1.1 4.3, H01-H06) besides take only a Host parsed
/// strictly (400) on the port listened on: loopback, and this Mac's own
/// addresses and Bonjour name (403 otherwise). The other endpoints keep the
/// rule they always had: localhost, IP addresses, this Mac's name, no Host.
final class APIHostPolicyTests: XCTestCase {
    private func parsed(_ raw: String?) -> HostHeader? {
        if case .success(let host) = HostHeader.parse(raw) { return host }
        return nil
    }

    private func status(_ policy: APIHostPolicy, _ host: String?, port: Int = 8431) -> Int {
        policy.refusal(host: host, port: port, uploads: true)?.status ?? 200
    }

    // MARK: Parsing (H03, H06)

    func testWellFormedHostsAreRead() throws {
        XCTAssertEqual(parsed("127.0.0.1:8431")?.text, "127.0.0.1:8431")
        XCTAssertEqual(parsed("LocalHost.:8431")?.text, "localhost:8431")
        XCTAssertEqual(parsed("Studio.Example-Tailnet.ts.net.:8765")?.text, "studio.example-tailnet.ts.net:8765")
        XCTAssertEqual(parsed("[::1]:8431")?.text, "[::1]:8431")
        // IPv6 compared as an address, whichever way it is written.
        XCTAssertEqual(parsed("[0:0:0:0:0:0:0:1]:8431"), parsed("[::1]:8431"))
        XCTAssertEqual(parsed("[FD00::0005]:80"), parsed("[fd00:0:0:0:0:0:0:5]:80"))
        // No port: 80, and said to be missing (a registered host needs one).
        let bare = try XCTUnwrap(parsed("studio"))
        XCTAssertEqual(bare.port, 80)
        XCTAssertFalse(bare.portGiven)
        XCTAssertTrue(try XCTUnwrap(parsed("studio:65535")).portGiven)
    }

    func testMalformedHostsAre400() {
        let malformed: [String?] = [
            nil, "", " ", "a b", "a,b", "a, b", "user@studio:8765", "studio/path", "studio?x", "studio#x",
            "studio:", "studio:0", "studio:65536", "studio:08", "studio:+80", "studio:8a", "studio:80:80",
            "::1", "::1:8431", "[::1", "[::1]x", "[::1]:", "[zz::1]:80", "[fe80::1%en0]:80", "[]:80",
            "studio..ts.net", ".studio", "studio.:80.", "127.1:8431", "256.0.0.1:80", "01.2.3.4:80",
            "例え.jp:80", "studio\t:80", "*.ts.net:443", "studio%2e:80",
        ]
        let policy = APIHostPolicy(acceptsExternal: true, extraHosts: { ["studio:8765"] })
        for host in malformed {
            XCTAssertNil(parsed(host), String(describing: host))
            XCTAssertEqual(status(policy, host), 400, String(describing: host))
        }
    }

    // MARK: Matching (H04-H06)

    func testLoopbackIsAllowedOnThePortListenedOn() {
        let policy = APIHostPolicy(acceptsExternal: false, extraHosts: { [] })
        XCTAssertEqual(status(policy, "127.0.0.1:8431"), 200)
        XCTAssertEqual(status(policy, "localhost:8431"), 200)
        XCTAssertEqual(status(policy, "[::1]:8431"), 200)
        XCTAssertEqual(status(policy, "127.0.0.1:8432"), 403)
        XCTAssertEqual(status(policy, "localhost"), 403) // port 80
        XCTAssertEqual(status(policy, "127.0.0.2:8431"), 403)
    }

    func testThisMacsOwnNamesNeedAccessFromOtherDevices() {
        let addresses: Set<HostHeader.Name> = [.ipv4([192, 168, 1, 5]), parsed("[fd00::5]:1")!.name]
        let off = APIHostPolicy(acceptsExternal: false, extraHosts: { [] }, ownNames: { ["mymac.local"] },
                                   ownAddresses: { addresses })
        XCTAssertEqual(status(off, "192.168.1.5:8431"), 403)
        XCTAssertEqual(status(off, "mymac.local:8431"), 403)
        let on = APIHostPolicy(acceptsExternal: true, extraHosts: { [] }, ownNames: { ["mymac.local"] },
                                  ownAddresses: { addresses })
        XCTAssertEqual(status(on, "192.168.1.5:8431"), 200)
        XCTAssertEqual(status(on, "MyMac.Local.:8431"), 200)
        XCTAssertEqual(status(on, "[fd00:0:0:0:0:0:0:5]:8431"), 200)
        XCTAssertEqual(status(on, "192.168.1.6:8431"), 403)
        XCTAssertEqual(status(on, "mymac.local:9999"), 403)
        XCTAssertEqual(status(on, "othermac.local:8431"), 403)
    }

    /// H06: the addresses are read for each request; one this Mac no longer
    /// has is not let in.
    func testAnAddressThisMacNoLongerHasIsRefused() {
        final class Box: @unchecked Sendable { var addresses: Set<HostHeader.Name> = [.ipv4([10, 0, 0, 7])] }
        let box = Box()
        let policy = APIHostPolicy(acceptsExternal: true, extraHosts: { [] }, ownAddresses: { box.addresses })
        XCTAssertEqual(status(policy, "10.0.0.7:8431"), 200)
        box.addresses = [.ipv4([10, 0, 0, 8])]
        XCTAssertEqual(status(policy, "10.0.0.7:8431"), 403)
        XCTAssertEqual(status(policy, "10.0.0.8:8431"), 200)
    }

    /// H01, H04: a registered name and port, exactly - not the name on
    /// another port, not a name ending the same, not a name inside it.
    func testRegisteredHostsMatchExactly() {
        final class Box: @unchecked Sendable {
            var hosts = ["studio:8765", "studio.example-tailnet.ts.net:8765", "images.example.org:443"]
        }
        let box = Box()
        let policy = APIHostPolicy(acceptsExternal: false, extraHosts: { box.hosts })
        XCTAssertEqual(status(policy, "studio:8765"), 200)
        XCTAssertEqual(status(policy, "STUDIO.:8765"), 200)
        XCTAssertEqual(status(policy, "studio.example-tailnet.ts.net:8765"), 200)
        XCTAssertEqual(status(policy, "images.example.org:443"), 200)
        XCTAssertEqual(status(policy, "images.example.org"), 200) // https://images.example.org/
        for host in ["studio:8766", "studio", "evilstudio:8765", "x.studio:8765", "studio.evil:8765",
                     "studio.example-tailnet.ts.net.evil:8765", "evil.example-tailnet.ts.net:8765",
                     "images.example.org:8443", "example.org:443"] {
            XCTAssertEqual(status(policy, host), 403, host)
        }
        // Not registered: the next request is refused.
        box.hosts = ["studio.example-tailnet.ts.net:8765"]
        XCTAssertEqual(status(policy, "studio:8765"), 403)
        // What is refused names no registered host.
        for uploads in [true, false] {
            let body = String(decoding: policy.refusal(host: "studio:8765", port: 8431, uploads: uploads)?.body ?? Data(),
                              as: UTF8.self)
            XCTAssertFalse(body.contains("tailnet"))
            XCTAssertFalse(body.contains("studio"))
        }
    }

    /// A URL without a port (https://name/ through a TLS proxy) sends a Host
    /// without one: it matches the name registered on 443 or 80, nothing
    /// else.
    func testAHostWithoutAPortMatchesTheNameOn443Or80() {
        let tls = APIHostPolicy(acceptsExternal: false, extraHosts: { ["mac.tailnet.ts.net:443"] })
        let plain = APIHostPolicy(acceptsExternal: false, extraHosts: { ["proxy.example:80"] })
        let other = APIHostPolicy(acceptsExternal: false, extraHosts: { ["mac.tailnet.ts.net:8420"] })
        for uploads in [true, false] {
            XCTAssertNil(tls.refusal(host: "mac.tailnet.ts.net", port: 8431, uploads: uploads))
            XCTAssertNil(plain.refusal(host: "Proxy.Example.", port: 8431, uploads: uploads))
            XCTAssertNotNil(other.refusal(host: "mac.tailnet.ts.net", port: 8431, uploads: uploads))
            XCTAssertNotNil(tls.refusal(host: "evil.tailnet.ts.net", port: 8431, uploads: uploads))
            XCTAssertNotNil(tls.refusal(host: "mac.tailnet.ts.net:80", port: 8431, uploads: uploads))
        }
    }

    // MARK: The other endpoints

    private func general(_ policy: APIHostPolicy, _ host: String?) -> Int {
        policy.refusal(host: host, port: 8431, uploads: false)?.status ?? 200
    }

    /// The rule the other endpoints have always had, unchanged: localhost
    /// and any IP address on any port, no Host at all, and this Mac's name
    /// while other devices are let in.
    func testTheOtherEndpointsKeepTheirRule() {
        let off = APIHostPolicy(acceptsExternal: false, extraHosts: { [] }, ownNames: { ["mymac.local"] })
        for host in [nil, "", "127.0.0.1", "127.0.0.1:8420", "127.1:9000", "0x7f.1:8420", "2130706433",
                     "[::1]:8420", "::1", "localhost", "LocalHost:1", "192.168.1.20:8420", "100.64.0.9:8420"] {
            XCTAssertEqual(general(off, host), 200, String(describing: host))
        }
        for host in ["mymac.local:8420", "evil.example", "evil.example:8420", "studio:8765", "a b", "user@127.0.0.1"] {
            XCTAssertEqual(general(off, host), 403, host)
            let body = off.refusal(host: host, port: 8431, uploads: false)?.body ?? Data()
            XCTAssertEqual((try? JSONSerialization.jsonObject(with: body) as? [String: Any])?["code"] as? String,
                           "host_not_allowed", host)
        }
        let on = APIHostPolicy(acceptsExternal: true, extraHosts: { [] }, ownNames: { ["mymac.local"] })
        XCTAssertEqual(general(on, "mymac.local:8420"), 200)
        XCTAssertEqual(general(on, "MyMac.Local"), 200)
        XCTAssertEqual(general(on, "othermac.local:8420"), 403)
    }

    /// A registered name and port: every endpoint, and only exactly that.
    func testTheOtherEndpointsTakeRegisteredHosts() {
        let policy = APIHostPolicy(acceptsExternal: false, extraHosts: { ["studio:8765", "mac.tailnet.ts.net:443"] })
        XCTAssertEqual(general(policy, "studio:8765"), 200)
        XCTAssertEqual(general(policy, "Studio.:8765"), 200)
        XCTAssertEqual(general(policy, "mac.tailnet.ts.net"), 200)
        for host in ["studio:8766", "studio", "x.studio:8765", "studio.evil:8765", "tailnet.ts.net"] {
            XCTAssertEqual(general(policy, host), 403, host)
        }
    }

    func testOnlyAWholeNameAndPortCanBeRegistered() {
        XCTAssertEqual(APIHostPolicy.registrable(" Studio:8765 "), "studio:8765")
        XCTAssertEqual(APIHostPolicy.registrable("studio.example-tailnet.ts.net.:8765"), "studio.example-tailnet.ts.net:8765")
        XCTAssertEqual(APIHostPolicy.registrable("[0:0::1]:80"), "[::1]:80")
        XCTAssertEqual(APIHostPolicy.registrable("100.64.0.9:8431"), "100.64.0.9:8431")
        for typed in ["studio", "studio:0", "*.ts.net:443", ".ts.net:443", "studio:8765,other:1", "https://studio:8765", ""] {
            XCTAssertNil(APIHostPolicy.registrable(typed), typed)
        }
    }

    // MARK: Through the server (H01, H03-H05)

    private var server: HTTPServer!
    private var store: APIUploadStore!
    private var folder: URL!

    override func tearDown() {
        server?.stop()
        if let folder { try? FileManager.default.removeItem(at: folder) }
    }

    private func startServer() throws {
        folder = try UploadTestSupport.temporaryDirectory("upload-hosts")
        store = APIUploadStore(directory: folder.appendingPathComponent("uploads"), freeSpace: { _ in 1 << 40 })
        let uploads = APIUploadEndpoint(store: store, isAuthorized: { $0.headers["authorization"] == "Bearer good" },
                                        refusalReason: { nil }, unavailableReason: { nil }, decoder: InProcessDecoder())
        server = HTTPServer(port: 0, gate: { head in
            head.headers["authorization"] == "Bearer good" ? nil : .error(401, "missing or wrong API token")
        }, streamRoutes: [uploads.route],
           hosts: APIHostPolicy(acceptsExternal: false, extraHosts: { ["studio:8765"] })) { request in
            .json(200, ["method": request.method, "path": request.path])
        }
        try server.start()
    }

    private func send(_ text: String, body: Data = Data(), expect100: Bool = false) throws -> RawResponse {
        let client = try RawHTTPClient(port: server.boundPort)
        client.send(Data(text.utf8))
        if !body.isEmpty, !expect100 { client.send(body) }
        return RawResponse(client.readToEnd())
    }

    private func uploadHead(host: String?, body: Data, extra: String = "") -> String {
        var head = "POST /api/uploads HTTP/1.1\r\n"
        if let host { head += "Host: \(host)\r\n" }
        head += "Authorization: Bearer good\r\nContent-Type: multipart/form-data; boundary=h3c-test-boundary\r\n"
        head += "Content-Length: \(body.count)\r\n\(extra)\r\n"
        return head
    }

    private func assertNothingHeld(_ line: UInt = #line) {
        XCTAssertEqual(store.receivingCount, 0, line: line)
        XCTAssertEqual(store.count, 0, line: line)
        let staging = store.directory.appendingPathComponent(".staging").path
        XCTAssertEqual((try? FileManager.default.contentsOfDirectory(atPath: staging)) ?? [], [], line: line)
    }

    func testTheServerChecksTheHostOfUploadsBeforeTheBody() throws {
        try startServer()
        let body = UploadTestSupport.multipart(UploadTestSupport.png())
        // H03: missing, duplicated, folded, a bad port - 400, no 100 Continue.
        for (host, extra) in [(nil as String?, ""), ("studio:8765", "Host: studio:8765\r\n"),
                              ("studio:8765", " evil.example\r\n"), ("studio:0", ""), ("[::1", "")] {
            let response = try send(uploadHead(host: host, body: body, extra: extra + "Expect: 100-continue\r\n"),
                                    body: body, expect100: true)
            XCTAssertEqual(response.status, 400, "\(String(describing: host)) \(extra)")
            XCTAssertFalse(String(decoding: response.raw, as: UTF8.self).contains("100 Continue"))
        }
        assertNothingHeld()
        // H04: not registered, or a forwarding header claiming one - 403.
        for (host, extra) in [("evil:8765", ""), ("evil:8765", "X-Forwarded-Host: studio:8765\r\n"),
                              ("evil:8765", "Forwarded: host=studio:8765\r\n"), ("studio:8766", "")] {
            let response = try send(uploadHead(host: host, body: body, extra: extra + "Expect: 100-continue\r\n"),
                                    body: body, expect100: true)
            XCTAssertEqual(response.status, 403, host + extra)
            XCTAssertEqual(response.json["code"] as? String, "host_not_allowed")
            XCTAssertFalse(String(decoding: response.raw, as: UTF8.self).contains("100 Continue"))
        }
        assertNothingHeld()
        // H01: the registered name and port uploads.
        let created = try send(uploadHead(host: "studio:8765", body: body), body: body)
        XCTAssertEqual(created.status, 201, String(decoding: created.body, as: UTF8.self))
        XCTAssertEqual(store.count, 1)
        // DELETE goes by the same rule.
        let id = try XCTUnwrap(created.json["upload_id"] as? String)
        let deleteHead = { (host: String) in
            "DELETE /api/uploads/\(id) HTTP/1.1\r\nHost: \(host)\r\nAuthorization: Bearer good\r\n\r\n"
        }
        XCTAssertEqual(try send(deleteHead("evil:8765")).status, 403)
        XCTAssertEqual(try send(deleteHead("studio:8765")).status, 200) // reaches the router
    }

    /// H05: the token and the origin rule still hold, for a registered host
    /// too; the rest of the API keeps its own Host rule besides.
    func testTheOtherRulesStillHold() throws {
        try startServer()
        let body = UploadTestSupport.multipart(UploadTestSupport.png())
        let port = server.boundPort
        var head = uploadHead(host: "127.0.0.1:\(port)", body: body).replacingOccurrences(of: "Authorization: Bearer good\r\n", with: "")
        XCTAssertEqual(try send(head, body: body).status, 401)
        head = uploadHead(host: "studio:8765", body: body, extra: "Origin: http://evil.example\r\n")
        XCTAssertEqual(try send(head, body: body).status, 403)
        assertNothingHeld()
        // Elsewhere: loopback and IP addresses on any port, and no Host, as
        // before...
        let status = "GET /api/status HTTP/1.1\r\nHost: %@\r\nAuthorization: Bearer good\r\n\r\n"
        XCTAssertEqual(try send(String(format: status, "127.0.0.1:1")).status, 200)
        XCTAssertEqual(try send(String(format: status, "localhost")).status, 200)
        XCTAssertEqual(try send("GET /api/status HTTP/1.0\r\nAuthorization: Bearer good\r\n\r\n").status, 200)
        // ...a registered host still needs the token, and no page of
        // another site gets in by it.
        XCTAssertEqual(try send("GET /api/status HTTP/1.1\r\nHost: studio:8765\r\n\r\n").status, 401)
        let post = "POST /api/generate HTTP/1.1\r\nHost: studio:8765\r\nAuthorization: Bearer good\r\n%@Content-Length: 2\r\n\r\n{}"
        XCTAssertEqual(try send(String(format: post, "Origin: http://studio:8765\r\n")).status, 403)
        XCTAssertEqual(try send(String(format: post, "Sec-Fetch-Site: cross-site\r\n")).status, 403)
    }

    /// Through a registered name and port (a Tailscale name, a reverse
    /// proxy), the whole round: capabilities, an upload, validate,
    /// generate, the job and its progress, the result, cancel, and deleting
    /// the upload - each reaches its handler. By a name not registered,
    /// none does.
    func testTheWholeRoundWorksThroughARegisteredHost() throws {
        try startServer()
        func round(host: String) throws -> [Int] {
            let auth = "Authorization: Bearer good\r\n"
            var statuses: [Int] = []
            statuses.append(try send("GET /api/capabilities HTTP/1.1\r\nHost: \(host)\r\n\(auth)\r\n").status)
            let body = UploadTestSupport.multipart(UploadTestSupport.png())
            let upload = try send(uploadHead(host: host, body: body), body: body)
            statuses.append(upload.status)
            let ref = upload.json["ref"] as? String ?? "upload:none"
            let id = upload.json["upload_id"] as? String ?? "none"
            for path in ["/api/validate", "/api/generate"] {
                let json = #"{"kind":"image","prompt":"x","references":["\#(ref)"]}"#
                statuses.append(try send("POST \(path) HTTP/1.1\r\nHost: \(host)\r\n\(auth)Content-Type: application/json\r\nContent-Length: \(json.utf8.count)\r\n\r\n\(json)").status)
            }
            for get in ["/api/jobs?limit=5", "/api/status", "/api/preview", "/api/result/image?index=0"] {
                statuses.append(try send("GET \(get) HTTP/1.1\r\nHost: \(host)\r\n\(auth)\r\n").status)
            }
            statuses.append(try send("POST /api/cancel HTTP/1.1\r\nHost: \(host)\r\n\(auth)Content-Length: 0\r\n\r\n").status)
            statuses.append(try send("DELETE /api/uploads/\(id) HTTP/1.1\r\nHost: \(host)\r\n\(auth)\r\n").status)
            return statuses
        }
        // The stub router answers 200; the upload is 201.
        XCTAssertEqual(try round(host: "studio:8765"), [200, 201, 200, 200, 200, 200, 200, 200, 200, 200])
        XCTAssertEqual(store.count, 1)
        XCTAssertEqual(try round(host: "evil:8765"), Array(repeating: 403, count: 10))
        XCTAssertEqual(store.count, 1)
    }
}
