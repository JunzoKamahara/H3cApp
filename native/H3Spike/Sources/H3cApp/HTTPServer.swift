import Darwin
import Foundation

/// A parsed HTTP/1.1 request. Bodies are expected to be small (JSON), so
/// this is read fully into memory - there is no chunked-transfer support,
/// which APIServer's endpoints never need. The one route with a large body,
/// an image upload, reads it itself (HTTPServer.StreamRoute).
struct HTTPRequest: Sendable {
    let method: String
    let path: String
    let query: [String: String]
    let headers: [String: String]
    let body: Data
}

/// What arrives before the body: the request line and the headers, each
/// header name lowercased (the few that must not repeat checked for that).
/// Enough to refuse a request - its host, origin and token - before any of
/// its body is read.
struct HTTPRequestHead: Sendable {
    let method: String
    let path: String
    let query: [String: String]
    let headers: [String: String]
    /// "HTTP/1.1", "HTTP/1.0" (or what the request line said).
    let version: String
    /// The head's size, the blank line included.
    let byteCount: Int

    /// As a request, for the checks that read headers only.
    func request(body: Data = Data()) -> HTTPRequest {
        HTTPRequest(method: method, path: path, query: query, headers: headers, body: body)
    }

    /// Header names that may appear once only: a second copy could make the
    /// server and whatever sits in front of it read the request differently.
    static let singleHeaders: Set<String> = ["host", "authorization", "content-length",
                                              "transfer-encoding", "expect", "content-type"]

    /// The head's bytes (without the blank line) as a request head, or the
    /// answer to give instead.
    static func parse(_ data: Data, byteCount: Int) -> Result<HTTPRequestHead, HTTPRefusal> {
        guard let text = String(data: data, encoding: .utf8) else {
            return .failure(HTTPRefusal(.error(400, "the request head is not UTF-8")))
        }
        let lines = text.components(separatedBy: "\r\n")
        let parts = (lines.first ?? "").split(separator: " ", maxSplits: 2, omittingEmptySubsequences: false)
        guard parts.count >= 2, !parts[0].isEmpty, !parts[1].isEmpty else {
            return .failure(HTTPRefusal(.error(400, "malformed request line")))
        }
        let version = parts.count > 2 ? String(parts[2]) : "HTTP/1.0"
        var headers: [String: String] = [:]
        for line in lines.dropFirst() where !line.isEmpty {
            // A line folded onto the one before (obs-fold), a line that is
            // no header, or a space before the colon: what sits in front of
            // the server may read those otherwise (RFC 9112 5.1, 5.2).
            guard line.first != " ", line.first != "\t" else {
                return .failure(HTTPRefusal(.error(400, "folded header lines are not accepted")))
            }
            guard let colon = line.firstIndex(of: ":"), colon != line.startIndex,
                  !line[..<colon].contains(where: { $0 == " " || $0 == "\t" }) else {
                return .failure(HTTPRefusal(.error(400, "malformed header line")))
            }
            let key = line[line.startIndex ..< colon].lowercased()
            let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            if singleHeaders.contains(key), headers[key] != nil {
                return .failure(HTTPRefusal(.error(400, "the \(key) header appears more than once")))
            }
            headers[key] = value
        }
        let (path, query) = splitPathAndQuery(String(parts[1]))
        return .success(HTTPRequestHead(method: String(parts[0]), path: path, query: query,
                                        headers: headers, version: version, byteCount: byteCount))
    }

    /// The body's length from Content-Length: nil when there is none. A
    /// Transfer-Encoding is not taken (with a length too it is a framing
    /// conflict); a length that is not plain decimal digits is refused, not
    /// read as 0.
    func bodyLength() -> Result<Int?, HTTPRefusal> {
        let length = headers["content-length"]
        if headers["transfer-encoding"] != nil {
            if length != nil {
                return .failure(HTTPRefusal(.error(400, "Content-Length and Transfer-Encoding cannot both be sent")))
            }
            return .failure(HTTPRefusal(.error(501, "Transfer-Encoding is not supported; send the body with a Content-Length")))
        }
        guard let length else { return .success(nil) }
        guard let value = Self.parseLength(length) else {
            return .failure(HTTPRefusal(.error(400, "Content-Length must be a decimal number of bytes")))
        }
        return .success(value)
    }

    /// Decimal digits only, around them nothing but spaces or tabs.
    static func parseLength(_ raw: String) -> Int? {
        let text = raw.trimmingCharacters(in: CharacterSet(charactersIn: " \t"))
        guard !text.isEmpty, text.utf8.allSatisfy({ (48 ... 57).contains($0) }) else { return nil }
        return Int(text)
    }

    /// 417 for an Expect other than 100-continue.
    var expectationRefusal: HTTPResponse? {
        guard let raw = headers["expect"] else { return nil }
        return raw.trimmingCharacters(in: .whitespaces).lowercased() == "100-continue"
            ? nil : .error(417, "the only Expect taken is 100-continue")
    }

    /// Whether the client waits for "100 Continue" before sending its body.
    var expectsContinue: Bool {
        version == "HTTP/1.1" && headers["expect"]?.trimmingCharacters(in: .whitespaces).lowercased() == "100-continue"
    }

    static func splitPathAndQuery(_ rawPath: String) -> (path: String, query: [String: String]) {
        guard let questionIndex = rawPath.firstIndex(of: "?") else {
            return (rawPath.removingPercentEncoding ?? rawPath, [:])
        }
        let path = String(rawPath[rawPath.startIndex ..< questionIndex])
        let queryString = String(rawPath[rawPath.index(after: questionIndex)...])
        var query: [String: String] = [:]
        for pair in queryString.split(separator: "&") {
            let keyValue = pair.split(separator: "=", maxSplits: 1)
            guard let key = keyValue.first else { continue }
            let value = keyValue.count > 1 ? String(keyValue[1]) : ""
            query[String(key).removingPercentEncoding ?? String(key)] = value.removingPercentEncoding ?? value
        }
        return (path.removingPercentEncoding ?? path, query)
    }
}

/// An answer that refuses a request, as a Result's failure.
struct HTTPRefusal: Error {
    let response: HTTPResponse
    init(_ response: HTTPResponse) { self.response = response }
}

/// A file sent as a response body, opened when the response is made (so a
/// rename or delete after that does not change what is sent) and read in
/// chunks on the connection's thread - never whole into memory.
final class ResponseFile: @unchecked Sendable {
    let descriptor: Int32
    let length: Int

    /// nil unless `path` is a regular file that can be read.
    init?(path: String) {
        let fd = open(path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else { return nil }
        var info = stat()
        guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else {
            close(fd)
            return nil
        }
        descriptor = fd
        length = Int(info.st_size)
    }

    deinit { close(descriptor) }

    /// Sends the file after the head; false when the client went away.
    func send(to socket: Int32) -> Bool {
        var buffer = [UInt8](repeating: 0, count: 1 << 20)
        var offset = 0
        while offset < length {
            let n = buffer.withUnsafeMutableBytes { pread(descriptor, $0.baseAddress, min($0.count, length - offset), off_t(offset)) }
            if n < 0, errno == EINTR { continue }
            guard n > 0 else { return false }
            guard HTTPServer.sendAll(Data(buffer[0 ..< n]), to: socket) else { return false }
            offset += n
        }
        return true
    }
}

struct HTTPResponse: Sendable {
    var status: Int
    var statusText: String
    var headers: [String: String]
    var body: Data
    /// Sent in place of `body` when set.
    var file: ResponseFile?

    init(status: Int, statusText: String? = nil, headers: [String: String] = [:], body: Data = Data()) {
        self.status = status
        self.statusText = statusText ?? Self.defaultStatusText(status)
        self.headers = headers
        self.body = body
    }

    static func defaultStatusText(_ status: Int) -> String {
        switch status {
        case 100: return "Continue"
        case 200: return "OK"
        case 201: return "Created"
        case 202: return "Accepted"
        case 204: return "No Content"
        case 400: return "Bad Request"
        case 401: return "Unauthorized"
        case 403: return "Forbidden"
        case 404: return "Not Found"
        case 408: return "Request Timeout"
        case 409: return "Conflict"
        case 411: return "Length Required"
        case 413: return "Content Too Large"
        case 415: return "Unsupported Media Type"
        case 417: return "Expectation Failed"
        case 429: return "Too Many Requests"
        case 431: return "Request Header Fields Too Large"
        case 500: return "Internal Server Error"
        case 501: return "Not Implemented"
        case 502: return "Bad Gateway"
        case 503: return "Service Unavailable"
        case 507: return "Insufficient Storage"
        default: return (200 ..< 300).contains(status) ? "OK" : "Error"
        }
    }

    /// Whether this answer has no body at all (no Content-Length either).
    var hasNoBody: Bool { (100 ... 199).contains(status) || status == 204 || status == 304 }

    static func json(_ status: Int, _ object: Any) -> HTTPResponse {
        let data = (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])) ?? Data("{}".utf8)
        return HTTPResponse(status: status, headers: ["Content-Type": "application/json"], body: data)
    }

    static func text(_ status: Int, _ text: String) -> HTTPResponse {
        HTTPResponse(status: status, headers: ["Content-Type": "text/plain; charset=utf-8"], body: Data(text.utf8))
    }

    static func error(_ status: Int, _ message: String) -> HTTPResponse {
        .json(status, ["error": message])
    }

    /// An error with a machine-readable "code" beside the message.
    static func error(_ status: Int, _ message: String, code: String) -> HTTPResponse {
        .json(status, ["error": message, "code": code])
    }

    static func file(atPath path: String, contentType: String) -> HTTPResponse {
        guard let data = FileManager.default.contents(atPath: path) else {
            return .error(404, "file not found")
        }
        return HTTPResponse(status: 200, headers: ["Content-Type": contentType], body: data)
    }
}

/// A minimal, dependency-free HTTP/1.1 server over raw POSIX sockets -
/// deliberately not Network.framework or any third-party library, matching
/// this app's "no external dependency" approach elsewhere (native
/// AVFoundation media I/O, the plain-URLSession model downloader). Bound to
/// 127.0.0.1 only, or to every interface when 全体設定 lets other devices
/// in (`acceptsExternal`). One OS thread per connection with blocking
/// reads/writes: entirely appropriate for an automation API that a script
/// hits occasionally, not a public-facing server under real concurrency -
/// though since a device on the network can connect before it shows any
/// token, connections, the time a request may take to arrive and its size
/// are all capped.
///
/// The head is read first and checked - its framing, Expect, origin, Host
/// and then `gate` (the token) - before a byte of the body is read, so a
/// request without the token is answered without its body being taken in.
/// One request per connection, answered with "Connection: close".
final class HTTPServer {
    typealias Router = @Sendable (HTTPRequest) async -> HTTPResponse
    /// The token check, on the head alone: the refusal, or nil to go on.
    typealias Gate = @Sendable (HTTPRequestHead) -> HTTPResponse?

    /// A route that reads its own (large) body, on the connection's thread,
    /// after the head passed every check: an image upload, or a generation
    /// sent with its text conditioning as multipart/form-data. It must have a
    /// Content-Length (411 otherwise) and a head of at most `maxHeadBytes`
    /// (431). Its handler answers, or returns nil to close without one.
    /// `accepts` picks, by the head, which requests to the method and path
    /// it takes: the others go on as small requests (POST /api/generate as
    /// JSON stays as it was).
    struct StreamRoute: Sendable {
        let method: String
        let path: String
        let maxHeadBytes: Int
        let accepts: @Sendable (HTTPRequestHead) -> Bool
        let handle: @Sendable (HTTPRequestHead, HTTPBodyReader) -> HTTPResponse?

        init(method: String, path: String, maxHeadBytes: Int,
             accepts: @escaping @Sendable (HTTPRequestHead) -> Bool = { _ in true },
             handle: @escaping @Sendable (HTTPRequestHead, HTTPBodyReader) -> HTTPResponse?) {
            self.method = method
            self.path = path
            self.maxHeadBytes = maxHeadBytes
            self.accepts = accepts
            self.handle = handle
        }

        func takes(_ head: HTTPRequestHead) -> Bool {
            method == head.method && path == head.path && accepts(head)
        }
    }

    private let port: UInt16
    private let acceptsExternal: Bool
    private let gate: Gate
    private let streamRoutes: [StreamRoute]
    /// The Host rule (APIHostPolicy.swift).
    private let hosts: APIHostPolicy
    private let router: Router
    private var listenSocket: Int32 = -1
    private var running = false
    private let connections = ConnectionCount()
    /// The port listened on (the one picked when `port` was 0).
    private(set) var boundPort: UInt16 = 0

    /// Connections served at once; more wait in the listen queue.
    static let maxConnections = 32
    /// How long a client may stall while sending its request (or taking
    /// the response) before the connection is dropped.
    private static let socketTimeoutSeconds = 30
    /// How long the whole head may take to arrive.
    static let headTimeout: Duration = .seconds(10)
    /// The largest head: headers this large mean something is wrong.
    static let maxHeadBytes = 1 << 20
    /// The largest request body read into memory: every endpoint but the
    /// stream routes takes a small JSON object.
    static let maxBodyBytes = 1 << 20
    /// How long such a body may stall, and take in all.
    private static let bodyIdleTimeout: Duration = .seconds(30)
    private static let bodyTotalTimeout: Duration = .seconds(120)
    /// After the response, how long the connection may stay to read and
    /// drop what the client still sends: in all, with nothing arriving, and
    /// at most how much (twice the largest upload).
    static let lingerTimeout: Duration = .seconds(30)
    static let lingerIdleTimeout: Duration = .seconds(5)
    static let lingerMaxBytes = 64 << 20

    /// `hosts` nil: no registered hosts, and `ownHostNames` as this Mac's
    /// names while other devices are let in.
    init(port: UInt16, acceptsExternal: Bool = false, ownHostNames: Set<String> = [],
         gate: @escaping Gate, streamRoutes: [StreamRoute] = [], hosts: APIHostPolicy? = nil,
         router: @escaping Router) {
        self.port = port
        self.acceptsExternal = acceptsExternal
        self.gate = gate
        self.streamRoutes = streamRoutes
        self.hosts = hosts ?? APIHostPolicy(acceptsExternal: acceptsExternal, extraHosts: { [] },
                                            ownNames: { ownHostNames })
        self.router = router
    }

    /// The requests that keep or delete an upload, and those that send a
    /// file to generate from (POST /api/generate as multipart/form-data):
    /// these take the stricter Host rule (APIHostPolicy).
    static func isUploadRequest(_ head: HTTPRequestHead) -> Bool {
        (head.method == "POST" && head.path == "/api/uploads")
            || (head.method == "DELETE" && head.path.hasPrefix("/api/uploads/"))
            || (head.method == "POST" && head.path == "/api/generate" && isMultipart(head))
    }

    /// Whether the head's Content-Type is multipart/form-data (its media
    /// type, matched without regard to case; the parameters are not read).
    static func isMultipart(_ head: HTTPRequestHead) -> Bool {
        guard let value = head.headers["content-type"] else { return false }
        let semicolon = value.firstIndex(of: ";") ?? value.endIndex
        return value[..<semicolon].trimmingCharacters(in: .whitespaces).lowercased() == "multipart/form-data"
    }

    /// Throws a short human-readable message (not a full Error type - the
    /// only caller just wants something to print/show, never to branch on).
    func start() throws {
        let sock = socket(AF_INET, SOCK_STREAM, 0)
        guard sock >= 0 else { throw HTTPServerError.socketFailed("socket() failed") }
        var reuse: Int32 = 1
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))

        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = port.bigEndian
        address.sin_addr = in_addr(s_addr: acceptsExternal ? INADDR_ANY : inet_addr("127.0.0.1"))

        let bindResult = withUnsafePointer(to: &address) { pointer -> Int32 in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockaddrPointer in
                bind(sock, sockaddrPointer, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindResult == 0 else {
            close(sock)
            throw HTTPServerError.socketFailed("bind() failed on port \(port) - is another process using it?")
        }
        guard listen(sock, 16) == 0 else {
            close(sock)
            throw HTTPServerError.socketFailed("listen() failed")
        }
        var bound = sockaddr_in()
        var boundLength = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &bound) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(sock, $0, &boundLength) }
        }
        boundPort = UInt16(bigEndian: bound.sin_port)

        listenSocket = sock
        running = true
        let thread = Thread { [weak self] in self?.acceptLoop() }
        thread.name = "H3 API accept loop"
        thread.start()
    }

    func stop() {
        running = false
        if listenSocket >= 0 {
            close(listenSocket)
            listenSocket = -1
        }
    }

    private func acceptLoop() {
        while running {
            // Wait for a free slot before taking the next connection, so a
            // flood of them queues in the kernel instead of each getting a
            // thread.
            connections.waitForSlot(limit: Self.maxConnections)
            let client = accept(listenSocket, nil, nil)
            guard client >= 0 else {
                connections.release()
                if running { continue }
                break
            }
            var timeout = timeval(tv_sec: Self.socketTimeoutSeconds, tv_usec: 0)
            setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
            setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
            var noSigPipe: Int32 = 1
            setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
            let connections = self.connections
            let thread = Thread { [weak self] in
                defer { connections.release() }
                self?.handle(client: client)
            }
            thread.name = "H3 API connection"
            thread.start()
        }
    }

    private func handle(client: Int32) {
        defer { Self.closeAfterResponse(client) }
        let reader = SocketReader(socket: client)
        let rawHead: Data
        switch reader.readHead(limit: Self.maxHeadBytes,
                               deadline: ContinuousClock.now.advanced(by: Self.headTimeout)) {
        case .success(let data): rawHead = data
        case .failure(.tooLarge): return Self.write(.error(431, "the request head is too large"), to: client)
        case .failure(.timeout): return Self.write(.error(408, "the request head took too long"), to: client)
        case .failure(.closed): return
        }
        let head: HTTPRequestHead
        switch HTTPRequestHead.parse(rawHead, byteCount: rawHead.count + 4) {
        case .success(let parsed): head = parsed
        case .failure(let refusal): return Self.write(refusal.response, to: client)
        }
        let declaredLength: Int?
        switch head.bodyLength() {
        case .success(let length): declaredLength = length
        case .failure(let refusal): return Self.write(refusal.response, to: client)
        }
        if let refusal = refusal(of: head) { return Self.write(refusal, to: client) }

        if let route = streamRoutes.first(where: { $0.takes(head) }) {
            guard head.byteCount <= route.maxHeadBytes else {
                return Self.write(.error(431, "the request head is too large for an upload"), to: client)
            }
            guard let length = declaredLength else {
                return Self.write(.error(411, "an upload needs a Content-Length"), to: client)
            }
            let body = HTTPBodyReader(reader: reader, length: length, expectsContinue: head.expectsContinue)
            if let response = route.handle(head, body) { Self.write(response, to: client) }
            return
        }

        let length = declaredLength ?? 0
        guard length <= Self.maxBodyBytes else {
            return Self.write(.error(413, "a request body may be at most \(Self.maxBodyBytes) bytes"), to: client)
        }
        let body = HTTPBodyReader(reader: reader, length: length, expectsContinue: head.expectsContinue)
        body.sendContinueIfNeeded()
        let data: Data
        do {
            data = try body.readAll(idleTimeout: Self.bodyIdleTimeout, totalTimeout: Self.bodyTotalTimeout)
        } catch BodyReadFailure.timeout {
            return Self.write(.error(408, "the request body took too long"), to: client)
        } catch {
            // Cut short: the client is gone, and half a body is not a request.
            return
        }
        let request = head.request(body: data)

        let semaphore = DispatchSemaphore(value: 0)
        let router = self.router
        let box = ResponseBox()
        Task {
            box.response = await router(request)
            semaphore.signal()
        }
        semaphore.wait()
        Self.write(box.response ?? .error(500, "no response"), to: client)
    }

    /// The checks on the head, in order, before any body is read: Expect,
    /// a browser page of another site, a foreign Host, then the token.
    private func refusal(of head: HTTPRequestHead) -> HTTPResponse? {
        if let refusal = head.expectationRefusal { return refusal }
        if head.method != "GET", head.method != "HEAD", isFromAnotherSite(head.headers) {
            return .error(403, "requests from web pages on other origins are not accepted")
        }
        let port = Int(boundPort == 0 ? self.port : boundPort)
        if let refusal = hosts.refusal(host: head.headers["host"], port: port, uploads: Self.isUploadRequest(head)) {
            return refusal
        }
        return gate(head)
    }

    /// Whether a browser sent this on behalf of a page from another origin -
    /// any site the user visits can POST here without a preflight (e.g. as
    /// text/plain). Browsers mark such requests with Origin (or "null" from a
    /// file:// page) and Sec-Fetch-Site; scripts and curl send neither.
    private func isFromAnotherSite(_ headers: [String: String]) -> Bool {
        let port = boundPort == 0 ? self.port : boundPort
        if let origin = headers["origin"]?.lowercased(),
           origin != "http://127.0.0.1:\(port)", origin != "http://localhost:\(port)" {
            return true
        }
        if let site = headers["sec-fetch-site"]?.lowercased(), site == "cross-site" || site == "same-site" {
            return true
        }
        return false
    }

    static func write(_ response: HTTPResponse, to socket: Int32) {
        var headers = response.headers.filter { $0.key.lowercased() != "content-length" }
        if !response.hasNoBody { headers["Content-Length"] = "\(response.file?.length ?? response.body.count)" }
        headers["Connection"] = "close"
        var head = "HTTP/1.1 \(response.status) \(response.statusText)\r\n"
        for (key, value) in headers { head += "\(key): \(value)\r\n" }
        head += "\r\n"

        var payload = Data(head.utf8)
        if let file = response.file, !response.hasNoBody {
            guard sendAll(payload, to: socket) else { return }
            _ = file.send(to: socket)
            return
        }
        if !response.hasNoBody { payload.append(response.body) }
        sendAll(payload, to: socket)
    }

    /// Ends a connection once its response is sent (RFC 9112, 9.6): the
    /// sending side first, so the client sees the end of the response;
    /// then what the client still sends is read and dropped until it closes
    /// too - or for `timeout` in all, `idleTimeout` with nothing arriving,
    /// `maxBytes` at most - and only then the socket. A refusal sent before
    /// the body was read (401, 413, 429, 507 ...) is thus not lost to a
    /// reset: a client that sends its whole body before it reads (Python's
    /// urllib, which sends no Expect: 100-continue) still reads it.
    static func closeAfterResponse(_ socket: Int32, timeout: Duration = lingerTimeout,
                                   idleTimeout: Duration = lingerIdleTimeout, maxBytes: Int = lingerMaxBytes) {
        defer { close(socket) }
        guard shutdown(socket, SHUT_WR) == 0 else { return } // the client is already gone
        let reader = SocketReader(socket: socket)
        let end = ContinuousClock.now.advanced(by: timeout)
        var chunk = [UInt8](repeating: 0, count: 64 << 10)
        var dropped = 0
        while dropped < maxBytes {
            let quiet = ContinuousClock.now.advanced(by: idleTimeout)
            guard case .success(let n) = reader.receive(into: &chunk, max: chunk.count, deadline: Swift.min(end, quiet)) else {
                return
            }
            dropped += n
        }
    }

    @discardableResult
    static func sendAll(_ payload: Data, to socket: Int32) -> Bool {
        payload.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Bool in
            guard var pointer = raw.baseAddress else { return true }
            var remaining = raw.count
            while remaining > 0 {
                let n = send(socket, pointer, remaining, 0)
                if n < 0, errno == EINTR { continue }
                guard n > 0 else { return false }
                pointer += n
                remaining -= n
            }
            return true
        }
    }
}

enum HeadReadFailure: Error { case tooLarge, timeout, closed }
enum BodyReadFailure: Error { case timeout, truncated, socket, write(Error) }

/// Reads from a connection's socket with deadlines: poll(2) for the time
/// left, then a non-blocking recv. What came in after the head is kept for
/// the body.
final class SocketReader {
    let socket: Int32
    /// Bytes received after the head (the start of the body).
    fileprivate(set) var leftover = Data()

    init(socket: Int32) { self.socket = socket }

    /// Up to the blank line that ends the head (not included); whatever came
    /// with it is kept in `leftover`. The limit is checked against where the
    /// blank line ends, not against how much arrived with it.
    func readHead(limit: Int, deadline: ContinuousClock.Instant) -> Result<Data, HeadReadFailure> {
        let separator = Data("\r\n\r\n".utf8)
        var buffer = Data()
        var chunk = [UInt8](repeating: 0, count: 16 << 10)
        var searchFrom = 0
        while true {
            if let range = buffer.range(of: separator, in: searchFrom ..< buffer.count) {
                guard range.upperBound <= limit else { return .failure(.tooLarge) }
                leftover = Data(buffer[range.upperBound...])
                return .success(Data(buffer[..<range.lowerBound]))
            }
            guard buffer.count <= limit else { return .failure(.tooLarge) }
            searchFrom = max(0, buffer.count - 3)
            switch receive(into: &chunk, max: chunk.count, deadline: deadline) {
            case .success(let n): buffer.append(contentsOf: chunk[0 ..< n])
            case .failure(.timeout): return .failure(.timeout)
            case .failure: return .failure(.closed)
            }
        }
    }

    /// One recv of at most `max` bytes, waiting no later than `deadline`.
    /// Zero bytes (the client closed) is `.truncated`.
    func receive(into chunk: inout [UInt8], max: Int, deadline: ContinuousClock.Instant) -> Result<Int, BodyReadFailure> {
        while true {
            let now = ContinuousClock.now
            guard now < deadline else { return .failure(.timeout) }
            let left = now.duration(to: deadline).components
            let milliseconds = left.seconds * 1000 + left.attoseconds / 1_000_000_000_000_000
            var descriptor = pollfd(fd: socket, events: Int16(POLLIN), revents: 0)
            let ready = poll(&descriptor, 1, Int32(clamping: Swift.max(1, milliseconds)))
            if ready < 0 {
                if errno == EINTR { continue }
                return .failure(.socket)
            }
            if ready == 0 { continue } // the loop's first check ends it once the time is up
            let n = chunk.withUnsafeMutableBytes { recv(socket, $0.baseAddress, Swift.min(max, $0.count), MSG_DONTWAIT) }
            if n < 0 {
                if errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK { continue }
                return .failure(.socket)
            }
            return n == 0 ? .failure(.truncated) : .success(n)
        }
    }
}

/// A request's body of exactly `length` bytes, read from the connection
/// (what came with the head first). Anything sent after it is not part of
/// it. Used on the connection's thread only.
final class HTTPBodyReader: @unchecked Sendable {
    let length: Int
    private let reader: SocketReader
    private let expectsContinue: Bool
    private var continued = false

    init(reader: SocketReader, length: Int, expectsContinue: Bool) {
        self.reader = reader
        self.length = length
        self.expectsContinue = expectsContinue
    }

    /// Tells a client that waits for it ("Expect: 100-continue") to send the
    /// body - once every check has passed, so a refused request never gets
    /// one. Not when the body has already arrived.
    func sendContinueIfNeeded() {
        guard expectsContinue, !continued, length > 0, reader.leftover.count < length else { return }
        continued = true
        HTTPServer.sendAll(Data("HTTP/1.1 100 Continue\r\n\r\n".utf8), to: reader.socket)
    }

    /// The whole body in memory (small bodies only).
    func readAll(idleTimeout: Duration, totalTimeout: Duration) throws -> Data {
        var data = Data()
        data.reserveCapacity(length)
        try read(idleTimeout: idleTimeout, totalTimeout: totalTimeout) { data.append($0) }
        return data
    }

    /// Hands the body to `sink` piece by piece. Throws `.timeout` once
    /// nothing arrived for `idleTimeout` or the whole body took longer than
    /// `totalTimeout`, `.truncated` when the client stopped early.
    func read(idleTimeout: Duration, totalTimeout: Duration, sink: (Data) throws -> Void) throws {
        let end = ContinuousClock.now.advanced(by: totalTimeout)
        var done = Swift.min(reader.leftover.count, length)
        do {
            if done > 0 { try sink(Data(reader.leftover.prefix(done))) }
        } catch {
            throw BodyReadFailure.write(error)
        }
        var chunk = [UInt8](repeating: 0, count: 64 << 10)
        while done < length {
            let idle = ContinuousClock.now.advanced(by: idleTimeout)
            switch reader.receive(into: &chunk, max: Swift.min(chunk.count, length - done), deadline: Swift.min(end, idle)) {
            case .success(let n):
                do {
                    try sink(Data(chunk[0 ..< n]))
                } catch {
                    throw BodyReadFailure.write(error)
                }
                done += n
            case .failure(let failure):
                throw failure
            }
        }
    }
}

/// A plain mutable box to hand a response back out of the `Task` in
/// `handle(client:)` - simpler than juggling `nonisolated(unsafe)` on a
/// local `var` just to satisfy the @Sendable closure capture.
private final class ResponseBox: @unchecked Sendable {
    var response: HTTPResponse?
}

enum HTTPServerError: Error, CustomStringConvertible {
    case socketFailed(String)
    var description: String {
        switch self {
        case .socketFailed(let message): return message
        }
    }
}

/// Connections being served, with a wait for a free slot.
private final class ConnectionCount: @unchecked Sendable {
    private let condition = NSCondition()
    private var count = 0

    func waitForSlot(limit: Int) {
        condition.lock()
        while count >= limit { condition.wait() }
        count += 1
        condition.unlock()
    }

    func release() {
        condition.lock()
        count -= 1
        condition.signal()
        condition.unlock()
    }
}
