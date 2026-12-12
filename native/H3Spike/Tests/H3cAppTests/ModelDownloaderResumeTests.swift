import XCTest
@testable import H3cApp

/// Answers the downloader in place of Hugging Face (spec 2B-12).
final class StubHFProtocol: URLProtocol {
    /// (status, Content-Range or nil, body) for a request's Range header.
    nonisolated(unsafe) static var answer: (_ range: String?, _ path: String) -> (Int, String?, Data) = { _, _ in (404, nil, Data()) }
    nonisolated(unsafe) static var ranges: [String?] = []

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let range = request.value(forHTTPHeaderField: "Range")
        Self.ranges.append(range)
        let (status, contentRange, body) = Self.answer(range, request.url?.lastPathComponent ?? "")
        var headers = ["Content-Length": "\(body.count)"]
        if let contentRange { headers["Content-Range"] = contentRange }
        let response = HTTPURLResponse(url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

@MainActor
final class ModelDownloaderResumeTests: XCTestCase {
    private var dir: String!
    private let whole = Data((0 ..< 1_000).map { UInt8($0 % 251) })
    private let other = Data(repeating: 7, count: 1_000)

    override func setUp() async throws {
        dir = NSTemporaryDirectory() + "dl-resume-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        ModelDownloader.downloadHost = "https://stub.invalid"
        ModelDownloader.protocolClassesForTesting = [StubHFProtocol.self]
        StubHFProtocol.ranges = []
    }

    override func tearDown() async throws {
        ModelDownloader.downloadHost = "https://huggingface.co"
        ModelDownloader.protocolClassesForTesting = []
        try? FileManager.default.removeItem(atPath: dir)
    }

    private func entry(_ name: String) -> HFFileEntry {
        HFFileEntry(path: name, size: Int64(whole.count), repo: "test/repo")
    }

    private func run(_ entries: [HFFileEntry]) async -> ModelDownloader.State {
        let downloader = ModelDownloader()
        downloader.use(entries)
        downloader.startDownload(destination: dir)
        for _ in 0 ..< 200 {
            switch downloader.state {
            case .completed, .failed: return downloader.state
            default: try? await Task.sleep(nanoseconds: 50_000_000)
            }
        }
        return downloader.state
    }

    private func contents(_ name: String) -> Data? { FileManager.default.contents(atPath: dir + "/" + name) }

    /// The right 206 is appended after the bytes on disk.
    func testA206FromTheFilesLengthIsAppended() async {
        FileManager.default.createFile(atPath: dir + "/a.bin", contents: whole.prefix(400))
        StubHFProtocol.answer = { range, _ in
            guard range == "bytes=400-" else { return (500, nil, Data()) }
            return (206, "bytes 400-999/1000", self.whole.suffix(from: 400))
        }
        let state = await run([entry("a.bin")])
        XCTAssertEqual(state, .completed)
        XCTAssertEqual(contents("a.bin"), whole)
        XCTAssertEqual(StubHFProtocol.ranges, ["bytes=400-"])
    }

    /// A 206 from another position appends nothing and stops (no retry);
    /// the bytes on disk and a good file beside it stay.
    func testA206FromAnotherPositionIsNotAppended() async {
        FileManager.default.createFile(atPath: dir + "/a.bin", contents: whole.prefix(400))
        FileManager.default.createFile(atPath: dir + "/b.bin", contents: whole)
        StubHFProtocol.answer = { _, _ in (206, "bytes 0-999/1000", self.other) }
        let state = await run([entry("a.bin"), entry("b.bin")])
        guard case .failed = state else { return XCTFail("expected a failure, got \(state)") }
        XCTAssertEqual(contents("a.bin"), whole.prefix(400))
        XCTAssertEqual(contents("b.bin"), whole)
        XCTAssertEqual(StubHFProtocol.ranges, ["bytes=400-"])
    }

    /// A 200 to a Range request: that file is fetched again whole.
    func testA200IgnoringTheRangeRefetchesTheFile() async throws {
        FileManager.default.createFile(atPath: dir + "/a.bin", contents: other.prefix(400))
        StubHFProtocol.answer = { _, _ in (200, nil, self.whole) }
        let state = await run([entry("a.bin")])
        XCTAssertEqual(state, .completed)
        XCTAssertEqual(contents("a.bin"), whole)
        XCTAssertEqual(StubHFProtocol.ranges, ["bytes=400-", nil])
    }

    func testContentRangeStart() {
        XCTAssertEqual(contentRangeStart("bytes 400-999/1000"), 400)
        XCTAssertEqual(contentRangeStart("bytes 0-0/1"), 0)
        XCTAssertNil(contentRangeStart(nil))
        XCTAssertNil(contentRangeStart("items 1-2/3"))
    }
}
