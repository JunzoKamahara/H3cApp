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

/// PiH3Setup against the stub (2B-4, 2B-5): one writer, a stopped run's
/// news dropped, a same-size broken file caught and fetched again.
@MainActor
final class PiH3SetupTests: XCTestCase {
    private let whole = Data((0 ..< 1_000).map { UInt8(($0 * 7) % 253) })
    private var release: PiH3Release!
    private var savedLicense: Date?

    override func setUp() async throws {
        ModelDownloader.downloadHost = "https://stub.invalid"
        ModelDownloader.protocolClassesForTesting = [StubHFProtocol.self]
        StubHFProtocol.ranges = []
        StubHFProtocol.answer = { range, _ in
            guard let range else { return (200, nil, self.whole) }
            let start = Int(range.dropFirst("bytes=".count).dropLast()) ?? 0
            return (206, "bytes \(start)-999/1000", self.whole.suffix(from: start))
        }
        let name = "pi_h3_1_5_2step_test_\(UUID().uuidString).safetensors"
        release = PiH3Release(version: .v1_5, steps: 2, fileName: name, bytes: Int64(whole.count),
                              sha256: FileHash.sha256(of: whole))
        savedLicense = PiH3Setup.licenseAcceptedAt
    }

    override func tearDown() async throws {
        PiH3Setup.shared.cancel()
        ModelDownloader.downloadHost = "https://huggingface.co"
        ModelDownloader.protocolClassesForTesting = []
        try? FileManager.default.removeItem(atPath: release.localPath)
        try? FileManager.default.removeItem(atPath: release.provenancePath)
        PiH3Setup.licenseAcceptedAt = savedLicense
    }

    private func settle() async -> PiH3Setup.Phase {
        for _ in 0 ..< 200 {
            if !PiH3Setup.shared.isBusy { return PiH3Setup.shared.phase }
            try? await Task.sleep(nanoseconds: 25_000_000)
        }
        return PiH3Setup.shared.phase
    }

    func testFetchesChecksAndRecords() async {
        PiH3Setup.licenseAcceptedAt = nil
        PiH3Setup.shared.start(release)
        XCTAssertNotNil(PiH3Setup.licenseAcceptedAt, "agreed and started: recorded")
        let phase = await settle()
        XCTAssertEqual(phase, .done)
        XCTAssertEqual(FileManager.default.contents(atPath: release.localPath), whole)
        XCTAssertTrue(release.verified())
    }

    /// Stopped and started again at once: the file is written once, whole,
    /// and the stopped run's late news does not undo the new one.
    func testAStoppedRunDoesNotWriteOverTheNext() async {
        PiH3Setup.shared.start(release)
        PiH3Setup.shared.cancel()
        PiH3Setup.shared.start(release)
        let phase = await settle()
        XCTAssertEqual(phase, .done)
        XCTAssertEqual(FileManager.default.contents(atPath: release.localPath), whole)
        try? await Task.sleep(nanoseconds: 200_000_000)
        XCTAssertEqual(PiH3Setup.shared.phase, .done)
    }

    /// A file of the right size with wrong bytes is not taken as done.
    func testSameSizeBrokenFileIsCaughtAndFetchedAgain() async throws {
        try FileManager.default.createDirectory(atPath: PiH3Release.directory, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: release.localPath, contents: Data(repeating: 1, count: whole.count))
        PiH3Setup.shared.start(release)
        let first = await settle()
        guard case .failed(let reason) = first else { return XCTFail("expected a failure, got \(first)") }
        XCTAssertTrue(reason.contains("SHA-256"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: release.localPath))
        XCTAssertTrue(StubHFProtocol.ranges.isEmpty, "the right size was not fetched")

        PiH3Setup.shared.start(release)
        let second = await settle()
        XCTAssertEqual(second, .done)
        XCTAssertEqual(FileManager.default.contents(atPath: release.localPath), whole)
        XCTAssertEqual(StubHFProtocol.ranges, [nil])
    }
}

/// The space screen ③ asks for, per disk (2B-6, 2B-13).
final class GuideVolumeNeedTests: XCTestCase {
    private let probe = GuideVolumeNeed.Probe(
        volume: { $0.hasPrefix("/Volumes/Ext") ? "ext" : "internal" },
        free: { $0.hasPrefix("/Volumes/Ext") ? 100_000_000_000 : 20_000_000_000 },
        problem: { $0.hasPrefix("/Volumes/Gone") ? "not connected" : nil })
    private let gib: Int64 = 1 << 30

    func testOneDiskCountsTheHeadroomOnce() {
        let needs = GuideVolumeNeed.group([("/a/TextEncoders", 9_000_000_000, 0), ("/a/LoRA/Lakonik-pi-H3", 2_000_000_000, 0)], probe: probe)
        XCTAssertEqual(needs.count, 1)
        XCTAssertEqual(needs[0].remaining, 11_000_000_000)
        XCTAssertEqual(needs[0].requiredFree, 11_000_000_000 + 2 * gib)
        XCTAssertTrue(needs[0].fits)
    }

    func testDisksAreCountedApart() {
        let needs = GuideVolumeNeed.group([("/Volumes/Ext/models", 60_000_000_000, 0), ("/a/TextEncoders", 9_000_000_000, 0)], probe: probe)
        XCTAssertEqual(needs.map(\.id), ["ext", "internal"])
        XCTAssertTrue(needs.allSatisfy(\.fits))
        // Together on the internal disk they would not fit.
        let one = GuideVolumeNeed.group([("/a/x", 60_000_000_000, 0), ("/a/y", 9_000_000_000, 0)], probe: probe)
        XCTAssertFalse(one[0].fits)
    }

    /// The cache is its own line: it does not block the download, and
    /// says when it will not fit later.
    func testTheCacheIsShownApart() {
        let needs = GuideVolumeNeed.group([("/a/TextEncoders", 9_000_000_000, 0), ("/a/cache", 0, 19_279_769_664)], probe: probe)
        XCTAssertEqual(needs.count, 1)
        XCTAssertEqual(needs[0].remaining, 9_000_000_000)
        XCTAssertEqual(needs[0].later, 19_279_769_664)
        XCTAssertTrue(needs[0].fits)
        XCTAssertFalse(needs[0].fitsWithLater)
    }

    func testAMissingDiskIsAProblemNotSpace() {
        let needs = GuideVolumeNeed.group([("/Volumes/Gone/m", 1, 0), ("/a/x", 0, 0)], probe: probe)
        XCTAssertEqual(needs.count, 1)
        XCTAssertEqual(needs[0].problem, "not connected")
        XCTAssertFalse(needs[0].fits)
    }
}
