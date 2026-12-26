import Foundation
import XCTest
import H3Engine
@testable import H3cApp

/// GET /api/cache and POST /api/cache/clear (GitHub issue #19, C4) without
/// a model: what they answer and what they say. Reading and freeing the
/// cache itself is checked in the app (docs/plans/ISSUE19_EXTERNAL_CONDITIONING.ja.md).
@MainActor
final class EngineCacheAPITests: XCTestCase {
    private func json(_ response: HTTPResponse) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
    }

    func testWithoutAModelBothAnswer503() async throws {
        let model = GenerationViewModel()
        XCTAssertNil(model.engine)
        let info = await model.handleCacheRequest()
        XCTAssertEqual(info.status, 503)
        XCTAssertEqual(try json(info)["code"] as? String, "engine_not_ready")
        let clear = await model.handleCacheClearRequest()
        XCTAssertEqual(clear.status, 503)
        XCTAssertEqual(try json(clear)["code"] as? String, "engine_not_ready")
    }

    func testTheRoutesReachTheHandlers() async throws {
        let model = GenerationViewModel()
        for (method, path) in [("GET", "/api/cache"), ("POST", "/api/cache/clear")] {
            let request = HTTPRequest(method: method, path: path, query: [:], headers: [:], body: Data())
            let response = await model.handleAPIRequest(request)
            XCTAssertEqual(response.status, 503, path)
            XCTAssertEqual(try json(response)["code"] as? String, "engine_not_ready", path)
        }
    }

    func testAReadingIsReportedItemByItem() throws {
        let taken = Date(timeIntervalSince1970: 1_798_000_000.25)
        let info = H3CacheInfo(conditioningEntries: 1, conditioningBytes: 3_000_000, refinedTextBytes: 700_000,
                               adalnBytes: 150_000_000, preparedDiT: false, videoDecoder: true, takenAt: taken)
        XCTAssertEqual(info.countedBytes, 153_700_000)
        let body = GenerationViewModel.cacheJSON(info)
        XCTAssertEqual(body["counted_bytes"] as? Int, 153_700_000)
        XCTAssertEqual(body["taken_at"] as? String, "2026-12-23T04:26:40.250Z")
        let items = try XCTUnwrap(body["items"] as? [String: [String: Any]])
        XCTAssertEqual(items["conditioning"]?["entries"] as? Int, 1)
        XCTAssertEqual(items["refined_text"]?["bytes"] as? Int, 700_000)
        XCTAssertEqual(items["adaln"]?["bytes"] as? Int, 150_000_000)
        XCTAssertEqual(items["prepared_dit"]?["kept"] as? Bool, false)
        XCTAssertTrue(items["prepared_dit"]?["bytes"] is NSNull)
        XCTAssertEqual(items["video_decoder"]?["kept"] as? Bool, true)
    }

    func testCapabilitiesNameTheCalls() throws {
        let body = try json(GenerationViewModel().capabilitiesResponse())
        let endpoints = try XCTUnwrap(body["endpoints"] as? [String])
        XCTAssertTrue(endpoints.contains("GET /api/cache"))
        XCTAssertTrue(endpoints.contains("POST /api/cache/clear"))
        let cache = try XCTUnwrap(body["cache"] as? [String: Any])
        XCTAssertEqual(cache["gpu_memory"] as? Bool, false)
        XCTAssertEqual(cache["clear_while_generating"] as? Bool, false)
    }
}

/// What a generation leaves in the temp folder when the app is quit during
/// it (GitHub issue #19, C6): swept at the next launch, latents included.
final class StaleTempFileTests: XCTestCase {
    func testTheLaunchSweepTakesVideosAndLatents() throws {
        let fm = FileManager.default
        let directory = fm.temporaryDirectory.appendingPathComponent("sweep-\(UUID().uuidString)").path
        try fm.createDirectory(atPath: directory, withIntermediateDirectories: true)
        defer { try? fm.removeItem(atPath: directory) }
        let gone = ["H3cApp_1798020414_1.h3lt", "H3cApp_1798020414_1.mp4", "h3c-app_1_0.mp4", "H3cApp_openh3_1.h3lt"]
        let kept = ["H3cApp_notes.txt", "other_1.h3lt", "H3cApp-build-scratch.lock"]
        for name in gone + kept { fm.createFile(atPath: directory + "/" + name, contents: Data([1])) }
        GenerationViewModel.sweepStaleTempFiles(in: directory)
        XCTAssertEqual(Set(try fm.contentsOfDirectory(atPath: directory)), Set(kept))
    }
}
