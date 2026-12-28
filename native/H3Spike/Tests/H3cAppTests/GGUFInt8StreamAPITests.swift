import Foundation
import XCTest
import H3Engine
@testable import H3cApp

/// "gguf_int8_stream" of POST /api/generate, /api/validate and /api/draft,
/// and video.gguf_int8_stream of GET /api/capabilities, without a model:
/// what a body is refused for, and that validate leaves the form as it
/// was. The stream itself is checked through H3Engine
/// (docs/perf/GGUF_INT8_STREAM.ja.md).
@MainActor
final class GGUFInt8StreamAPITests: XCTestCase {
    private func validate(_ model: GenerationViewModel, _ body: [String: Any]) throws -> [String: Any] {
        let data = try JSONSerialization.data(withJSONObject: body.merging(["prompt": "a"]) { a, _ in a })
        let response = model.handleValidateOrDraft(
            HTTPRequest(method: "POST", path: "/api/validate", query: [:], headers: [:], body: data), draft: false)
        XCTAssertEqual(response.status, 200)
        return try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
    }

    func testABodyIsRefusedForWhatTheStreamCannotServe() throws {
        let model = GenerationViewModel()
        let notBoolean = try validate(model, ["gguf_int8_stream": "yes"])
        XCTAssertEqual(notBoolean["status"] as? Int, 400)
        XCTAssertEqual(notBoolean["error"] as? String, "\"gguf_int8_stream\" must be true or false")

        let otherMode = try validate(model, ["gguf_int8_stream": true, "compute_mode": "ssdStreaming"])
        XCTAssertEqual(otherMode["status"] as? Int, 400)
        XCTAssertEqual(otherMode["error"] as? String, "\"gguf_int8_stream\" needs compute_mode attentionCache")

        // No model here, so no transformer can.
        let noModel = try validate(model, ["gguf_int8_stream": true, "compute_mode": "attentionCache"])
        XCTAssertEqual(noModel["status"] as? Int, 400)
        XCTAssertTrue((noModel["error"] as? String ?? "").contains("FL2VA transformer is not a Q4_K or Q8_0 GGUF"),
                      "\(noModel)")

        // false and omitted are always taken: the cache file is read.
        for body in [["gguf_int8_stream": false], [:]] as [[String: Any]] {
            let taken = try validate(model, body)
            XCTAssertNil(taken["error"], "\(body)")
        }
    }

    func testValidatePutsTheFormBack() throws {
        let model = GenerationViewModel()
        model.ggufInt8StreamOverride = false
        _ = try validate(model, ["gguf_int8_stream": true, "compute_mode": "ssdStreaming"])
        XCTAssertEqual(model.ggufInt8StreamOverride, false)
        _ = try validate(model, [:])
        XCTAssertEqual(model.ggufInt8StreamOverride, false)
    }

    func testTheFormsSwitchClearsTheAPIsAnswer() {
        let model = GenerationViewModel()
        let setting = model.preferences.useGGUFInt8Stream
        defer { model.preferences.useGGUFInt8Stream = setting }
        model.ggufInt8StreamOverride = !setting
        XCTAssertEqual(model.useGGUFInt8Stream, !setting)
        model.useGGUFInt8Stream = setting
        XCTAssertNil(model.ggufInt8StreamOverride)
        XCTAssertEqual(model.ggufInt8StreamChoice, setting)
    }

    func testWithoutAModelTheCacheFileIsAskedFor() {
        let model = GenerationViewModel()
        model.ggufInt8StreamOverride = true
        var params = H3GenerationParams()
        model.applyComputeMode(.attentionCache, usesReferences: false, to: &params)
        XCTAssertFalse(params.ggufInt8Stream)
        XCTAssertFalse(params.ssdStreaming)
        XCTAssertNotNil(params.attentionCachePath)
        model.applyComputeMode(.ssdStreaming, usesReferences: false, streamChoice: true, to: &params)
        XCTAssertFalse(params.ggufInt8Stream)
        XCTAssertTrue(params.ssdStreaming)
        XCTAssertNil(params.attentionCachePath)
    }

    func testCapabilitiesSayWhichTransformerCan() throws {
        let response = GenerationViewModel().capabilitiesResponse()
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        let video = try XCTUnwrap(body["video"] as? [String: Any])
        let stream = try XCTUnwrap(video["gguf_int8_stream"] as? [String: Any])
        XCTAssertNotNil(stream["setting"] as? Bool)
        XCTAssertEqual(stream["fl2va"] as? Bool, false)
        XCTAssertEqual(stream["ref2va"] as? Bool, false)
        XCTAssertEqual(stream["needs"] as? [String], ["compute_mode attentionCache", "dit_layers 50"])
        XCTAssertEqual(stream["experimental"] as? Bool, true)
    }
}
