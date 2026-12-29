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
        XCTAssertTrue((noModel["error"] as? String ?? "").contains(
                          "FL2VA transformer is neither a Q4_K/Q8_0 GGUF nor a ComfyUI int8 safetensors"),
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
        let cache = model.applyComputeMode(.attentionCache, usesReferences: false, adapterCount: 0,
                                           allLayers: true, codecopsdCorrection: false, to: &params)
        XCTAssertEqual(cache.source, .attentionCache)
        XCTAssertEqual(cache.problem, .cacheMissing)
        XCTAssertFalse(params.ggufInt8Stream)
        XCTAssertFalse(params.ssdStreaming)
        XCTAssertNotNil(params.attentionCachePath)
        model.applyComputeMode(.ssdStreaming, usesReferences: false, streamChoice: true, adapterCount: 0,
                               allLayers: true, codecopsdCorrection: false, to: &params)
        XCTAssertFalse(params.ggufInt8Stream)
        XCTAssertTrue(params.ssdStreaming)
        XCTAssertNil(params.attentionCachePath)
    }

    // MARK: External conditioning (the ComfyUI node's params)

    func testExternalParamsTakeTheStreamAsABoolean() throws {
        XCTAssertNil(try ExternalVideoSpec.parse([:]).get().ggufInt8Stream)
        XCTAssertEqual(try ExternalVideoSpec.parse(["gguf_int8_stream": true]).get().ggufInt8Stream, true)
        XCTAssertEqual(try ExternalVideoSpec.parse(["gguf_int8_stream": false]).get().ggufInt8Stream, false)
        for value in ["on", 1, NSNull()] as [Any] {
            guard case .failure(let refusal) = ExternalVideoSpec.parse(["gguf_int8_stream": value]) else {
                return XCTFail("\(value) taken")
            }
            let body = try XCTUnwrap(JSONSerialization.jsonObject(with: refusal.response.body) as? [String: Any])
            XCTAssertEqual(body["code"] as? String, "invalid_params")
        }
        XCTAssertNil(ExternalVideoSpec.refusedKeys["gguf_int8_stream"])
    }

    func testTheDuplicateCheckSeesTheStreamOnlyWhenGiven() throws {
        let rows = try ExternalTextRows.parse(ExternalConditioningTests.safetensors()).get()
        let plain = try ExternalVideoSpec.parse([:]).get().requestHash(conditioning: rows)
        let on = try ExternalVideoSpec.parse(["gguf_int8_stream": true]).get().requestHash(conditioning: rows)
        let off = try ExternalVideoSpec.parse(["gguf_int8_stream": false]).get().requestHash(conditioning: rows)
        XCTAssertEqual(Set([plain, on, off]).count, 3)
    }

    func testAnExternalRequestForTheStreamIsRefusedWithoutATransformerThatCan() throws {
        let model = GenerationViewModel()
        let rows = try ExternalTextRows.parse(ExternalConditioningTests.safetensors()).get()
        let spec = try ExternalVideoSpec.parse(["gguf_int8_stream": true]).get()
        guard case .failure(let refusal) = model.makeExternalRequest(spec, rows: rows) else {
            return XCTFail("taken without a model")
        }
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: refusal.response.body) as? [String: Any])
        XCTAssertEqual(refusal.response.status, 400)
        XCTAssertEqual(body["code"] as? String, "unsupported_param")
    }

    func testExternalCapabilitiesNameTheStream() throws {
        let response = GenerationViewModel().capabilitiesResponse()
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        let external = try XCTUnwrap(body["external_conditioning"] as? [String: Any])
        let params = try XCTUnwrap(external["params"] as? [String: Any])
        let stream = try XCTUnwrap(params["gguf_int8_stream"] as? [String: Any])
        XCTAssertEqual(stream["available"] as? Bool, false)
        XCTAssertTrue(stream["source"] is NSNull)
        XCTAssertEqual(stream["values"] as? [Bool], [true, false])
        XCTAssertFalse((external["refused_params"] as? [String] ?? []).contains("gguf_int8_stream"))
    }

    func testCapabilitiesSayWhichTransformerCan() throws {
        let response = GenerationViewModel().capabilitiesResponse()
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        let video = try XCTUnwrap(body["video"] as? [String: Any])
        let stream = try XCTUnwrap(video["gguf_int8_stream"] as? [String: Any])
        XCTAssertNotNil(stream["setting"] as? Bool)
        XCTAssertEqual(stream["fl2va"] as? Bool, false)
        XCTAssertEqual(stream["ref2va"] as? Bool, false)
        XCTAssertTrue(stream["fl2va_source"] is NSNull)
        XCTAssertTrue(stream["ref2va_source"] is NSNull)
        XCTAssertEqual(stream["needs"] as? [String],
                       ["compute_mode attentionCache", "dit_layers 50", "no LoRA with comfy_int8",
                        "no Open-H3 with comfy_int8", "no codecopsd_correction with gguf"])
        XCTAssertEqual(stream["experimental"] as? Bool, true)
    }

    /// A folder with no transformer is neither kind; the names the API
    /// gives each kind.
    func testTheSourceOfAFolderWithoutATransformer() throws {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("int8-source-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder.appendingPathComponent("FL2VA/transformer"),
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        XCTAssertNil(H3Engine.int8StreamSource(modelDirectory: folder.path, usesReferences: false))
        XCTAssertNil(H3Engine.int8StreamSource(modelDirectory: folder.path, usesReferences: true))
        XCTAssertFalse(H3Engine.ggufInt8StreamAvailable(modelDirectory: folder.path, usesReferences: false))
        XCTAssertNil(GenerationViewModel().int8StreamSourceName(usesReferences: false))
    }
}
