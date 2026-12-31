import XCTest
@testable import H3cApp

/// A generate refused because the video model is not ready (none selected,
/// still loading, failed to load) used to answer "a generation is already
/// running", so a client waiting for that generation to end waited for
/// ever. It is still 409, now with the reason and a "code".
@MainActor
final class APINotReadyReasonTests: XCTestCase {
    private func body(_ response: HTTPResponse) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
    }

    func testEachEngineStateHasItsOwnCode() throws {
        let loading = try XCTUnwrap(GenerationViewModel.engineNotReadyRefusal(.loading, modelSelected: true))
        XCTAssertEqual(loading.status, 409)
        XCTAssertEqual(try body(loading)["code"] as? String, "model_loading")

        let none = try XCTUnwrap(GenerationViewModel.engineNotReadyRefusal(.failed("no folder"), modelSelected: false))
        XCTAssertEqual(none.status, 409)
        XCTAssertEqual(try body(none)["code"] as? String, "model_not_selected")

        let failed = try XCTUnwrap(GenerationViewModel.engineNotReadyRefusal(.failed("weights missing"), modelSelected: true))
        XCTAssertEqual(failed.status, 409)
        XCTAssertEqual(try body(failed)["code"] as? String, "model_load_failed")
        XCTAssertTrue((try body(failed)["error"] as? String ?? "").contains("weights missing"))

        XCTAssertNil(GenerationViewModel.engineNotReadyRefusal(.ready, modelSelected: true))
    }

    func testOtherWorkInTheWindowIsBusyNotARunningGeneration() throws {
        let model = AppModels.shared.primary
        guard !model.isGenerating, !model.isMovingProjectFiles, model.decodeJobID == nil else {
            throw XCTSkip("needs the API's model idle")
        }
        model.isMovingProjectFiles = true
        defer { model.isMovingProjectFiles = false }
        let moving = try body(model.notFreeRefusal())
        XCTAssertEqual(moving["code"] as? String, "busy")
        XCTAssertEqual(moving["error"] as? String, "the project's files are being moved")
        model.isMovingProjectFiles = false
        model.decodeJobID = "test"
        defer { model.decodeJobID = nil }
        XCTAssertEqual(try body(model.notFreeRefusal())["error"] as? String, "latents are being decoded")
    }

    // MARK: The API with no video model (the test runner has none, and
    // never loads one: its engine stays .loading, the app's turns .failed)

    private func modelWithoutVideoModel() throws -> GenerationViewModel {
        let model = AppModels.shared.primary
        guard model.library.activeModel == nil, model.engineState != .ready,
              !model.isGenerating, model.project == nil else {
            throw XCTSkip("needs the API's model with no video model selected, idle, no project open")
        }
        return model
    }

    /// The reason the engine state gives: model_loading here, model_not_selected in the app.
    private func expected(_ model: GenerationViewModel) throws -> (code: String, error: String) {
        let refusal = try XCTUnwrap(model.engineNotReadyRefusal())
        let answer = try body(refusal)
        return (try XCTUnwrap(answer["code"] as? String), try XCTUnwrap(answer["error"] as? String))
    }

    private func post(_ path: String, _ json: [String: Any], to model: GenerationViewModel) async throws -> HTTPResponse {
        let kind = model.generationKind
        defer { model.generationKind = kind }
        let request = HTTPRequest(method: "POST", path: path, query: [:], headers: [:],
                                  body: try JSONSerialization.data(withJSONObject: json))
        return try await model.handleAPIRequest(request)
    }

    func testGenerateWithoutAModelSaysSo() async throws {
        let model = try modelWithoutVideoModel()
        let response = try await post("/api/generate", ["prompt": "a cat on a sofa"], to: model)
        XCTAssertEqual(response.status, 409)
        let answer = try body(response)
        XCTAssertEqual(answer["code"] as? String, try expected(model).code)
        XCTAssertTrue(["model_loading", "model_not_selected"].contains(answer["code"] as? String ?? ""))
        XCTAssertFalse((answer["error"] as? String ?? "").contains("already running"))
        XCTAssertFalse(model.isGenerating)
    }

    func testFromFormWithoutAModelSaysSo() async throws {
        let model = try modelWithoutVideoModel()
        let response = try await post("/api/generate", ["from_form": true], to: model)
        XCTAssertEqual(response.status, 409)
        XCTAssertEqual(try body(response)["code"] as? String, try expected(model).code)
        XCTAssertFalse(model.isGenerating)
    }

    func testValidateNamesTheSameReason() async throws {
        let model = try modelWithoutVideoModel()
        let response = try await post("/api/validate", ["prompt": "a cat on a sofa"], to: model)
        XCTAssertEqual(response.status, 200)
        let answer = try body(response)
        XCTAssertEqual(answer["valid"] as? Bool, false)
        let problems = answer["problems"] as? [String] ?? []
        XCTAssertTrue(problems.contains(try expected(model).error), "\(problems)")
        XCTAssertFalse(problems.contains("the engine is not ready"))
    }

    func testImageImportReturnsBusyWithTheDisplayedReason() async throws {
        let model = GenerationViewModel()
        model.isImportingImages = true
        defer { model.isImportingImages = false }
        let reason = try XCTUnwrap(model.imageValidationMessage)
        let response = try await post("/api/generate", ["kind": "image", "prompt": "a teapot"], to: model)
        XCTAssertEqual(response.status, 409)
        let answer = try body(response)
        XCTAssertEqual(answer["code"] as? String, "busy")
        XCTAssertEqual(answer["error"] as? String, reason)
        XCTAssertFalse(model.isGenerating)
    }

    func testVideoWorkIsBusyOnceTheEngineIsReady() throws {
        // Exercise the checks after the readiness guard without loading weights.
        let model = GenerationViewModel()
        model.isImportingVideo = true
        defer { model.isImportingVideo = false }
        let importing = try XCTUnwrap(model.videoIssueWhenReady)
        let answer = try body(importing.apiResponse)
        XCTAssertEqual(answer["code"] as? String, "busy")
        XCTAssertEqual(answer["error"] as? String, importing.message)
        model.isImportingVideo = false
        model.isUpscalingVideo = true
        defer { model.isUpscalingVideo = false }
        let enlarging = try XCTUnwrap(model.videoIssueWhenReady)
        XCTAssertEqual(try body(enlarging.apiResponse)["code"] as? String, "busy")
    }

    func testImageGenerateWithoutAnImageModelKeepsItsReason() async throws {
        // An image request writes its own draft before validation.
        let model = GenerationViewModel()
        guard GPULease.heldElsewhereMessage() == nil else { throw XCTSkip("needs an idle GPU") }
        guard model.library.activeImageModel == nil else { throw XCTSkip("an image model is registered") }
        let response = try await post("/api/generate", ["kind": "image", "prompt": "a teapot"], to: model)
        XCTAssertEqual(response.status, 409)
        let answer = try body(response)
        let error = try XCTUnwrap(answer["error"] as? String)
        XCTAssertFalse(error.isEmpty)
        XCTAssertNotEqual(answer["code"] as? String, "busy")
        XCTAssertNotEqual(answer["code"] as? String, "generation_running")
        XCTAssertFalse(error.contains("already running"), error)
        XCTAssertFalse(model.isGenerating)
    }
}
