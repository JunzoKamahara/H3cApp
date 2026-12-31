import XCTest
import H3Engine
@testable import H3cApp

/// An API request that waits for a LoRA header (prepareLoRAHeaders) is
/// refused when the window switches between 動画 and 画像 meanwhile: the
/// kind is not part of the draft, so formRevision alone misses it. The
/// library's header reader is replaced by one that holds the read until
/// the test lets it go - no timing guesses, and no file: an entry left
/// behind by an interrupted run names a path that does not exist, whose
/// read just fails.
@MainActor
final class LoRAWaitKindTests: XCTestCase {
    private let reason = "the project, model or form changed while checking the LoRAs"
    private struct HeaderReadNotDone: Error {}

    func testValidateRefusedWhenKindChangesDuringLoRAWait() async throws {
        let (response, after) = try await request("/api/validate", switchKind: true)
        XCTAssertEqual(response.status, 200)
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        XCTAssertEqual(body["valid"] as? Bool, false)
        XCTAssertEqual(body["status"] as? Int, 409)
        XCTAssertEqual(body["error"] as? String, reason)
        XCTAssertEqual(after.kind, .image)
    }

    func testGenerateRefusedWhenKindChangesDuringLoRAWait() async throws {
        let (response, after) = try await request("/api/generate", switchKind: true)
        XCTAssertEqual(response.status, 409)
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        XCTAssertEqual(body["error"] as? String, reason)
        // No job, and the form the window switched to stays.
        XCTAssertFalse(after.generating)
        XCTAssertEqual(after.kind, .image)
    }

    func testValidateNotRefusedForTheKindWhenItStays() async throws {
        let (response, after) = try await request("/api/validate", switchKind: false)
        XCTAssertEqual(response.status, 200)
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        XCTAssertNotEqual(body["error"] as? String, reason)
        XCTAssertEqual(after.kind, .video)
    }

    private func request(_ path: String, switchKind: Bool) async throws
        -> (HTTPResponse, (kind: GenerationKind, generating: Bool)) {
        let model = AppModels.shared.primary
        guard model.modelFamily.can(.lora), !model.isGenerating, model.project == nil else {
            throw XCTSkip("needs the API's model idle, with no project open")
        }
        let kindBefore = model.generationKind
        model.generationKind = .video
        defer { model.generationKind = kindBefore }

        // Entries an interrupted run left behind.
        for stale in model.library.loras where stale.name.hasPrefix("kind-wait-") {
            model.library.removeLoRA(id: stale.id)
        }
        let name = "kind-wait-\(UUID().uuidString)"
        let file = "/nonexistent-h3capp-test/\(name).safetensors"
        // The read of this one file waits for the semaphore; others read as usual.
        let hold = DispatchSemaphore(value: 0)
        let reader = model.library.loraHeaderReader
        model.library.loraHeaderReader = { path in
            if path == file {
                hold.wait()
                throw CocoaError(.fileNoSuchFile)
            }
            return try reader(path)
        }
        var released = false
        func release() {
            if !released { released = true; hold.signal() }
        }
        defer {
            release()
            model.library.loraHeaderReader = reader
        }
        let id = model.library.addLoRA(path: file, name: name)
        defer { model.library.removeLoRA(id: id) }
        let entry = try XCTUnwrap(model.library.loras.first { $0.id == id })

        let body: [String: Any] = ["prompt": "a cat on a sofa", "loras": [name]]
        let request = HTTPRequest(method: "POST", path: path, query: [:], headers: [:],
                                  body: try JSONSerialization.data(withJSONObject: body))
        let task = Task { try await model.handleAPIRequest(request) }
        // The handler runs up to its wait for the header, which cannot end
        // before release().
        try await Task.sleep(nanoseconds: 200_000_000)
        XCTAssertTrue(model.library.isLoRAInfoPending(entry), "the header read did not wait")
        if switchKind { model.generationKind = .image }
        release()
        for _ in 0 ..< 500 where model.library.isLoRAInfoPending(entry) {
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        // Never waits on a read that did not end.
        guard !model.library.isLoRAInfoPending(entry) else { throw HeaderReadNotDone() }
        let response = try await task.value
        // Read before the defers put the window's kind back.
        return (response, (model.generationKind, model.isGenerating))
    }
}
