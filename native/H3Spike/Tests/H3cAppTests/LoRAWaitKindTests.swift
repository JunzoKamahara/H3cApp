import XCTest
import Darwin
@testable import H3cApp

/// An API request that waits for a LoRA header (prepareLoRAHeaders) is
/// refused when the window switches between 動画 and 画像 meanwhile: the
/// kind is not part of the draft, so formRevision alone misses it. The
/// adapter's path is a FIFO, so its header read waits until the test lets
/// it go - no timing guesses.
@MainActor
final class LoRAWaitKindTests: XCTestCase {
    private let reason = "the project, model or form changed while checking the LoRAs"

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

    private func request(_ path: String, switchKind: Bool) async throws -> (HTTPResponse, (kind: GenerationKind, generating: Bool)) {
        let model = AppModels.shared.primary
        guard model.modelFamily.can(.lora), !model.isGenerating, model.project == nil else {
            throw XCTSkip("needs the API's model idle, with no project open")
        }
        let kindBefore = model.generationKind
        model.generationKind = .video
        defer { model.generationKind = kindBefore }

        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let fifo = folder.appendingPathComponent("kind-wait.safetensors").path
        XCTAssertEqual(mkfifo(fifo, 0o600), 0)
        var released = false
        // Lets the header read finish (it fails at end of file).
        func release() {
            guard !released else { return }
            released = true
            let fd = open(fifo, O_WRONLY | O_NONBLOCK)
            if fd >= 0 { close(fd) }
        }
        defer { release() }

        let name = "kind-wait-\(UUID().uuidString)"
        let id = model.library.addLoRA(path: fifo, name: name)
        defer { model.library.removeLoRA(id: id) }
        let entry = try XCTUnwrap(model.library.loras.first { $0.id == id })

        let body: [String: Any] = ["prompt": "a cat on a sofa", "loras": [name]]
        let request = HTTPRequest(method: "POST", path: path, query: [:], headers: [:],
                                  body: try JSONSerialization.data(withJSONObject: body))
        let task = Task { try await model.handleAPIRequest(request) }
        // The handler runs up to its wait for the header, which cannot end
        // until release().
        try await Task.sleep(nanoseconds: 300_000_000)
        XCTAssertTrue(model.library.isLoRAInfoPending(entry), "the header read did not wait")
        if switchKind { model.generationKind = .image }
        release()
        let response = try await task.value
        // Read before the defers put the window's kind back.
        return (response, (model.generationKind, model.isGenerating))
    }
}
