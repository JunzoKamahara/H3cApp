import XCTest
@testable import LLMProviders
@testable import SharedModels
import StudioCore

/// Answers every request with a canned chat completion, and keeps the last
/// request body.
final class StubProtocol: URLProtocol {
    nonisolated(unsafe) static var lastBody: [String: Any]?
    nonisolated(unsafe) static var reply = ""
    override class func canInit(with request: URLRequest) -> Bool { request.url?.path.hasSuffix("/chat/completions") == true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        if let stream = request.httpBodyStream {
            stream.open()
            var data = Data()
            var buffer = [UInt8](repeating: 0, count: 4096)
            while stream.hasBytesAvailable {
                let count = stream.read(&buffer, maxLength: buffer.count)
                if count <= 0 { break }
                data.append(buffer, count: count)
            }
            stream.close()
            Self.lastBody = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        }
        let body = try! JSONSerialization.data(withJSONObject: [
            "choices": [["message": ["role": "assistant", "content": Self.reply], "finish_reason": "stop"]]])
        client?.urlProtocol(self, didReceive: HTTPURLResponse(url: request.url!, statusCode: 200,
                                                               httpVersion: nil, headerFields: nil)!,
                            cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }
    override func stopLoading() {}
}

final class OpenAICompatibleTests: XCTestCase {
    func testRequestAndReply() async throws {
        URLProtocol.registerClass(StubProtocol.self)
        defer { URLProtocol.unregisterClass(StubProtocol.self) }
        StubProtocol.reply = "{\"english\": \"x\", \"summary_ja\": \"訳です。\"}"
        let provider = OpenAICompatibleProvider(baseURL: URL(string: "http://127.0.0.1:9")!, model: "m", apiKey: nil)
        let reply = try await provider.complete(LLMRequest(
            messages: [LLMMessage(.system, "s"), LLMMessage(.user, "u")], sampling: .qwenDefault))
        XCTAssertEqual(reply.text, StubProtocol.reply)
        XCTAssertEqual(StubProtocol.lastBody?["model"] as? String, "m")
        XCTAssertEqual((StubProtocol.lastBody?["messages"] as? [[String: String]])?.map { $0["role"]! }, ["system", "user"])
    }
}

final class SharedModelsTests: XCTestCase {
    func testMissingAndIncomplete() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("shared-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let model = PinnedModels.qwen3vl2b
        let folder = root.appendingPathComponent(model.folderName)
        XCTAssertEqual(SharedModelResolver.status(of: model, in: folder, source: "t").state, .missing)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: folder.appendingPathComponent("config.json"))
        guard case .incomplete(let files) = SharedModelResolver.status(of: model, in: folder, source: "t").state else {
            return XCTFail("expected incomplete")
        }
        XCTAssertEqual(files.count, model.files.count)
    }

    /// H3_SHARED_MODELS: a folder holding Qwen3-VL-4B-Instruct and
    /// Qwen3-VL-2B-Instruct as H3cApp keeps them.
    /// The ids go to H3cApp's POST /api/window/show (text_encoder_setup), which
    /// takes only its own light text encoders' ids.
    func testModelIDsAreH3cAppTextEncoderIDs() {
        XCTAssertEqual(PinnedModels.all.map(\.id), [TargetEncoder.qwen3vl4b.rawValue, TargetEncoder.qwen3vl2b.rawValue])
    }

    func testRealFolders() throws {
        guard let path = ProcessInfo.processInfo.environment["H3_SHARED_MODELS"] else {
            throw XCTSkip("H3_SHARED_MODELS is not set")
        }
        let found = SharedModelResolver.scan(extraFolders: [URL(fileURLWithPath: path)])
        let ready = found.filter { $0.isReady && $0.source != "H3cApp" }.map(\.model.id)
        XCTAssertEqual(Set(ready), ["qwen3vl-4b", "qwen3vl-2b"])
    }
}

/// The native worker for real. H3_LLM_WORKER: h3_llm_worker (with
/// h3_shaders.metal beside it); H3_LLM_MODEL: a Qwen3-VL model folder.
final class WorkerProviderTests: XCTestCase {
    func worker() throws -> WorkerProvider {
        let environment = ProcessInfo.processInfo.environment
        guard let binary = environment["H3_LLM_WORKER"], let model = environment["H3_LLM_MODEL"] else {
            throw XCTSkip("H3_LLM_WORKER and H3_LLM_MODEL are not set")
        }
        return WorkerProvider(workerURL: URL(fileURLWithPath: binary),
                              modelDirectory: URL(fileURLWithPath: model), revision: nil)
    }

    func testEnhanceCancelAndStop() async throws {
        let provider = try worker()
        let item = PromptItem(kind: .video, mode: .t2va, seconds: 6,
                              original: "古い喫茶店の看板に「珈琲 月光」と書かれている。ドアが開いて店主が出てくる",
                              level: .standard)
        var sampling = Sampling.qwenDefault
        sampling.seed = 7
        let candidate = await Enhancer.candidate(for: item, provider: provider, sampling: sampling)
        XCTAssertNil(candidate.error, candidate.rawReply ?? "")
        XCTAssertNotNil(candidate.text)
        XCTAssertTrue(provider.isRunning)
        print("worker candidate: checks \(candidate.failedChecks), \(String(format: "%.1f", candidate.seconds ?? 0)) s")
        // H3_SAMPLE_STORE: leave the item, with the candidate accepted, for
        // looking at the app.
        if let folder = ProcessInfo.processInfo.environment["H3_SAMPLE_STORE"] {
            var saved = item
            saved.title = "喫茶店の看板（4B）"
            saved.candidates = [candidate]
            saved.accepted = candidate.text.map { AcceptedPrompt(text: $0, fromCandidate: candidate.id) }
            try PlanStore(folder: URL(fileURLWithPath: folder)).save(saved)
        }

        // Cancel a long one shortly after it starts.
        let long = Task {
            try await provider.complete(LLMRequest(messages: [LLMMessage(.user, "Count from 1 to 2000, one number per line.")],
                                                   sampling: Sampling(temperature: 0, topP: 1, topK: 0, seed: 1, maxTokens: 3000)))
        }
        try await Task.sleep(nanoseconds: 3_000_000_000)
        provider.cancelCurrent()
        let reply = try await long.value
        XCTAssertEqual(reply.stop, .cancel)

        provider.stop()
        XCTAssertFalse(provider.isRunning)
    }

    func testImageAndTranslationWithWorker() async throws {
        let provider = try worker()
        defer { provider.stop() }
        var sampling = Sampling.qwenDefault
        sampling.seed = 11
        let image = PromptItem(kind: .image, original: "雨の夜の交差点で赤い傘をさした女性。看板に「深夜食堂」", level: .standard)
        let picture = await Enhancer.candidate(for: image, provider: provider, sampling: sampling)
        XCTAssertNil(picture.error, picture.rawReply ?? "")
        print("worker image: checks \(picture.failedChecks): \(picture.text ?? "")")
        let plain = PromptItem(kind: .video, original: "台所で祖母が「熱いから気をつけてね」と言う", level: .translateOnly)
        let translated = await Enhancer.candidate(for: plain, provider: provider, sampling: sampling)
        XCTAssertNil(translated.error, translated.rawReply ?? "")
        print("worker translation: checks \(translated.failedChecks): \(translated.text ?? "")")
    }
}
