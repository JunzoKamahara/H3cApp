import XCTest
@testable import H3APIClient
import StudioCore

/// A pretend H3cApp v0.13.1 behind URLProtocol: the endpoints the helper
/// uses, a generation that runs for a few status polls, and switches to make
/// it misbehave.
final class FakeH3: URLProtocol {
    struct State {
        var projectPath = "/tmp/studio/H3 Prompt Studio"
        var untitled = false
        var videos: [[String: Any]] = [["file": "old.mp4", "path": "/tmp/studio/H3 Prompt Studio/videos/old.mp4"]]
        var images: [[String: Any]] = []
        var generating = 0              // polls left while generating
        var generateStatus = 202
        var generateError = ""
        var errorMessage: String?
        var addFiles = 1
        var joinedLast = false
        var switchProject = false
        var family = "h3"
        var modelPath = "/nonexistent"
        var unauthorized = false
        var generatePosts: [String] = []
        var validateReply: [String: Any]? = nil   // nil: no /api/validate (an older H3cApp)
        var formRevision = "rev1"
        var draftPosts: [[String: Any]] = []
        // Jobs (API version 3, H5). Off: an older H3cApp.
        var jobsAPI = false
        var jobs: [String: [String: Any]] = [:]   // job id -> job
        var currentJob: String?
        var loseGenerateReplies = 0     // taken, but the reply is lost
        var dropGenerates = 0           // lost before H3cApp took it
        var cancelPosts: [[String: Any]] = []
        var forcedJobState: String?
    }
    nonisolated(unsafe) static var state = State()
    static let lock = NSLock()

    override class func canInit(with request: URLRequest) -> Bool { request.url?.host == "127.0.0.1" }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    static func body(_ request: URLRequest) -> String {
        if let data = request.httpBody { return String(decoding: data, as: UTF8.self) }
        guard let stream = request.httpBodyStream else { return "" }
        stream.open(); defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: buffer.count)
            if count <= 0 { break }
            data.append(buffer, count: count)
        }
        return String(decoding: data, as: UTF8.self)
    }

    override func startLoading() {
        let url = request.url!
        var status = 200
        var json: Any = [:]
        var lose = false
        Self.lock.lock()
        var s = Self.state
        if s.unauthorized {
            status = 401; json = ["error": "unauthorized"]
        } else {
            switch (request.httpMethod ?? "GET", url.path) {
            case ("GET", "/api/status"):
                let running = s.generating > 0
                if running { s.generating -= 1
                    if s.generating == 0 {
                        for n in 0..<s.addFiles {
                            let file = "new\(n).\(s.images.isEmpty && s.videos.count >= 0 ? "mp4" : "png")"
                            var video: [String: Any] = ["file": file, "path": s.projectPath + "/videos/" + file,
                                                        "seed": "42", "generation_seconds": 12.5]
                            if s.joinedLast && n == s.addFiles - 1 { video["joined_clips"] = ["a.mp4", "b.mp4"] }
                            s.videos.append(video)
                        }
                        if s.switchProject { s.projectPath = "/tmp/other" }
                        if let id = s.currentJob {
                            s.jobs[id]?["state"] = s.errorMessage == nil ? "completed" : "failed"
                            s.jobs[id]?["message"] = s.errorMessage
                            s.jobs[id]?["result"] = s.videos.last?["path"]
                            s.currentJob = nil
                        }
                    }
                }
                var body: [String: Any] = ["engine_state": "ready", "is_generating": running, "form_revision": s.formRevision,
                                           "progress": 0.5, "stage_title": "ノイズ除去"]
                if !running, let message = s.errorMessage { body["error_message"] = message }
                if s.jobsAPI { body["job_id"] = s.currentJob ?? NSNull() }
                json = body
            case ("GET", "/api/capabilities"):
                if s.jobsAPI { json = ["api_version": 3] } else { status = 404; json = ["error": "no such endpoint"] }
            case ("GET", "/api/jobs"):
                let client = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems?
                    .first { $0.name == "client_request_id" }?.value
                if let job = s.jobs.values.first(where: { $0["client_request_id"] as? String == client }) {
                    json = job
                } else { status = 404; json = ["error": "no job"] }
            case ("GET", let path) where path.hasPrefix("/api/jobs/"):
                let id = String(path.dropFirst("/api/jobs/".count))
                if var job = s.jobs[id] {
                    if let forced = s.forcedJobState { job["state"] = forced }
                    json = job
                } else { status = 404; json = ["error": "no job"] }
            case ("GET", "/api/models"):
                json = [["id": "M1", "name": "MiniMax-H3", "path": s.modelPath, "active": true]]
            case ("GET", "/api/models/detail"):
                json = s.family == "hyperflow"
                    ? ["family": "hyperflow", "steps": [4, 6, 8]] as [String: Any]
                    : ["family": "h3", "steps": ["min": 2, "max": 40]]
            case ("GET", "/api/image-models"):
                json = ["models": [["id": "I1", "name": "P-H3-Image", "path": "/x", "active": true]]]
            case ("GET", "/api/text-encoders"):
                json = ["text_encoders": [["id": "standard", "ready": true], ["id": "qwen3vl-4b", "ready": true],
                                          ["id": "qwen3vl-2b", "ready": false]]]
            case ("GET", "/api/project"):
                json = ["open": true, "path": s.projectPath, "untitled": s.untitled,
                        "videos": s.videos, "images": s.images]
            case ("POST", "/api/generate") where s.dropGenerates > 0:
                s.dropGenerates -= 1
                lose = true
            case ("POST", "/api/generate"):
                let text = Self.body(request)
                s.generatePosts.append(text)
                status = s.generateStatus
                let posted = (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? [String: Any] ?? [:]
                if status == 202, s.jobsAPI, let client = posted["client_request_id"] as? String,
                   let earlier = s.jobs.values.first(where: { $0["client_request_id"] as? String == client }) {
                    s.generatePosts.removeLast()
                    status = 200
                    json = earlier.merging(["duplicate": true]) { $1 }
                } else if status == 202 {
                    s.generating = 3
                    json = ["accepted": true]
                    if s.jobsAPI {
                        let id = "J\(s.jobs.count + 1)"
                        s.jobs[id] = ["job_id": id, "state": "running",
                                      "client_request_id": posted["client_request_id"] ?? NSNull()]
                        s.currentJob = id
                        json = ["ok": true, "job_id": id, "state": "running"]
                    }
                } else { json = ["error": s.generateError] }
                if s.loseGenerateReplies > 0 { s.loseGenerateReplies -= 1; lose = true }
            case ("POST", "/api/validate"):
                if let reply = s.validateReply { json = reply } else { status = 404; json = ["error": "no such endpoint"] }
            case ("POST", "/api/draft"):
                let posted = (try? JSONSerialization.jsonObject(with: Data(Self.body(request).utf8))) as? [String: Any] ?? [:]
                s.draftPosts.append(posted)
                if posted["expected_form_revision"] as? String != s.formRevision {
                    status = 409; json = ["error": "the form changed"]
                } else {
                    s.formRevision = "rev2"; json = ["ok": true, "problems": ["注意"], "form_revision": "rev2"]
                }
            case ("POST", "/api/cancel"):
                s.cancelPosts.append((try? JSONSerialization.jsonObject(with: Data(Self.body(request).utf8))) as? [String: Any] ?? [:])
                json = ["ok": true]
            default:
                status = 404; json = ["error": "no such endpoint"]
            }
        }
        Self.state = s
        Self.lock.unlock()
        if lose {
            client?.urlProtocol(self, didFailWithError: URLError(.networkConnectionLost))
            return
        }
        let data = try! JSONSerialization.data(withJSONObject: json)
        client?.urlProtocol(self, didReceive: HTTPURLResponse(url: url, statusCode: status, httpVersion: nil,
                                                              headerFields: nil)!, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }
}

final class GenerationCoordinatorTests: XCTestCase {
    var coordinator: GenerationCoordinator!
    var tokenURL: URL!

    override func setUpWithError() throws {
        FakeH3.state = FakeH3.State()
        tokenURL = FileManager.default.temporaryDirectory.appendingPathComponent("token-\(UUID().uuidString)")
        try Data("secret-token".utf8).write(to: tokenURL)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [FakeH3.self]
        coordinator = GenerationCoordinator(api: H3API(port: 8420, tokenURL: tokenURL,
                                                       session: URLSession(configuration: configuration)))
        coordinator.pollInterval = 0.01
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: tokenURL) }

    func run() async -> JobRecord {
        await coordinator.run(kind: .video, request: "{\"kind\":\"video\"}",
                              projectPath: "/tmp/studio/H3 Prompt Studio", modelName: "M") { _ in }
    }

    // MARK: jobs (API version 3, H5)

    func testJobSendsItsClientIDAndFollowsTheJob() async throws {
        FakeH3.state.jobsAPI = true
        let kept = Kept()
        let job = await coordinator.run(kind: .video, request: "{\"kind\":\"video\"}",
                                        projectPath: "/tmp/studio/H3 Prompt Studio", modelName: "M",
                                        record: { kept.add($0) }) { _ in }
        XCTAssertEqual(job.state, .completed, job.message ?? "")
        XCTAssertEqual(job.appJobID, "J1")
        XCTAssertEqual(job.result?.file, "new0.mp4")
        XCTAssertEqual(job.result?.seed, "42")
        let posted = try JSONSerialization.jsonObject(with: Data(FakeH3.state.generatePosts[0].utf8)) as! [String: Any]
        XCTAssertEqual(posted["client_request_id"] as? String, job.clientRequestID)
        XCTAssertEqual(kept.jobs.map(\.state), [.submitting, .running])
        XCTAssertEqual(kept.jobs.last?.appJobID, "J1")
    }

    func testLostReplyFindsTheJobAndSendsNothingMore() async {
        FakeH3.state.jobsAPI = true
        FakeH3.state.loseGenerateReplies = 1
        let job = await run()
        XCTAssertEqual(job.state, .completed, job.message ?? "")
        XCTAssertEqual(FakeH3.state.generatePosts.count, 1)
        XCTAssertEqual(FakeH3.state.jobs.count, 1)
    }

    func testRequestLostBeforeH3cAppTookItIsSentAgainWithTheSameID() async {
        FakeH3.state.jobsAPI = true
        FakeH3.state.dropGenerates = 1
        let job = await run()
        XCTAssertEqual(job.state, .completed, job.message ?? "")
        XCTAssertEqual(FakeH3.state.generatePosts.count, 1)
        XCTAssertEqual(FakeH3.state.jobs["J1"]?["client_request_id"] as? String, job.clientRequestID)
    }

    func testLostTwiceStaysUnknownAndReconnectable() async {
        FakeH3.state.jobsAPI = true
        FakeH3.state.dropGenerates = 2
        let job = await run()
        XCTAssertEqual(job.state, .acceptanceUnknown)
        XCTAssertTrue(job.canReconnect)
        let settled = await coordinator.reconnect(job) { _ in }
        XCTAssertEqual(settled.state, .failed)
        XCTAssertTrue(settled.message!.contains("受け取っていませんでした"))
        XCTAssertTrue(FakeH3.state.generatePosts.isEmpty)
    }

    func testReconnectFollowsAKeptJobToItsVideo() async {
        FakeH3.state.jobsAPI = true
        FakeH3.state.jobs["J7"] = ["job_id": "J7", "state": "running", "client_request_id": "studio-kept"]
        FakeH3.state.currentJob = "J7"
        FakeH3.state.generating = 2
        var saved = JobRecord(kind: .video, request: "{}", projectPath: "/tmp/studio/H3 Prompt Studio", modelName: nil)
        saved.clientRequestID = "studio-kept"
        saved.state = .running
        let settled = await coordinator.reconnect(saved) { _ in }
        XCTAssertEqual(settled.state, .completed, settled.message ?? "")
        XCTAssertEqual(settled.appJobID, "J7")
        XCTAssertEqual(settled.result?.file, "new0.mp4")
        XCTAssertTrue(FakeH3.state.generatePosts.isEmpty)
    }

    func testInterruptedJob() async {
        FakeH3.state.jobsAPI = true
        FakeH3.state.forcedJobState = "interrupted"
        let job = await run()
        XCTAssertEqual(job.state, .interrupted)
        XCTAssertFalse(job.canReconnect)
    }

    func testCancelNamesTheJob() async {
        await coordinator.cancel(jobID: "J3")
        await coordinator.cancel()
        XCTAssertEqual(FakeH3.state.cancelPosts.first?["job_id"] as? String, "J3")
        XCTAssertNil(FakeH3.state.cancelPosts.last?["job_id"])
    }

    func testUpsertKeepsOneRecordPerJob() {
        var job = JobRecord(kind: .video, request: "{}", projectPath: "/p", modelName: nil)
        let other = JobRecord(kind: .video, request: "{}", projectPath: "/p", modelName: nil)
        var list = [other].upserting(job)
        XCTAssertEqual(list.map(\.id), [job.id, other.id])
        job.state = .completed
        list = list.upserting(job)
        var late = job
        late.state = .running
        list = list.upserting(late)
        XCTAssertEqual(list.count, 2)
        XCTAssertEqual(list.first?.state, .completed)
    }

    func testEnvironment() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("model-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder.appendingPathComponent("FL2VA/text_encoder"),
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        FakeH3.state.modelPath = folder.path
        FakeH3.state.family = "hyperflow"
        let environment = try await coordinator.environment()
        XCTAssertTrue(environment.engineReady)
        XCTAssertEqual(environment.videoModel?.stepChoices, [4, 6, 8])
        XCTAssertEqual(environment.videoModel?.hasStandardEncoder, true)
        XCTAssertEqual(environment.imageModel?.isPH3, true)
        XCTAssertEqual(environment.readyEncoders, [.standard, .qwen3vl4b])
    }

    func testCompletedTiesTheOneNewFile() async {
        let job = await run()
        XCTAssertEqual(job.state, .completed, job.message ?? "")
        XCTAssertEqual(job.result?.file, "new0.mp4")
        XCTAssertEqual(job.result?.seed, "42")
        XCTAssertEqual(FakeH3.state.generatePosts.count, 1)
    }

    func testRefusalIsReportedAndNotResent() async {
        FakeH3.state.generateStatus = 409
        FakeH3.state.generateError = "the text encoder is not ready"
        let job = await run()
        XCTAssertEqual(job.state, .failed)
        XCTAssertTrue(job.message!.contains("the text encoder is not ready"))
        XCTAssertEqual(FakeH3.state.generatePosts.count, 1)
    }

    func testSwitchedProjectStops() async {
        FakeH3.state.switchProject = true
        let job = await run()
        XCTAssertEqual(job.state, .failed)
        XCTAssertNil(job.result)
    }

    func testTwoNewFilesAreNotGuessed() async {
        FakeH3.state.addFiles = 2
        let job = await run()
        XCTAssertEqual(job.state, .failed)
        XCTAssertNil(job.result)
    }

    func testChainTakesTheJoinedVideo() async {
        FakeH3.state.addFiles = 3
        FakeH3.state.joinedLast = true
        let job = await run()
        XCTAssertEqual(job.state, .completed, job.message ?? "")
        XCTAssertEqual(job.result?.file, "new2.mp4")
    }

    func testValidateProblemsStopBeforeSending() async {
        FakeH3.state.validateReply = ["valid": false, "problems": ["テキストエンコーダが読めません"]]
        let job = await run()
        XCTAssertEqual(job.state, .failed)
        XCTAssertTrue(job.message!.contains("テキストエンコーダが読めません"))
        XCTAssertTrue(FakeH3.state.generatePosts.isEmpty)
    }

    func testValidOrNoValidateGoesOn() async {
        FakeH3.state.validateReply = ["valid": true, "problems": [String]()]
        let job = await run()
        XCTAssertEqual(job.state, .completed, job.message ?? "")
        XCTAssertEqual(FakeH3.state.generatePosts.count, 1)
    }

    func testDraftSendsTheRevisionItRead() async throws {
        let problems = try await coordinator.draft("{\"kind\":\"video\",\"prompt\":\"x\"}")
        XCTAssertEqual(problems, ["注意"])
        XCTAssertEqual(FakeH3.state.draftPosts.first?["expected_form_revision"] as? String, "rev1")
        XCTAssertEqual(FakeH3.state.draftPosts.first?["prompt"] as? String, "x")
    }

    func testEngineError() async {
        FakeH3.state.errorMessage = "out of memory"
        let job = await run()
        XCTAssertEqual(job.state, .failed)
        XCTAssertTrue(job.message!.contains("out of memory"))
    }

    func testOtherProjectIsRefusedBeforeSending() async {
        FakeH3.state.projectPath = "/Users/someone/their project"
        let job = await run()
        XCTAssertEqual(job.state, .failed)
        XCTAssertTrue(FakeH3.state.generatePosts.isEmpty)
    }

    func testUnauthorized() async {
        FakeH3.state.unauthorized = true
        do {
            _ = try await coordinator.environment()
            XCTFail("expected an error")
        } catch let error as H3APIError {
            XCTAssertEqual(error.kind, .unauthorized)
            XCTAssertFalse(error.errorDescription!.contains("secret-token"))
        } catch { XCTFail("\(error)") }
    }
}

final class Kept: @unchecked Sendable {
    private let lock = NSLock()
    private var list: [JobRecord] = []
    func add(_ job: JobRecord) { lock.withLock { list.append(job) } }
    var jobs: [JobRecord] { lock.withLock { list } }
}

final class RequestCompilerTests: XCTestCase {
    func environment(hasStandard: Bool = true, family: String = "h3", isPH3: Bool = false,
                     ready: Set<TargetEncoder> = [.standard, .qwen3vl4b]) -> H3Environment {
        H3Environment(engineReady: true, generating: false,
                      videoModel: .init(id: "M", name: "MiniMax-H3", path: "/m", family: family,
                                        stepChoices: family == "hyperflow" ? [4, 6, 8] : nil,
                                        stepRange: 2...40, hasStandardEncoder: hasStandard),
                      imageModel: .init(name: isPH3 ? "P-H3-Image" : "MiniMax H3 Image", isPH3: isPH3),
                      readyEncoders: ready, projectPath: "/p", projectUntitled: false)
    }

    func item(kind: GenerationKind = .video, encoder: TargetEncoder = .standard) -> PromptItem {
        var item = PromptItem(kind: kind, mode: .t2va, seconds: 5, original: "x", targetEncoder: encoder)
        item.accepted = AcceptedPrompt(text: "integrated_multimodal_description: [Shot 1] A cat.", fromCandidate: nil)
        return item
    }

    func testRules() {
        XCTAssertEqual(H3RequestCompiler.problems(item(), .standard, environment()), [])
        XCTAssertEqual(H3RequestCompiler.problems(item(encoder: .qwen3vl4b), .standard, environment(hasStandard: false)), [])
        XCTAssertEqual(H3RequestCompiler.problems(item(), .standard, environment(hasStandard: false)).count, 1)
        XCTAssertEqual(H3RequestCompiler.problems(item(encoder: .qwen3vl2b), .standard, environment()).count, 1)
        XCTAssertEqual(H3RequestCompiler.problems(item(), .standard, environment(family: "hyperflow")).count, 1)
        var six = GenerationProfile.standard
        six.steps = 6
        XCTAssertEqual(H3RequestCompiler.problems(item(), six, environment(family: "hyperflow")), [])
        XCTAssertEqual(H3RequestCompiler.problems(item(kind: .image, encoder: .qwen3vl4b), .standard, environment(isPH3: true)).count, 1)
        XCTAssertEqual(H3RequestCompiler.problems(item(kind: .image, encoder: .qwen3vl4b), .standard, environment()), [])
        var untitled = environment()
        untitled.projectUntitled = true
        XCTAssertEqual(H3RequestCompiler.problems(item(), .standard, untitled).count, 1)
        var startsFromPicture = item()
        startsFromPicture.mode = .i2va
        XCTAssertEqual(H3RequestCompiler.problems(startsFromPicture, .standard, environment()).count, 1)
        var unaccepted = item()
        unaccepted.accepted = nil
        XCTAssertEqual(H3RequestCompiler.problems(unaccepted, .standard, environment()).count, 1)
    }

    func testBodySpellsOutEverything() throws {
        let body = H3RequestCompiler.body(item(encoder: .qwen3vl4b), .standard, seed: 18446744073709551615)
        let object = try JSONSerialization.jsonObject(with: Data(body.utf8)) as! [String: Any]
        XCTAssertEqual(object["text_encoder"] as? String, "qwen3vl-4b")
        XCTAssertEqual(object["seed"] as? String, "18446744073709551615")
        XCTAssertEqual(object["loras"] as? [String], [])
        XCTAssertEqual(object["speed_mode"] as? String, "quality")
        XCTAssertEqual(Set(object.keys), ["kind", "text_encoder", "prompt", "seed", "count", "size_profile",
                                          "seconds", "steps", "speed_mode", "reuse", "loras"])
        let image = try JSONSerialization.jsonObject(with: Data(
            H3RequestCompiler.body(item(kind: .image), .standard, seed: 1).utf8)) as! [String: Any]
        XCTAssertEqual(Set(image.keys), ["kind", "text_encoder", "prompt", "seed", "count", "image_size"])
        XCTAssertEqual(body, H3RequestCompiler.body(item(encoder: .qwen3vl4b), .standard, seed: 18446744073709551615))
    }

    func testSizes() {
        XCTAssertTrue(H3RequestCompiler.validSize("custom-672x384"))
        XCTAssertTrue(H3RequestCompiler.validSize("landscape-large-x2"))
        XCTAssertFalse(H3RequestCompiler.validSize("custom-670x384"))
        XCTAssertTrue(H3RequestCompiler.validImageSize("1024x1024"))
        XCTAssertFalse(H3RequestCompiler.validImageSize("100x100"))
    }
}

/// H4 against a running H3cApp built from this repository (API version 2).
/// H3_LIVE_H4=1; the window's form is changed by the draft step.
final class LiveH4Tests: XCTestCase {
    func testValidateDraftCapabilities() async throws {
        guard ProcessInfo.processInfo.environment["H3_LIVE_H4"] == "1" else { throw XCTSkip("H3_LIVE_H4 is not set") }
        let coordinator = GenerationCoordinator(api: H3API())
        let fetched = await coordinator.capabilities()
        let capabilities = try XCTUnwrap(fetched)
        XCTAssertGreaterThanOrEqual(capabilities["api_version"] as? Int ?? 0, 2)
        var item = PromptItem(kind: .video, mode: .t2va, seconds: 3, original: "x", targetEncoder: .standard)
        item.accepted = AcceptedPrompt(text: "integrated_multimodal_description: [Shot 1] A lighthouse at dusk.", fromCandidate: nil)
        var profile = GenerationProfile.standard
        profile.steps = 8
        let good = H3RequestCompiler.body(item, profile, seed: 1)
        let verdict = await coordinator.validate(good)
        XCTAssertEqual(verdict, .valid)
        var project = ClipProject(title: "t", story: "s")
        project.commonPrompt = "Live-action."
        project.clips = [ClipSpec(seconds: 3, prompt: "a"), ClipSpec(seconds: 3, prompt: "b")]
        project.targetEncoder = .qwen3vl4b
        let chainVerdict = await coordinator.validate(ClipRequest.body(project, profile, seed: 1))
        if case .problems(let problems) = chainVerdict {
            print("light chain refused: \(problems.first ?? "")")
        } else { XCTFail("a light encoder chain should be refused") }
        let problems = try await coordinator.draft(good)
        XCTAssertEqual(problems, [])
        let status = try await coordinator.api.get("/api/status")
        XCTAssertEqual((status["form"] as? [String: Any])?["prompt"] as? String, item.accepted?.text)
        XCTAssertEqual(status["is_generating"] as? Bool, false)
    }
}

/// H5 against a running H3cApp built from this repository (API version 3).
/// H3_LIVE_H5=1; makes one 1-second video in the test project.
final class LiveH5Tests: XCTestCase {
    func testJobRunsAndIsFoundAgain() async throws {
        guard ProcessInfo.processInfo.environment["H3_LIVE_H5"] == "1" else { throw XCTSkip("H3_LIVE_H5 is not set") }
        let coordinator = GenerationCoordinator(api: H3API())
        let project = NSString(string: "~/H3cApp-models/prompt-h2/project").expandingTildeInPath
        let path = try await coordinator.openProject(directory: URL(fileURLWithPath: project), name: "H3 Prompt Studio test")
        var item = PromptItem(kind: .video, mode: .t2va, seconds: 1, original: "x", targetEncoder: .qwen3vl4b)
        item.accepted = AcceptedPrompt(text: "integrated_multimodal_description: [Shot 1] A lantern sways in the wind.", fromCandidate: nil)
        var profile = GenerationProfile.standard
        profile.steps = 8
        profile.sizeProfile = "custom-672x384"
        let kept = Kept()
        let job = await coordinator.run(kind: .video, request: H3RequestCompiler.body(item, profile, seed: 3),
                                        projectPath: path, modelName: nil, record: { kept.add($0) }) { _ in }
        XCTAssertEqual(job.state, .completed, job.message ?? "")
        XCTAssertNotNil(job.appJobID)
        XCTAssertTrue(FileManager.default.fileExists(atPath: job.result?.path ?? ""))
        XCTAssertEqual(kept.jobs.last?.appJobID, job.appJobID)
        // Found again by its client ID, as after a lost reply or a quit.
        var saved = job
        saved.state = .running
        saved.appJobID = nil
        let again = await coordinator.reconnect(saved) { _ in }
        XCTAssertEqual(again.state, .completed)
        XCTAssertEqual(again.appJobID, job.appJobID)
        XCTAssertEqual(again.result?.path, job.result?.path)
        print("live H5 job \(job.appJobID ?? "") -> \(job.result?.file ?? "") in \(Int(job.wallSeconds ?? 0)) s")
    }
}
