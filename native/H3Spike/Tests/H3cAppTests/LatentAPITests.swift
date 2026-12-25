import Foundation
import H3Engine
import XCTest
@testable import H3cApp

/// Final latents through the API (GitHub issue #19, Phase 2): the
/// safetensors file read and written by the engine's reader, POST
/// /api/decode's parts, its params and duplicate check, "output": "latent"
/// in a generation with external conditioning, what a record and a job keep
/// of latents, and that such a video gives no settings back.
@MainActor
final class LatentAPITests: XCTestCase {
    private let boundary = "h3c-latent-boundary"

    // MARK: Fixtures

    /// The latents of 22 frames at 64x32 (T 7, latent 2x4, A 37) as a
    /// safetensors file, its metadata as given.
    nonisolated static func latentFile(frames: Int = 22, width: Int = 64, height: Int = 32, latentT: Int = 7,
                           audioT: Int = 37, metadata: [String: String] = [:], value: Float = 0.25) -> Data {
        let latentH = height / 16, latentW = width / 16
        var meta = ["format_version": "1", "latent_space": "minimax-h3-av-normalized", "model_family": "minimax-h3",
                    "frames": String(frames), "fps": "24", "width": String(width), "height": String(height)]
        for (key, given) in metadata { meta[key] = given }
        let videoCount = 24 * latentT * latentH * latentW, audioCount = 64 * audioT
        let metaJSON = meta.keys.sorted().map { "\"\($0)\":\"\(meta[$0]!)\"" }.joined(separator: ",")
        let header = "{\"__metadata__\":{\(metaJSON)},"
            + "\"video_latent\":{\"dtype\":\"F32\",\"shape\":[24,\(latentT),\(latentH),\(latentW)],\"data_offsets\":[0,\(videoCount * 4)]},"
            + "\"audio_latent\":{\"dtype\":\"F32\",\"shape\":[32,2,\(audioT)],\"data_offsets\":[\(videoCount * 4),\((videoCount + audioCount) * 4)]}}"
        var file = Data()
        var length = UInt64(header.utf8.count).littleEndian
        withUnsafeBytes(of: &length) { file.append(contentsOf: $0) }
        file.append(Data(header.utf8))
        var values = [Float](repeating: 0, count: videoCount + audioCount)
        for index in values.indices { values[index] = value * Float(index % 17) - 1 }
        values.withUnsafeBytes { file.append(contentsOf: $0) }
        return file
    }

    private func latents(_ file: Data = LatentAPITests.latentFile()) throws -> H3Latents {
        try H3Latents.parse(file).get()
    }

    private struct Part {
        var name: String
        var type: String?
        var data: Data
    }

    private func body(_ parts: [Part]) -> Data {
        var body = Data()
        for (index, part) in parts.enumerated() {
            var head = (index == 0 ? "" : "\r\n") + "--\(boundary)\r\nContent-Disposition: form-data; name=\"\(part.name)\""
            if part.name == "latent" { head += "; filename=\"../../latent.safetensors\"" }
            head += "\r\n"
            if let type = part.type { head += "Content-Type: \(type)\r\n" }
            head += "\r\n"
            body.append(Data(head.utf8))
            body.append(part.data)
        }
        body.append(Data("\r\n--\(boundary)--\r\n".utf8))
        return body
    }

    private func check(_ parts: [Part]) -> Result<LatentDecodeSubmission, HTTPRefusal> {
        LatentDecodeEndpoint.check(body(parts), boundary: boundary, limits: LatentDecodeLimits())
    }

    private func code(_ response: HTTPResponse) -> String? {
        ((try? JSONSerialization.jsonObject(with: response.body)) as? [String: Any])?["code"] as? String
    }

    private func latentPart(_ file: Data = LatentAPITests.latentFile(), type: String? = "application/x-safetensors") -> Part {
        Part(name: "latent", type: type, data: file)
    }

    // MARK: The file

    func testTheFileIsReadAndWrittenByTheEnginesReader() throws {
        let read = try latents()
        XCTAssertEqual([read.frames, read.width, read.height, read.latentT, read.latentH, read.latentW, read.audioT],
                       [22, 64, 32, 7, 2, 4, 37])
        XCTAssertEqual(read.sha256.count, 64)
        let written = try read.safetensors().get()
        let back = try latents(written)
        XCTAssertEqual(back, read)
        // Laid out otherwise (the fixture's key order), the same latents
        // give the same digest; other values another.
        XCTAssertEqual(try latents(Self.latentFile()).sha256, read.sha256)
        XCTAssertNotEqual(try latents(Self.latentFile(value: 0.5)).sha256, read.sha256)
    }

    func testFilesThatDoNotDescribeH3LatentsAreRefused() {
        let refused: [Data] = [
            Self.latentFile(metadata: ["model_family": "ltx-video"]),
            Self.latentFile(metadata: ["format_version": "2"]),
            Self.latentFile(metadata: ["latent_space": "minimax-h3-av"]),
            Self.latentFile(metadata: ["frames": "23"]),
            Self.latentFile(metadata: ["frames": "39"]),
            Self.latentFile(metadata: ["fps": "25"]),
            Self.latentFile(metadata: ["width": "96"]),
            Self.latentFile(metadata: ["source": "comfyui"]),
            Self.latentFile(audioT: 36),
            Self.latentFile(value: .nan),
            Data("not a file".utf8),
        ]
        for file in refused {
            guard case .failure(let error) = H3Latents.parse(file) else { return XCTFail("taken: \(file.prefix(40))") }
            XCTAssertFalse(error.message.isEmpty)
        }
    }

    func testTheLargestLatentsFitTheLimits() {
        // 362 frames at 768x1344: 24 x 107 x 48 x 84 floats, and the audio.
        let largest = 8 + H3Latents.maxHeaderBytes + 24 * 107 * 48 * 84 * 4 + 64 * 603 * 4
        XCTAssertEqual(LatentDecodeLimits.largestLatentFile, largest)
        XCTAssertLessThan(LatentDecodeLimits().maxBodyBytes, 48 << 20)
        XCTAssertGreaterThan(LatentDecodeLimits().maxBodyBytes, LatentDecodeLimits().maxLatentBytes)
    }

    // MARK: POST /api/decode's parts and params

    func testTheDecodeBodyTakesALatentPartAndOptionalParams() throws {
        let both = try check([Part(name: "params", type: "application/json", data: Data(#"{"client_request_id":"d1"}"#.utf8)),
                              latentPart()]).get()
        XCTAssertEqual(both.latents, try latents())
        let alone = try check([latentPart(type: "application/octet-stream")]).get()
        XCTAssertEqual(try JSONSerialization.jsonObject(with: alone.params) as? [String: String], [:])

        func refusal(_ parts: [Part]) -> HTTPResponse? {
            guard case .failure(let refusal) = check(parts) else { return nil }
            return refusal.response
        }
        XCTAssertEqual(refusal([Part(name: "params", type: "application/json", data: Data("{}".utf8))]).map(code),
                       "missing_part")
        XCTAssertEqual(refusal([latentPart(), Part(name: "positive_conditioning", type: "application/octet-stream",
                                                   data: Data([1]))]).map(code), "unknown_part")
        XCTAssertEqual(refusal([latentPart(), latentPart()]).map(code), "duplicate_part")
        XCTAssertEqual(refusal([latentPart(type: "image/png")])?.status, 415)
        XCTAssertEqual(refusal([latentPart(type: nil)])?.status, 415)
        XCTAssertEqual(refusal([Part(name: "params", type: "application/json", data: Data("[1]".utf8)),
                                latentPart()]).map(code), "invalid_params")
        let invalid = refusal([latentPart(Self.latentFile(metadata: ["model_family": "wan"]))])
        XCTAssertEqual(invalid?.status, 400)
        XCTAssertEqual(invalid.map(code), "invalid_latents")
    }

    func testTheDecodeParamsAndTheDuplicateCheck() throws {
        XCTAssertNoThrow(try LatentDecodeSpec.parse([:]).get())
        XCTAssertNoThrow(try LatentDecodeSpec.parse(["client_request_id": "x"]).get())
        for refused: [String: Any] in [["frames": 22], ["model": "h3"], ["client_request_id": ""], ["client_request_id": 3]] {
            guard case .failure(let refusal) = LatentDecodeSpec.parse(refused) else { return XCTFail("taken: \(refused)") }
            XCTAssertEqual(refusal.response.status, 400)
        }
        let one = try latents()
        XCTAssertEqual(LatentDecodeSpec.requestHash(one), LatentDecodeSpec.requestHash(try latents(one.safetensors().get())))
        XCTAssertNotEqual(LatentDecodeSpec.requestHash(one), LatentDecodeSpec.requestHash(try latents(Self.latentFile(value: 2))))
    }

    func testADecodeIsRefusedWithoutAModelAndLeavesTheFormAlone() throws {
        let model = GenerationViewModel()
        model.prompt = "the form's own prompt"
        let jobsBefore = model.apiJobs.jobs.count
        let response = model.submitLatentDecode(LatentDecodeSubmission(params: Data("{}".utf8), latents: try latents()))
        XCTAssertEqual(response.status, 503)
        XCTAssertEqual(code(response), "engine_not_ready")
        let refused = model.submitLatentDecode(LatentDecodeSubmission(params: Data(#"{"seed":1}"#.utf8), latents: try latents()))
        XCTAssertEqual(code(refused), "unknown_param")
        XCTAssertEqual(model.apiJobs.jobs.count, jobsBefore)
        XCTAssertNil(model.decodeJobID)
        XCTAssertEqual(model.prompt, "the form's own prompt")
    }

    // MARK: "output": "latent"

    func testOutputLatentIsAParamOfItsOwnInTheDuplicateCheck() throws {
        XCTAssertFalse(try ExternalVideoSpec.parse([:]).get().latentOutput)
        XCTAssertFalse(try ExternalVideoSpec.parse(["output": "video"]).get().latentOutput)
        XCTAssertTrue(try ExternalVideoSpec.parse(["output": "latent"]).get().latentOutput)
        for refused: [String: Any] in [["output": "latents"], ["output": 1],
                                       ["output": "latent", "size_profile": "landscape-medium-x2"]] {
            guard case .failure = ExternalVideoSpec.parse(refused) else { return XCTFail("taken: \(refused)") }
        }
        let rows = try ExternalTextRows.parse(ExternalConditioningTests.safetensors()).get()
        let video = try ExternalVideoSpec.parse(["seed": 1]).get()
        let videoNamed = try ExternalVideoSpec.parse(["seed": 1, "output": "video"]).get()
        let latent = try ExternalVideoSpec.parse(["seed": 1, "output": "latent"]).get()
        XCTAssertEqual(video.requestHash(conditioning: rows), videoNamed.requestHash(conditioning: rows))
        XCTAssertNotEqual(video.requestHash(conditioning: rows), latent.requestHash(conditioning: rows))
    }

    func testLatentFilesAreKeptInMemoryNewestFirst() {
        var store = LatentFileStore()
        for index in 0 ..< LatentFileStore.maxCount + 2 { store.add(Data([UInt8(index)]), job: "j\(index)") }
        XCTAssertEqual(store.files.count, LatentFileStore.maxCount)
        XCTAssertNil(store.file("j0"))
        XCTAssertEqual(store.file("j\(LatentFileStore.maxCount + 1)"), Data([UInt8(LatentFileStore.maxCount + 1)]))
        // One file over the budget still stays: the newest is never dropped.
        var big = LatentFileStore()
        big.add(Data(count: 10), job: "a")
        big.add(Data(count: LatentFileStore.maxBytes + 1), job: "b")
        XCTAssertNil(big.file("a"))
        XCTAssertNotNil(big.file("b"))
    }

    func testALatentJobAnswersWithItsFileOrSaysWhy() throws {
        let model = GenerationViewModel()
        let read = try latents()
        var job = APIJob(id: "l1", clientRequestID: nil, requestHash: "h", kind: APIJob.latentKind, projectPath: nil,
                         state: "running", message: nil, createdAt: Date(), startedAt: Date(), finishedAt: nil,
                         outputs: [], cancelRequested: false, knownFiles: [])
        XCTAssertEqual(model.latentsResponse(job).status, 409)
        job.state = "completed"
        job.latents = LatentsRecord(read)
        XCTAssertEqual(model.latentsResponse(job).status, 410)
        let file = try read.safetensors().get()
        model.latentFiles.add(file, job: "l1")
        let answer = model.latentsResponse(job)
        XCTAssertEqual(answer.status, 200)
        XCTAssertEqual(answer.body, file)
        XCTAssertEqual(answer.headers["X-H3cApp-SHA256"], read.sha256)
        XCTAssertEqual(answer.headers["Content-Type"], "application/x-safetensors")
        let json = try XCTUnwrap(job.json()["latents"] as? [String: Any])
        XCTAssertEqual(json["sha256"] as? String, read.sha256)
        XCTAssertEqual(json["video_latent_shape"] as? [Int], [24, 7, 2, 4])
        XCTAssertEqual(json["audio_latent_shape"] as? [Int], [32, 2, 37])
    }

    // MARK: Records

    func testADecodedVideoKeepsTheDigestAndGivesNoSettingsBack() throws {
        let record = LatentsRecord(try latents())
        let draft = ProjectDraft(prompt: "", creationMethod: "text", imageInputMode: "firstLastFrame", firstFrame: nil,
                                 lastFrame: nil, references: [], sizeProfile: "custom-64x32", seconds: 1, steps: 0,
                                 denoiseReuse: 1, computeMode: "attentionCache", speedMode: "quality",
                                 fastAttention: false, ditLayers: 50, seedFixed: false, seed: "", loras: [])
        var video = ProjectVideoRecord(video: "d.mp4", completedAt: Date(timeIntervalSince1970: 1_000_000), seed: "0",
                                       seedWasRandom: false, generationSeconds: 1, actualFrameCount: 22, fps: 24,
                                       effectiveDenoiseReuse: 1, ccvAttentionCalls: 0, ccvAttentionDirectCalls: 0,
                                       deviceLine: "M5", appVersion: "test", draft: draft)
        video.decodedLatents = record
        let data = try ProjectFiles.encoder.encode(video)
        let back = try ProjectFiles.decoder.decode(ProjectVideoRecord.self, from: data)
        XCTAssertEqual(back.decodedLatents, record)
        XCTAssertTrue(back.isDecodedFromLatents)
        XCTAssertEqual(back.shownPrompt, String(localized: "潜在から復号（22フレーム）"))
        XCTAssertTrue(ResolvedResult(record: back).settingsSummaryText.contains(String(record.sha256.prefix(12))))

        let model = GenerationViewModel()
        model.prompt = "the form's own prompt"
        model.seconds = 9
        model.applyDraft(from: ResolvedResult(record: back))
        XCTAssertEqual(model.prompt, "the form's own prompt")
        XCTAssertEqual(model.seconds, 9)
        XCTAssertEqual(model.projectMessage, GenerationViewModel.decodedLatentsNotice)
    }

    func testADecodedVideoIsNamedDecodedAndHasNoSeed() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("h3-decoded-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let when = Date(timeIntervalSince1970: 1_000_000)
        let name = ProjectFiles.videoBaseName(completedAt: when, label: ProjectFiles.decodedVideoLabel, in: folder)
        XCTAssertTrue(name.hasSuffix("_decoded"), name)
        XCTAssertFalse(name.contains("seed"))
        try Data().write(to: folder.appendingPathComponent(name + ".mp4"))
        XCTAssertEqual(ProjectFiles.videoBaseName(completedAt: when, label: ProjectFiles.decodedVideoLabel, in: folder),
                       name + "-2")
        // The seed form is unchanged.
        XCTAssertTrue(ProjectFiles.videoBaseName(completedAt: when, seed: 1919, in: folder).hasSuffix("_seed1919"))

        let draft = ProjectDraft(prompt: "", creationMethod: "text", imageInputMode: "firstLastFrame", firstFrame: nil,
                                 lastFrame: nil, references: [], sizeProfile: "custom-64x32", seconds: 1, steps: 0,
                                 denoiseReuse: 1, computeMode: "attentionCache", speedMode: "quality",
                                 fastAttention: false, ditLayers: 50, seedFixed: false, seed: "", loras: [])
        var video = ProjectVideoRecord(video: "d.mp4", completedAt: when, seed: "1919", seedWasRandom: false,
                                       generationSeconds: 1, actualFrameCount: 22, fps: 24, effectiveDenoiseReuse: 1,
                                       ccvAttentionCalls: 0, ccvAttentionDirectCalls: 0, deviceLine: "M5",
                                       appVersion: "test", draft: draft)
        XCTAssertEqual(ProjectFiles.videoLabel(video), "seed1919")
        // Decoded, as now (seed "") and as before (seed "0"): no seed in the name.
        video.decodedLatents = LatentsRecord(try latents())
        for seed in ["", "0"] {
            video.seed = seed
            XCTAssertEqual(ProjectFiles.videoLabel(video), "decoded")
        }
    }

    func testCapabilitiesDescribeDecodeAndLatentOutput() throws {
        let model = GenerationViewModel()
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: model.capabilitiesResponse().body) as? [String: Any])
        XCTAssertTrue((body["endpoints"] as? [String])?.contains("POST /api/decode") == true)
        let decode = try XCTUnwrap(body["decode"] as? [String: Any])
        XCTAssertEqual(decode["endpoint"] as? String, "POST /api/decode")
        let parts = try XCTUnwrap(decode["parts"] as? [String: [String: Any]])
        XCTAssertEqual(parts["latent"]?["max_bytes"] as? Int, LatentDecodeLimits().maxLatentBytes)
        XCTAssertEqual(parts["params"]?["required"] as? Bool, false)
        let format = try XCTUnwrap(decode["format"] as? [String: Any])
        XCTAssertEqual((format["metadata"] as? [String: Any])?["model_family"] as? [String], ["minimax-h3"])
        let external = try XCTUnwrap(body["external_conditioning"] as? [String: Any])
        let output = try XCTUnwrap((external["params"] as? [String: [String: Any]])?["output"])
        XCTAssertEqual(output["values"] as? [String], ["video", "latent"])
    }
}
