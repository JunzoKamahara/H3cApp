import Foundation
import XCTest
@testable import H3cApp

/// A generation with external conditioning as a job apart from the form
/// (GitHub issue #19, C3): its params, its duplicate check, what a record and
/// a job keep of it, and that a refused one leaves the form alone.
@MainActor
final class ExternalGenerateJobTests: XCTestCase {
    private func spec(_ json: [String: Any]) -> Result<ExternalVideoSpec, HTTPRefusal> {
        ExternalVideoSpec.parse(json)
    }

    private func code(_ json: [String: Any]) -> String? {
        guard case .failure(let refusal) = spec(json) else { return nil }
        return ((try? JSONSerialization.jsonObject(with: refusal.response.body)) as? [String: Any])?["code"] as? String
    }

    private func rows(_ file: Data = ExternalConditioningTests.safetensors()) throws -> ExternalTextRows {
        try ExternalTextRows.parse(file).get()
    }

    func testTheParamsTakeTheAPIDefaults() throws {
        let defaults = try spec([:]).get()
        XCTAssertEqual(defaults, ExternalVideoSpec(seconds: 5, sizeProfile: .square, steps: 20, seed: nil))
        let given = try spec(["kind": "video", "count": 1, "seconds": 3, "size_profile": "landscape-medium",
                              "steps": 8, "seed": "18446744073709551615", "client_request_id": "a"]).get()
        XCTAssertEqual(given, ExternalVideoSpec(seconds: 3, sizeProfile: SizeProfile(rawValue: "landscape-medium")!, steps: 8, seed: UInt64.max, stepsGiven: true,
                                               secondsGiven: true, sizeGiven: true))
        XCTAssertEqual(try spec(["seed": 1919]).get().seed, 1919)
    }

    func testWhatAJSONGenerationTakesIsRefusedWithItsReason() {
        XCTAssertEqual(code(["prompt": "a cat"]), "unsupported_param")
        XCTAssertEqual(code(["negative_conditioning": true]), "unsupported_param")
        XCTAssertEqual(code(["cfg_scale": 4]), "unsupported_param")
        XCTAssertEqual(code(["reference_paths": ["/tmp/a.png"]]), "unsupported_param")
        XCTAssertEqual(code(["first_frame_path": "/tmp/a.png"]), "unsupported_param")
        XCTAssertEqual(code(["forced_audio_path": "/tmp/a.wav"]), "unsupported_param")
        XCTAssertEqual(code(["continue_from": "a.mp4"]), "unsupported_param")
        XCTAssertEqual(code(["chained": true]), "unsupported_param")
        XCTAssertEqual(code(["loras": ["a", "b"]]), "unsupported_param")
        XCTAssertEqual(code(["lora_name": "a"]), "unsupported_param")
        XCTAssertEqual(code(["sampler": "euler"]), "unsupported_param")
        XCTAssertEqual(code(["audio_shift": 12]), "unsupported_param")
        XCTAssertEqual(code(["text_encoder": "qwen3vl-4b"]), "unsupported_param")
        XCTAssertEqual(code(["from_form": true]), "unsupported_param")
        XCTAssertEqual(code(["codecopsd": true]), "unsupported_param")
        XCTAssertEqual(code(["speed_mode": "fast"]), "unsupported_param")
        XCTAssertEqual(code(["something": 1]), "unknown_param")
    }

    func testValuesOutOfRangeAreRefused() {
        XCTAssertEqual(code(["kind": "image"]), "invalid_params")
        XCTAssertEqual(code(["count": 2]), "invalid_params")
        XCTAssertEqual(code(["seconds": 16]), "invalid_params")
        XCTAssertEqual(code(["seconds": 0]), "invalid_params")
        XCTAssertEqual(code(["seconds": 2.5]), "invalid_params")
        XCTAssertEqual(code(["seconds": true]), "invalid_params")
        XCTAssertEqual(code(["steps": 41]), "invalid_params")
        XCTAssertEqual(code(["size_profile": "huge"]), "invalid_params")
        XCTAssertEqual(code(["seed": -1]), "invalid_params")
        XCTAssertEqual(code(["seed": "12a"]), "invalid_params")
        XCTAssertEqual(code(["seed": 1e300]), "invalid_params")
        XCTAssertEqual(code(["client_request_id": ""]), "invalid_params")
        XCTAssertEqual(code(["client_request_id": String(repeating: "x", count: 129)]), "invalid_params")
    }

    /// The same request hashes the same with its defaults written out or
    /// left out, and with the tags left out; another seed, setting or
    /// conditioning hashes otherwise. The client's ID is not part of it.
    func testTheDuplicateCheckSeesTheResolvedRequest() throws {
        let conditioning = try rows()
        let implicit = try spec([:]).get().requestHash(conditioning: conditioning)
        let explicit = try spec(["seconds": 5, "size_profile": "square", "steps": 20, "client_request_id": "x"]).get()
            .requestHash(conditioning: conditioning)
        XCTAssertEqual(implicit, explicit)
        XCTAssertEqual(try spec([:]).get().requestHash(conditioning: try rows(ExternalConditioningTests.safetensors(tags: false))),
                       implicit)
        XCTAssertNotEqual(try spec(["seed": 1]).get().requestHash(conditioning: conditioning), implicit)
        XCTAssertNotEqual(try spec(["steps": 8]).get().requestHash(conditioning: conditioning), implicit)
        let other = try rows(ExternalConditioningTests.safetensors(value: { $0 == 3 ? 0x4000 : UInt16(0x3F80 + ($0 % 64)) }))
        XCTAssertNotEqual(try spec([:]).get().requestHash(conditioning: other), implicit)
        XCTAssertEqual(implicit.count, 32)
    }

    /// "loras" names one pi-H3 adapter, as a name or {"name"}; nothing of
    /// its strength or sampling is taken.
    func testLorasNameOneAdapter() throws {
        XCTAssertNil(try spec(["loras": []]).get().lora)
        XCTAssertEqual(try spec(["loras": ["pi_h3_2step_dwd_adapter"]]).get().lora, "pi_h3_2step_dwd_adapter")
        XCTAssertEqual(try spec(["loras": [["name": "pi"]]]).get().lora, "pi")
        XCTAssertEqual(code(["loras": [["name": "pi", "strength": 0.8]]]), "unsupported_param")
        XCTAssertEqual(code(["loras": [["name": "pi", "sampler": "euler"]]]), "unsupported_param")
        XCTAssertEqual(code(["loras": "pi"]), "invalid_params")
        XCTAssertEqual(code(["loras": [3]]), "invalid_params")
        XCTAssertEqual(code(["loras": [""]]), "invalid_params")
        XCTAssertFalse(try spec(["steps": 4]).get().lora != nil)
        XCTAssertTrue(try spec(["steps": 4]).get().stepsGiven)
        XCTAssertFalse(try spec([:]).get().stepsGiven)
    }

    /// Without an adapter the hash is what it was (resent requests of
    /// earlier jobs still match); the adapter and its settings change it.
    func testTheAdapterIsPartOfTheDuplicateCheck() throws {
        let conditioning = try rows()
        let plain = try spec([:]).get()
        XCTAssertEqual(plain.requestHash(conditioning: conditioning), plain.requestHash(conditioning: conditioning, adapter: nil))
        let adapter = ExternalAdapter(name: "pi", path: "/x/pi.safetensors", strength: 1, steps: 2, pixelHead: true,
                                      renoise: false, audioShift: 0)
        let with = plain.requestHash(conditioning: conditioning, adapter: adapter)
        XCTAssertNotEqual(with, plain.requestHash(conditioning: conditioning))
        var stronger = adapter
        stronger.strength = 0.8
        XCTAssertNotEqual(plain.requestHash(conditioning: conditioning, adapter: stronger), with)
        var shifted = adapter
        shifted.audioShift = 12
        XCTAssertNotEqual(plain.requestHash(conditioning: conditioning, adapter: shifted), with)
    }

    /// An adapter that is not registered is refused by name; no "loras"
    /// resolves to none. The library is not changed either way.
    func testAnUnknownAdapterIsRefused() throws {
        let model = GenerationViewModel()
        let enabled = model.library.enabledLoRAs.map(\.id)
        guard case .success(nil) = model.resolveExternalAdapter(try spec([:]).get()) else {
            return XCTFail("no loras should resolve to no adapter")
        }
        guard case .failure(let refusal) = model.resolveExternalAdapter(try spec(["loras": ["no-such-lora-\(UUID())"]]).get()) else {
            return XCTFail("an unknown LoRA should be refused")
        }
        XCTAssertEqual(refusal.response.status, 400)
        XCTAssertEqual(((try? JSONSerialization.jsonObject(with: refusal.response.body)) as? [String: Any])?["code"] as? String,
                       "unknown_lora")
        XCTAssertEqual(model.library.enabledLoRAs.map(\.id), enabled)
    }

    // MARK: Records

    func testAVideoRecordKeepsTheDigestAndOldRecordsStillRead() throws {
        let conditioning = ExternalConditioningRecord(try rows())
        let draft = ProjectDraft(prompt: "", creationMethod: "text", imageInputMode: "firstLastFrame", firstFrame: nil,
                                 lastFrame: nil, references: [], sizeProfile: "square", seconds: 5, steps: 20,
                                 denoiseReuse: 2, computeMode: "attentionCache", speedMode: "quality",
                                 fastAttention: false, ditLayers: 50, seedFixed: false, seed: "", loras: [])
        var record = ProjectVideoRecord(video: "a.mp4", completedAt: Date(timeIntervalSince1970: 1_000_000), seed: "7",
                                        seedWasRandom: true, generationSeconds: 1, actualFrameCount: 56, fps: 24,
                                        effectiveDenoiseReuse: 2, ccvAttentionCalls: 0, ccvAttentionDirectCalls: 0,
                                        deviceLine: "M5", appVersion: "test", draft: draft)
        record.externalConditioning = conditioning
        let data = try ProjectFiles.encoder.encode(record)
        let text = String(decoding: data, as: UTF8.self)
        XCTAssertTrue(text.contains(conditioning.sha256))
        XCTAssertFalse(text.contains("values"))
        let back = try ProjectFiles.decoder.decode(ProjectVideoRecord.self, from: data)
        XCTAssertEqual(back.externalConditioning, conditioning)
        XCTAssertEqual(back.shownPrompt, String(localized: "外部の文章条件（\(conditioning.rows)行）"))
        XCTAssertEqual(ResolvedResult(record: back).externalConditioning, conditioning)

        // A record from before: no such key, read as before.
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        object.removeValue(forKey: "externalConditioning")
        let old = try ProjectFiles.decoder.decode(ProjectVideoRecord.self,
                                                  from: JSONSerialization.data(withJSONObject: object))
        XCTAssertNil(old.externalConditioning)
        XCTAssertEqual(old.shownPrompt, "")

        // 設定を戻す on such a video: the form's prompt stays, with a notice;
        // the other settings come back.
        let model = GenerationViewModel()
        model.prompt = "the form's own prompt"
        model.seconds = 9
        model.applyDraft(from: ResolvedResult(record: back))
        XCTAssertEqual(model.prompt, "the form's own prompt")
        XCTAssertEqual(model.seconds, 5)
        XCTAssertEqual(model.projectMessage, ExternalConditioningRecord.restoreNotice)
    }

    func testAJobKeepsTheDigestAndANewJobIsKeptOnlyIfRecorded() throws {
        let folder = try UploadTestSupport.temporaryDirectory("external-jobs")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = APIJobStore(fileURL: folder.appendingPathComponent("api-jobs.json"))
        let conditioning = ExternalConditioningRecord(try rows())
        let job = APIJob(id: "j1", clientRequestID: "c1", requestHash: "h", kind: "video", projectPath: nil,
                         state: "accepted", message: nil, createdAt: Date(), startedAt: nil, finishedAt: nil,
                         outputs: [], cancelRequested: false, knownFiles: [], externalConditioning: conditioning)
        XCTAssertTrue(store.addSaved(job))
        let reread = APIJobStore(fileURL: folder.appendingPathComponent("api-jobs.json"))
        XCTAssertEqual(reread.job("j1")?.externalConditioning, conditioning)
        // Read back after a restart, an unfinished job is interrupted.
        XCTAssertEqual(reread.job("j1")?.state, "interrupted")
        let json = try XCTUnwrap(reread.job("j1")?.json()["external_conditioning"] as? [String: Any])
        XCTAssertEqual(json["sha256"] as? String, conditioning.sha256)

        // A record that cannot be written keeps no job.
        let blocker = folder.appendingPathComponent("file")
        try Data().write(to: blocker)
        let broken = APIJobStore(fileURL: blocker.appendingPathComponent("api-jobs.json"))
        XCTAssertFalse(broken.addSaved(job))
        XCTAssertNil(broken.job("j1"))
    }

    // MARK: The window's form

    /// A refused generation - here with no model loaded - leaves the form,
    /// the LoRA stack and the job record as they were.
    func testARefusedGenerationLeavesTheFormAlone() throws {
        let model = GenerationViewModel()
        model.prompt = "the form's own prompt"
        model.seconds = 9
        let jobsBefore = model.apiJobs.jobs.count
        let lorasBefore = model.library.enabledLoRAs.map(\.id)
        let submission = ExternalGenerateSubmission(params: Data(#"{"seconds":3,"seed":5}"#.utf8), rows: try rows())
        let response = model.submitExternalGenerate(submission)
        XCTAssertEqual(response.status, 503)
        XCTAssertEqual(((try? JSONSerialization.jsonObject(with: response.body)) as? [String: Any])?["code"] as? String,
                       "engine_not_ready")
        let refused = model.submitExternalGenerate(
            ExternalGenerateSubmission(params: Data(#"{"prompt":"x"}"#.utf8), rows: try rows()))
        XCTAssertEqual(refused.status, 400)
        XCTAssertEqual(model.prompt, "the form's own prompt")
        XCTAssertEqual(model.seconds, 9)
        XCTAssertEqual(model.library.enabledLoRAs.map(\.id), lorasBefore)
        XCTAssertEqual(model.apiJobs.jobs.count, jobsBefore)
        XCTAssertFalse(model.isGenerating)
    }

    /// GET /api/capabilities says what is taken, in the terms the engine and
    /// the params check use (the ComfyUI node reads this before it sends).
    func testCapabilitiesDescribeExternalConditioning() throws {
        let model = GenerationViewModel()
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: model.capabilitiesResponse().body) as? [String: Any])
        XCTAssertEqual(body["api_version"] as? Int, 4)
        let caps = try XCTUnwrap(body["external_conditioning"] as? [String: Any])
        XCTAssertEqual(caps["available"] as? Bool, model.modelFamily == .h3)
        XCTAssertEqual(caps["model_families"] as? [String], ["h3"])
        XCTAssertEqual(caps["negative"] as? Bool, false)
        XCTAssertEqual(caps["validate"] as? Bool, false)
        let format = try XCTUnwrap(caps["format"] as? [String: Any])
        let metadata = try XCTUnwrap(format["metadata"] as? [String: [String]])
        XCTAssertEqual(metadata["format_version"], ["1"])
        XCTAssertEqual(metadata["target_space"], ["minimax-h3-text-5120-pre-refiner"])
        XCTAssertEqual(metadata["source_profile"], ["qwen3-vl-32b-l50-pre-final-norm"])
        XCTAssertEqual(format["rows"] as? [Int], [1, 2048])
        let parts = try XCTUnwrap(caps["parts"] as? [String: [String: Any]])
        XCTAssertEqual(parts["positive_conditioning"]?["max_bytes"] as? Int, ExternalConditioningLimits().maxConditioningBytes)
        XCTAssertEqual(parts["params"]?["max_bytes"] as? Int, 1 << 20)
        XCTAssertEqual(caps["max_body_bytes"] as? Int, ExternalConditioningLimits().maxBodyBytes)
        // The params listed are exactly the ones taken; the refused ones are
        // the ones refused with a reason.
        let params = try XCTUnwrap(caps["params"] as? [String: [String: Any]])
        XCTAssertEqual(Set(params.keys), ExternalVideoSpec.keys)
        XCTAssertEqual(params["kind"]?["values"] as? [String], ["video"])
        XCTAssertEqual(params["count"]?["values"] as? [Int], [1])
        XCTAssertEqual(params["seconds"]?["default"] as? Int, ExternalVideoSpec().seconds)
        XCTAssertEqual(params["steps"]?["max"] as? Int, 40)
        let sizes = try XCTUnwrap(params["size_profile"]?["values"] as? [String])
        XCTAssertEqual(sizes.count, 18)
        XCTAssertTrue(sizes.contains("landscape-medium"))
        XCTAssertTrue(sizes.allSatisfy { SizeProfile(rawValue: $0) != nil })
        let defaultSize = try XCTUnwrap(params["size_profile"]?["default"] as? String)
        XCTAssertEqual(SizeProfile(rawValue: defaultSize), ExternalVideoSpec().sizeProfile)
        XCTAssertEqual(Set(caps["refused_params"] as? [String] ?? []), Set(ExternalVideoSpec.refusedKeys.keys))
        // The node's size names (shape-tier[-x2]) all parse.
        for shape in ["square", "landscape", "portrait"] {
            for tier in ["small", "medium", "large"] {
                for x2 in ["", "-x2"] { XCTAssertNotNil(SizeProfile(rawValue: "\(shape)-\(tier)\(x2)")) }
            }
        }
    }
}
