import CryptoKit
import Foundation
import H3Engine

// Final latents through the API (GitHub issue #19, Phase 2). A generation
// with external conditioning can stop at its latents ("output": "latent" in
// the params of POST /api/generate): the job's result is then the latents
// as a safetensors file (GET /api/jobs/<id>/result), and no video is made
// or kept. POST /api/decode takes such a file - or ComfyUI's MiniMax H3
// latents in the same layout - and decodes it with the active model's VAEs
// into an MP4 in the project, as a job. The latents are never written to
// the project: a decode records their digest, and a latent result is kept
// in memory until newer ones push it out or H3cApp quits.

extension APIJob {
    static let latentKind = "latent"
    static let decodeKind = "decode"
}

/// What a job or a record says of latents (never the values).
struct LatentsRecord: Codable, Equatable, Sendable {
    var sha256: String
    var frames: Int
    var width: Int
    var height: Int
    /// [24, T, H, W] and [32, 2, A].
    var videoShape: [Int]
    var audioShape: [Int]
    var formatVersion: String
    var latentSpace: String
    var modelFamily: String

    init(_ latents: H3Latents) {
        sha256 = latents.sha256
        frames = latents.frames
        width = latents.width
        height = latents.height
        videoShape = [24, latents.latentT, latents.latentH, latents.latentW]
        audioShape = [32, 2, latents.audioT]
        formatVersion = H3Latents.formatVersion
        latentSpace = H3Latents.space
        modelFamily = H3Latents.family
    }

    var json: [String: Any] {
        ["sha256": sha256, "frames": frames, "fps": 24, "width": width, "height": height,
         "video_latent_shape": videoShape, "audio_latent_shape": audioShape,
         "format_version": formatVersion, "latent_space": latentSpace, "model_family": modelFamily]
    }
}

/// The latent files of "output": "latent" jobs, newest last, in memory
/// only: at most `maxCount` and `maxBytes` together (5 s at 672x384 is
/// about 4 MB, the largest about 42 MB); the oldest go first, the newest
/// always stays.
struct LatentFileStore {
    static let maxCount = 8
    static let maxBytes = 192 << 20
    private(set) var files: [(job: String, data: Data)] = []

    mutating func add(_ data: Data, job: String) {
        files.removeAll { $0.job == job }
        files.append((job, data))
        while files.count > 1,
              files.count > Self.maxCount || files.reduce(0, { $0 + $1.data.count }) > Self.maxBytes {
            files.removeFirst()
        }
    }

    func file(_ job: String) -> Data? { files.last { $0.job == job }?.data }
}

/// The params part of POST /api/decode.
struct LatentDecodeSpec: Equatable {
    static let keys: Set<String> = ["client_request_id"]

    static func parse(_ json: [String: Any]) -> Result<LatentDecodeSpec, HTTPRefusal> {
        func refuse(_ message: String, _ code: String = "invalid_params") -> Result<LatentDecodeSpec, HTTPRefusal> {
            .failure(HTTPRefusal(.error(400, "params: \(message)", code: code)))
        }
        for key in json.keys.sorted() where !keys.contains(key) {
            return refuse("\"\(key)\" is not taken by POST /api/decode (only \"client_request_id\"): the size, length "
                          + "and model family come from the latents' own metadata", "unknown_param")
        }
        if let value = json["client_request_id"] {
            guard let id = value as? String, !id.isEmpty, id.count <= 128 else {
                return refuse("\"client_request_id\" must be a string of 1 to 128 characters")
            }
        }
        return .success(LatentDecodeSpec())
    }

    /// The request as a job's duplicate check sees it: the latents' digest
    /// and what they decode to, each with its length.
    static func requestHash(_ latents: H3Latents) -> String {
        let fields = ["h3-decode-latents", "v1", "format_version=\(H3Latents.formatVersion)",
                      "frames=\(latents.frames)", "width=\(latents.width)", "height=\(latents.height)",
                      "sha256=\(latents.sha256)"]
        var data = Data()
        for field in fields {
            let bytes = Data(field.utf8)
            var length = UInt64(bytes.count).littleEndian
            withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
            data.append(bytes)
        }
        return SHA256.hash(data: data).prefix(16).map { String(format: "%02x", $0) }.joined()
    }
}

extension ProjectVideoRecord {
    /// A video decoded from latents (POST /api/decode): no settings of its
    /// own to put back or continue from.
    var isDecodedFromLatents: Bool { decodedLatents != nil }
}

extension GenerationViewModel {
    /// Shown when a decoded video's settings would be put back or continued.
    static var decodedLatentsNotice: String {
        String(localized: "この動画は外部（ComfyUIなど）から受け取った潜在を復号しただけなので、戻せる設定や続きを作るためのデータがありません")
    }

    // MARK: "output": "latent"

    /// The latents a generation with "output": "latent" wrote, kept as the
    /// job's result; the latent file itself is removed by the caller.
    func externalLatentsProduced(_ id: String, latentFile url: URL) {
        switch H3Latents.read(latentFile: url.path).flatMap({ latents in latents.safetensors().map { (latents, $0) } }) {
        case .success(let (latents, file)):
            latentFiles.add(file, job: id)
            apiJobs.update(id) { job in job.latents = LatentsRecord(latents) }
        case .failure(let error):
            apiJobs.update(id) { job in job.message = "the latents could not be read back: \(error.message)" }
        }
    }

    /// GET /api/jobs/<id>/result for "output": "latent": the safetensors
    /// file. 409 until it has completed; 410 once it is no longer held.
    func latentsResponse(_ job: APIJob) -> HTTPResponse {
        guard job.state == "completed" else {
            return .json(409, ["error": "job \(job.id) is \(job.state); its result is there once it has completed",
                               "code": "job_not_completed", "state": job.state])
        }
        guard let data = latentFiles.file(job.id), let record = job.latents else {
            return .error(410, "the latents of job \(job.id) are no longer held (H3cApp keeps the newest \(LatentFileStore.maxCount) "
                          + "in memory until it quits): generate them again", code: "result_gone")
        }
        return HTTPResponse(status: 200, headers: [
            "Content-Type": "application/x-safetensors",
            "Content-Disposition": "attachment; filename=\"h3-latents-\(record.sha256.prefix(12)).safetensors\"",
            "X-H3cApp-Job": job.id,
            "X-H3cApp-Frames": String(record.frames),
            "X-H3cApp-Size": "\(record.width)x\(record.height)",
            "X-H3cApp-SHA256": record.sha256,
        ], body: data)
    }

    // MARK: POST /api/decode

    /// A checked decode, on the main actor: the params read, the client's
    /// ID matched, the app's state checked, the job recorded - and only once
    /// that is written, the decoding started.
    func submitLatentDecode(_ submission: LatentDecodeSubmission) -> HTTPResponse {
        guard let json = (try? JSONSerialization.jsonObject(with: submission.params)) as? [String: Any] else {
            return .error(400, "params: not a JSON object", code: "invalid_params")
        }
        if case .failure(let refusal) = LatentDecodeSpec.parse(json) { return refusal.response }
        let latents = submission.latents
        let hash = LatentDecodeSpec.requestHash(latents)
        let clientID = json["client_request_id"] as? String
        if let clientID, let earlier = apiJobs.job(clientRequestID: clientID) {
            guard earlier.requestHash == hash else {
                return .error(409, "client_request_id \(clientID) was already used for a different request (job \(earlier.id))",
                              code: "client_request_id_conflict")
            }
            var body = earlier.json()
            body["ok"] = true
            body["duplicate"] = true
            return .json(200, body)
        }
        if let refusal = decodeStateRefusal() { return refusal }
        guard let engine else { return .error(503, "the model is not ready yet", code: "engine_not_ready") }
        let job = APIJob(id: UUID().uuidString, clientRequestID: clientID, requestHash: hash, kind: APIJob.decodeKind,
                         projectPath: project?.url.path, state: "running", message: nil, createdAt: Date(),
                         startedAt: Date(), finishedAt: nil, outputs: [], cancelRequested: false, knownFiles: [],
                         latents: LatentsRecord(latents))
        guard apiJobs.addSaved(job) else {
            return .error(500, "the job could not be recorded (api-jobs.json); nothing was started", code: "job_not_recorded")
        }
        decodeJobID = job.id
        decodeProgress = nil
        let projectURL = project?.url
        Task { await runDecode(job.id, latents: latents, engine: engine, projectURL: projectURL) }
        var reply = job.json()
        reply["ok"] = true
        return .json(202, reply)
    }

    /// Why latents cannot be decoded now, or nil: what stops a generation
    /// with external conditioning, said for decoding, and the VAEs.
    func decodeStateRefusal() -> HTTPResponse? {
        if let refusal = externalStateRefusal() {
            guard modelFamily != .h3, refusal.status == 409,
                  ((try? JSONSerialization.jsonObject(with: refusal.body)) as? [String: Any])?["code"] as? String == "unsupported_model"
            else { return refusal }
            return .error(409, "POST /api/decode needs a plain MiniMax-H3 model (its VAEs decode the latents); the active one is "
                          + "\(modelFamily.label)", code: "unsupported_model")
        }
        guard let model = library.activeModel else {
            return .error(503, "the model is not ready yet", code: "engine_not_ready")
        }
        let files = FileManager.default
        guard files.fileExists(atPath: model.path + "/FL2VA/video_vae"), files.fileExists(atPath: model.path + "/FL2VA/audio_vae") else {
            return .error(409, "the active model has no FL2VA/video_vae and FL2VA/audio_vae to decode with", code: "no_vae")
        }
        return nil
    }

    private func runDecode(_ id: String, latents: H3Latents, engine: H3Engine, projectURL: URL?) async {
        let outputPath = NSTemporaryDirectory() + "H3cApp_decode_\(Int(Date().timeIntervalSince1970)).mp4"
        let startedAt = Date()
        var produced: URL?
        var failure: Error?
        do {
            for try await event in engine.decodeLatents(latents, outputPath: outputPath, videoHEVC: true,
                                                        videoQuality: Float(VideoQuality.saved.value)) {
                switch event {
                case .progress(let phase, let completed, let total):
                    if decodeJobID == id { decodeProgress = (phase, completed, total) }
                case .finished(let result):
                    produced = storeDecodedVideo(result, latents: latents, projectURL: projectURL, startedAt: startedAt)
                default:
                    break
                }
            }
        } catch {
            failure = error
        }
        var cancelled = apiJobs.job(id)?.cancelRequested == true
        if case H3EngineError.cancelled? = failure { cancelled = true }
        if produced == nil { try? FileManager.default.removeItem(atPath: outputPath) }
        apiJobs.update(id) { job in
            job.finishedAt = Date()
            if let produced, !cancelled {
                job.state = "completed"
                job.outputs = [.init(file: produced.lastPathComponent, path: produced.path, joinedClips: false)]
            } else if cancelled {
                job.state = "cancelled"
            } else {
                job.state = "failed"
                job.message = failure.map { Self.userFacingMessage(for: $0) } ?? "the video could not be saved"
            }
        }
        if decodeJobID == id {
            decodeJobID = nil
            decodeProgress = nil
        }
    }

    /// The decoded video, tagged and recorded, in the project (or left in
    /// the temporary folder without one).
    private func storeDecodedVideo(_ result: H3GenerationResult, latents: H3Latents, projectURL: URL?,
                                   startedAt: Date) -> URL? {
        let url = URL(fileURLWithPath: result.outputPath)
        let completedAt = Date()
        let seconds = max(1, Int((Double(result.frames) / 24).rounded()))
        let size = SizeProfile.custom(width: Int32(latents.width), height: Int32(latents.height), upscaled: false)
        let draft = ProjectDraft(
            prompt: "", creationMethod: CreationMethod.text.rawValue,
            imageInputMode: ImageInputMode.firstLastFrame.rawValue, firstFrame: nil, lastFrame: nil, references: [],
            sizeProfile: size.rawValue, seconds: seconds, steps: 0, denoiseReuse: 1,
            computeMode: defaultComputeMode.rawValue, speedMode: SpeedMode.quality.rawValue, fastAttention: false,
            ditLayers: defaultDitLayers, seedFixed: false, seed: "", loras: [])
        let record = ProjectVideoRecord(
            video: url.lastPathComponent, completedAt: completedAt, seed: "", seedWasRandom: false,
            generationSeconds: completedAt.timeIntervalSince(startedAt), actualFrameCount: result.frames, fps: result.fps,
            effectiveDenoiseReuse: 1, ccvAttentionCalls: 0, ccvAttentionDirectCalls: 0, deviceLine: deviceLine,
            appVersion: Self.appVersion, draft: draft, decodedLatents: LatentsRecord(latents),
            model: loadedModelRecord)
        GenerationMetadata.tag(url, record: record)
        guard let projectURL else { return url }
        guard let stored = storeInProject(videoAt: url, projectURL: projectURL, record: record,
                                          completedAt: completedAt, label: ProjectFiles.decodedVideoLabel)
        else { return nil }
        return stored
    }

    /// GET /api/capabilities' "decode".
    var decodeCapabilities: [String: Any] {
        [
            "available": modelFamily == .h3,
            "endpoint": "POST /api/decode",
            "content_type": "multipart/form-data",
            "requires_content_length": true,
            "parts": [
                "params": ["required": false, "content_types": ExternalConditioningLimits.paramsTypes.sorted(),
                           "max_bytes": LatentDecodeLimits().maxParamsBytes,
                           "is": "a JSON object: {\"client_request_id\"?}"] as [String: Any],
                "latent": ["required": true, "content_types": LatentDecodeLimits.latentTypes.sorted(),
                           "max_bytes": LatentDecodeLimits().maxLatentBytes, "is": "safetensors"] as [String: Any],
            ],
            "format": latentFormatCapabilities,
            "max_body_bytes": LatentDecodeLimits().maxBodyBytes,
            "max_concurrent": LatentDecodeLimits().maxConcurrent,
            "gives": "an MP4 (H.265, AAC stereo) at the latents' own size and length, in the project open in H3cApp "
                + "(or a temporary folder), with a record of the latents' digest",
            "result": ["job": "GET /api/jobs/{job_id}", "states": ["running", "completed", "failed", "cancelled"],
                       "outputs": "outputs[].path: the MP4", "file": "GET /api/jobs/{job_id}/result (the MP4 itself)",
                       "progress": "progress.fraction (the decoder's chunks) while running",
                       "cancel": "POST /api/cancel {\"job_id\"}"] as [String: Any],
            "records": ["stores_latents": false, "keeps": ["sha256", "frames", "width", "height"]] as [String: Any],
        ]
    }

    /// The latents' safetensors layout, for both "decode" and
    /// "external_conditioning"'s "output": "latent".
    var latentFormatCapabilities: [String: Any] {
        [
            "container": "safetensors",
            "metadata": ["format_version": [H3Latents.formatVersion], "latent_space": [H3Latents.space],
                         "model_family": [H3Latents.family], "fps": ["24"],
                         "frames": "17k + 5, from 22 to 362, as a decimal string",
                         "width": "16 x W", "height": "16 x H"] as [String: Any],
            "metadata_required": ["format_version", "latent_space", "model_family", "frames", "fps", "width", "height"],
            "tensors": ["video_latent": ["dtype": "F32", "shape": [24, "T", "H", "W"],
                                         "T": "(frames - 5) / 17 * 5 + 2"] as [String: Any],
                        "audio_latent": ["dtype": "F32", "shape": [32, 2, "A"],
                                         "A": "frames * 5 / 3, rounded"] as [String: Any]],
            "normalized": "as the DiT gives them, before the VAEs' own mean and std (ComfyUI's MiniMax H3 latents without "
                + "their batch dimension)",
            "size": "W and H even, 16W x 16H within 768 x 1344",
            "finite_values_only": true,
            "max_header_bytes": H3Latents.maxHeaderBytes,
        ]
    }
}
