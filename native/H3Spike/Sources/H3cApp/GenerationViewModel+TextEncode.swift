import CryptoKit
import Foundation
import H3Engine

// POST /api/encode/text (GitHub issue #19, Phase 1b): H3's own text encoder
// alone on a prompt, as a job. Its result is the rows a generation of that
// prompt without pictures reads, as the safetensors file POST /api/generate
// takes back as positive_conditioning (GET /api/jobs/<id>/result). Sending
// the file back with the same settings and seed generates what the prompt
// does. Only H3's own text encoder (Qwen3-VL-32B) for now: the receiver
// takes no other source_profile, and a light encoder's rows are not
// claimed to be the 32B's. Neither the prompt nor the rows are written to
// disk: the job records the rows' digest, and the file is kept in memory
// until it is pushed out by newer ones or H3cApp quits.

extension APIJob {
    static let textEncodeKind = "text_encode"
}

/// The files made by POST /api/encode/text, newest last, in memory only:
/// at most `maxCount` and `maxBytes` together (a 2,048-row file is about
/// 21 MB); the oldest go first.
struct EncodedTextStore {
    static let maxCount = 8
    static let maxBytes = 96 << 20
    private(set) var files: [(job: String, data: Data)] = []

    mutating func add(_ data: Data, job: String) {
        files.removeAll { $0.job == job }
        files.append((job, data))
        while files.count > Self.maxCount || files.reduce(0, { $0 + $1.data.count }) > Self.maxBytes {
            files.removeFirst()
        }
    }

    func file(_ job: String) -> Data? { files.last { $0.job == job }?.data }
}

/// The body of POST /api/encode/text.
struct TextEncodeSpec: Equatable {
    var prompt: String

    static let keys: Set<String> = ["prompt", "text_encoder", "client_request_id"]
    static let textEncoders = [TextEncoderChoice.standard.rawValue]

    static func parse(_ json: [String: Any]) -> Result<TextEncodeSpec, HTTPRefusal> {
        func refuse(_ message: String, _ code: String = "invalid_params") -> Result<TextEncodeSpec, HTTPRefusal> {
            .failure(HTTPRefusal(.error(400, message, code: code)))
        }
        for key in json.keys.sorted() where !keys.contains(key) {
            return refuse("\"\(key)\" is not taken by POST /api/encode/text (it takes \"prompt\", \"text_encoder\" and \"client_request_id\"): "
                          + "the rows do not depend on the video's settings", "unknown_param")
        }
        guard let prompt = (json["prompt"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
              !prompt.isEmpty else {
            return refuse("\"prompt\" is required")
        }
        if let value = json["text_encoder"] {
            guard let name = value as? String, textEncoders.contains(name) else {
                return refuse("\"text_encoder\" must be \"standard\" (H3's own Qwen3-VL-32B): the rows of a light text encoder "
                              + "are not taken back by POST /api/generate yet", "unsupported_param")
            }
        }
        if let value = json["client_request_id"] {
            guard let id = value as? String, !id.isEmpty, id.count <= 128 else {
                return refuse("\"client_request_id\" must be a string of 1 to 128 characters")
            }
        }
        return .success(TextEncodeSpec(prompt: prompt))
    }

    /// The request as a job's duplicate check sees it: the prompt as it is
    /// encoded (trimmed) and the encoder, each with its length.
    var requestHash: String {
        let fields = ["h3-text-encode", "v1", "text_encoder=standard", "prompt=\(prompt)"]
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

extension GenerationViewModel {
    /// POST /api/encode/text: {"prompt", "text_encoder"?, "client_request_id"?}.
    /// 202 with the job; its result is GET /api/jobs/<id>/result.
    func handleTextEncodeRequest(_ request: HTTPRequest) -> HTTPResponse {
        guard let json = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any] else {
            return .error(400, "the body must be a JSON object", code: "invalid_body")
        }
        let spec: TextEncodeSpec
        switch TextEncodeSpec.parse(json) {
        case .success(let parsed): spec = parsed
        case .failure(let refusal): return refusal.response
        }
        let hash = spec.requestHash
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
        if let refusal = textEncodeStateRefusal() { return refusal }
        guard let engine else { return .error(503, "the model is not ready yet", code: "engine_not_ready") }
        let job = APIJob(id: UUID().uuidString, clientRequestID: clientID, requestHash: hash, kind: APIJob.textEncodeKind,
                         projectPath: nil, state: "running", message: nil, createdAt: Date(), startedAt: Date(),
                         finishedAt: nil, outputs: [], cancelRequested: false, knownFiles: [])
        guard apiJobs.addSaved(job) else {
            return .error(500, "the job could not be recorded (api-jobs.json); nothing was started", code: "job_not_recorded")
        }
        textEncodeJobID = job.id
        textEncodeLayers = nil
        Task { await runTextEncode(job.id, prompt: spec.prompt, engine: engine) }
        var reply = job.json()
        reply["ok"] = true
        return .json(202, reply)
    }

    /// Why a prompt cannot be encoded now, or nil: the checks a generation
    /// with external conditioning has, and the standard text encoder.
    func textEncodeStateRefusal() -> HTTPResponse? {
        if let refusal = externalStateRefusal() {
            // externalStateRefusal names external conditioning for another
            // model family; say it for encoding.
            guard modelFamily != .h3, refusal.status == 409,
                  ((try? JSONSerialization.jsonObject(with: refusal.body)) as? [String: Any])?["code"] as? String == "unsupported_model"
            else { return refusal }
            return .error(409, "POST /api/encode/text needs a plain MiniMax-H3 model; the active one is \(modelFamily.label)",
                          code: "unsupported_model")
        }
        guard modelHasOwnTextEncoder else {
            return .error(409, "the active model has no FL2VA/text_encoder (H3's own Qwen3-VL-32B) to encode with",
                          code: "no_text_encoder")
        }
        return nil
    }

    private func runTextEncode(_ id: String, prompt: String, engine: H3Engine) async {
        do {
            let encoded = try await engine.encodeText(prompt: prompt) { done, total in
                Task { @MainActor [weak self] in
                    guard let self, self.textEncodeJobID == id else { return }
                    self.textEncodeLayers = (done, total)
                }
            }
            let cancelled = apiJobs.job(id)?.cancelRequested == true
            if !cancelled { encodedTexts.add(encoded.safetensors, job: id) }
            apiJobs.update(id) { job in
                job.finishedAt = Date()
                if cancelled {
                    job.state = "cancelled"
                } else {
                    job.state = "completed"
                    job.encodedText = ExternalConditioningRecord(encoded)
                }
            }
        } catch {
            let cancelled = apiJobs.job(id)?.cancelRequested == true
            apiJobs.update(id) { job in
                job.finishedAt = Date()
                job.state = cancelled ? "cancelled" : "failed"
                if !cancelled { job.message = error.localizedDescription }
            }
        }
        if textEncodeJobID == id {
            textEncodeJobID = nil
            textEncodeLayers = nil
        }
    }

    /// GET /api/jobs/<id>/result for an encoded prompt: the safetensors
    /// file. 409 until it has completed; 410 once it is no longer held
    /// (pushed out by newer ones, or H3cApp quit since).
    func encodedTextResponse(_ job: APIJob) -> HTTPResponse {
        guard job.state == "completed" else {
            return .json(409, ["error": "job \(job.id) is \(job.state); its result is there once it has completed",
                               "code": "job_not_completed", "state": job.state])
        }
        guard let data = encodedTexts.file(job.id), let record = job.encodedText else {
            return .error(410, "the rows of job \(job.id) are no longer held (H3cApp keeps the newest \(EncodedTextStore.maxCount) "
                          + "in memory until it quits): encode the prompt again", code: "result_gone")
        }
        return HTTPResponse(status: 200, headers: [
            "Content-Type": "application/x-safetensors",
            "Content-Disposition": "attachment; filename=\"h3-text-\(record.sha256.prefix(12)).safetensors\"",
            "X-H3cApp-Job": job.id,
            "X-H3cApp-Rows": String(record.rows),
            "X-H3cApp-SHA256": record.sha256,
        ], body: data)
    }

    /// GET /api/capabilities' "text_encode".
    var textEncodeCapabilities: [String: Any] {
        [
            "available": modelFamily == .h3 && modelHasOwnTextEncoder,
            "endpoint": "POST /api/encode/text",
            "body": [
                "prompt": ["required": true, "is": "a string, trimmed as POST /api/generate trims it"] as [String: Any],
                "text_encoder": ["values": TextEncodeSpec.textEncoders, "default": "standard"] as [String: Any],
                "client_request_id": ["max_length": 128, "duplicate_returns_same_job": true] as [String: Any],
            ] as [String: Any],
            "inputs": ["text"],
            "pictures": false,
            "max_rows": ExternalTextRows.maxRows,
            "gives": [
                "container": "safetensors",
                "content_type": "application/x-safetensors",
                "metadata": ["format_version": ExternalTextRows.formatVersion,
                             "target_space": ExternalTextRows.targetSpace,
                             "source_profile": ExternalTextRows.sourceProfiles[0],
                             "modality": "text"],
                "tensors": ["embedding": ["dtype": "BF16", "shape": ["rows", ExternalTextRows.width]] as [String: Any],
                            "tags": ["dtype": "U8", "shape": ["rows"], "values": [1]] as [String: Any]],
                "same_as": "the rows a generation of the same prompt without pictures reads; POST /api/generate "
                    + "(multipart, positive_conditioning) takes the file back",
            ] as [String: Any],
            "result": ["job": "GET /api/jobs/{job_id}", "states": ["running", "completed", "failed", "cancelled"],
                       "conditioning": "conditioning (sha256, rows, source_profile, target_space, format_version) once completed",
                       "progress": "progress.fraction (the text encoder's layers) while running",
                       "file": "GET /api/jobs/{job_id}/result",
                       "kept": "in memory only, the newest \(EncodedTextStore.maxCount) up to \(EncodedTextStore.maxBytes >> 20) MB, "
                           + "until H3cApp quits; then 410 result_gone",
                       "cancel": "POST /api/cancel {\"job_id\"}: ends as cancelled once the text encoder's pass is done"] as [String: Any],
            "records": ["stores_prompt": false, "stores_rows": false,
                        "keeps": ["sha256", "rows", "source_profile", "target_space", "format_version"]] as [String: Any],
        ]
    }
}
