import CryptoKit
import Foundation
import H3Engine

// A generation from text conditioning made elsewhere (GitHub issue #19, C3):
// POST /api/generate as multipart/form-data, received and checked by
// ExternalGenerateEndpoint (ExternalConditioning.swift), runs here as a job
// apart from the form. Nothing of the window's form is read or written - no
// prompt, references, LoRAs or advanced settings: what the params leave out
// takes the API's defaults (as a JSON generation's omitted fields do),
// fixed when the job is accepted. Plain MiniMax-H3, text only, one video,
// with no LoRA or one pi-H3 adapter (at its entry's own strength and
// sampling, every step whole); anything else is refused before the job
// exists.

/// What a record, a job and an answer say of the conditioning a video was
/// made from (never the rows).
struct ExternalConditioningRecord: Codable, Equatable, Sendable {
    var sha256: String
    var rows: Int
    var sourceProfile: String
    var targetSpace: String
    var formatVersion: String
    /// Regenerated from latents (P2-4): what they were (never the values)
    /// and how much of their video was redrawn.
    var initialLatents: LatentsRecord? = nil
    var denoise: Double? = nil

    init(_ rows: ExternalTextRows) {
        sha256 = rows.sha256
        self.rows = rows.rows
        sourceProfile = rows.sourceProfile
        targetSpace = ExternalTextRows.targetSpace
        formatVersion = ExternalTextRows.formatVersion
    }

    /// The rows H3's own text encoder gave (POST /api/encode/text).
    init(_ encoded: H3EncodedText) {
        sha256 = encoded.sha256
        rows = encoded.rows
        sourceProfile = encoded.sourceProfile
        targetSpace = ExternalTextRows.targetSpace
        formatVersion = ExternalTextRows.formatVersion
    }

    var json: [String: Any] {
        var json: [String: Any] = ["sha256": sha256, "rows": rows, "source_profile": sourceProfile,
                                   "target_space": targetSpace, "format_version": formatVersion]
        if let initialLatents {
            json["initial_latents"] = initialLatents.json
            json["denoise"] = denoise ?? 1
        }
        return json
    }

    /// The record of `rows`, regenerated from `initial` at `denoise` if given.
    init(_ rows: ExternalTextRows, initial: H3Latents?, denoise: Double?) {
        self.init(rows)
        if let initial {
            initialLatents = LatentsRecord(initial)
            self.denoise = denoise ?? 1
        }
    }

    /// Shown when the settings of such a video are put back in the form.
    static var restoreNotice: String {
        String(localized: "この動画は外部（ComfyUIなど）で計算した文章の条件からつくられました。条件そのものは保存していないため、文章の欄は今のままにして、ほかの設定を戻しました")
    }
}

extension ProjectVideoRecord {
    /// The prompt as a project's list shows it: for a video made from
    /// external conditioning (no prompt), what it was made from.
    var shownPrompt: String {
        if let decoded = decodedLatents, draft.prompt.isEmpty {
            return String(localized: "潜在から復号（\(decoded.frames)フレーム）")
        }
        guard let external = externalConditioning, draft.prompt.isEmpty else { return draft.prompt }
        return String(localized: "外部の文章条件（\(external.rows)行）")
    }
}

/// The settings of a generation with external conditioning, from its params
/// part: the API's defaults for what is left out, a random seed when none
/// is given.
struct ExternalVideoSpec: Equatable {
    var seconds = 5
    var sizeProfile: SizeProfile = .square
    var steps = 20
    var seed: UInt64?
    /// "steps" was given (with a pi-H3 adapter, the adapter's own count
    /// is the default instead of 20).
    var stepsGiven = false
    /// The registered LoRA named in "loras" (one pi-H3 adapter), or nil.
    var lora: String?
    /// "output": "latent" (Phase 2): stop at the latents, which are the
    /// job's result; no video.
    var latentOutput = false
    /// "seconds" and "size_profile" were given (with a "latent" part the
    /// latents set both, so neither is taken).
    var secondsGiven = false
    var sizeGiven = false
    /// "denoise" (P2-4), with a "latent" part: how much of its video is
    /// redrawn, as ComfyUI's KSampler denoise. nil: 1.
    var denoise: Double?
    /// "gguf_int8_stream": int8 made from the GGUF in place of the int8
    /// cache file (true) or the file (false). nil: the app's setting.
    var ggufInt8Stream: Bool?

    /// The preset sizes as "<shape>-<tier>[-x2]" (each also has an older
    /// name where it had one, such as "square" for square-medium).
    static let presetNames: [String] = AspectShape.allCases.flatMap { shape in
        SizeTier.allCases.flatMap { tier in ["", "-x2"].map { "\(shape.rawValue)-\(tier.rawValue)\($0)" } }
    }

    /// Every key the params may have.
    static let keys: Set<String> = ["kind", "client_request_id", "count", "seconds", "size_profile", "steps", "seed", "loras",
                                    "output", "denoise", "gguf_int8_stream"]

    /// Keys of a JSON generation that are not taken here, and why.
    static let refusedKeys: [String: String] = {
        var reasons: [String: String] = [:]
        for key in ["prompt", "clip_prompts"] {
            reasons[key] = "the text comes from positive_conditioning; send no prompt"
        }
        for key in ["negative_conditioning", "negative_prompt", "cfg", "cfg_scale", "guidance", "guidance_scale"] {
            reasons[key] = "negative conditioning and guidance are not taken: H3cApp's engine has no CFG"
        }
        for key in ["reference_paths", "first_frame_path", "last_frame_path", "frame_latents", "codecopsd"] {
            reasons[key] = "pictures, videos and sounds to generate from are not taken with external conditioning"
        }
        for key in ["forced_audio_path", "forced_audio_offset"] {
            reasons[key] = "a soundtrack to keep is not taken with external conditioning"
        }
        for key in ["continue_from", "chained", "chain_clip_seconds", "clips", "clip_references"] {
            reasons[key] = "continuing or chaining videos is not taken with external conditioning"
        }
        for key in ["lora_name", "lora_scale"] {
            reasons[key] = "name a pi-H3 adapter in \"loras\" instead; no other LoRA is taken with external conditioning yet"
        }
        for key in ["sampler", "audio_shift"] {
            reasons[key] = "the step rule and audio shift are the pi-H3 adapter's own (its entry in GET /api/loras)"
        }
        reasons["text_encoder"] = "the conditioning replaces every text encoder"
        reasons["from_form"] = "a generation with external conditioning never reads the form"
        for key in ["compute_mode", "speed_mode", "reuse", "dit_layers", "dit_layer_order",
                    "fast_attention", "sol_attention", "sol_tau"] {
            reasons[key] = "speed and compute settings are not taken with external conditioning yet; the defaults are used"
        }
        return reasons
    }()

    static func parse(_ json: [String: Any]) -> Result<ExternalVideoSpec, HTTPRefusal> {
        func refuse(_ message: String, _ code: String = "invalid_params") -> Result<ExternalVideoSpec, HTTPRefusal> {
            .failure(HTTPRefusal(.error(400, "params: \(message)", code: code)))
        }
        for key in json.keys.sorted() where !keys.contains(key) {
            if let reason = refusedKeys[key] { return refuse("\"\(key)\": \(reason)", "unsupported_param") }
            return refuse("\"\(key)\" is not taken with external conditioning", "unknown_param")
        }
        if let kind = json["kind"], (kind as? String) != "video" {
            return refuse("\"kind\" must be \"video\"")
        }
        if let count = json["count"], externalInteger(count) != 1 {
            return refuse("\"count\" must be 1: one video per request")
        }
        if let value = json["client_request_id"] {
            guard let id = value as? String, !id.isEmpty, id.count <= 128 else {
                return refuse("\"client_request_id\" must be a string of 1 to 128 characters")
            }
        }
        var spec = ExternalVideoSpec()
        if let value = json["seconds"] {
            guard let seconds = externalInteger(value), secondsRange.contains(seconds) else {
                return refuse("\"seconds\" must be an integer from \(secondsRange.lowerBound) to \(secondsRange.upperBound)")
            }
            spec.seconds = seconds
            spec.secondsGiven = true
        }
        if let value = json["size_profile"] {
            guard let raw = value as? String, let profile = SizeProfile(rawValue: raw) else {
                return refuse("\"size_profile\" must be one of: " + SizeProfile.presetNames.joined(separator: ", ")
                              + ", their -x2 or custom-WxH")
            }
            spec.sizeProfile = profile
            spec.sizeGiven = true
        }
        if let value = json["steps"] {
            guard let steps = externalInteger(value), stepsRange.contains(steps) else {
                return refuse("\"steps\" must be an integer from \(stepsRange.lowerBound) to \(stepsRange.upperBound)")
            }
            spec.steps = steps
            spec.stepsGiven = true
        }
        if let value = json["loras"] {
            guard let list = value as? [Any] else {
                return refuse("\"loras\" must be a list: [] or one pi-H3 adapter's name")
            }
            if list.count > 1 {
                return refuse("\"loras\": one pi-H3 adapter at most; no other LoRA is taken with external conditioning yet",
                              "unsupported_param")
            }
            if let item = list.first {
                if let name = item as? String, !name.isEmpty {
                    spec.lora = name
                } else if let object = item as? [String: Any], let name = object["name"] as? String, !name.isEmpty {
                    if let other = object.keys.sorted().first(where: { $0 != "name" }) {
                        return refuse("\"loras\": \"\(other)\" is not taken; the adapter runs at its entry's own strength and "
                                      + "sampling (GET /api/loras)", "unsupported_param")
                    }
                    spec.lora = name
                } else {
                    return refuse("each \"loras\" item must be a name or {\"name\"} (GET /api/loras)")
                }
            }
        }
        if let value = json["output"] {
            guard let output = value as? String, ["video", "latent"].contains(output) else {
                return refuse("\"output\" must be \"video\" or \"latent\"")
            }
            spec.latentOutput = output == "latent"
        }
        if spec.latentOutput, spec.sizeProfile.upscaled {
            return refuse("\"output\": \"latent\" takes no -x2 size: the enlargement is made after decoding, and the latents "
                          + "are at the generated size; ask for the size without -x2", "unsupported_param")
        }
        if let value = json["denoise"] {
            guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                  number.doubleValue.isFinite, number.doubleValue > 0, number.doubleValue <= 1 else {
                return refuse("\"denoise\" must be a number greater than 0 and at most 1")
            }
            spec.denoise = number.doubleValue
        }
        if let value = json["gguf_int8_stream"] {
            guard let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
                return refuse("\"gguf_int8_stream\" must be true or false")
            }
            spec.ggufInt8Stream = number.boolValue
        }
        if let value = json["seed"] {
            guard let seed = externalUInt64(value) else {
                return refuse("\"seed\" must be an integer from 0 to \(UInt64.max), as a number or a decimal string")
            }
            spec.seed = seed
        }
        return .success(spec)
    }

    /// The request as a job's duplicate check sees it: the settings with
    /// their defaults filled in, and the conditioning's digest (over its
    /// source, row count, values and tags), each with its length.
    func requestHash(conditioning: ExternalTextRows, adapter: ExternalAdapter? = nil,
                     initial: H3Latents? = nil) -> String {
        var fields = ["h3-external-generate", "v1", "seconds=\(seconds)", "size_profile=\(sizeProfile.rawValue)",
                      "steps=\(adapter?.steps ?? steps)", "seed=\(seed.map(String.init) ?? "random")",
                      "format_version=\(ExternalTextRows.formatVersion)", "target_space=\(ExternalTextRows.targetSpace)",
                      "source_profile=\(conditioning.sourceProfile)", "rows=\(conditioning.rows)",
                      "sha256=\(conditioning.sha256)"]
        // Without an adapter or latent output the fields stay as they were
        // (earlier jobs still match their resent requests).
        if latentOutput { fields.append("output=latent") }
        if let ggufInt8Stream { fields.append("gguf_int8_stream=\(ggufInt8Stream)") }
        if let adapter {
            fields += ["lora=\(adapter.name)", "lora_path=\(adapter.path)", "lora_strength=\(adapter.strength)",
                       "renoise=\(adapter.renoise)", "audio_shift=\(adapter.audioShift)"]
        }
        // From latents (P2-4): what they are and how much is redrawn; the
        // size and length are theirs.
        if let initial {
            fields += ["initial_latent=\(initial.sha256)", "initial_frames=\(initial.frames)",
                       "initial_size=\(initial.width)x\(initial.height)", "denoise=\(Float(denoise ?? 1))"]
        }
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

/// The pi-H3 adapter of a generation with external conditioning, as it
/// will run: its entry's strength and sampling, its own step count, its
/// pixel head where it has one.
struct ExternalAdapter: Equatable {
    var name: String
    var path: String
    var strength: Float
    var steps: Int
    var pixelHead: Bool
    var renoise: Bool
    /// 0: the engine's default for the adapter.
    var audioShift: Float

    var resolved: ResolvedLoRA { ResolvedLoRA(name: name, path: path, strength: strength) }
}

private func externalInteger(_ value: Any) -> Int? {
    guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
    let double = number.doubleValue
    guard double.rounded() == double, abs(double) < 1e15 else { return nil }
    return number.intValue
}

private func externalUInt64(_ value: Any) -> UInt64? {
    if let text = value as? String {
        guard !text.isEmpty, text.utf8.allSatisfy({ (0x30 ... 0x39).contains($0) }) else { return nil }
        return UInt64(text)
    }
    guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
    // Integers as JSON numbers: exact up to 2^53 when read as doubles.
    let double = number.doubleValue
    guard double >= 0, double.rounded() == double, double <= 9_007_199_254_740_992 else { return nil }
    return number.uint64Value
}

extension GenerationViewModel {
    /// A checked generation with external conditioning, on the main actor:
    /// the params read, the client's ID matched against earlier jobs, the
    /// app's state checked, the request made without the form, the job
    /// recorded - and only once that is written, the generation started.
    func submitExternalGenerate(_ submission: ExternalGenerateSubmission) -> HTTPResponse {
        guard let json = (try? JSONSerialization.jsonObject(with: submission.params)) as? [String: Any] else {
            return ExternalConditioningError.invalidParams("not a JSON object").response
        }
        let spec: ExternalVideoSpec
        switch ExternalVideoSpec.parse(json) {
        case .success(let parsed): spec = parsed
        case .failure(let refusal): return refusal.response
        }
        let adapter: ExternalAdapter?
        switch resolveExternalAdapter(spec) {
        case .success(let found): adapter = found
        case .failure(let refusal): return refusal.response
        }
        let initial = submission.latents
        if initial != nil {
            if spec.secondsGiven || spec.sizeGiven {
                return .error(400, "params: with a \"latent\" part the size and length are the latents' own; send no "
                              + "\"seconds\" or \"size_profile\"", code: "unsupported_param")
            }
            if let adapter {
                return .error(400, "params: \"loras\": \(adapter.name) (pi-H3) brings its own time grid; regenerating from "
                              + "latents takes no adapter", code: "unsupported_param")
            }
        } else if spec.denoise != nil {
            return .error(400, "params: \"denoise\" needs a \"latent\" part to regenerate from", code: "invalid_params")
        }
        if spec.latentOutput, let adapter, adapter.pixelHead {
            return .error(400, "params: \"output\": \"latent\" cannot be taken with \(adapter.name): its pixel head makes the "
                          + "picture from the last step itself, not from the latents, so decoding them would give another video",
                          code: "unsupported_param")
        }
        let hash = spec.requestHash(conditioning: submission.rows, adapter: adapter, initial: initial)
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
        if let refusal = externalStateRefusal() { return refusal }
        let request: GenerationRequest
        switch makeExternalRequest(spec, rows: submission.rows, adapter: adapter, initial: initial) {
        case .success(let made): request = made
        case .failure(let refusal): return refusal.response
        }

        let record = ExternalConditioningRecord(submission.rows, initial: initial, denoise: spec.denoise)
        let job = APIJob(id: UUID().uuidString, clientRequestID: clientID, requestHash: hash,
                         kind: spec.latentOutput ? APIJob.latentKind : "video",
                         projectPath: request.projectURL?.path, state: "accepted", message: nil, createdAt: Date(),
                         startedAt: nil, finishedAt: nil, outputs: [], cancelRequested: false, knownFiles: [],
                         externalConditioning: record)
        // A job still waiting to be closed (its 2 s idle) is closed first,
        // and its watcher stopped: this one follows its own generation.
        if let previous = apiJobs.activeID, apiJobs.job(previous)?.isFinished == false { finishJob(previous) }
        apiJobFinish?.cancel()
        apiJobWatch = nil
        guard apiJobs.addSaved(job) else {
            request.initialLatentFile.map { try? FileManager.default.removeItem(at: $0) }
            return .error(500, "the job could not be recorded (api-jobs.json); nothing was started", code: "job_not_recorded")
        }
        apiJobs.activeID = job.id
        var prepared = request
        prepared.jobID = job.id
        startPreparedRequest(prepared, seed: spec.seed)
        guard isGenerating else {
            request.initialLatentFile.map { try? FileManager.default.removeItem(at: $0) }
            apiJobs.update(job.id) { job in
                job.state = "failed"
                job.message = "the generation did not start"
                job.finishedAt = Date()
            }
            apiJobs.activeID = nil
            return .error(503, "the generation could not start", code: "engine_not_ready")
        }
        apiJobs.update(job.id) { job in
            job.state = "running"
            job.startedAt = Date()
        }
        var reply = apiJobs.job(job.id)?.json() ?? [:]
        reply["ok"] = true
        return .json(202, reply)
    }

    /// The adapter "loras" names, checked: a registered pi-H3 adapter whose
    /// file is there and has been read, with a step count it has a
    /// schedule for. nil without "loras". The library is not changed.
    func resolveExternalAdapter(_ spec: ExternalVideoSpec) -> Result<ExternalAdapter?, HTTPRefusal> {
        guard let name = spec.lora else { return .success(nil) }
        func refuse(_ status: Int, _ message: String, _ code: String) -> Result<ExternalAdapter?, HTTPRefusal> {
            .failure(HTTPRefusal(.error(status, "params: \(message)", code: code)))
        }
        guard let entry = library.loras.first(where: { $0.name == name }) else {
            return refuse(400, "\"loras\": unknown LoRA \(name) - see GET /api/loras", "unknown_lora")
        }
        guard modelFamily.can(.lora) else {
            return refuse(409, "the active model takes no LoRA", "unsupported_model")
        }
        guard FileManager.default.fileExists(atPath: entry.path) else {
            return refuse(409, "the file of LoRA \(name) is missing", "lora_missing")
        }
        guard let read = library.loraInfo(for: entry) else {
            return refuse(409, "LoRA \(name) is still being read; try again in a moment", "lora_not_ready")
        }
        guard case .success(let info) = read else {
            return refuse(400, "LoRA \(name) cannot be read as a MiniMax-H3 LoRA", "invalid_lora")
        }
        guard info.piH3 != .none else {
            return refuse(400, "\"loras\": \(name) is not a pi-H3 adapter; no other LoRA is taken with external conditioning yet",
                          "unsupported_param")
        }
        let adapterSteps = entry.recommendedSteps.flatMap { PiH3Rules.steps.contains($0) ? $0 : nil }
        let steps = spec.stepsGiven ? spec.steps : (adapterSteps ?? PiH3Rules.steps.last!)
        if let adapterSteps, steps != adapterSteps {
            return refuse(400, "\"steps\": \(name) (pi-H3) samples in \(adapterSteps) steps", "invalid_params")
        }
        if !PiH3Rules.steps.contains(steps) {
            return refuse(400, "\"steps\": \(name) (pi-H3) samples in 2 or 4 steps", "invalid_params")
        }
        let sampling = library.sampling(for: entry)
        return .success(ExternalAdapter(name: entry.name, path: entry.path, strength: entry.strength, steps: steps,
                                        pixelHead: info.piH3 == .pixels, renoise: sampling.renoise,
                                        audioShift: sampling.audioShift ?? 0))
    }

    /// Why nothing can start now - the checks the window's 生成 has, but for
    /// the prompt, the inputs and the text encoder - or nil.
    func externalStateRefusal() -> HTTPResponse? {
        if let closing = AppWork.closingMessage { return .error(503, closing, code: "unavailable") }
        guard engine != nil, case .ready = engineState else {
            return .error(503, "the model is not ready yet", code: "engine_not_ready")
        }
        func busy(_ message: String) -> HTTPResponse { .error(409, message, code: "busy") }
        if isGenerating { return busy("a generation is already running") }
        if isBuildingCache { return busy("the int8 cache is being built") }
        if isImportingVideo { return busy("a video is being imported") }
        if isUpscalingVideo { return busy("a video or picture is being enlarged") }
        if isJoiningChain { return busy("clips are being joined") }
        if isMovingProjectFiles { return busy("the project's files are being moved") }
        if textEncodeJobID != nil { return busy("a prompt is being encoded (POST /api/encode/text)") }
        if decodeJobID != nil { return busy("latents are being decoded (POST /api/decode)") }
        if encodeVideoJobID != nil { return busy("pictures are being encoded into latents (POST /api/encode/video)") }
        if let elsewhere = GPULease.heldElsewhereMessage() { return busy(elsewhere) }
        guard modelFamily == .h3 else {
            return .error(409, "external conditioning needs a plain MiniMax-H3 model; the active one is \(modelFamily.label)",
                          code: "unsupported_model")
        }
        return nil
    }

    /// The request for `spec`, made without the form: text only, the API's
    /// defaults for speed and compute (quality, all layers, default reuse,
    /// standard attention, the int8 cache where it can be used), no LoRA
    /// or the pi-H3 adapter (every step whole: no denoiser reuse), the
    /// project open now as where the video goes.
    func makeExternalRequest(_ spec: ExternalVideoSpec, rows: ExternalTextRows, adapter: ExternalAdapter? = nil,
                             initial: H3Latents? = nil) -> Result<GenerationRequest, HTTPRefusal> {
        let computeMode = defaultComputeMode
        let maxPixels = SizeProfile.customLimit(physicalMemory: ProcessInfo.processInfo.physicalMemory,
                                                tensorOps: supportsInt8Cache, computeMode: computeMode)
        // From latents (P2-4): their own size and length.
        let sizeProfile = initial.map { SizeProfile.custom(width: Int32($0.width), height: Int32($0.height), upscaled: false) }
            ?? spec.sizeProfile
        guard sizeProfile.isWithinCustomLimit(maxPixels: maxPixels) else {
            let what = initial == nil ? "\"size_profile\"" : "the latents' size"
            return .failure(HTTPRefusal(.error(400, "params: \(what) is larger than this Mac allows (\(maxPixels) pixels)",
                                               code: "too_large")))
        }
        // The request's "gguf_int8_stream", else the app's setting: this
        // request does not read the form.
        let streamChoice = spec.ggufInt8Stream ?? preferences.useGGUFInt8Stream
        if spec.ggufInt8Stream == true {
            if computeMode != .attentionCache {
                return .failure(HTTPRefusal(.error(400, "params: \"gguf_int8_stream\" needs the int8 cache compute mode, "
                                                   + "which this Mac does not use", code: "unsupported_param")))
            }
            if !ggufInt8StreamAvailable(usesReferences: false) {
                return .failure(HTTPRefusal(.error(400, "params: \"gguf_int8_stream\": the active model's FL2VA transformer "
                                                   + "is neither a Q4_K/Q8_0 GGUF nor a ComfyUI int8 safetensors",
                                                   code: "unsupported_param")))
            }
        }
        // Where its weights come from, by the rule the form uses
        // (WeightSourceRule): every layer, at most one pi-H3 adapter, no
        // 参照補正. Said here, before the job starts.
        let weightSource = weightSourceDecision(mode: computeMode, usesReferences: false,
                                                streamChoice: streamChoice,
                                                adapterCount: adapter == nil ? 0 : 1,
                                                allLayers: true, codecopsdCorrection: false)
        switch weightSource.problem {
        case .comfyWithAdapters?:
            // A ComfyUI int8 checkpoint streamed as stored takes no
            // adapter (h3_dit_setup.c refuses it).
            return .failure(HTTPRefusal(.error(spec.ggufInt8Stream == true ? 400 : 409,
                                               "the active model's ComfyUI int8 weights streamed without a cache file "
                                               + "(gguf_int8_stream) take no pi-H3 adapter; send \"gguf_int8_stream\": false "
                                               + "(its int8 cache file) or no \"loras\"",
                                               code: "unsupported_combination")))
        case .cacheMissing?:
            return .failure(HTTPRefusal(.error(409, "the int8 cache of the active model is missing; build it in H3cApp first",
                                               code: "attention_cache_missing")))
        case let problem?:
            return .failure(HTTPRefusal(.error(spec.ggufInt8Stream == true ? 400 : 409, problem.apiMessage,
                                               code: problem.apiCode)))
        case nil:
            break
        }
        let frames = initial?.frames ?? Int(h3AlignedFrameCount(seconds: Double(spec.seconds)))
        let seconds = initial.map { max(1, Int((Double($0.frames) / 24).rounded())) } ?? spec.seconds
        let dimensions = sizeProfile.dimensions
        // Every step whole from latents, as the Open-H3 regeneration runs.
        let reuse = adapter == nil && initial == nil ? defaultReuse.clamped(to: reuseRange) : 1
        let steps = adapter?.steps ?? spec.steps

        var params = H3GenerationParams()
        params.width = dimensions.width
        params.height = dimensions.height
        params.renderWidth = dimensions.renderWidth
        params.renderHeight = dimensions.renderHeight
        params.frames = Int32(frames)
        params.steps = Int32(steps)
        params.denoiseReuse = Int32(reuse)
        weightSource.apply(to: &params)
        params.keptModels = ModelResidency.kept(enabled: preferences.keepsModelsLoaded, computeMode: computeMode)
        params.adalnCurveDirectory = preferences.useAdaLNCurve && modelFamily.can(.adalnCurve)
            ? library.activeModel.map { modelCacheDirectory(path: $0.path, id: $0.id) } : nil
        params.ditLayers = Int32(defaultDitLayers)
        params.ditLayerOrder = DitLayerOrder.hyperflow.engineValue
        params.coreReuse = 1
        params.tokenReduction = false
        params.fastAttention = false
        params.solTau = nil
        params.videoHEVC = true
        params.videoQuality = Float(VideoQuality.saved.value)
        params.latentPreviewEvery = denoisePreviewActive
            ? DenoisePreviewRenderer.interval(steps: steps, reuse: reuse) : 0
        if let adapter {
            params.loras = [H3LoRAInput(path: adapter.path, strength: adapter.strength)]
            params.renoise = adapter.renoise
            params.audioSigmaShift = adapter.audioShift
        }
        params.externalText = H3ExternalText(values: rows.values, tags: rows.tags, rows: rows.rows,
                                             sourceProfile: rows.sourceProfile)
        params.latentOnly = spec.latentOutput

        // The engine's own plan, as the generation will make it: refused
        // here when it cannot run, instead of failing as a job.
        let plan = engine?.plan(prompt: "", params: params)
        guard let plan else {
            return .failure(HTTPRefusal(.error(400, "the generation cannot be planned with this conditioning", code: "plan_failed")))
        }
        if plan.verdict == .tooLarge {
            return .failure(HTTPRefusal(.error(400, "this Mac's memory is not enough for this size and length", code: "too_large")))
        }
        // The latents to start from, as the engine reads them; removed once
        // the generation has ended (or if it never starts).
        var initialLatentFile: URL?
        if let initial {
            let url = URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("H3cApp_initial_\(UUID().uuidString).h3lt")
            if case .failure(let error) = initial.writeLatentFile(to: url.path) {
                return .failure(HTTPRefusal(.error(500, "the latents could not be prepared: \(error.message)",
                                                   code: "latent_not_prepared")))
            }
            params.initialLatentPath = url.path
            params.denoise = Float(spec.denoise ?? 1)
            initialLatentFile = url
        }

        let projectURL = project?.url
        let draft = ProjectDraft(
            prompt: "", creationMethod: CreationMethod.text.rawValue,
            imageInputMode: ImageInputMode.firstLastFrame.rawValue, firstFrame: nil, lastFrame: nil, references: [],
            sizeProfile: sizeProfile.rawValue, seconds: seconds, steps: steps, denoiseReuse: reuse,
            computeMode: computeMode.rawValue, speedMode: SpeedMode.quality.rawValue, fastAttention: false,
            ditLayers: defaultDitLayers, seedFixed: spec.seed != nil, seed: spec.seed.map(String.init) ?? "",
            loras: adapter.map { [.init(path: $0.path, strength: $0.strength)] } ?? [])
        return .success(GenerationRequest(
            params: params,
            pixelHead: adapter?.pixelHead ?? false,
            prompt: "",
            creationMethod: .text,
            imageInputMode: nil,
            sizeProfile: sizeProfile,
            requestedSeconds: seconds,
            requestedFrames: frames,
            steps: steps,
            denoiseReuse: reuse,
            effectiveDenoiseReuse: reuse,
            ditLayers: defaultDitLayers,
            ditLayerOrder: .hyperflow,
            computeMode: computeMode,
            speedMode: .quality,
            loras: adapter.map { [$0.resolved] } ?? [],
            sampling: SamplingSettings(renoise: adapter?.renoise ?? false, audioShift: adapter?.audioShift ?? 0),
            referenceNames: [],
            deviceLine: deviceLine,
            shape: progressShape(sizeProfile: sizeProfile, frames: frames, steps: steps,
                                 reuse: reuse, plan: plan),
            projectURL: projectURL,
            draft: draft,
            externalConditioning: ExternalConditioningRecord(rows, initial: initial, denoise: spec.denoise),
            latentOutput: spec.latentOutput,
            initialLatentFile: initialLatentFile,
            model: loadedModelRecord))
    }

    /// The job's video, once it is saved (in the project, or the preview's
    /// file without one).
    func externalJobProduced(_ id: String, video url: URL) {
        apiJobs.update(id) { job in
            job.outputs = [.init(file: url.lastPathComponent, path: url.path, joinedClips: false)]
        }
    }

    /// The job's generation has ended: completed with its video, cancelled
    /// (by this window or the API), or failed with the reason.
    func externalJobEnded(_ id: String, succeeded: Bool, cancelled: Bool) {
        let error = errorMessage
        apiJobs.update(id) { job in
            guard !job.isFinished else { return }
            job.finishedAt = Date()
            if job.cancelRequested || cancelled {
                job.state = "cancelled"
            } else if succeeded, !job.outputs.isEmpty || job.latents != nil {
                job.state = "completed"
            } else {
                job.state = "failed"
                job.message = error ?? (succeeded ? "the video could not be saved" : "the generation stopped")
            }
        }
        if apiJobs.activeID == id { apiJobs.activeID = nil }
    }
}

extension GenerationViewModel {
    /// The registered pi-H3 adapters whose file has been read (GET
    /// /api/capabilities lists them for "loras").
    var externalPiH3AdapterNames: [String] {
        guard modelFamily.can(.lora) else { return [] }
        return library.loras.compactMap { entry in
            guard let info = try? library.loraInfo(for: entry)?.get(), info.piH3 != .none else { return nil }
            return entry.name
        }
    }

    /// GET /api/capabilities' "external_conditioning": what a client such
    /// as the ComfyUI node checks before it sends conditioning. A client
    /// that finds no such field does not send any.
    var externalConditioningCapabilities: [String: Any] {
        let limits = ExternalConditioningLimits()
        let width = ExternalTextRows.width
        let rows = ExternalTextRows.maxRows
        return [
            // Whether a request would be taken now as far as the model
            // goes; a running generation still gives 409 busy.
            "available": modelFamily == .h3,
            "model_families": ["h3"],
            "endpoint": "POST /api/generate",
            "content_type": "multipart/form-data",
            "requires_content_length": true,
            "parts": [
                "params": ["required": true, "content_types": ExternalConditioningLimits.paramsTypes.sorted(),
                           "max_bytes": limits.maxParamsBytes, "is": "a JSON object"] as [String: Any],
                "positive_conditioning": ["required": true,
                                          "content_types": ExternalConditioningLimits.conditioningTypes.sorted(),
                                          "max_bytes": limits.maxConditioningBytes, "is": "safetensors"] as [String: Any],
                // P2-4: latents to regenerate from, as POST /api/decode takes them.
                "latent": ["required": false, "content_types": LatentDecodeLimits.latentTypes.sorted(),
                           "max_bytes": limits.maxLatentBytes, "is": "safetensors (the latent format below)"] as [String: Any],
            ],
            "format": [
                "container": "safetensors",
                "metadata": ["format_version": [ExternalTextRows.formatVersion],
                             "target_space": [ExternalTextRows.targetSpace],
                             "source_profile": ExternalTextRows.sourceProfiles,
                             "modality": ["text"]],
                "tensors": ["embedding": ["dtype": "BF16", "shape": ["rows", width], "required": true] as [String: Any],
                            "tags": ["dtype": "U8", "shape": ["rows"], "values": [1], "required": false] as [String: Any]],
                "rows": [1, rows],
                "finite_values_only": true,
            ] as [String: Any],
            "max_body_bytes": limits.maxBodyBytes,
            "max_concurrent": limits.maxConcurrent,
            "idle_timeout_seconds": limits.idleTimeoutSeconds,
            "body_timeout_seconds": limits.bodyTimeoutSeconds,
            "inputs": ["text"],
            "negative": false,
            "cfg": false,
            // One pi-H3 adapter may be named in "loras" (params below).
            "loras": ["pi_h3_only": true, "max": 1],
            "validate": false,
            "params": [
                "kind": ["values": ["video"], "default": "video"] as [String: Any],
                "count": ["values": [1], "default": 1] as [String: Any],
                "seconds": ["min": secondsRange.lowerBound,
                            "max": secondsRange.upperBound, "default": ExternalVideoSpec().seconds],
                // The presets as "<shape>-<tier>[-x2]"; the older names
                // ("square", "landscapeNative", ...) and
                // "custom-<W>x<H>[-x2]" within this Mac's limit are taken too.
                "size_profile": ["default": "square-medium",
                                 "values": ExternalVideoSpec.presetNames,
                                 "also": ["older names", "custom-<W>x<H>[-x2]"]] as [String: Any],
                "steps": ["min": stepsRange.lowerBound,
                          "max": stepsRange.upperBound, "default": ExternalVideoSpec().steps],
                "seed": ["min": 0, "max": String(UInt64.max), "default": "random",
                         "as": "a number up to 2^53 or a decimal string"] as [String: Any],
                "client_request_id": ["max_length": 128, "duplicate_returns_same_job": true] as [String: Any],
                "loras": ["default": [String](), "max_items": 1,
                          "adapters": externalPiH3AdapterNames,
                          "is": "[] or [\"<a pi-H3 adapter's name in GET /api/loras>\"]: its entry's strength and sampling, "
                              + "every step whole; steps default to the adapter's own (2 or 4)"] as [String: Any],
                // int8 from the active model's own file in place of its
                // int8 cache file; omitted: the app's setting (詳細設定).
                "gguf_int8_stream": ["values": [true, false], "default": "the app's setting",
                                     "setting": preferences.useGGUFInt8Stream,
                                     "available": ggufInt8StreamAvailable(usesReferences: false),
                                     "source": int8StreamSourceName(usesReferences: false) as Any? ?? NSNull(),
                                     "experimental": true,
                                     "is": "true: no int8 cache file - each DiT block's int8 weights are made on the GPU "
                                         + "from the model's Q4_K/Q8_0 GGUF as it streams in (source \"gguf\": the same "
                                         + "values as the cache file), or a ComfyUI int8 (ConvRot) safetensors' int8 values "
                                         + "are used as stored (source \"comfy_int8\": not the cache's values, no pi-H3 "
                                         + "adapter); false: the cache file"] as [String: Any],
                // Phase 2: stop at the latents (no -x2 size, no pi-H3
                // adapter with a pixel head).
                "output": ["values": ["video", "latent"], "default": "video",
                           "latent": "the job's result is the latents as safetensors (GET /api/jobs/{job_id}/result), "
                               + "in the layout POST /api/decode takes; no video is made or kept",
                           "latent_refuses": ["-x2 sizes", "pi-H3 adapters with a pixel head"],
                           "latent_format": latentFormatCapabilities] as [String: Any],
                // P2-4: with a "latent" part, ComfyUI's KSampler denoise.
                "denoise": ["min_exclusive": 0, "max": 1, "default": 1, "needs": "a \"latent\" part",
                            "is": "how much of the latents' video is redrawn: steps are the steps run, the last steps + 1 "
                                + "sigmas of the model's schedule for floor(steps / denoise) steps; at 1 the video starts "
                                + "from noise",
                            "audio": "the latents' own audio is kept as it is (not redrawn)",
                            // All-zero audio (ComfyUI's empty latent) would decode to a hum.
                            "all_zero_audio": "silence",
                            "size_and_length": "the latents' own: send no seconds or size_profile",
                            "refuses": ["seconds", "size_profile", "loras (pi-H3 adapters)"],
                            "steps": "every step whole (no step reuse)"] as [String: Any],
            ] as [String: Any],
            "refused_params": ExternalVideoSpec.refusedKeys.keys.sorted(),
            // The settings the params do not name: as a JSON generation
            // that leaves them out.
            "fixed": ["compute_mode": "the API's default (its int8 cache file or gguf_int8_stream)", "dit_layers": "all", "attention": "standard",
                      "text_encoder": "none (the conditioning replaces it)"],
            "result": ["job": "GET /api/jobs/{job_id}", "states": ["running", "completed", "failed", "cancelled"],
                       "outputs": "outputs[].path: the MP4 in the project open in H3cApp (or a temporary folder)",
                       "progress": "progress.fraction (0 to 1) while running",
                       "file": "GET /api/jobs/{job_id}/result (the MP4 itself, for a client on another machine)",
                       "cancel": "POST /api/cancel {\"job_id\"}"] as [String: Any],
            // What is kept: never the rows themselves.
            "records": ["stores_conditioning": false, "keeps": ["sha256", "rows", "source_profile", "target_space",
                                                                "format_version"],
                        "stores_latents": false,
                        "keeps_of_latents": ["initial_latents (sha256, frames, width, height)", "denoise"]] as [String: Any],
        ]
    }
}
