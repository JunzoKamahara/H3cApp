import CryptoKit
import H3Engine
import Foundation

// POST /api/validate, POST /api/draft and GET /api/capabilities: for a
// helper (H3cApp Prompt Helper, docs/plans/PROMPT_PLAN.ja.md 10, H4) to check a
// video request before sending it, to put one into the form without
// generating, and to learn what this app and its models can be asked for.
// Both read the body with the same code as POST /api/generate
// (applyVideoGenerateBody); validate puts the form back afterwards, and
// draft puts it back when the body is refused, so neither changes anything
// by failing.

/// Everything applyVideoGenerateBody (and the lines before it in
/// handleGenerateRequest) can set, as it was.
struct GenerateFormSnapshot {
    let generationKind: GenerationKind
    let frameLatentsOverride: Bool?
    let prompt: String
    let sizeProfile: SizeProfile
    let chained: Bool
    let chainCustom: Bool
    let seconds: Int
    let chainClipLength: ChainClipLength
    let clipPrompts: [String]
    let clipReferences: [Bool]
    let customClips: [ChainClipSpec]
    let computeMode: ComputeMode
    let ggufInt8StreamOverride: Bool?
    let speedMode: SpeedMode
    let denoiseReuse: Int
    let ditLayers: Int
    let ditLayerOrder: DitLayerOrder
    let fastAttention: Bool
    let textEncoder: TextEncoderChoice
    let compressReferences: Bool
    let compressPikaReferences: Bool
    let correctReferences: Bool
    let solAttention: Bool
    let solStrength: SolStrength
    let seedFixed: Bool
    let seedText: String
    let creationMethod: CreationMethod
    let imageInputMode: ImageInputMode
    let firstFramePath: String?
    let lastFramePath: String?
    let referenceImages: [H3ReferenceInput]
    let continuation: ContinuationSource?
    let forcedAudioPath: String?
    let forcedAudioOffset: Double
    let fileNamedInputs: [String: URL]
    let steps: Int
    let samplingOverride: GenerationViewModel.SamplingOverride?
    let activePresetID: UUID?
    let loras: [LoRAEntry]
}

extension GenerationViewModel {
    func snapshotGenerateForm() -> GenerateFormSnapshot {
        GenerateFormSnapshot(
            generationKind: generationKind, frameLatentsOverride: frameLatentsOverride, prompt: prompt,
            sizeProfile: sizeProfile, chained: chained, chainCustom: chainCustom, seconds: seconds,
            chainClipLength: chainClipLength, clipPrompts: clipPrompts, clipReferences: clipReferences,
            customClips: customClips, computeMode: computeMode,
            ggufInt8StreamOverride: ggufInt8StreamOverride, speedMode: speedMode,
            denoiseReuse: denoiseReuse, ditLayers: ditLayers, ditLayerOrder: ditLayerOrder,
            fastAttention: fastAttention, textEncoder: textEncoder,
            compressReferences: compressReferences, compressPikaReferences: compressPikaReferences,
            correctReferences: correctReferences, solAttention: solAttention,
            solStrength: solStrength, seedFixed: seedFixed, seedText: seedText,
            creationMethod: creationMethod, imageInputMode: imageInputMode,
            firstFramePath: firstFramePath, lastFramePath: lastFramePath, referenceImages: referenceImages,
            continuation: continuation, forcedAudioPath: forcedAudioPath, forcedAudioOffset: forcedAudioOffset,
            fileNamedInputs: fileNamedInputs, steps: steps, samplingOverride: samplingOverride,
            activePresetID: activePresetID, loras: library.loras)
    }

    /// Puts the snapshot back. The LoRA list goes first: a Turbo LoRA's
    /// step count follows the stack (followTurboLoRASteps), so the steps
    /// are set last. seedFixed before seedText: switching seedFixed on
    /// fills seedText in.
    func restoreGenerateForm(_ saved: GenerateFormSnapshot) {
        library.restoreLoRAs(saved.loras)
        generationKind = saved.generationKind
        frameLatentsOverride = saved.frameLatentsOverride
        prompt = saved.prompt
        sizeProfile = saved.sizeProfile
        chained = saved.chained
        chainCustom = saved.chainCustom
        seconds = saved.seconds
        chainClipLength = saved.chainClipLength
        clipPrompts = saved.clipPrompts
        clipReferences = saved.clipReferences
        customClips = saved.customClips
        computeMode = saved.computeMode
        ggufInt8StreamOverride = saved.ggufInt8StreamOverride
        speedMode = saved.speedMode
        denoiseReuse = saved.denoiseReuse
        ditLayers = saved.ditLayers
        ditLayerOrder = saved.ditLayerOrder
        fastAttention = saved.fastAttention
        textEncoder = saved.textEncoder
        compressReferences = saved.compressReferences
        compressPikaReferences = saved.compressPikaReferences
        correctReferences = saved.correctReferences
        solAttention = saved.solAttention
        solStrength = saved.solStrength
        seedFixed = saved.seedFixed
        seedText = saved.seedText
        creationMethod = saved.creationMethod
        imageInputMode = saved.imageInputMode
        firstFramePath = saved.firstFramePath
        lastFramePath = saved.lastFramePath
        referenceImages = saved.referenceImages
        continuation = saved.continuation
        forcedAudioPath = saved.forcedAudioPath
        forcedAudioOffset = saved.forcedAudioOffset
        fileNamedInputs = saved.fileNamedInputs
        samplingOverride = saved.samplingOverride
        activePresetID = saved.activePresetID
        steps = saved.steps
    }

    /// A short hash of the video form as a project would save it (and of
    /// the LoRAs' own settings): what POST /api/draft's
    /// "expected_form_revision" is compared with.
    var formRevision: String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var data = (try? encoder.encode(currentDraft())) ?? Data()
        data.append((try? encoder.encode(library.loras)) ?? Data())
        return SHA256.hash(data: data).prefix(8).map { String(format: "%02x", $0) }.joined()
    }

    private func formJSON() -> Any {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(currentDraft()),
              let object = try? JSONSerialization.jsonObject(with: data) else { return NSNull() }
        return object
    }

    /// What a request that can run is better told: never in "problems", and
    /// "valid" does not depend on it.
    var requestWarnings: [[String: String]] {
        var warnings: [[String: String]] = []
        if pikaFlexLowResolution {
            warnings.append(["code": "pika_low_resolution",
                             "message": "480p or higher is recommended for Pika-H3-Flex. At lower resolutions the picture can be briefly disturbed."])
        }
        return warnings
    }

    private static func message(of response: HTTPResponse) -> String {
        ((try? JSONSerialization.jsonObject(with: response.body)) as? [String: Any])?["error"] as? String
            ?? String(decoding: response.body, as: UTF8.self)
    }

    /// POST /api/validate (draft false) and POST /api/draft (draft true).
    func handleValidateOrDraft(_ request: HTTPRequest, draft: Bool) -> HTTPResponse {
        guard var json = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any] else {
            return .error(400, "expected a JSON object body")
        }
        if let kind = json["kind"], (kind as? String) != "video" {
            return .error(400, "\(draft ? "draft" : "validate") takes a video request (\"kind\": \"video\" or none); images are not supported yet")
        }
        if json["from_form"] != nil {
            return .error(400, "\"from_form\" is for POST /api/generate")
        }
        let expected = json.removeValue(forKey: "expected_form_revision")
        if expected != nil && !(expected is String) {
            return .error(400, "\"expected_form_revision\" must be a string from GET /api/status")
        }
        var count = 1
        if let value = json["count"] {
            guard let number = (value as? NSNumber)?.intValue, batchCountRange.contains(number),
                  CFGetTypeID(value as CFTypeRef) != CFBooleanGetTypeID() else {
                return .error(400, "\"count\" must be an integer from \(batchCountRange.lowerBound) to \(batchCountRange.upperBound)")
            }
            count = number
        }
        if draft {
            guard !isGenerating else { return .error(409, "a generation is running; the form was not changed") }
            if let expected = expected as? String, expected != formRevision {
                return .error(409, "the form changed since revision \(expected) (now \(formRevision)); nothing was changed")
            }
        }

        let saved = snapshotGenerateForm()
        generationKind = .video
        frameLatentsOverride = nil
        if let value = json["frame_latents"] {
            guard let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
                restoreGenerateForm(saved)
                return .error(400, "\"frame_latents\" must be true or false")
            }
            frameLatentsOverride = number.boolValue
        }
        var override = SamplingOverride()
        if let refusal = applyVideoGenerateBody(json, override: &override) {
            restoreGenerateForm(saved)
            if draft { return refusal }
            return .json(200, ["valid": false, "status": refusal.status, "error": Self.message(of: refusal),
                               "form_revision": formRevision])
        }

        // What POST /api/generate would check next, and the form's own
        // checks (validationMessage: the prompt, the inputs, the text
        // encoder, a continuation, custom clips, LoRA files, pi-H3 steps...).
        var problems: [String] = []
        if let pending = pendingLoRARefusal() { problems.append(Self.message(of: pending)) }
        if let notReady = engineNotReadyRefusal() { problems.append(Self.message(of: notReady)) }
        if isGenerating { problems.append("a generation is running") }
        if let message = validationMessage { problems.append(message) }
        if isChained && project == nil {
            problems.append("a chained length needs an open project (POST /api/project/new or /api/project/open)")
        }
        if isChained && count != 1 { problems.append("a chained length makes one video; \"count\" must be 1") }
        if count > 1 && project == nil { problems.append("\"count\" above 1 needs an open project") }
        var memory: Any = "unchecked"
        if let plan = currentGenerationPlan {
            var entry: [String: Any] = ["verdict": "\(plan.verdict)", "peak_bytes": plan.peakBytes,
                                        "memory_bytes": plan.memoryBytes]
            // 参照を圧縮: the masks are not known yet, so these are the
            // uncompressed counts; needs_mask: too large as they are, but
            // the engine decides once the masks are in.
            if let codec = plan.codecopsd {
                entry["counts"] = "upper_bound"
                entry["needs_mask"] = codec.needsMask
                entry["reference_share"] = codec.pictureShare
                entry["limited_speedup"] = codec.limitedSpeedup
            }
            memory = entry
        }
        let normalized = formJSON()
        let warnings = requestWarnings

        if draft {
            samplingOverride = override.renoise == nil && override.audioShift == nil ? nil : override
            return .json(200, ["ok": true, "problems": problems, "form": normalized,
                               "form_revision": formRevision])
        }
        restoreGenerateForm(saved)
        return .json(200, ["valid": problems.isEmpty, "problems": problems, "warnings": warnings, "normalized": normalized,
                           "memory": memory, "form_revision": formRevision])
    }

    private func pikaFlexRegistered(_ model: PikaFlexRelease.Model) -> Bool {
        library.loras.contains { library.pikaFlexFile(for: $0).release?.model == model }
    }

    /// GET /api/capabilities: what this app and its models can be asked
    /// for, for a client that would otherwise guess (docs/plans/PROMPT_PLAN.ja.md 10).
    func capabilitiesResponse() -> HTTPResponse {
        let lightLimits: [String: Bool] = ["text_to_video": true, "first_last_frame": true,
                                           "image_references": true, "refmods": true,
                                           "video_audio_references": false, "continuation": false,
                                           "chained": false, "custom_clips": false, "forced_audio": false]
        let encoders: [[String: Any]] = TextEncoderChoice.allCases.map { choice in
            var item: [String: Any] = ["id": choice.rawValue, "ready": choice.isReady,
                                       "takes_images": choice.takesPictures]
            if choice == .standard {
                // "ready" is always true for H3's own; whether the active
                // video model actually has it is "available".
                item["available"] = modelHasOwnTextEncoder
                item["can"] = lightLimits.mapValues { _ in true }
            } else {
                item["available"] = choice.isReady
                item["can"] = lightLimits
            }
            return item
        }
        var steps: Any = ["min": stepsRange.lowerBound, "max": stepsRange.upperBound]
        if let choices = fixedSteps { steps = choices }
        let imageModel: Any = library.activeImageModel.map { model -> [String: Any] in
            ["name": model.name, "is_ph3": imageModelIsPH3, "light_text_encoders": !imageModelIsPH3]
        } ?? NSNull()
        let videoModel: Any = library.activeModel.map { model -> [String: Any] in
            ["name": model.name, "family": modelFamily.rawValue, "steps": steps,
             "has_standard_text_encoder": modelHasOwnTextEncoder]
        } ?? NSNull()
        return .json(200, [
            "api_version": 4,
            "app_version": Self.appVersion,
            "build": Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "dev",
            "endpoints": ["GET /api/capabilities", "POST /api/validate", "POST /api/draft",
                          "POST /api/generate", "POST /api/cancel", "GET /api/jobs", "GET /api/jobs/{id}", "GET /api/jobs/{id}/result",
                          "GET /api/status", "GET /api/project",
                          "GET /api/text-encoders", "GET /api/models", "GET /api/image-models",
                          "POST /api/uploads", "DELETE /api/uploads/{upload_id}",
                          "GET /api/cache", "POST /api/cache/clear", "POST /api/encode/text", "POST /api/decode",
                          "POST /api/encode/video"],
            // Images sent from another device (POST /api/uploads), named
            // as "ref" ("upload:<upload_id>") in the fields under "fields".
            "uploads": uploadCapabilities,
            // Issue #19: text conditioning made elsewhere (ComfyUI), sent
            // to POST /api/generate as multipart/form-data.
            "external_conditioning": externalConditioningCapabilities,
            // Issue #19 Phase 1b: H3's own text encoder alone, giving the
            // rows "external_conditioning" takes back.
            "text_encode": textEncodeCapabilities,
            // Issue #19 Phase 2: latents (from "output": "latent", or
            // ComfyUI's) decoded by the active model's VAEs.
            "decode": decodeCapabilities,
            "encode_video": encodeVideoCapabilities,
            // What the engine keeps between generations (not GPU memory in
            // use), and freeing it while nothing runs.
            "cache": ["info": "GET /api/cache", "clear": "POST /api/cache/clear", "gpu_memory": false,
                      "clear_while_generating": false,
                      "items": ["conditioning", "refined_text", "adaln", "prepared_dit", "video_decoder"],
                      "keeps": ["models", "loras", "uploads", "int8 cache file"],
                      // 全体設定 > 生成 > 常駐: whether the prepared DiT and the
                      // video decoder stay loaded between generations.
                      "keep_models_loaded": Self.residencyJSON(enabled: AppPreferences.shared.keepsModelsLoaded,
                                                               computeMode: defaultComputeMode)] as [String: Any],
            "validate": ["kinds": ["video"], "changes_nothing": true],
            "draft": ["kinds": ["video"], "starts_generation": false, "revision_field": "expected_form_revision"],
            "jobs": ["client_request_id": true, "duplicate_returns_same_job": true,
                     "cancel_by_job_id": true, "kept": APIJobStore.limit,
                     "states": ["accepted", "running", "completed", "failed", "cancelled", "interrupted"]],
            "video": ["seconds": ["single": [1, 15], "chained": [chainedSecondsRange.lowerBound,
                                                                 chainedSecondsRange.upperBound]],
                      "custom_clip_seconds": [ChainClipSpec.secondsRange.lowerBound,
                                              ChainClipSpec.secondsRange.upperBound],
                      "steps": steps, "count": [batchCountRange.lowerBound, batchCountRange.upperBound],
                      // A custom size_profile's generated canvas: this Mac's
                      // limit in the current compute mode (customMaxPixels)
                      // and the sides.
                      "custom_size": ["max_pixels": customMaxPixels,
                                      "side": [Int(SizeProfile.customCanvasSideRange.lowerBound),
                                               Int(SizeProfile.customCanvasSideRange.upperBound)]],
                      // "gguf_int8_stream": int8 from the active model's
                      // own file in place of its int8 cache file - the
                      // app's setting (詳細設定), which transformer can
                      // and how ("gguf", "comfy_int8" or null).
                      "gguf_int8_stream": [
                        "setting": preferences.useGGUFInt8Stream,
                        "fl2va": ggufInt8StreamAvailable(usesReferences: false),
                        "ref2va": ggufInt8StreamAvailable(usesReferences: true),
                        "fl2va_source": int8StreamSourceName(usesReferences: false) as Any? ?? NSNull(),
                        "ref2va_source": int8StreamSourceName(usesReferences: true) as Any? ?? NSNull(),
                        "needs": ["compute_mode attentionCache", "dit_layers 50", "no LoRA with comfy_int8",
                                  "no Open-H3 with comfy_int8", "no codecopsd_correction with gguf"],
                        "experimental": true] as [String: Any]],
            "video_model": videoModel,
            "image_model": imageModel,
            "text_encoders": encoders,
            // Pika-H3-Flex: asked for by naming its LoRA in "loras" (GET
            // /api/loras, "pika_flex"); there is no setting without it.
            "pika_flex": [
                "available": modelFamily == .h3,
                // Of the FL2VA adapter; each one's under "models".
                "registered": pikaFlexRegistered(.fl2va),
                "steps": PikaFlexRules.steps,
                "needs": ["the adapter for the inputs (\"models\") alone in loras, at strength 1"],
                "inputs": ["text", "first_frame_path", "first_frame_path and last_frame_path", "reference_paths"],
                "models": [
                    "fl2va": ["registered": pikaFlexRegistered(.fl2va),
                              "inputs": ["text", "first_frame_path", "first_frame_path and last_frame_path"]] as [String: Any],
                    "ref2va": ["registered": pikaFlexRegistered(.ref2va), "inputs": ["reference_paths"],
                               "references": ["kinds": ["image", "video", "audio"], "min": 1,
                                              "max": ["image": PikaFlexRules.maxReferences,
                                                      "video": PikaFlexRules.maxReferenceVideos,
                                                      // Audio files and videos with "sound": true together.
                                                      "audio": PikaFlexRules.maxReferenceSounds,
                                                      "files": PikaFlexRules.maxReferenceFiles],
                                              // Each video, and all of them together at most the second.
                                              "video_seconds": [PikaFlexRules.referenceVideoSeconds.lowerBound,
                                                                PikaFlexRules.referenceVideoSeconds.upperBound],
                                              "audio_seconds": [PikaFlexRules.referenceVideoSeconds.lowerBound,
                                                                PikaFlexRules.referenceVideoSeconds.upperBound],
                                              // Chosen per video: {"path", "sound": true}.
                                              "video_sound": true] as [String: Any]] as [String: Any],
                ] as [String: Any],
                "excludes": ["refmod references", "chained lengths", "continue_from", "forced_audio_path",
                             "other loras", "speed_mode", "reuse", "dit_layers below 50", "hyperflow"],
                // 参照を圧縮 with the Ref2VA adapter, not FL2VA ("codecopsd").
                "codecopsd": ["ref2va": true, "fl2va": false],
            ],
            // "codecopsd": true (参照を圧縮, experimental): in-process masks
            // of the reference pictures and videos. The adapter (参照補正,
            // "codecopsd_correction": true) only with Pika-H3-Flex's Ref2VA
            // adapter, from its own optional file; nothing else needs it.
            "codecopsd": [
                "available": modelFamily == .h3,
                "profile_version": Int(H3CodecOPSDProfile.version),
                "mask_algorithm": "native-v1",
                "adapter": false,
                "correction": [
                    "field": "codecopsd_correction",
                    "with": ["pika_flex ref2va"],
                    "needs": ["codecopsd true", "attention other than fast"],
                    "model": CodecOPSDCorrectionRelease.repo,
                    "bytes": CodecOPSDCorrectionRelease.bytes,
                    "sha256": CodecOPSDCorrectionRelease.sha256,
                    "required": false,
                    "state": CodecOPSDCorrection.shared.state.apiName,
                    "strength": 1,
                ] as [String: Any],
                "needs": ["reference_paths with a picture or video"],
                // An image edit ("kind": "image" with "references"):
                // MiniMax H3 Image, not P-H3-Image.
                "image_edits": true,
                "excludes": ["refmod references", "continue_from", "chained lengths", "hyperflow",
                             "sol_attention", "speed_mode fastest", "dit_layers below 50"],
            ],
        ])
    }
}
