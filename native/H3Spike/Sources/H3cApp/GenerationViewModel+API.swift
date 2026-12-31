import AppKit
import Foundation
import H3Engine

/// The local automation API this app exposes while it's running - the
/// direct replacement for the old Python gui/server.py, which this app no
/// longer ships (removed along with the Python dependency it needed). The
/// difference in shape isn't incidental: gui/server.py had to accept
/// browser file uploads because its client was a browser; a script driving
/// this API runs on the same Mac, so it can just pass filesystem paths.
///
/// POST /api/generate fully replaces the current draft from its JSON body
/// (same fields the form itself edits) and, if valid, starts a job exactly
/// as pressing the window's generate button would - there is only ever one job at a time,
/// shared with the UI, so a request while one is already running gets 409.
/// GET /api/status polls progress. GET /api/result/video streams the
/// current result until the next generate() call deletes it.
///
/// H3_API_PORT is for a copy under test that runs next to the installed app
/// (tools/perf/app_status.sh --port).
let h3APIPort: UInt16 = ProcessInfo.processInfo.environment["H3_API_PORT"]
    .flatMap { UInt16($0) }.flatMap { $0 >= 1024 ? $0 : nil } ?? 8420

/// Where the running server's API token is kept (mode 0600, see APIToken):
/// every request must send it as `Authorization: Bearer <token>`.
let h3APITokenPath = h3AppSupportDirectory + "/api-token"

extension GenerationValidationIssue {
    var apiResponse: HTTPResponse {
        switch self {
        case .busy(let message): return .error(409, message, code: "busy")
        case .other(let message): return .error(409, message)
        }
    }
}

extension OpenH3Refusal {
    var apiResponse: HTTPResponse {
        switch self {
        case .input(let reason): return .error(400, reason)
        case .model(let reason): return .error(409, reason)
        case .weights(let problem): return .error(409, problem.message, code: problem.apiCode)
        }
    }
}

extension GenerationViewModel {
    /// The 400 for a "scale" this video can't take with this upscaler.
    private func upscaleScaleError(_ name: String, _ factor: UpscaleFactor, _ choices: UpscaleChoices) -> String {
        guard let range = choices.range else { return "\(name) can't be enlarged by \(choices.upscaler.rawValue)" }
        return "\(name) can't be enlarged \(factor.suffix) by \(choices.upscaler.rawValue): "
            + "it takes \(UpscaleFactor.text(range.lowerBound)) to \(UpscaleFactor.text(range.upperBound))"
    }

    func handleAPIRequest(_ request: HTTPRequest) async -> HTTPResponse {
        // 作業中の保護: while the app gets ready to update and restart,
        // nothing new starts or changes; reading and cancelling still work.
        if request.method == "POST", AppWork.shared.isClosingForUpdate,
           !["/api/cancel", "/api/upscale/cancel", "/api/validate",
             "/api/image-models/setup/cancel"].contains(request.path) {
            return .error(503, "H3cApp is getting ready to update and restart; try again once it has restarted")
        }
        if request.method == "GET", request.path == "/api/jobs" || request.path.hasPrefix("/api/jobs/") {
            return handleJobsRequest(request)
        }
        // Images sent with POST /api/uploads (read on the connection's own
        // thread, HTTPUploadReceiver.swift) are deleted here.
        if request.method == "DELETE", request.path.hasPrefix("/api/uploads/") {
            return handleUploadDelete(request)
        }
        // No request names a file in the uploads folders by path - its body
        // and query, every field and list, whatever the endpoint
        // (ProtectedPaths.swift): uploads are "upload:<id>".
        if let refusal = ProtectedPaths.refusal(for: request, protecting: uploadStore.protectedFolders) {
            return refusal
        }
        if request.method == "POST", ["/api/validate", "/api/draft", "/api/generate"].contains(request.path),
           let refusal = await prepareLoRAHeaders(request) {
            return refusal
        }
        switch (request.method, request.path) {
        case ("GET", "/api/status"):
            return replacingUploadPaths(in: statusResponse())
        case ("POST", "/api/validate"):
            return await handleValidateOrDraftWithUploads(request, draft: false)
        case ("POST", "/api/draft"):
            return await handleValidateOrDraftWithUploads(request, draft: true)
        case ("GET", "/api/capabilities"):
            return capabilitiesResponse()
        case ("POST", "/api/generate"):
            return await handleGenerateWithUploads(request)
        case ("POST", "/api/encode/text"):
            return handleTextEncodeRequest(request)
        case ("POST", "/api/decode"):
            // Taken as multipart/form-data before it gets here
            // (LatentDecodeEndpoint).
            return .error(415, "POST /api/decode takes multipart/form-data: a \"latent\" part (safetensors) and an "
                          + "optional \"params\" part (JSON)", code: "unsupported_media_type")
        case ("POST", "/api/encode/video"):
            // Taken as multipart/form-data before it gets here (MediaEncodeEndpoint).
            return .error(415, "POST /api/encode/video takes multipart/form-data: a \"media\" part (a video or an image) "
                          + "or a \"frames\" part (safetensors), and an optional \"params\" part (JSON)",
                          code: "unsupported_media_type")
        case ("POST", "/api/cancel"):
            return handleCancelRequest(request)
        case ("GET", "/api/cache"):
            return await handleCacheRequest()
        case ("POST", "/api/cache/clear"):
            return await handleCacheClearRequest()
        case ("POST", "/api/window/show"):
            // {"panel": "advanced_settings" | "model_manager" | "none",
            //  "section"?: 詳細設定's tab - "basic", "speed", "lora" - or
            //  モデル管理's section - "models", "images", "loras", "refmods",
            //  "upscalers"}: puts that sheet up over this window, or takes
            // the sheets down.
            let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
            guard let name = json["panel"] as? String, let panel = WindowPanel(rawValue: name) else {
                return .error(400, "\"panel\" must be \"advanced_settings\", \"model_manager\", \"text_encoder_setup\", \"model_download\" or \"none\"")
            }
            if panel == .textEncoderSetup, let section = json["section"] as? String,
               TextEncoderChoice(rawValue: section).map({ $0 == .standard }) ?? true {
                return .error(400, "for \"text_encoder_setup\", \"section\" must be a light text encoder of GET /api/text-encoders")
            }
            if panel == .modelDownload, let section = json["section"] as? String,
               TextEncoderChoice(rawValue: section).map({ $0 == .standard }) ?? true {
                return .error(400, "for \"model_download\", \"section\" must be a light text encoder of GET /api/text-encoders (the wizard then opens without the standard text encoder)")
            }
            if panel == .advancedSettings, let section = json["section"] as? String,
               AdvancedSettingsTab(rawValue: section) == nil {
                return .error(400, "for \"advanced_settings\", \"section\" must be \"basic\", \"speed\" or \"lora\"")
            }
            showPanel(panel, json["section"] as? String)
            return .json(200, ["ok": true])
        case ("POST", "/api/upscale-file"):
            // 動画ファイルを2倍に拡大: {"path", "output", "upscaler"?} writes
            // the video at "path" enlarged 2x to "output" (an .mp4 path).
            // Answers at once; GET /api/project reports upscaling_video and
            // upscale_progress, and its message when done.
            // Any web page can send this POST blind (a text/plain form or
            // no-cors fetch needs no preflight) and it replaces whatever file
            // "output" names, so a browser request from another site - a
            // foreign Origin (or "null"), or Sec-Fetch-Site cross-site or
            // same-site - is refused before any file is looked at. Scripts
            // and curl send neither header.
            let origin = request.headers["origin"]?.lowercased()
            let site = request.headers["sec-fetch-site"]?.lowercased()
            guard origin == nil || origin == "http://127.0.0.1:\(h3APIPort)" || origin == "http://localhost:\(h3APIPort)",
                  site != "cross-site", site != "same-site" else {
                var refused = HTTPResponse.error(403, "requests from web pages on other origins are not accepted")
                refused.statusText = "Forbidden"
                return refused
            }
            let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
            guard let path = json["path"] as? String, FileManager.default.fileExists(atPath: path) else {
                return .error(400, "\"path\" must name an existing video file")
            }
            guard let output = json["output"] as? String, output.lowercased().hasSuffix(".mp4") else {
                return .error(400, "\"output\" must be an .mp4 path")
            }
            guard !isUpscalingVideo else { return .error(409, "a video is already being enlarged") }
            guard !VideoUpscale.isSameFile(URL(fileURLWithPath: path), URL(fileURLWithPath: output)) else {
                return .error(400, "\"output\" is the input video itself")
            }
            var upscaler = VideoUpscaler.standard
            if let raw = json["upscaler"] {
                guard let name = raw as? String, let chosen = VideoUpscaler(rawValue: name), chosen.isAvailable else {
                    return .error(400, "\"upscaler\" must be one of: " + VideoUpscaler.allCases.filter(\.isAvailable).map(\.rawValue).joined(separator: ", "))
                }
                upscaler = chosen
            }
            if let reason = upscaleBlockedReason(upscaler) { return .error(409, reason) }
            var factor = UpscaleFactor.two
            if let raw = json["scale"] {
                guard let number = raw as? NSNumber, let chosen = UpscaleFactor(rawValue: number.doubleValue) else {
                    return .error(400, "\"scale\" must be a number from \(UpscaleFactor.text(UpscaleFactor.minimum)) to \(UpscaleFactor.text(UpscaleFactor.maximum))")
                }
                factor = chosen
            }
            let source = URL(fileURLWithPath: path)
            do {
                let size = try await VideoUpscale.frameSize(of: source)
                let choices = UpscaleChoices(upscaler: upscaler, width: size.width, height: size.height)
                guard choices.allows(factor) else {
                    return .error(400, upscaleScaleError(source.lastPathComponent, factor, choices))
                }
            } catch {
                return .error(400, "cannot read \(source.lastPathComponent): \(error.localizedDescription)")
            }
            Task { await upscaleVideoFile(source, to: URL(fileURLWithPath: output), upscaler: upscaler, factor: factor) }
            return .json(202, ["ok": true, "output": output])
        case ("POST", "/api/upscale/cancel"):
            guard isUpscalingVideo else { return .error(409, "no video is being enlarged") }
            cancelUpscale()
            return .json(200, ["ok": true])
        case ("GET", "/api/result/video"):
            return resultVideoResponse()
        case ("GET", "/api/result/image"):
            // The project image in the preview, as PNG.
            guard let image = displayedImage else { return .error(404, "no image is shown") }
            return .file(atPath: image.url.path, contentType: "image/png")
        case ("GET", "/api/preview"):
            // 途中の様子 as PNG: the latest picture of the running generation.
            guard let image = denoisePreviewImage,
                  let png = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]) else {
                return .error(404, "no denoise preview yet (turn it on with POST /api/preview/settings)")
            }
            return HTTPResponse(status: 200, headers: ["Content-Type": "image/png"], body: png)
        case ("POST", "/api/preview/settings"):
            // {"enabled": bool} - 全体設定 > 生成's 途中の様子; turning it on
            // downloads the decoder (22.7 MB) when it is not there yet.
            let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
            guard let enabled = json["enabled"] as? Bool else { return .error(400, "\"enabled\" must be true or false") }
            preferences.setShowDenoisePreview(enabled)
            return .json(200, denoisePreviewStatus)
        case ("GET", "/api/models"):
            return .json(200, library.models.map {
                ["id": $0.id.uuidString, "name": $0.name, "path": $0.path, "active": $0.id == library.activeModelID]
            })
        case ("POST", "/api/models/import"):
            return await handleModelImport(request)
        case ("GET", "/api/models/detail"):
            // Model Management's 詳細 as JSON (?id=<model id>).
            guard let id = request.query["id"].flatMap(UUID.init(uuidString:)),
                  let entry = library.models.first(where: { $0.id == id }) else {
                return .error(400, "\"id\" must be a model id from GET /api/models")
            }
            let path = entry.path
            let detail = await Task.detached { ModelDetail.inspect(path: path, id: id) }.value
            let family = await Task.detached { H3ModelFamily.detect(modelDirectory: path) }.value
            return .json(200, ["name": entry.name, "path": path, "total_bytes": detail.totalBytes,
                               "family": family.rawValue,
                               "steps": family.stepChoices.isEmpty
                                   ? ["min": stepsRange.lowerBound, "max": stepsRange.upperBound]
                                   : family.stepChoices as Any,
                               "sections": detail.sections.map { section in
                                   ["title": section.title, "note": section.note ?? NSNull(),
                                    "rows": section.rows.map { row in
                                        ["title": row.title, "status": "\(row.status)", "lines": row.lines] as [String: Any]
                                    }] as [String: Any]
                               }])
        case ("GET", "/api/models/import/downloads"):
            // What the import wizard would offer to download for a part
            // (?kind=dit|ref2va|textEncoder|vision|shared); lists only.
            // Listing fetches and parses file headers from `repo`, and any
            // web page can send this GET blind (<img>, no-cors fetch), so
            // browser requests from other sites are refused.
            guard !isFromAnotherSite(request) else {
                var refused = HTTPResponse.error(403, "requests from web pages on other origins are not accepted")
                refused.statusText = "Forbidden"
                return refused
            }
            guard let kind = request.query["kind"].flatMap(ImportDownloadKind.init(rawValue:)) else {
                return .error(400, "\"kind\" must be one of dit, ref2va, textEncoder, vision, shared")
            }
            do {
                let repo = request.query["repo"] ?? kind.savedRepo
                let choices = try await ImportDownloadChoice.list(kind, repo: repo)
                return .json(200, ["repo": repo, "destination": kind.destination,
                                   "choices": choices.map {
                                       ["title": $0.title, "files": $0.entries.count, "bytes": $0.bytes,
                                        "verified": $0.verified,
                                        "unsupported": $0.unsupported ?? NSNull()] as [String: Any]
                                   }])
            } catch {
                return .error(502, error.localizedDescription)
            }
        case ("POST", "/api/models/remove"):
            // Unregisters a model and deletes its generation caches.
            let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
            guard !isGenerating else { return .error(409, "a generation is running") }
            guard let text = json["id"] as? String, let id = UUID(uuidString: text),
                  let entry = library.models.first(where: { $0.id == id }) else {
                return .error(400, "\"id\" must be a model id from GET /api/models")
            }
            // "delete_files": true also moves the model's files to the Trash,
            // like Model Management's 削除… ("dry_run": true only reports
            // what would go and the space it frees). Only a folder holding
            // FL2VA weights goes: a request has no confirmation to show.
            // One the user is not known to have registered (POST
            // /api/models/add did, or it was saved before that was noted)
            // goes only when the app made it, since a request may have
            // chosen it and can make those weights. The model's generation
            // caches are always deleted.
            let others = library.models.filter { $0.id != id }.map { (path: $0.path, id: $0.id) }
            let path = entry.path, files = json["delete_files"] as? Bool == true
            let userRegistered = entry.addedThroughAPI == false
            let plan = await Task.detached {
                ModelRemovalPlan.make(modelPath: path, id: id, others: others, includeFiles: files,
                                      requireWeights: true, requireMadeByApp: !userRegistered)
            }.value
            let report: [String: Any] = [
                "targets": plan.targets.map { ["path": $0.path, "label": $0.label, "bytes": $0.bytes] },
                "caches": plan.caches.map { ["path": $0.path, "label": $0.label, "bytes": $0.bytes] },
                "freed_bytes": plan.freedBytes, "cache_bytes": plan.cacheBytes,
                "shared_bytes": plan.sharedBytes, "shared_files": plan.sharedFiles, "refused": plan.refused,
                // The image models reading this model's text encoder in
                // place: with its files gone they read "next"'s (another
                // video model's folder), or nothing (null).
                "text_encoder_dependents": (files ? SharedTextEncoder.dependents(
                    onVideoModel: path, imageModels: library.imageModels.map { (name: $0.name, path: $0.path) },
                    videoModelPaths: library.models.map(\.path)) : []).map { dependent -> [String: Any] in
                    ["name": dependent.name, "path": dependent.directory,
                     "next": dependent.next.map { $0 as Any } ?? NSNull(),
                     // "next" holds the same encoder (the pictures stay);
                     // or the others hold a different one, and it makes
                     // nothing until one is chosen.
                     "same_encoder": dependent.sameEncoder, "needs_choice": dependent.needsChoice]
                }]
            if json["dry_run"] as? Bool == true { return .json(200, report) }
            guard id != library.activeModelID else { return .error(409, "that model is in use") }
            // Not from under an image being generated in any window that
            // reads this model's text encoder; and from here on nothing
            // new reads it.
            if files, let problem = SharedTextEncoder.removalProblem(
                videoModel: path, imageModels: library.imageModels.map { (name: $0.name, path: $0.path) },
                videoModelPaths: library.models.map(\.path)) {
                return .error(409, problem)
            }
            library.removeModel(id: id)
            if files { SharedTextEncoder.beginRemoval(ofVideoModel: path) }
            let failed = await Task.detached { plan.execute() }.value
            if files { SharedTextEncoder.endRemoval(ofVideoModel: path) }
            return .json(200, report.merging(["ok": failed.isEmpty, "failed": failed]) { $1 })
        case ("POST", "/api/models/add_ref2va"):
            return await handleAddRef2VA(request)
        case ("POST", "/api/models/add"):
            // Registers a model folder, like Model Management's フォルダを追加….
            let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
            guard let path = json["path"] as? String, FileManager.default.fileExists(atPath: path + "/FL2VA") else {
                return .error(400, "\"path\" must be a folder holding FL2VA")
            }
            library.addModel(path: path, name: json["name"] as? String, throughAPI: true)
            return .json(200, ["id": library.models.first { $0.path == path }?.id.uuidString ?? ""])
        case ("POST", "/api/models/select"):
            let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
            guard !isGenerating else { return .error(409, "a generation is running") }
            guard let text = json["id"] as? String, let id = UUID(uuidString: text),
                  library.models.contains(where: { $0.id == id }) else {
                return .error(400, "\"id\" must be a model id from GET /api/models")
            }
            switchModel(to: id)
            return .json(200, ["ok": true])
        case ("GET", "/api/project"):
            return projectResponse()
        case ("POST", "/api/project/import-video"):
            return handleProjectRequest(request)
        case ("GET", "/api/image-models"), ("POST", "/api/image-models/add"),
             ("POST", "/api/image-models/setup"), ("POST", "/api/image-models/setup/cancel"),
             ("POST", "/api/image-models/share-text-encoder"):
            return handleImageModelsRequest(request)
        case ("POST", "/api/project/import-image"), ("POST", "/api/project/show-image"),
             ("POST", "/api/project/use-image"), ("POST", "/api/project/delete-image"),
             ("POST", "/api/project/upscale-image"),
             ("POST", "/api/kind"):
            return handleImageRequest(request)
        case ("POST", "/api/project/new"), ("POST", "/api/project/open"), ("POST", "/api/project/close"),
            ("POST", "/api/project/upscale-video"),
            ("POST", "/api/upscale-file"),
            ("POST", "/api/upscale/cancel"),
             ("POST", "/api/project/restore"), ("POST", "/api/project/use-as-reference"),
             ("POST", "/api/project/delete-video"):
            return handleProjectRequest(request)
        case ("POST", "/api/project/join"):
            return await handleJoinRequest(request)
        case ("POST", "/api/project/save"), ("POST", "/api/project/move-video"),
             ("POST", "/api/project/move-image"):
            return await handleProjectFilesRequest(request)
        case ("GET", "/api/upscalers"):
            // The enlargement methods: which can be chosen now and why not
            // (not on this Mac, or its model not installed), and for
            // SwiftVR where its model goes and how far it is set up.
            return .json(200, VideoUpscaler.allCases.map { upscaler -> [String: Any] in
                var item: [String: Any] = ["id": upscaler.rawValue, "label": upscaler.label,
                                           "available": upscaler.isAvailable]
                if let reason = upscaler.unavailableReason { item["reason"] = reason }
                if let reason = upscaleBlockedReason(upscaler) { item["busy_reason"] = reason }
                // "scale" takes any number in hundredths up to this; a given
                // video may stop earlier (a side, the GPU's memory, the canvas).
                item["min_scale"] = upscaler.factorFloor
                item["max_scale"] = upscaler.factorCeiling
                // Its model (where it goes, how far it is set up, the pinned
                // revision and whether the files were checked against it),
                // then what the method itself adds.
                if let model = upscaler.model { item.merge(model.apiFields) { _, new in new } }
                item.merge(upscaler.method.apiFields) { _, new in new }
                return item
            })
        case ("GET", "/api/text-encoders"):
            // The text encoders a video can be made with: H3's own
            // ("standard") and the light ones (text to video only), with
            // what each downloads and whether it is here and checked.
            return .json(200, ["text_encoders": TextEncoderSetup.apiList(current: textEncoder),
                               "selected": textEncoder.rawValue,
                               "directory": TextEncoderComponent.root,
                               "setup": TextEncoderSetup.shared.phase.apiText,
                               "setup_id": TextEncoderSetup.shared.choice?.rawValue as Any,
                               "license_accepted": TextEncoderSetup.licenseAcceptedAt != nil,
                               "license_notice": "Every file is declared Apache-2.0 by its model card; the Qwen models are kept as published. Videos made with them remain under MiniMax H3's license."])
        case ("POST", "/api/text-encoders/setup"):
            // {"id": a light text encoder, "confirm_license": true}: lists
            // its pinned revisions, downloads what is missing and checks
            // the files' SHA-256 (the sheet's button).
            let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
            guard let id = json["id"] as? String, let choice = TextEncoderChoice(rawValue: id), choice != .standard else {
                return .error(400, "\"id\" must be one of " + TextEncoderChoice.allCases.filter { $0 != .standard }.map { "\"\($0.rawValue)\"" }.joined(separator: ", "))
            }
            guard (json["confirm_license"] as? Bool) == true else {
                return .error(400, "confirm_license must be true: the license notice (GET /api/text-encoders) was read")
            }
            guard !TextEncoderSetup.shared.isBusy else { return .error(409, "a text encoder is being set up") }
            TextEncoderSetup.shared.start(choice)
            return .json(200, ["ok": true, "setup": TextEncoderSetup.shared.phase.apiText])
        case ("POST", "/api/upscalers/openH3/setup"):
            // Lists the pinned revision, downloads what is missing, checks
            // the files' SHA-256 against it, extracts the refiner (ranks
            // 0-383, BF16) and deletes the merged file. The caller confirms
            // the license notice.
            let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
            guard (json["confirm_license"] as? Bool) == true else {
                return .error(400, "confirm_license must be true: the Open-H3 license notice (GET /api/upscalers) was read")
            }
            guard !OpenH3Setup.shared.isBusy else { return .error(409, "the Open-H3 model is being set up") }
            OpenH3Setup.shared.start()
            return .json(200, ["ok": true, "setup": OpenH3Setup.shared.phase.apiText])
        case ("POST", "/api/upscalers/seedVR2/setup"):
            // Lists the pinned revision, downloads what is missing and checks
            // the files' SHA-256 against it (no conversion). The caller
            // confirms the license notice.
            let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
            guard (json["confirm_license"] as? Bool) == true else {
                return .error(400, "confirm_license must be true: the SeedVR2 license notice (GET /api/upscalers) was read")
            }
            guard !SeedVR2Setup.shared.isBusy else { return .error(409, "the SeedVR2 model is being set up") }
            SeedVR2Setup.shared.start()
            return .json(200, ["ok": true, "setup": SeedVR2Setup.shared.phase.apiText])
        case ("POST", "/api/upscalers/swiftVR/setup"):
            // The same chain as the sheet's button: list the pinned
            // revision, download what is missing, check the files' SHA-256
            // against it, convert for this Mac. The caller confirms the
            // license notice (what the sheet's checkbox records).
            let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
            guard (json["confirm_license"] as? Bool) == true else {
                return .error(400, "confirm_license must be true: the SwiftVR license notice (GET /api/upscalers) was read")
            }
            guard !SwiftVRSetup.shared.isBusy else { return .error(409, "the SwiftVR model is being set up") }
            if let reason = upscaleBlockedReason(.swiftVR), SwiftVRModel.cachePath == nil { return .error(409, reason) }
            SwiftVRSetup.shared.start()
            return .json(200, ["ok": true, "setup": SwiftVRSetup.shared.phase.apiText])
        case ("POST", "/api/upscalers/swiftVR/remove-original"):
            // Deletes the downloaded F32 weights once converted; the cache
            // keeps running (converting again needs a new download).
            guard !SwiftVRSetup.shared.isBusy else { return .error(409, "the SwiftVR model is being set up") }
            guard SwiftVRModel.weightsPresent else { return .error(409, "the original SwiftVR weights are not here") }
            guard SwiftVRModel.originalRemovable else {
                return .error(409, "the SwiftVR weights are not converted for this Mac yet")
            }
            do {
                let freed = try SwiftVRModel.removeOriginalWeights()
                return .json(200, ["ok": true, "freed_bytes": freed, "cache": SwiftVRModel.cachePath as Any])
            } catch {
                return .error(500, error.localizedDescription)
            }
        case ("GET", "/api/refmods"):
            // The RefMod library (モデル管理 > RefMod): each file with what its
            // header says, or "members": null while it is still being read.
            library.syncRefModFolder()
            return .json(200, library.refmods.map { entry -> [String: Any] in
                var item: [String: Any] = ["id": entry.id.uuidString, "name": entry.name, "path": entry.path]
                switch library.refmodInfo(for: entry) {
                case .success(let info)?:
                    item["format_version"] = info.formatVersion
                    item["bundle"] = info.isBundle
                    item["file_name"] = info.name
                    item["members"] = info.members.map { member -> [String: Any] in
                        ["index": member.id, "kind": refModKindName(member.kind),
                         "mode": member.mode == .compressed ? "compressed" : "full",
                         "latent_t": member.latentT, "latent_h": member.latentH, "latent_w": member.latentW,
                         "tokens": member.tokens, "name": member.name, "source": member.source,
                         "pool": member.pool, "optimize_steps": member.optimizeSteps,
                         "supported": member.supported]
                    }
                case .failure(let error)?:
                    item["members"] = NSNull()
                    item["error"] = error.localizedDescription
                case nil:
                    item["members"] = NSNull()
                }
                return item
            })
        case ("POST", "/api/refmods/extract"):
            // Makes a Full RefMod from a file: {"path", "name"?, "mode"?
            // ("full" only: compressed RefMods are no longer made here, as
            // the sheet no longer offers them; ones made elsewhere still
            // load), "resolution_cap"?, "latent_frames"?, "max_seconds"?}, or from
            // 2-32 still images stacked into one ("paths": [...] in place of
            // "path"; resolution_cap defaults to 512 then). Answers
            // 202 with the output path; GET /api/status reports
            // refmod_extracting and its phase while it runs, and the file is
            // listed by GET /api/refmods once written.
            let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
            var stackPaths: [String] = []
            if let raw = json["paths"] {
                guard let list = raw as? [String], (2 ... H3RefModExtractRequest.maxStackImages).contains(list.count) else {
                    return .error(400, "\"paths\" must list 2 to \(H3RefModExtractRequest.maxStackImages) image files")
                }
                for item in list where !FileManager.default.fileExists(atPath: item) || referenceKind(forPath: item) != .image {
                    return .error(400, "\"paths\" must list existing still images: \(item)")
                }
                stackPaths = list
            }
            guard let path = stackPaths.first ?? (json["path"] as? String),
                  FileManager.default.fileExists(atPath: path) else {
                return .error(400, "\"path\" must name an existing image, video or audio file")
            }
            guard refModExtraction == nil else { return .error(409, "a RefMod is already being made") }
            let sourceKind = referenceKind(forPath: path)
            let kind: H3RefModKind
            switch sourceKind {
            case .video, .videoAudio: kind = .video
            case .audio: kind = .audio
            case .image: kind = .image
            case .refmod: return .error(400, "\"path\" is already a RefMod file")
            }
            let stem = URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent
            let name = ((json["name"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            try? FileManager.default.createDirectory(atPath: defaultRefModDirectory, withIntermediateDirectories: true)
            var extractRequest = H3RefModExtractRequest(
                sourcePath: path,
                outputPath: ModelLibrary.freePath(in: defaultRefModDirectory, stem: name.isEmpty ? stem : name,
                                                  extension: "safetensors"),
                kind: kind)
            extractRequest.name = name.isEmpty ? stem : name
            if !stackPaths.isEmpty {
                extractRequest.imagePaths = stackPaths
                extractRequest.resolutionCap = 512
            }
            if let raw = json["mode"] {
                switch raw as? String {
                case "full": extractRequest.mode = .full
                case "compressed":
                    return .error(400, "compressed RefMods are no longer made by H3cApp (they kept only rough colours "
                                  + "of a subject); make a Full one. Compressed files made elsewhere still load.")
                default: return .error(400, "\"mode\" must be full")
                }
            }
            func integer(_ key: String, _ range: ClosedRange<Int>) -> Result<Int?, ReferenceParseError> {
                guard let raw = json[key], !(raw is NSNull) else { return .success(nil) }
                guard let value = jsonInteger(raw), range.contains(value) else {
                    return .failure(ReferenceParseError(
                        message: "\"\(key)\" must be an integer from \(range.lowerBound) to \(range.upperBound)"))
                }
                return .success(value)
            }
            let fields: [(String, ClosedRange<Int>, (Int) -> Void)] = [
                ("resolution_cap", 320 ... 4096, { extractRequest.resolutionCap = $0 }),
                ("latent_frames", 1 ... 362, { extractRequest.latentFrames = $0 }),
                ("max_seconds", 1 ... 15, { extractRequest.maxSeconds = $0 }),
            ]
            for (key, range, apply) in fields {
                switch integer(key, range) {
                case .success(let value): if let value { apply(value) }
                case .failure(let error): return .error(400, error.message)
                }
            }
            let finalRequest = extractRequest
            Task { [weak self] in
                guard let self else { return }
                do {
                    _ = try await self.extractRefMod(finalRequest)
                    self.projectMessage = String(localized: "RefMod「\(finalRequest.name)」を作りました")
                } catch {
                    self.projectMessage = String(localized: "RefModを作れませんでした: \(error.localizedDescription)")
                }
            }
            return .json(202, ["ok": true, "output": finalRequest.outputPath])
        case ("POST", "/api/refmods/extract/cancel"):
            guard refModExtraction != nil else { return .error(409, "no RefMod is being made") }
            cancelRefModExtraction()
            return .json(200, ["ok": true])
        case ("GET", "/api/loras"):
            return .json(200, library.loras.map {
                ["id": $0.id.uuidString, "name": $0.name, "path": $0.path,
                 "strength": $0.strength, "recommended_steps": $0.recommendedSteps.map { $0 as Any } ?? NSNull(),
                 "enabled": $0.enabled, "recommended_sampling": recommendedSampling($0),
                 "sampler": $0.sampler.rawValue, "audio_shift": $0.audioShift.map { $0 as Any } ?? NSNull(),
                 "pika_flex": pikaFlexJSON($0),
                 "sha256": $0.sha256.map { $0 as Any } ?? NSNull(),
                 "provenance": library.provenance(for: $0).map {
                     ["repo": $0.repo, "revision": $0.revision, "revision_date": $0.revisionDate,
                      "declared_license": $0.declaredLicense] as Any
                 } ?? NSNull()]
            })
        default:
            return .error(404, "no such endpoint: \(request.method) \(request.path)")
        }
    }

    /// POST /api/models/import: {"files": [GGUF paths - or a ComfyUI int8
    /// safetensors DiT]?, "folder"? (every H3 GGUF in it is added), "ref2va": [paths that are the Ref2VA DiT]?
    /// (default: DiT files named ref2va), "name"?, "base_model"? (a
    /// registered model's id), "base_path"? (a folder, registered or not)} -
    /// the same import as Model Management's
    /// wizard: files are sorted by what they hold (of several for one part,
    /// the first is used and "notes" says so), a text encoder without a
    /// vision tower gets the base model's. "dry_run": true returns the plan
    /// (parts, duplicates, problems) without importing. Returns the plan's problems as a
    /// 400, else registers the new model (not selected) and returns its id.
    private func handleModelImport(_ request: HTTPRequest) async -> HTTPResponse {
        let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
        guard !isGenerating else { return .error(409, "a generation is running") }
        var picks = (json["files"] as? [String] ?? []).map(ImportPick.init(path:))
        var skipped: [String] = []
        if let folder = json["folder"] as? String {
            let found = importableGGUFs(in: folder)
            picks += found.picks.filter { pick in !picks.contains { $0.path == pick.path } }
            skipped = found.skipped
        }
        guard !picks.isEmpty else {
            return .error(400, "\"files\" (GGUF paths) or \"folder\" (holding H3 GGUFs) is required")
        }
        var bases = preferredImportBases(library.models) + (downloadedImportBase().map { [$0] } ?? [])
        if let folder = json["base_path"] as? String {
            guard let entry = unregisteredImportBase(path: folder, registered: library.models) ??
                    library.models.first(where: { $0.path == folder }) else {
                return .error(400, "\"base_path\" has no FL2VA tokenizer, VAEs and configs")
            }
            bases.insert(entry, at: 0)
        }
        let base = (json["base_model"] as? String).flatMap(UUID.init(uuidString:))
            .map { id in bases.first { $0.id == id } } ?? bases.first
        let ref2va = json["ref2va"] as? [String] ??
            picks.filter { $0.info?.role == .dit && $0.looksLikeRef2VA }.map(\.path)
        // "without_text_encoder": true leaves Qwen3-VL-32B out: the model
        // is then used with a light text encoder (text to video) only.
        let withoutTextEncoder = json["without_text_encoder"] as? Bool ?? false
        let plan = ImportPlan(files: picks, ref2vaPaths: Set(ref2va), base: base,
                              availableBytes: availableBytes(at: importedModelsDirectory),
                              withoutTextEncoder: withoutTextEncoder)
        if json["dry_run"] as? Bool == true {
            // What the wizard's review page would show, nothing written.
            return .json(200, [
                "can_import": plan.canImport,
                "files": picks.map(\.path), "skipped": skipped,
                "base": base.map { ["name": $0.name, "path": $0.path] } ?? NSNull(),
                "items": plan.items.map { item in
                    ["part": item.title, "detail": item.detail,
                     "candidates": item.candidates.map(\.fileName),
                     "hint": item.hint ?? NSNull(),
                     "hint_url": item.hintURL?.absoluteString ?? NSNull(),
                     "download": item.download?.rawValue ?? NSNull()] as [String: Any]
                },
                "problems": plan.problems, "notes": plan.notes,
                "unused": plan.unused.map { ["file": ($0.key as NSString).lastPathComponent, "reason": $0.value] },
                "bytes_written": plan.bytesWritten])
        }
        guard let dit = plan.dit, let base, plan.canImport else {
            let missing = plan.items.filter { $0.status == .missing }.map(\.title)
            return .error(400, (plan.problems + missing.map { "missing: \($0)" }).joined(separator: "; "))
        }
        let importer = ModelImporter()
        do {
            let path = try await importer.importNow(.init(
                name: json["name"] as? String ?? "MiniMax-H3 GGUF", dit: dit,
                ref2vaDit: plan.ref2vaDit, textEncoder: plan.textEncoder,
                vision: plan.vision, base: base, withoutTextEncoder: withoutTextEncoder))
            library.addModel(path: path)
            let entry = library.models.first { $0.path == path }
            return .json(200, ["id": entry?.id.uuidString ?? "", "path": path,
                               "items": plan.items.map { ["part": $0.title, "detail": $0.detail] },
                               "notes": plan.notes])
        } catch {
            return .error(500, error.localizedDescription)
        }
    }

    /// POST /api/models/add_ref2va: {"id", "file"? (a Ref2VA DiT GGUF),
    /// "dry_run"?} - Model Manager's Ref2VAを追加… for a model without
    /// Ref2VA. A GGUF model takes "file" and clones everything else from its
    /// FL2VA. An official model's Ref2VA (about 66 GB) is downloaded from
    /// Model Manager only; "dry_run" reports what either would download
    /// and clone, nothing written.
    private func handleAddRef2VA(_ request: HTTPRequest) async -> HTTPResponse {
        let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
        guard let text = json["id"] as? String, let id = UUID(uuidString: text),
              let entry = library.models.first(where: { $0.id == id }) else {
            return .error(400, "\"id\" must be a model id from GET /api/models")
        }
        guard !modelHasRef2VA(entry) else { return .error(409, "that model already has Ref2VA") }
        let gguf = isGGUFModel(entry)
        let plan: Ref2VAAddPlan
        do {
            plan = gguf ? try await .gguf(modelPath: entry.path) : try await .official(modelPath: entry.path)
        } catch {
            return .error(502, error.localizedDescription)
        }
        var clones = plan.clones
        var part: ModelImportManifest.Part?
        if let file = json["file"] as? String {
            guard gguf else { return .error(400, "\"file\" is for a model made from GGUF files") }
            guard let local = Ref2VAAddPlan.localDiT(ImportPick(path: file), modelPath: entry.path) else {
                return .error(400, "\"file\" must be a DiT GGUF")
            }
            clones.append(local.clone)
            part = local.part
        }
        let report: [String: Any] = [
            "gguf_model": gguf,
            "downloads": plan.downloads.map { ["path": $0.path, "bytes": $0.size] },
            "download_bytes": plan.downloadBytes,
            "clones": clones.map { ["from": $0.from, "to": $0.to] }, "clone_bytes": plan.cloneBytes]
        if json["dry_run"] as? Bool == true { return .json(200, report) }
        guard gguf else {
            return .error(400, "an official model's Ref2VA is downloaded from Model Manager (Ref2VAを追加…)")
        }
        guard part != nil else { return .error(400, "\"file\" (a Ref2VA DiT GGUF) is required") }
        let path = entry.path
        do {
            try FileManager.default.createDirectory(atPath: path + "/" + ref2vaStagingFolderName,
                                                    withIntermediateDirectories: true)
            try await Ref2VAAddPlan.downloadSmall(plan.downloads, modelPath: path)
            let manifestPart = part
            // finish can move Ref2VA into place and then fail to save h3c-import.json.
            // Refresh the API and all windows before returning either 200 or 500.
            defer { Self.forgetModelFolderAnswersEverywhere() }
            try await Task.detached(priority: .userInitiated) {
                try Ref2VAAddPlan.finish(modelPath: path, clones: clones, manifestPart: manifestPart)
            }.value
            return .json(200, report.merging(["ok": true, "path": path + "/Ref2VA"]) { $1 })
        } catch {
            return .error(500, error.localizedDescription)
        }
    }

    /// What the adapter's metadata asks for (see samplingSettings).
    private func recommendedSampling(_ entry: LoRAEntry) -> Any {
        if library.pikaFlexFile(for: entry).release != nil { return ["sampler": "pika-flex", "audio_shift": 3] }
        guard case .success(let info)? = library.loraInfo(for: entry) else { return NSNull() }
        return ["sampler": info.recommendsRenoise ? "renoise" : "euler",
                "audio_shift": info.recommendedAudioShift.map { $0 as Any } ?? NSNull()]
    }

    /// Which published Pika-H3-Flex file an entry is (told by SHA-256):
    /// null for any other LoRA.
    private func pikaFlexJSON(_ entry: LoRAEntry) -> Any {
        switch library.pikaFlexFile(for: entry) {
        case .no: return NSNull()
        case .checking: return ["state": "checking"]
        case .release(let release):
            return ["state": "identified", "model": release.model.rawValue, "precision": release.precision.rawValue,
                    "supported": true, "steps": PikaFlexRules.steps]
        }
    }

    private func statusResponse() -> HTTPResponse {
        let engineStateText: String
        switch engineState {
        case .loading: engineStateText = "loading"
        case .ready: engineStateText = "ready"
        case .failed(let message): engineStateText = "failed: \(message)"
        }
        var body: [String: Any] = [
            "engine_state": engineStateText,
            // The video form's revision (POST /api/draft's
            // "expected_form_revision").
            "form_revision": formRevision,
            // The API job running now (GET /api/jobs/<id>), if any.
            "job_id": apiJobs.activeID.map { $0 as Any } ?? NSNull(),
            "device": deviceLine,
            "is_generating": isGenerating,
            // 作業中の保護: an update is about to restart the app.
            "closing_for_update": AppWork.shared.isClosingForUpdate,
            // The text encoder the form uses (GET /api/text-encoders).
            "text_encoder": textEncoder.rawValue,
            // 2倍に拡大 (project video or file): running, how far, and the
            // window's last word on it (also in GET /api/project).
            "upscaling_video": isUpscalingVideo,
            "upscale_progress": upscaleProgress,
            // A RefMod being made (POST /api/refmods/extract): its phase and
            // the phase's own progress.
            "refmod_extracting": refModExtraction != nil,
            "message": projectMessage as Any,
            "is_cancelling": isCancelling,
            "phase": phase,
            "elapsed_seconds": elapsedSeconds,
            "stage_title": stageTitle,
            "stage_detail": stageDetail,
            "result_available": resultURL != nil,
            // What the composer makes ("video" or "image"), and the inputs
            // the video form holds (set by hand, by a restore or by
            // POST /api/project/use-image).
            "generation_kind": generationKind.rawValue,
            "generating_image": isGeneratingImage,
            "form": [
                "prompt": prompt,
                "creation_method": creationMethod.rawValue,
                "image_input_mode": imageInputMode.rawValue,
                "first_frame": firstFramePath as Any? ?? NSNull(),
                "last_frame": lastFramePath as Any? ?? NSNull(),
                "references": referenceImages.map(\.path),
                "image": ["prompt": imagePrompt, "size": imageSizeProfile.rawValue,
                          "text_encoder": imageTextEncoder.rawValue,
                          "width": Int(imageSizeProfile.dimensions.width),
                          "height": Int(imageSizeProfile.dimensions.height), "count": imageCount,
                          // The pictures of an edit, in the prompt's order,
                          // and what the edit will take once the form has
                          // worked it out (null until then, and without
                          // references).
                          "references": imageEditReferences,
                          "codecopsd": compressImageReferences,
                          "plan": currentImagePlan.map { plan -> Any in
                              ["verdict": plan.verdict == .ok ? "ok" : plan.verdict == .tight ? "tight" : "too_large",
                               "text_tokens": plan.textTokens, "vision_tokens": plan.visionTokens,
                               "text_token_limit": plan.textTokenLimit,
                               "dit_tokens": plan.ditTokens, "dit_reference_tokens": plan.ditReferenceTokens,
                               "peak_bytes": plan.peakBytes, "memory_bytes": plan.memoryBytes,
                               "peak_stage": plan.peakStage] as [String: Any]
                          } ?? NSNull()],
            ] as [String: Any],
        ]
        if let state = refModExtraction {
            body["refmod_extract_phase"] = state.phase
            body["refmod_extract_progress"] = state.total > 0 ? Double(state.completed) / Double(state.total) : 0
            body["refmod_extract_name"] = state.name
        }
        if let estimatedRemainingSeconds { body["estimated_remaining_seconds"] = estimatedRemainingSeconds }
        if let progressBarFraction { body["progress_fraction"] = progressBarFraction }
        if let errorMessage { body["error_message"] = errorMessage }
        if let project { body["project"] = project.name }
        body["denoise_preview"] = denoisePreviewStatus
        if let batchProgress {
            var batch: [String: Any] = ["index": batchProgress.index, "total": batchProgress.total,
                                        "chained": batchProgress.chained]
            if let batchTiming {
                batch["elapsed_seconds"] = batchTiming.elapsed
                if let remaining = batchTiming.remaining { batch["estimated_remaining_seconds"] = remaining }
            }
            body["batch"] = batch
        }
        return .json(200, body)
    }

    // MARK: Projects (see Projects.swift)

    private func projectResponse() -> HTTPResponse {
        guard let project else { return .json(200, ["open": false]) }
        let formatter = ISO8601DateFormatter()
        return .json(200, [
            "open": true,
            "name": project.name,
            "path": project.url.path,
            // A window's 無題のプロジェクト, until POST /api/project/save names it.
            "untitled": project.untitled,
            "batch_count": batchCount,
            // What the window last said about the project (an import's
            // progress or failure), and whether a video is being imported.
            "message": projectMessage as Any,
            "importing_video": isImportingVideo,
            "upscaling_video": isUpscalingVideo,
            "upscale_progress": upscaleProgress,
            // Still images (images/ in the project): whether image files are
            // being brought in, the one in the preview, and all of them.
            "importing_images": isImportingImages,
            "displayed_image": displayedImage.map { $0.url.lastPathComponent as Any } ?? NSNull(),
            "images": projectImages.map { image -> [String: Any] in
                var item: [String: Any] = ["file": image.url.lastPathComponent, "path": image.url.path,
                                           "has_latent": image.latentURL != nil]
                if let record = image.record {
                    item["asset_id"] = record.assetID
                    item["width"] = record.width
                    item["height"] = record.height
                    item["completed_at"] = formatter.string(from: record.completedAt)
                    item["imported_from"] = record.importedFrom as Any? ?? NSNull()
                    if let seed = record.seed { item["seed"] = seed }
                    if let prompt = record.prompt { item["prompt"] = prompt }
                    if let seconds = record.generationSeconds { item["generation_seconds"] = seconds }
                    // An edit: what it was made from, in the prompt's order.
                    if let references = record.references, !references.isEmpty {
                        item["references"] = references.map { reference -> [String: Any] in
                            ["file": reference.file, "source_image": reference.sourceImage as Any? ?? NSNull(),
                             "width": reference.width, "height": reference.height,
                             "used_latent": reference.usedLatent ?? false]
                        }
                    }
                    // 参照を圧縮: the DiT rows before and after, per reference.
                    if let run = record.codecopsdRun {
                        item["codecopsd"] = run.apiItem
                    }
                }
                return item
            },
            "videos": projectVideos.map { video -> [String: Any] in
                var item: [String: Any] = ["file": video.url.lastPathComponent, "path": video.url.path]
                if let record = video.record {
                    // A video decoded from latents has no seed (older ones recorded "0").
                    if !record.isDecodedFromLatents { item["seed"] = record.seed }
                    item["completed_at"] = formatter.string(from: record.completedAt)
                    item["generation_seconds"] = record.generationSeconds
                    item["continued_from"] = record.draft.continueFrom
                        .map { URL(fileURLWithPath: $0).lastPathComponent as Any } ?? NSNull()
                    // The project image its first frame is (an image's "asset_id").
                    if let source = record.sourceImage { item["source_image"] = source }
                    // The model that made it: its name and id in GET /api/models.
                    if let model = record.model {
                        item["model"] = ["name": model.name, "id": model.id as Any? ?? NSNull()]
                    }
                    // Where its DiT weights came from, as the job decided it
                    // ("mixed" with each clip's in order for a joined video).
                    if let source = record.weightSource { item["weight_source"] = source }
                    if let clips = record.clipWeightSources { item["clip_weight_sources"] = clips }
                    // 参照を圧縮: the DiT rows before and after, per reference.
                    if let run = record.codecopsdRun {
                        item["codecopsd"] = run.apiItem
                    }
                    if let clips = record.joinedClips {
                        item["joined_clips"] = clips
                        item["planned_clips"] = record.chainPlannedClips as Any? ?? NSNull()
                    }
                }
                item["can_continue"] = canContinue(video)
                return item
            },
        ])
    }

    /// POST /api/generate {"kind": "image", "prompt", "image_size"?, "seed"?,
    /// "count"?, "references"?, "reference_short_edge"?,
    /// "reference_latents"?, "text_encoder"?, "codecopsd"?}: images with the active image model, into the
    /// open project (an untitled one is started when none is open).
    /// "image_size" is "<width>x<height>" (multiples of 32) or a preset name
    /// ("square-standard", "landscape-large", ...); default the form's.
    /// "references" makes it an edit: up to the model's limit (16, P-H3-Image
    /// 8) of pictures - image files by
    /// path, or images of the open project by the name GET /api/project
    /// lists - which the prompt calls <Picture 1>, <Picture 2>, ... in that
    /// order. Without it the image is made from the prompt alone.
    private func handleImageGenerateRequest(_ json: [String: Any]) -> HTTPResponse {
        let known: Set<String> = ["kind", "prompt", "image_size", "seed", "count", "references",
                                  "reference_short_edge", "reference_latents", "text_encoder", "codecopsd"]
        let extra = Set(json.keys).subtracting(known)
        guard extra.isEmpty else {
            return .error(400, "an image request takes \(known.sorted().joined(separator: ", ")); not \(extra.sorted().joined(separator: ", "))")
        }
        guard !isGenerating else { return .error(409, "a generation is already running", code: "generation_running") }
        guard let requestedPrompt = (json["prompt"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
              !requestedPrompt.isEmpty else { return .error(400, "\"prompt\" is required") }
        var size = imageSizeProfile
        if let value = json["image_size"] {
            guard let text = value as? String else { return .error(400, "\"image_size\" must be a string") }
            let sides = text.split(separator: "x").compactMap { Int32($0) }
            if let profile = ImageSizeProfile(rawValue: text) {
                size = profile
            } else if sides.count == 2, ImageSizeProfile.isWellFormedCanvas(width: sides[0], height: sides[1]) {
                size = .canvas(width: sides[0], height: sides[1])
            } else {
                return .error(400, "\"image_size\" must be <width>x<height> (multiples of 32 from \(ImageSizeProfile.sideRange.lowerBound) to \(ImageSizeProfile.sideRange.upperBound)) or a preset name")
            }
        }
        var seed: UInt64?
        if let value = json["seed"] {
            if let text = value as? String, let parsed = UInt64(text) {
                seed = parsed
            } else if let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                      let parsed = UInt64(exactly: number) {
                seed = parsed
            } else {
                return .error(400, "\"seed\" must be an integer from 0 to 18446744073709551615")
            }
        }
        var count = 1
        if let value = json["count"] {
            guard let parsed = jsonInteger(value), imageCountRange.contains(parsed) else {
                return .error(400, "\"count\" must be an integer from \(imageCountRange.lowerBound) to \(imageCountRange.upperBound)")
            }
            count = parsed
        }
        var references: [String] = []
        if let value = json["references"] {
            guard let list = value as? [String], list.count <= imageReferenceLimit else {
                return .error(400, "\"references\" must be an array of up to \(imageReferenceLimit) image paths or project image names")
            }
            for item in list {
                if let image = projectImages.first(where: { $0.url.lastPathComponent == item }) {
                    references.append(image.url.path)
                } else if item.hasPrefix("/"), FileManager.default.fileExists(atPath: item) {
                    references.append(item)
                } else {
                    return .error(400, "reference \"\(item)\" is neither an existing file (give its full path) nor an image of the open project")
                }
            }
            guard Set(references).count == references.count else {
                return .error(400, "\"references\" names the same picture twice")
            }
        }
        var shortEdge: Int?
        if let value = json["reference_short_edge"] {
            guard let parsed = jsonInteger(value), (512 ... 2048).contains(parsed) else {
                return .error(400, "\"reference_short_edge\" must be an integer from 512 to 2048")
            }
            shortEdge = parsed
        }
        var textEncoderChoice = TextEncoderChoice.standard
        if let value = json["text_encoder"] {
            guard let text = value as? String, let choice = TextEncoderChoice(rawValue: text) else {
                return .error(400, "\"text_encoder\" must be one of \(TextEncoderChoice.allCases.map(\.rawValue).joined(separator: ", "))")
            }
            textEncoderChoice = choice
        }
        var referenceLatents: Bool?
        if let value = json["reference_latents"] {
            guard let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
                return .error(400, "\"reference_latents\" must be true or false")
            }
            referenceLatents = number.boolValue
        }
        var codecopsd = false
        if let value = json["codecopsd"] {
            guard let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
                return .error(400, "\"codecopsd\" must be true or false")
            }
            codecopsd = number.boolValue
        }
        generationKind = .image
        imagePrompt = requestedPrompt
        imageSizeProfile = size
        // After the size: the first reference of an empty form would set it.
        imageEditReferences = []
        if !references.isEmpty {
            noteInputsChosen(references)
            imageEditReferences = references
        }
        imageReferenceShortEdgeOverride = shortEdge
        imageReferenceLatentsOverride = referenceLatents
        imageSeedFixed = seed != nil
        if let seed { imageSeedText = String(seed) }
        imageCount = count
        imageTextEncoder = textEncoderChoice
        compressImageReferences = codecopsd
        if codecopsd, let reason = imageCodecopsdAPIBlock {
            return .error(400, "\"codecopsd\" \(reason)")
        }
        guard canGenerateImage else {
            return imageValidationIssue?.apiResponse ?? notFreeRefusal()
        }
        generateImages()
        guard isGenerating else { return .error(400, errorMessage ?? projectMessage ?? "the image could not be started") }
        return .json(202, ["ok": true])
    }

    /// GET /api/image-models: the registered image model folders. POST
    /// /api/image-models/add {"path", "name"?} lists one (after checking it)
    /// and makes it the active one.
    private func handleImageModelsRequest(_ request: HTTPRequest) -> HTTPResponse {
        // Which install a setup call is about: {"model": "ph3"} for
        // P-H3-Image, "ph3-lora" for P-H3-Image on a video model's DiT,
        // MiniMax H3 Image otherwise.
        let body = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
        let chosen = H3ImageModel.all.first { $0.id == body["model"] as? String } ?? H3ImageModel.h3
        let setup = H3ImageModelSetup.of(chosen)
        if request.path == "/api/image-models/setup/cancel" {
            guard setup.isBusy else { return .error(409, "the image model is not being set up") }
            setup.cancel()
        } else if request.path == "/api/image-models/setup" {
            // The same chain as the sheet's button: {"confirm_license": true}
            // says the caller has read what the license asks.
            guard (body["confirm_license"] as? NSNumber)?.boolValue == true else {
                return .error(400, chosen.kind == .ph3
                    ? "\"confirm_license\": true is required: the \(chosen.licenseName) applies (\(chosen.licenseURL.absoluteString)); it excludes the EU, the UK, the Republic of Korea and the USA, and products using it show \"Powered by MiniMax H3\""
                    : "\"confirm_license\": true is required: the \(chosen.licenseName) applies (\(chosen.licenseURL.absoluteString)); it excludes the EU, the UK, the Republic of Korea and the USA, also for the images made")
            }
            guard !setup.isBusy else { return .error(409, "the image model is already being set up") }
            // "location": the folder the model's own folder is made in
            // (the sheet's 保存する場所); null goes back to the app's own.
            if let location = body["location"] {
                let chosen = location as? String
                guard location is NSNull || chosen?.hasPrefix("/") == true || chosen?.hasPrefix("~/") == true else {
                    return .error(400, "\"location\" must be an absolute path to a folder, or null for the app's own")
                }
                if let reason = setup.setLocation(chosen, library: library) { return .error(400, reason) }
            }
            setup.start(videoModelPaths: videoModelPaths)
        } else if request.path == "/api/image-models/share-text-encoder" {
            // The sheet's 動画モデルと共用にする… (the model's own copy of the
            // text encoder goes, a video model's is read in place), or,
            // for a model reading one already, ほかの動画モデルのものにする:
            // {"video_model": "<folder>"} names the registered video model
            // (otherwise the one holding the same files as the copy).
            guard chosen.sharesTextEncoder else {
                return .error(400, "\(chosen.displayName) has a text encoder of its own kind, not a video model's")
            }
            guard !setup.isBusy, !AppModels.shared.isGeneratingImageAnywhere else {
                return .error(409, "the image model is being set up or is generating")
            }
            let named = body["video_model"] as? String
            if let named, !SharedTextEncoder.candidates(in: videoModelPaths).contains(named) {
                return .error(400, "\"video_model\" must be the folder of a registered video model that has a text encoder")
            }
            if chosen.hasTextEncoder {
                // Started here, done in the background: the copy and the
                // video model's files are read through and compared
                // ("comparing the text encoder") before the copy goes.
                if let reason = setup.shareTextEncoder(videoModelPaths: videoModelPaths, named: named) {
                    return .error(409, reason)
                }
            } else if let named {
                // Also in the background: its files are read through for
                // their SHA-256 ("reading the text encoder"), then it is
                // recorded - a request names it, so also when it differs
                // from the one chosen before.
                if let reason = setup.chooseTextEncoder(videoModel: named, confirmed: true) {
                    return .error(409, reason)
                }
            } else {
                return .error(409, "\(chosen.displayName) has no copy of the text encoder to give up; \"video_model\" chooses which video model's it reads")
            }
        } else if request.method == "POST" {
            guard let path = body["path"] as? String else { return .error(400, "\"path\" is required") }
            projectMessage = nil
            if let reason = addImageModel(at: path, name: body["name"] as? String) {
                projectMessage = nil
                return .error(400, reason)
            }
        }
        func source(_ model: H3ImageModel) -> String? { model.textEncoderSource(in: videoModelPaths) }
        func readingText(_ model: H3ImageModel) -> String {
            switch model.textEncoderReading(in: videoModelPaths) {
            case .shared: return "shared"
            case .needsChoice: return "needs_choice"
            case .own, .missing: return "missing"
            }
        }
        func describe(_ model: H3ImageModel) -> [String: Any] {
            let setup = H3ImageModelSetup.of(model)
            return [
                "model": model.id,
                "name": model.displayName,
                "phase": setup.phase.apiText,
                "location": model.location,
                "directory": model.directory,
                "installed": model.complete,
                "verified": model.verified,
                // Where the text encoder is: "own" (in the model's folder),
                // "shared" (a video model's, read in place: its folder is
                // "text_encoder_directory") or "missing".
                "text_encoder": model.hasTextEncoder ? "own" : readingText(model),
                "text_encoder_directory": model.hasTextEncoder
                    ? model.path(H3ImageModel.textEncoderFolder)
                    : source(model).map(SharedTextEncoder.folder(inVideoModel:)) ?? NSNull(),
                // The video model chosen for it (its folder), which is
                // read whenever its files are there; null when none was.
                "text_encoder_video_model": SharedTextEncoder.record(forImageModel: model.directory)?.videoModel ?? NSNull(),
                "repo": model.weightsRepo,
                "revision": model.weightsRevision,
                "license": model.licenseName,
                "license_url": model.licenseURL.absoluteString,
                "download_bytes": model.downloadBytes,
                "downloaded_bytes": setup.downloader.downloadedBytes,
                "total_bytes": setup.downloader.totalBytes,
            ]
        }
        return .json(200, [
            "models": library.imageModels.map { model -> [String: Any] in
                ["id": model.id.uuidString, "name": model.name, "path": model.path,
                 "active": model.id == library.activeImageModelID]
            },
            // The models the app downloads itself (POST /api/image-models/setup,
            // {"model": "<id>"}); "setup" is MiniMax H3 Image's.
            "setup": describe(.h3),
            "setups": H3ImageModel.all.map(describe),
        ])
    }

    /// Still images. POST /api/kind {"kind": "video" | "image"} switches what
    /// the composer makes. POST /api/project/import-image {"path"} or
    /// {"paths": [...]} brings image files into the open project as PNG (an
    /// untitled project is started if none is open); answers at once, and
    /// they are listed by GET /api/project once in. POST
    /// /api/project/show-image {"image"} shows one in the preview. POST
    /// /api/project/use-image {"image", "as": "first_frame" | "last_frame" |
    /// "reference"} hands it to the video form without generating; "as":
    /// "edit" makes it the image form's only reference (an edit of it) and
    /// "edit_reference" adds it to the image form's references. POST
    /// /api/project/delete-image {"image"} moves it to the Trash.
    private func handleImageRequest(_ request: HTTPRequest) -> HTTPResponse {
        let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
        guard !isGenerating else { return .error(409, "a generation is running") }
        projectMessage = nil
        if request.path == "/api/kind" {
            guard let kind = (json["kind"] as? String).flatMap(GenerationKind.init(rawValue:)) else {
                return .error(400, "\"kind\" must be \"video\" or \"image\"")
            }
            generationKind = kind
            return .json(200, ["ok": true, "generation_kind": kind.rawValue])
        }
        if request.path == "/api/project/import-image" {
            var paths = (json["paths"] as? [String]) ?? []
            if let path = json["path"] as? String { paths.append(path) }
            guard !paths.isEmpty, paths.allSatisfy({ FileManager.default.fileExists(atPath: $0) }) else {
                return .error(400, "\"path\" (or \"paths\") must name existing image files")
            }
            guard !isImportingImages else { return .error(409, "images are already being imported") }
            importImages(from: paths.map { URL(fileURLWithPath: $0) })
            guard isImportingImages else {
                return .error(400, projectMessage ?? "the images could not be imported")
            }
            return .json(202, ["ok": true, "count": paths.count])
        }
        guard project != nil else { return .error(400, "no project is open") }
        guard let name = json["image"] as? String,
              let image = projectImages.first(where: { $0.url.lastPathComponent == name }) else {
            return .error(400, "\"image\" must name a file listed under \"images\" by GET /api/project")
        }
        if request.path == "/api/project/upscale-image" {
            // 高解像度化: "method" "redraw" (default) or an enlarger's name;
            // "factor" (default 2); "strength" for a redraw ("gentle",
            // "standard", "strong"). The redraw runs as an image generation,
            // the others as an enlargement (upscaling_video, upscale_progress).
            let methodName = json["method"] as? String ?? ImageUpscaleMethod.redraw.id
            guard let method = ImageUpscaleMethod(id: methodName) else {
                return .error(400, "\"method\" must be \"redraw\" or one of " +
                    ImageUpscaleMethod.frameUpscalers.map(\.rawValue).joined(separator: ", "))
            }
            guard let factor = UpscaleFactor(rawValue: (json["factor"] as? Double) ?? 2) else {
                return .error(400, "\"factor\" must be from 1 to 8")
            }
            let strengthName = json["strength"] as? String ?? RedrawStrength.standard.rawValue
            guard let strength = RedrawStrength(rawValue: strengthName) else {
                return .error(400, "\"strength\" must be \"gentle\", \"standard\" or \"strong\"")
            }
            if let reason = imageUpscaleBlockedReason(method) { return .error(409, reason) }
            guard upscaleImage(image, method: method, factor: factor, strength: strength) else {
                return .error(400, projectMessage ?? "the image cannot be enlarged this way")
            }
            return .json(202, ["ok": true, "method": method.id])
        }
        switch request.path {
        case "/api/project/show-image":
            showProjectImage(image)
        case "/api/project/use-image":
            switch json["as"] as? String {
            case "first_frame"?: makeVideo(from: image)
            case "last_frame"?: useImageAsLastFrame(image)
            case "reference"?:
                if !addImageAsReference(image) {
                    return .json(200, ["ok": true, "warning": "the active model has no Ref2VA: add it before generating with references (POST /api/models/add_ref2va)"])
                }
            case let kind? where (kind == "edit" || kind == "edit_reference") && !imageModelCanEdit:
                return .error(409, "the image model in use (\(activeImageEngine()?.modelName ?? "")) cannot edit pictures yet")
            case "edit"?: editImage(image)
            case "edit_reference"?:
                guard imageEditReferences.count < imageReferenceLimit else {
                    return .error(400, "an edit takes at most \(imageReferenceLimit) references")
                }
                addImageAsEditReference(image)
            default:
                return .error(400, "\"as\" must be \"first_frame\", \"last_frame\", \"reference\", \"edit\" or \"edit_reference\"")
            }
            return .json(200, ["ok": true, "generation_kind": generationKind.rawValue])
        default:
            deleteProjectImage(image)
        }
        if let projectMessage { return .error(400, projectMessage) }
        return projectResponse()
    }

    /// POST /api/project/join {"video": name}: joins the continuation chain
    /// ending at that video into joined/<name>_joined.mp4 and waits for it.
    private func handleJoinRequest(_ request: HTTPRequest) async -> HTTPResponse {
        let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
        guard project != nil else { return .error(400, "no project is open") }
        guard let name = json["video"] as? String,
              let video = projectVideos.first(where: { $0.url.lastPathComponent == name }) else {
            return .error(400, "\"video\" must name a file listed by GET /api/project")
        }
        guard !isExportingJoined else { return .error(409, "a joined video is being exported") }
        switch await exportJoinedVideo(endingAt: video, reveal: false) {
        case .success(let url):
            let chain = continuationChain(endingAt: video) ?? []
            return .json(200, ["path": url.path, "clips": chain.map { $0.url.lastPathComponent }])
        case .failure(let error):
            return .error(400, error.localizedDescription)
        }
    }

    /// POST /api/project/save {"name", "directory"?}: names the open
    /// 無題のプロジェクト, moving its folder with its videos into "directory"
    /// (default ~/Movies/H3cApp). POST /api/project/move-video {"video",
    /// "project"}: moves that video with its record, latent and a つなげて生成's
    /// clips to the project folder "project". Both wait for the files.
    private func handleProjectFilesRequest(_ request: HTTPRequest) async -> HTTPResponse {
        let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
        guard let project else { return .error(400, "no project is open") }
        if let busy = projectFilesBusyReason { return .error(409, busy) }
        projectMessage = nil
        if request.path == "/api/project/save" {
            guard project.untitled else {
                return .error(400, "the open project already has a name (only an untitled project is saved this way)")
            }
            guard let name = json["name"] as? String else { return .error(400, "\"name\" is required") }
            let parent = (json["directory"] as? String).map { URL(fileURLWithPath: $0, isDirectory: true) }
                ?? ProjectStore.defaultParentDirectory
            guard await saveUntitledProject(name: name, parent: parent) else {
                return .error(400, projectMessage ?? "the project could not be saved")
            }
            projectMessage = nil
            return projectResponse()
        }
        if request.path == "/api/project/move-image" {
            // {"image", "project"}: the image with its record and latent.
            guard let name = json["image"] as? String,
                  let image = projectImages.first(where: { $0.url.lastPathComponent == name }) else {
                return .error(400, "\"image\" must name a file listed under \"images\" by GET /api/project")
            }
            guard let path = json["project"] as? String else { return .error(400, "\"project\" (a project folder) is required") }
            if let failure = await moveProjectImage(image, to: URL(fileURLWithPath: path, isDirectory: true)) {
                return .error(400, failure)
            }
            let moved = projectMessageFile?.lastPathComponent
            projectMessage = nil
            projectMessageFile = nil
            var response: [String: Any] = ["ok": true, "project": path]
            response["image"] = moved
            return .json(200, response)
        }
        guard let name = json["video"] as? String,
              let video = projectVideos.first(where: { $0.url.lastPathComponent == name }) else {
            return .error(400, "\"video\" must name a file listed by GET /api/project")
        }
        guard let path = json["project"] as? String else { return .error(400, "\"project\" (a project folder) is required") }
        if let failure = await moveProjectVideo(video, to: URL(fileURLWithPath: path, isDirectory: true)) {
            return .error(400, failure)
        }
        let moved = projectMessageFile?.lastPathComponent
        projectMessage = nil
        projectMessageFile = nil
        var response: [String: Any] = ["ok": true, "project": path]
        response["video"] = moved
        return .json(200, response)
    }

    private func handleProjectRequest(_ request: HTTPRequest) -> HTTPResponse {
        let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
        guard !isGenerating else { return .error(409, "a generation is running") }
        projectMessage = nil
        func video() -> ProjectVideo? {
            guard let name = json["video"] as? String else { return nil }
            return projectVideos.first { $0.url.lastPathComponent == name }
        }
        switch request.path {
        case "/api/project/new":
            guard let name = json["name"] as? String else { return .error(400, "\"name\" is required") }
            let parent = (json["directory"] as? String).map { URL(fileURLWithPath: $0, isDirectory: true) }
                ?? ProjectStore.defaultParentDirectory
            createProject(name: name, parent: parent)
        case "/api/project/open":
            guard let path = json["path"] as? String else { return .error(400, "\"path\" is required") }
            openProject(at: URL(fileURLWithPath: path, isDirectory: true))
        case "/api/project/close":
            // A window goes on with a new untitled project, as from its menu.
            closeProjectToUntitled()
            return .json(200, ["ok": true, "untitled": project?.untitled == true])
        case "/api/project/upscale-video":
            // 2倍に拡大した動画をつくる: {"video": "<name>.mp4"} enlarges that
            // project video 2x into a new one. Answers at once with the name
            // it will have; it is listed by GET /api/project once written.
            guard project != nil else { return .error(400, "no project is open") }
            guard let video = video() else { return .error(400, "\"video\" must name a file listed by GET /api/project") }
            guard !isUpscalingVideo else { return .error(409, "a video is already being enlarged") }
            var factor = UpscaleFactor.two
            if let raw = json["scale"] {
                guard let number = raw as? NSNumber, let chosen = UpscaleFactor(rawValue: number.doubleValue) else {
                    return .error(400, "\"scale\" must be a number from \(UpscaleFactor.text(UpscaleFactor.minimum)) to \(UpscaleFactor.text(UpscaleFactor.maximum))")
                }
                factor = chosen
            }
            guard canUpscale(video, by: factor), let name = upscaledVideoName(for: video, factor: factor) else {
                return .error(400, "\(video.url.lastPathComponent) can't be enlarged \(factor.suffix) (larger than \(VideoUpscale.maximumSide) pixels a side, or no record)")
            }
            var upscaler = VideoUpscaler.standard
            if let raw = json["upscaler"] {
                guard let name = raw as? String, let chosen = VideoUpscaler(rawValue: name), chosen.isAvailable else {
                    return .error(400, "\"upscaler\" must be one of: " + VideoUpscaler.allCases.filter(\.isAvailable).map(\.rawValue).joined(separator: ", "))
                }
                upscaler = chosen
            }
            if let reason = upscaleBlockedReason(upscaler) { return .error(409, reason) }
            var strength = OpenH3Strength.standard
            if let raw = json["strength"] {
                let names = OpenH3Strength.allCases.map(\.rawValue).joined(separator: ", ")
                guard upscaler.regeneratesFromLatent else {
                    return .error(400, "\"strength\" applies to upscaler \(VideoUpscaler.openH3.rawValue) only")
                }
                guard let name = raw as? String, let chosen = OpenH3Strength(rawValue: name) else {
                    return .error(400, "\"strength\" must be one of: \(names)")
                }
                strength = chosen
            }
            // Open-H3's factor applies to the latent's own size (openH3Base).
            if let record = video.record,
               let size = upscaler.regeneratesFromLatent ? openH3Base(for: video) : recordedSize(of: record) {
                let choices = UpscaleChoices(upscaler: upscaler, width: size.width, height: size.height)
                guard choices.allows(factor) else {
                    return .error(400, upscaleScaleError(video.url.lastPathComponent, factor, choices))
                }
            }
            if upscaler.regeneratesFromLatent, let refusal = openH3Refusal(for: video, factor: factor) {
                return refusal.apiResponse
            }
            Task { await upscaleProjectVideo(video, as: name, upscaler: upscaler, factor: factor, strength: strength) }
            return .json(202, ["ok": true, "video": name])
        case "/api/project/import-video":
            // 動画ファイルの続きを作る: {"path": "/…/video.mp4"} brings the
            // video into the open project (at the size closest to its own
            // unless "size_profile" says otherwise) and sets the form to
            // continue it. Answers at once with the name
            // it will have; it is listed by GET /api/project (and usable as
            // "continue_from") once converted.
            guard let path = json["path"] as? String, FileManager.default.fileExists(atPath: path) else {
                return .error(400, "\"path\" must name an existing video file")
            }
            guard project != nil else { return .error(400, "no project is open") }
            guard !isImportingVideo else { return .error(409, "a video is already being imported") }
            // "size_profile": omitted (or "video") is the size closest to the
            // video's own, "current" the form's, or a size_profile name.
            var size: SizeProfile?
            switch json["size_profile"] as? String {
            case nil, "video"?: size = nil
            case "current"?: size = sizeProfile
            case let raw?:
                guard let profile = SizeProfile(rawValue: raw) else {
                    return .error(400, "unknown size_profile \(raw)")
                }
                size = profile
            }
            // "carry_frames": 22 (default), 39 or 56 frames carried over.
            var carry = continuationFrames
            if let value = json["carry_frames"] {
                guard let frames = jsonInteger(value), Self.importCarryFrames.contains(frames) else {
                    return .error(400, "\"carry_frames\" must be 22, 39 or 56")
                }
                carry = frames
            }
            // "crop_position": [x, y], 0-1 each, where the kept part sits
            // across what is cut off when the shapes differ (default centred).
            var position = CGPoint(x: 0.5, y: 0.5)
            if let value = json["crop_position"] {
                guard let pair = value as? [NSNumber], pair.count == 2,
                      pair.allSatisfy({ (0 ... 1).contains($0.doubleValue) }) else {
                    return .error(400, "\"crop_position\" must be [x, y] with each from 0 to 1")
                }
                position = CGPoint(x: pair[0].doubleValue, y: pair[1].doubleValue)
            }
            let source = URL(fileURLWithPath: path)
            guard let name = importedVideoName(for: source) else { return .error(400, "no project is open") }
            Task { await importVideoToContinue(source, as: name, size: size, carryFrames: carry,
                                               cropPosition: position) }
            return .json(202, ["ok": true, "video": name])
        default:
            guard project != nil else { return .error(400, "no project is open") }
            guard let video = video() else { return .error(400, "\"video\" must name a file listed by GET /api/project") }
            switch request.path {
            case "/api/project/restore": restoreProjectVideo(video)
            case "/api/project/use-as-reference": useVideoAsReference(video.url)
            default: deleteProjectVideo(video)
            }
        }
        if let projectMessage, project == nil || request.path != "/api/project/restore" {
            return .error(400, projectMessage)
        }
        return projectResponse()
    }

    private var denoisePreviewStatus: [String: Any] {
        var status: [String: Any] = ["enabled": preferences.showDenoisePreview,
                                     "decoder_ready": DenoisePreviewWeights.isPresent,
                                     "available": denoisePreviewImage != nil]
        switch preferences.denoisePreviewDownloader.state {
        case .downloading: status["downloading"] = true
        case .failed(let message): status["download_error"] = message
        case .idle: break
        }
        if denoisePreviewImage != nil {
            status["step"] = denoisePreviewStep
            status["steps"] = denoisePreviewSteps
        }
        return status
    }

    private func resultVideoResponse() -> HTTPResponse {
        guard let resultURL else { return .error(404, "no result available yet") }
        return .file(atPath: resultURL.path, contentType: "video/mp4")
    }

    func handleGenerateRequest(_ request: HTTPRequest) -> HTTPResponse {
        guard let json = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any] else {
            return .error(400, "expected a JSON object body")
        }
        // "count": videos made one after another with different seeds
        // (needs an open project, where they are kept).
        var count = 1
        if let value = json["count"] {
            guard let value = jsonInteger(value), batchCountRange.contains(value) else {
                return .error(400, "\"count\" must be an integer from \(batchCountRange.lowerBound) to \(batchCountRange.upperBound)")
            }
            guard value == 1 || project != nil else {
                return .error(400, "\"count\" above 1 needs an open project (POST /api/project/new or /api/project/open)")
            }
            count = value
        }
        // "kind": "video" (the default) or "image" (its own, smaller body).
        switch json["kind"] as? String {
        case nil, "video"?:
            if json["kind"] != nil && !(json["kind"] is String) { return .error(400, "\"kind\" must be \"video\" or \"image\"") }
        case "image"?:
            return handleImageGenerateRequest(json)
        default:
            return .error(400, "\"kind\" must be \"video\" or \"image\"")
        }
        guard !isGenerating else { return .error(409, "a generation is already running", code: "generation_running") }
        // A body refused from here on (a 400 or a 409) leaves the form as it
        // was before it - the window's switches, the stream answer
        // (ggufInt8StreamOverride) and the LoRAs included - so the next
        // "from_form" or click runs what the window showed. Only an accepted
        // job (202) keeps what the body set.
        let saved = snapshotGenerateForm()
        let response = startVideoGenerate(json, count: count)
        if response.status != 202 { restoreGenerateForm(saved) }
        return response
    }

    /// Parse once per pass using the same names for preflight and the form.
    private typealias RequestedLoRA = (name: String, strength: Any?, sampler: Any?, audioShift: Any?)

    private func requestedLoRAs(in json: [String: Any]) -> [RequestedLoRA]? {
        var requested: [RequestedLoRA] = []
        if let list = json["loras"] as? [Any] {
            for item in list {
                if let name = item as? String {
                    requested.append((name, nil, nil, nil))
                } else if let object = item as? [String: Any], let name = object["name"] as? String {
                    requested.append((name, object["strength"], object["sampler"], object["audio_shift"]))
                } else {
                    return nil
                }
            }
        } else if let loraName = json["lora_name"] as? String, !loraName.isEmpty {
            requested.append((loraName, json["lora_scale"], nil, nil))
        }
        return requested
    }

    /// Join the background reader before changing the form or acquiring uploads.
    /// The synchronous handlers below recheck the stack before accepting it.
    private func prepareLoRAHeaders(_ request: HTTPRequest) async -> HTTPResponse? {
        guard modelFamily.can(.lora),
              let json = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any],
              (json["kind"] as? String ?? "video") == "video" else { return nil }
        let generate = request.path == "/api/generate"
        if generate, earlierJobResponse(json) != nil { return nil } // Normal retry path.
        if isGenerating && request.path != "/api/validate" { return nil }
        let fromForm = generate && (json["from_form"] as? Bool == true)
        let entries: [LoRAEntry]
        if fromForm {
            entries = library.enabledLoRAs
        } else {
            guard let requested = requestedLoRAs(in: json), requested.count <= maxStackedLoRAs else { return nil }
            entries = requested.compactMap { item in library.loras.first { $0.name == item.name } }
            guard entries.count == requested.count else { return nil } // Usual 400 for an unknown adapter.
        }
        let pending = entries.filter { library.isLoRAInfoPending($0) }
        guard !pending.isEmpty else { return nil }
        let openID = project?.openID
        let modelID = library.activeModelID
        let engineID = engine.map { ObjectIdentifier($0) }
        let revision = formRevision
        let choice = ggufInt8StreamChoice
        // Not part of the draft, so a switch to 画像 leaves formRevision as it was.
        let kind = generationKind
        await library.loadLoRAInfo(for: pending)
        if generate, earlierJobResponse(json) != nil { return nil }
        if Task.isCancelled || (AppWork.shared.isClosingForUpdate && request.path != "/api/validate") {
            return .error(503, "the request was interrupted while checking the LoRAs")
        }
        guard project?.openID == openID, library.activeModelID == modelID,
              engine.map({ ObjectIdentifier($0) }) == engineID, revision == formRevision,
              choice == ggufInt8StreamChoice, generationKind == kind else {
            let reason = "the project, model or form changed while checking the LoRAs"
            if request.path == "/api/validate" {
                return .json(200, ["valid": false, "status": 409, "error": reason, "form_revision": formRevision])
            }
            return .error(409, reason)
        }
        return nil
    }

    /// Why a video can't start when canGenerate is false. The form's own
    /// reason comes first, as before; validationMessage says nothing while
    /// the engine isn't ready, which used to fall back to "a generation is
    /// already running" - a client waiting for that generation to end would
    /// wait for ever. Still 409 (what clients already handle), with a
    /// "code" saying which.
    func videoGenerateRefusal() -> HTTPResponse {
        validationIssue?.apiResponse ?? engineNotReadyRefusal() ?? notFreeRefusal()
    }

    /// What keeps the video engine from generating, or nil once it is ready.
    func engineNotReadyRefusal() -> HTTPResponse? {
        Self.engineNotReadyRefusal(engineState, modelSelected: library.activeModel != nil)
    }

    static func engineNotReadyRefusal(_ engineState: EngineState, modelSelected: Bool) -> HTTPResponse? {
        switch engineState {
        case .loading:
            return .error(409, "the video model is still loading; try again once GET /api/status shows engine_state \"ready\"",
                          code: "model_loading")
        case .failed(let reason):
            guard modelSelected else {
                return .error(409, "no video model is selected: add a MiniMax-H3 folder in モデル管理 (Model Manager) "
                              + "or with POST /api/models/add, or choose one with POST /api/models/select",
                              code: "model_not_selected")
            }
            return .error(409, "the video model could not be loaded: \(reason)", code: "model_load_failed")
        case .ready:
            return nil
        }
    }

    /// The window is taken by something else for now: a generation, or one
    /// of the jobs canGenerate and canGenerateImage wait for.
    func notFreeRefusal() -> HTTPResponse {
        func busy(_ message: String) -> HTTPResponse { .error(409, message, code: "busy") }
        if isGenerating { return .error(409, "a generation is already running", code: "generation_running") }
        if isBuildingCache { return busy("the int8 cache is being built") }
        if isImportingVideo { return busy("a video is being imported") }
        if isMovingProjectFiles { return busy("the project's files are being moved") }
        if decodeJobID != nil { return busy("latents are being decoded") }
        if encodeVideoJobID != nil { return busy("a video is being encoded to latents") }
        return busy("the window is busy")
    }

    /// The selection might have changed during an upload. Never inspect a
    /// file on the main actor, or accept a job with an unknown header: a
    /// generate is refused here once its body is in the form (the body's
    /// own 400s first), and validate and draft list it as a problem.
    func pendingLoRARefusal() -> HTTPResponse? {
        guard modelFamily.can(.lora),
              library.enabledLoRAs.contains(where: { library.isLoRAInfoPending($0) }) else { return nil }
        return .error(409, "a selected LoRA header is still being read", code: "lora_info_pending")
    }

    /// The rest of handleGenerateRequest for a video body: sets the form
    /// from it (or keeps the form for "from_form") and starts the job.
    private func startVideoGenerate(_ json: [String: Any], count: Int) -> HTTPResponse {
        // This request makes a video, whatever the window's composer shows.
        generationKind = .video
        // "frame_latents": false encodes the first/last frame images even
        // when they are generated images of the clip's size; true uses
        // their latents; absent follows the app's setting.
        frameLatentsOverride = nil
        if let value = json["frame_latents"] {
            guard let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
                return .error(400, "\"frame_latents\" must be true or false")
            }
            frameLatentsOverride = number.boolValue
        }
        // "from_form": true generates from the form as it is (e.g. a
        // project's saved form) instead of replacing it from this body.
        if let value = json["from_form"] {
            guard let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
                return .error(400, "\"from_form\" must be true or false")
            }
            if number.boolValue {
                let extra = Set(json.keys).subtracting(["from_form", "count", "kind", "frame_latents"])
                guard extra.isEmpty else {
                    return .error(400, "\"from_form\" can't be combined with \(extra.sorted().joined(separator: ", "))")
                }
                if let refusal = pendingLoRARefusal() { return refusal }
                guard canGenerate else {
                    return videoGenerateRefusal()
                }
                guard !isChained || project != nil else {
                    return .error(400, "a chained length needs an open project (POST /api/project/new or /api/project/open)")
                }
                generate(count: count)
                return .json(202, ["ok": true])
            }
        }
        var override = SamplingOverride()
        if let failure = applyVideoGenerateBody(json, override: &override) { return failure }
        if let refusal = pendingLoRARefusal() { return refusal }
        guard canGenerate else {
            return videoGenerateRefusal()
        }
        guard !isChained || project != nil else {
            return .error(400, "a chained length needs an open project (POST /api/project/new or /api/project/open)")
        }
        guard !isChained || count == 1 else {
            return .error(400, "a chained length makes one video; \"count\" must be 1")
        }
        samplingOverride = override.renoise == nil && override.audioShift == nil ? nil : override
        generate(count: count)
        return .json(202, ["ok": true])
    }

    /// The part of POST /api/generate that reads a video body into the
    /// form (and the LoRA stack), as it always has: every field set from
    /// the body, defaults for what it leaves out. Returns the refusal, or
    /// nil with `override` filled in. Shared with POST /api/validate and
    /// /api/draft, which put the form back afterwards or on a refusal
    /// (GenerationViewModel+APIForm.swift).
    func applyVideoGenerateBody(_ json: [String: Any], override overrideOut: inout SamplingOverride) -> HTTPResponse? {
        guard let requestedPrompt = (json["prompt"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
              !requestedPrompt.isEmpty else {
            return .error(400, "\"prompt\" is required")
        }
        // Checked before anything below touches the draft/LoRA state. The
        // engine params clamp to stepsRange, so an out-of-range value would
        // otherwise be accepted and silently run a different step count.
        var requestedSteps: Int?
        if let stepsValue = json["steps"] {
            if let choices = fixedSteps {
                guard let value = jsonInteger(stepsValue), choices.contains(value) else {
                    return .error(400, "\"steps\" must be \(modelFamily.stepChoicesText) for the active \(modelFamily.label) model")
                }
            }
            guard let value = jsonInteger(stepsValue), stepsRange.contains(value) else {
                return .error(400, "\"steps\" must be an integer from \(stepsRange.lowerBound) to \(stepsRange.upperBound)")
            }
            requestedSteps = value
        }
        // HyperFlow H3 Flash runs its own 4/6/8-step schedule on every
        // block; say so instead of quietly dropping what it cannot use.
        if isHyperFlow, let problem = hyperFlowRequestProblem(json) {
            return .error(400, "the active model is HyperFlow H3 Flash: \(problem)")
        }

        // Every field below is set from this request (defaulting when
        // omitted), not merged onto whatever the UI's form last held - a
        // script driving this endpoint shouldn't have to know or care what
        // a human last typed into the window.
        prompt = requestedPrompt

        if let profileRaw = json["size_profile"] as? String {
            guard let profile = SizeProfile(rawValue: profileRaw) else {
                return .error(400, "unknown size_profile \(profileRaw) - expected one of: "
                    + SizeProfile.allCases.map(\.rawValue).joined(separator: ", "))
            }
            sizeProfile = profile
        } else {
            sizeProfile = .square
        }

        // 1-15 s in one generation; 16-90 s (or "chained": true from 15 s)
        // by つなげて生成, joining clips of "chain_clip_seconds" (5 or 7).
        var wantsChain = false
        if let chainedValue = json["chained"] {
            guard let flag = chainedValue as? Bool else { return .error(400, "\"chained\" must be true or false") }
            wantsChain = flag
        }
        if let secondsValue = json["seconds"] {
            guard let value = jsonInteger(secondsValue), (1 ... chainedSecondsRange.upperBound).contains(value) else {
                return .error(400, "\"seconds\" must be an integer from 1 to \(chainedSecondsRange.upperBound)")
            }
            if wantsChain && value < chainedSecondsRange.lowerBound {
                return .error(400, "\"chained\" needs \"seconds\" of \(chainedSecondsRange.lowerBound) or more")
            }
            setDuration(seconds: value, chained: wantsChain)
        } else {
            setDuration(seconds: 5, chained: false)
        }
        if let clipValue = json["chain_clip_seconds"] {
            switch jsonInteger(clipValue) {
            case 5: chainClipLength = .five
            case 7: chainClipLength = .seven
            default: return .error(400, "\"chain_clip_seconds\" must be 5 or 7")
            }
        } else {
            chainClipLength = defaultChainClipLength
        }
        // クリップごとの指示: what each clip adds to "prompt", in order.
        if let value = json["clip_prompts"] {
            guard let list = value as? [String] else {
                return .error(400, "\"clip_prompts\" must be an array of strings")
            }
            clipPrompts = list
        } else {
            clipPrompts = []
        }
        // カスタムクリップ: "clips" lays the chain out clip by clip -
        // [{"seconds": 7, "prompt": "...", "images": "same" | "references" |
        // "frames", "reference_paths": [...], "first_frame_path": ...,
        // "last_frame_path": ..., "audio": "carry_on" | "file" | "none",
        // "audio_path": ..., "audio_offset": 0}, ...]; the first clip takes
        // the request's own images and lip sync.
        chainCustom = false
        customClips = []
        if let value = json["clips"] {
            guard let list = value as? [[String: Any]], !list.isEmpty else {
                return .error(400, "\"clips\" must be a non-empty array of objects")
            }
            var clips: [ChainClipSpec] = []
            for (index, item) in list.enumerated() {
                var clip = ChainClipSpec()
                if let seconds = item["seconds"] {
                    let range = ChainClipSpec.secondsRange
                    guard let value = jsonInteger(seconds), range.contains(value) else {
                        return .error(400, "clip \(index + 1): \"seconds\" must be an integer from \(range.lowerBound) to \(range.upperBound)")
                    }
                    clip.seconds = value
                }
                clip.prompt = (item["prompt"] as? String) ?? ""
                if let images = item["images"] {
                    guard let raw = images as? String, let parsed = ChainClipSpec.Images(rawValue: raw) else {
                        return .error(400, "clip \(index + 1): \"images\" must be same, references or frames")
                    }
                    clip.images = parsed
                }
                switch parseReferenceEntries(item["reference_paths"]) {
                case .success(let references): clip.references = references.map { ProjectDraft.Reference($0) }
                case .failure(let error): return .error(400, "clip \(index + 1): \(error.message)")
                }
                clip.firstFrame = item["first_frame_path"] as? String
                clip.lastFrame = item["last_frame_path"] as? String
                if let audio = item["audio"] {
                    let names: [String: ChainClipSpec.Audio] = ["carry_on": .carryOn, "file": .file, "none": .none]
                    guard let raw = audio as? String, let parsed = names[raw] else {
                        return .error(400, "clip \(index + 1): \"audio\" must be carry_on, file or none")
                    }
                    clip.audio = parsed
                }
                clip.audioPath = item["audio_path"] as? String
                clip.audioOffset = (item["audio_offset"] as? NSNumber)?.doubleValue ?? 0
                clips.append(clip)
            }
            // The API's paths are its caller's choice, as picked files are.
            noteInputsChosen(clips.flatMap(\.paths))
            customClips = clips
            chainCustom = true
            chained = true
        }
        // With reference images: whether each clip uses them (default yes).
        if let value = json["clip_references"] {
            guard let list = value as? [Bool] else {
                return .error(400, "\"clip_references\" must be an array of true/false")
            }
            clipReferences = list
        } else {
            clipReferences = []
        }

        if let modeRaw = json["compute_mode"] as? String {
            guard let mode = ComputeMode(rawValue: modeRaw) else {
                return .error(400, "unknown compute_mode \(modeRaw) - expected attentionCache, resident, or ssdStreaming")
            }
            computeMode = mode
        } else {
            computeMode = defaultComputeMode
        }
        // "gguf_int8_stream": true makes the int8 weights from the model's
        // GGUF instead of reading the int8 cache file, false reads the
        // file; omitted follows the app's setting (詳細設定). Checked
        // against the inputs and layers at the end.
        ggufInt8StreamOverride = nil
        if let value = json["gguf_int8_stream"] {
            guard let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
                return .error(400, "\"gguf_int8_stream\" must be true or false")
            }
            ggufInt8StreamOverride = number.boolValue
        }

        if let speedRaw = json["speed_mode"] as? String {
            guard let speed = SpeedMode(rawValue: speedRaw) else {
                return .error(400, "unknown speed_mode \(speedRaw) - expected quality, fast, or fastest")
            }
            speedMode = speed
        } else {
            speedMode = .quality
        }
        // Stored as given (default when omitted); a speed preset still runs
        // at reuse 1 - see effectiveDenoiseReuse. The engine rejects values
        // outside reuseRange and the params builder would clamp them
        // silently, so reject them here.
        if let reuse = json["reuse"] {
            guard let reuse = jsonInteger(reuse), reuseRange.contains(reuse) else {
                return .error(400, "\"reuse\" must be an integer from \(reuseRange.lowerBound) to \(reuseRange.upperBound)")
            }
            denoiseReuse = reuse
        } else {
            denoiseReuse = modelFamily.can(.stepReuse) ? defaultReuse : 1
        }

        if let layers = json["dit_layers"] {
            guard let layers = jsonInteger(layers), ditLayersRange.contains(layers) else {
                return .error(400, "\"dit_layers\" must be an integer in \(ditLayersRange.lowerBound)-\(ditLayersRange.upperBound)")
            }
            ditLayers = layers
        } else {
            ditLayers = defaultDitLayers
        }

        if let order = json["dit_layer_order"] {
            guard let name = order as? String, let order = DitLayerOrder(rawValue: name) else {
                return .error(400, "\"dit_layer_order\" must be \"hyperflow\" or \"h3tiny\"")
            }
            ditLayerOrder = order
        } else {
            ditLayerOrder = .hyperflow
        }

        if let fast = json["fast_attention"] {
            guard let fast = fast as? Bool else {
                return .error(400, "\"fast_attention\" must be true or false")
            }
            if fast && !fastAttentionAvailable {
                return .error(400, "fast_attention is not available on this build/device")
            }
            fastAttention = fast
        } else {
            fastAttention = false
        }
        // Sol-Attn (experimental): "sol_attention": true, with "sol_tau"
        // 0.5 (default) or 1.0 - the two values 詳細設定 offers.
        // "text_encoder": "standard" (H3's own, the default) or a light one
        // (GET /api/text-encoders), text to video only.
        if let value = json["text_encoder"] {
            guard let id = value as? String, let choice = TextEncoderChoice(rawValue: id) else {
                return .error(400, "\"text_encoder\" must be one of " + TextEncoderChoice.allCases.map { "\"\($0.rawValue)\"" }.joined(separator: ", "))
            }
            textEncoder = choice
        } else {
            textEncoder = .standard
        }
        if let sol = json["sol_attention"] {
            guard let sol = sol as? Bool else {
                return .error(400, "\"sol_attention\" must be true or false")
            }
            if sol && !fastAttentionAvailable {
                return .error(400, "sol_attention is not available on this build/device")
            }
            if sol && fastAttention {
                return .error(400, "\"sol_attention\" and \"fast_attention\" cannot both be true")
            }
            solAttention = sol
        } else {
            solAttention = false
        }
        if let tauValue = json["sol_tau"] {
            guard let tau = (tauValue as? NSNumber)?.doubleValue,
                  let strength = SolStrength.allCases.first(where: { $0.tau == tau }) else {
                return .error(400, "\"sol_tau\" must be 0.5 or 1.0")
            }
            solStrength = strength
        } else {
            solStrength = .moderate
        }

        // A JSON number, or a decimal string for clients whose JSON numbers
        // are doubles and would round a large seed.
        if let seedValue = json["seed"] {
            guard let seed = jsonUInt64(seedValue) else {
                return .error(400, "\"seed\" must be an integer from 0 to \(UInt64.max), as a number or a decimal string")
            }
            seedFixed = true
            seedText = String(seed)
        } else {
            seedFixed = false
        }

        let firstFrame = json["first_frame_path"] as? String
        let lastFrame = json["last_frame_path"] as? String
        let references: [H3ReferenceInput]
        switch parseReferenceEntries(json["reference_paths"]) {
        case .success(let parsed): references = parsed
        case .failure(let error): return .error(400, error.message)
        }

        if firstFrame != nil || lastFrame != nil {
            if !references.isEmpty {
                return .error(400, "first_frame_path/last_frame_path cannot be combined with reference_paths")
            }
            creationMethod = .image
            imageInputMode = .firstLastFrame
            noteInputsChosen([firstFrame, lastFrame].compactMap { $0 })
            firstFramePath = firstFrame
            lastFramePath = lastFrame
        } else if !references.isEmpty {
            creationMethod = .image
            imageInputMode = .referenceImage
            noteInputsChosen(references.map(\.path))
            referenceImages = references
        } else {
            creationMethod = .text
        }

        // "continue_from": a video of the open project to continue (its last
        // 22 frames carried over); its size must match "size_profile".
        // Omitted means a fresh clip. Like この動画の続きを作る, but the
        // request's own prompt and settings are used as given.
        if let source = json["continue_from"] {
            guard let name = source as? String,
                  let video = projectVideos.first(where: { $0.url.lastPathComponent == name }) else {
                return .error(400, "\"continue_from\" must name a video listed by GET /api/project")
            }
            guard canContinue(video), let record = video.record else {
                return .error(400, "\(name) has no saved latents to continue from")
            }
            if creationMethod == .image && imageInputMode == .firstLastFrame {
                return .error(400, "continue_from cannot be combined with first/last frames (references are fine)")
            }
            // An imported video carries over what its latent file was made for.
            let latent = continuationLatent(of: video) ?? ProjectFiles.latentURL(for: video.url)
            let frames = record.importedFrom != nil
                ? (ProjectFiles.latentFrames(latent) ?? continuationFrames) : continuationFrames
            continuation = ContinuationSource(videoURL: video.url, latentURL: latent,
                                              sizeProfileRaw: record.draft.sizeProfile, frames: frames,
                                              enlargement: enlargement(of: video))
        } else {
            continuation = nil
        }

        // Lip sync: "forced_audio_path" holds that file's audio as the
        // soundtrack, from "forced_audio_offset" seconds on (default 0).
        // Works with every creation method; omitted means off.
        if let forced = json["forced_audio_path"] {
            guard let path = forced as? String, !path.isEmpty else {
                return .error(400, "\"forced_audio_path\" must be a file path")
            }
            guard FileManager.default.fileExists(atPath: path) else {
                return .error(400, "forced_audio_path not found: \(path)")
            }
            var offset = 0.0
            if let value = json["forced_audio_offset"] {
                guard let number = value as? NSNumber, number.doubleValue.isFinite,
                      number.doubleValue >= 0 else {
                    return .error(400, "\"forced_audio_offset\" must be a number of seconds >= 0")
                }
                offset = number.doubleValue
            }
            noteInputsChosen([path])
            forcedAudioPath = path
            forcedAudioOffset = offset
        } else {
            if json["forced_audio_offset"] != nil {
                return .error(400, "\"forced_audio_offset\" needs \"forced_audio_path\"")
            }
            forcedAudioPath = nil
            forcedAudioOffset = 0
        }

        // "loras": [{"name": ..., "strength": 0.8}, ...] (or bare names)
        // replaces the stack; the older single "lora_name"/"lora_scale"
        // pair still works. Neither means no LoRA. Strength multiplies the
        // adapter's own alpha/rank scale; omitted keeps the entry's own.
        // "sampler" ("auto", "euler", "renoise") and "audio_shift" (0 =
        // auto) set the entry's own step rule and audio shift, like モデル管理.
        guard let requested = requestedLoRAs(in: json) else {
            return .error(400, "each \"loras\" item must be a name or {\"name\", \"strength\"}")
        }
        if requested.count > maxStackedLoRAs {
            return .error(400, "at most \(maxStackedLoRAs) LoRAs can be stacked")
        }
        var stack: [(entry: LoRAEntry, strength: Any?, sampler: LoRASampler?, audioShift: Double?)] = []
        for (name, strength, sampler, audioShift) in requested {
            guard let entry = library.loras.first(where: { $0.name == name }) else {
                return .error(400, "unknown LoRA \(name) - see GET /api/loras")
            }
            if let strength, !(strength is NSNumber) {
                return .error(400, "strength for \(name) must be a number")
            }
            var samplerChoice: LoRASampler?
            if let sampler {
                guard let text = sampler as? String, let choice = LoRASampler(rawValue: text) else {
                    return .error(400, "sampler for \(name) must be \"auto\", \"euler\" or \"renoise\"")
                }
                samplerChoice = choice
            }
            var shift: Double?
            if let audioShift {
                guard let number = audioShift as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                      (0 ... 100).contains(number.doubleValue) else {
                    return .error(400, "audio_shift for \(name) must be a number from 0 (auto) to 100")
                }
                shift = number.doubleValue
            }
            stack.append((entry, strength, samplerChoice, shift))
        }
        // Pika-H3-Flex brings its own settings: what contradicts them is
        // refused, not dropped.
        if let problem = pikaFlexRequestProblem(json, stack: stack.map {
            PikaFlexRequestLoRA(entry: $0.entry, strength: ($0.strength as? NSNumber)?.doubleValue,
                                sampler: $0.sampler, audioShift: $0.audioShift)
        }) {
            return .error(400, problem)
        }
        for (entry, strength, sampler, audioShift) in stack {
            if let strength { library.setLoRAScale(id: entry.id, scaleText: "\(strength)") }
            if let sampler { library.setLoRASampler(id: entry.id, sampler) }
            if let audioShift {
                library.setLoRAAudioShift(id: entry.id, text: audioShift > 0 ? audioShift.formatted(.number.grouping(.never)) : "")
            }
        }
        library.setEnabledLoRAs(Set(stack.map { $0.entry.id }))

        // After the LoRAs are settled: enabling a Turbo LoRA moves the draft
        // to its recommended steps (followTurboLoRASteps), which an explicit
        // "steps" in the request still overrides.
        let turboSteps = library.enabledLoRAs.first { $0.recommendedSteps != nil }?.recommendedSteps
        steps = requestedSteps ?? (fixedSteps != nil ? modelFamily.defaultSteps
                                                     : turboSteps ?? defaultStepsForAPI)

        // "sampler" ("auto", "euler", "renoise") and "audio_shift" (0 =
        // auto) override, for this one generation, the step rule and audio
        // shift the enabled LoRAs' metadata recommends - for A/B tests.
        var override = SamplingOverride()
        if let sampler = json["sampler"] {
            switch sampler as? String {
            case "auto"?: break
            case "euler"?: override.renoise = false
            case "renoise"?: override.renoise = true
            default: return .error(400, "\"sampler\" must be \"auto\", \"euler\" or \"renoise\"")
            }
        }
        if let shift = json["audio_shift"] {
            guard let number = shift as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                  (0 ... 100).contains(number.doubleValue) else {
                return .error(400, "\"audio_shift\" must be a number from 0 (auto) to 100")
            }
            if number.doubleValue > 0 { override.audioShift = number.floatValue }
        }
        overrideOut = override

        // "codecopsd": true asks for 参照を圧縮（実験的）; omitted is off.
        // After everything it depends on (references, continuation, length,
        // attention, speed, layers) is in the form.
        // Pika-H3-Flex keeps a switch of its own (codecopsdChoice).
        var compress = false
        if let value = json["codecopsd"] {
            guard let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
                return .error(400, "\"codecopsd\" must be true or false")
            }
            if number.boolValue, let block = codecopsdBlock {
                return .error(400, "\"codecopsd\" \(block.apiMessage)")
            }
            compress = number.boolValue
        }
        compressReferences = compress && !usesPikaFlex
        compressPikaReferences = compress && usesPikaFlex
        // "codecopsd_correction": true adds 参照補正 (Pika-H3-Flex's Ref2VA
        // adapter with "codecopsd": true); omitted is off. Its file is
        // optional: a request for it without one is a 409, never run
        // without the correction.
        correctReferences = false
        if let value = json["codecopsd_correction"] {
            guard let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
                return .error(400, "\"codecopsd_correction\" must be true or false")
            }
            if number.boolValue {
                guard compress else {
                    return .error(400, "\"codecopsd_correction\" needs \"codecopsd\": true")
                }
                guard usesPikaFlex else {
                    return .error(400, "\"codecopsd_correction\" needs Pika-H3-Flex's Ref2VA adapter in \"loras\"")
                }
                correctReferences = true
                if codecopsdCorrectionUnavailableReason != nil {
                    correctReferences = false
                    return .error(400, "\"codecopsd_correction\" cannot be combined with fast attention")
                }
                if let problem = CodecOPSDCorrection.shared.state.apiProblem {
                    return .error(409, "\"codecopsd_correction\": \(problem)")
                }
            }
        }
        // "gguf_int8_stream": true, once the inputs (which transformer),
        // the compute mode, the layers, the adapters and 参照補正 are in the
        // form: what WeightSourceRule refuses it for is a 400 (the int8
        // cache file it does not need is no reason). For つなげて生成, the
        // transformers its clips run (references in the first clip only:
        // Ref2VA, then FL2VA), never one no clip runs.
        if ggufInt8StreamOverride == true {
            if effectiveComputeMode != .attentionCache {
                return .error(400, "\"gguf_int8_stream\" needs compute_mode attentionCache")
            }
            if let message = WeightSourceRule.streamRequestProblem(
                jobs: currentWeightSourceJobs, available: { self.ggufInt8StreamAvailable(usesReferences: $0) },
                defaultLayers: defaultDitLayers) {
                return .error(400, message)
            }
        }
        return nil
    }
}

/// h3.h's own default - kept here rather than importing CH3 into this
/// small API file just for one constant.
private let defaultStepsForAPI = 20

extension GenerationViewModel {
    /// What a /api/generate body asks for that HyperFlow H3 Flash cannot do
    /// (h3.c would refuse it), or nil.
    func hyperFlowRequestProblem(_ json: [String: Any]) -> String? {
        func number(_ key: String) -> Double? { (json[key] as? NSNumber)?.doubleValue }
        if let speed = json["speed_mode"] as? String, speed != SpeedMode.quality.rawValue {
            return "\"speed_mode\" must be quality (it runs every block at every step)"
        }
        if let reuse = number("reuse"), reuse != 1 { return "\"reuse\" must be 1" }
        if let layers = number("dit_layers"), Int(layers) != defaultDitLayers {
            return "\"dit_layers\" must be omitted or \(defaultDitLayers)"
        }
        if let order = json["dit_layer_order"] as? String, order != DitLayerOrder.hyperflow.rawValue {
            return "\"dit_layer_order\" must be omitted or hyperflow"
        }
        if let list = json["loras"] as? [Any], !list.isEmpty { return "LoRAs do not apply to it" }
        if let name = json["lora_name"] as? String, !name.isEmpty { return "LoRAs do not apply to it" }
        if (json["sampler"] as? String) == "renoise" { return "it has no re-noise sampler" }
        if let shift = number("audio_shift"), shift > 0, shift != 3 { return "its audio shift is fixed at 3" }
        return nil
    }
}

/// A JSON number as an Int. JSONSerialization hands booleans back as
/// NSNumber too, and `true as? Int` succeeds as 1 - so without this check
/// "reuse": true would quietly run reuse 1.
/// "reference_paths": an array of paths, or of {"path", "strength"?,
/// "member"?} objects for RefMods (a plain .safetensors path is a RefMod at
/// strength 1, single-latent file), or of {"path", "sound"?} for videos
/// ("sound": true uses the video's own sound too). Absent or null means none.
struct ReferenceParseError: Error { let message: String }

func refModKindName(_ kind: H3RefModKind) -> String {
    switch kind {
    case .image: return "image"
    case .video: return "video"
    case .audio: return "audio"
    }
}

func parseReferenceEntries(_ value: Any?) -> Result<[H3ReferenceInput], ReferenceParseError> {
    guard let value, !(value is NSNull) else { return .success([]) }
    guard let list = value as? [Any] else {
        return .failure(ReferenceParseError(message: "\"reference_paths\" must be an array of paths or {\"path\", \"strength\", \"member\", \"sound\"} objects"))
    }
    var references: [H3ReferenceInput] = []
    for (index, item) in list.enumerated() {
        if let path = item as? String {
            references.append(H3ReferenceInput(kind: referenceKind(forPath: path), path: path))
            continue
        }
        guard let object = item as? [String: Any], let path = object["path"] as? String, !path.isEmpty else {
            return .failure(ReferenceParseError(message: "reference \(index + 1) must be a path or an object with \"path\""))
        }
        var reference = H3ReferenceInput(kind: referenceKind(forPath: path), path: path)
        if let raw = object["strength"], !(raw is NSNull) {
            // Not `raw is Bool`: a JSON 1 or 1.0 is an NSNumber that bridges to Bool too.
            guard let number = raw as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                  number.doubleValue > 0, number.doubleValue <= 1 else {
                return .failure(ReferenceParseError(message: "reference \(index + 1): \"strength\" must be a number above 0 and at most 1"))
            }
            reference.strength = number.floatValue
        }
        if let raw = object["member"], !(raw is NSNull) {
            guard let member = jsonInteger(raw), member >= -1 else {
                return .failure(ReferenceParseError(message: "reference \(index + 1): \"member\" must be a member index (0-based) or -1"))
            }
            reference.member = Int32(member)
        }
        if reference.kind != .refmod && (object["strength"] != nil || object["member"] != nil) {
            return .failure(ReferenceParseError(message: "reference \(index + 1): \"strength\" and \"member\" apply to RefMod (.safetensors) files only"))
        }
        if let raw = object["sound"], !(raw is NSNull) {
            guard let number = raw as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
                return .failure(ReferenceParseError(message: "reference \(index + 1): \"sound\" must be true or false"))
            }
            guard reference.kind == .video else {
                return .failure(ReferenceParseError(message: "reference \(index + 1): \"sound\" applies to video files only"))
            }
            reference.includeEmbeddedAudio = number.boolValue
        }
        references.append(reference)
    }
    return .success(references)
}

private func jsonInteger(_ value: Any) -> Int? {
    guard let number = value as? NSNumber,
          CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
    return value as? Int
}

/// A seed: a non-negative JSON integer, or a string of decimal digits.
private func jsonUInt64(_ value: Any) -> UInt64? {
    if let text = value as? String {
        guard !text.isEmpty, text.allSatisfy({ $0.isASCII && $0.isNumber }) else { return nil }
        return UInt64(text)
    }
    guard let number = value as? NSNumber,
          CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
    return value as? UInt64
}

/// Whether a browser sent this on behalf of a page from another origin.
/// Browsers mark such requests with Origin (or "null" from a file:// page)
/// and Sec-Fetch-Site - an <img> GET carries at least the latter; scripts
/// and curl send neither.
private func isFromAnotherSite(_ request: HTTPRequest) -> Bool {
    if let origin = request.headers["origin"]?.lowercased(),
       origin != "http://127.0.0.1:\(h3APIPort)", origin != "http://localhost:\(h3APIPort)" {
        return true
    }
    if let site = request.headers["sec-fetch-site"]?.lowercased(), site == "cross-site" || site == "same-site" {
        return true
    }
    return false
}
