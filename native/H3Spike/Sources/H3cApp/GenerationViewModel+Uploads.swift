import Foundation

// "upload:<upload_id>" in a generation request (GitHub issue #18): an image
// sent with POST /api/uploads, named where a request takes an image path -
// an edit's "references", "first_frame_path", "last_frame_path",
// "reference_paths" (a string or an object's "path") and the same fields of
// "clips". Nothing else in a request is read for it (a prompt that happens
// to start with "upload:" is a prompt). The request's client_request_id is
// compared against the body as it was sent, never against the paths the
// uploads stand for, so a retry is the same request whatever happened to
// the uploads since.
//
// When the result goes into a project (always for images; for videos when
// one is open), the uploads are copied into its references folder first and
// the request runs with the copies - neither the form nor project.json ever
// names the caches folder, and the project keeps working after the uploads
// are deleted or expire. Without a project a video job reads the upload
// itself, which is then held (not deleted, not expired) until the job ends.

enum UploadReferences {
    static let prefix = "upload:"

    /// A request that names an upload wrongly (400).
    struct Problem: Error {
        let message: String
        let code: String
        var response: HTTPResponse { .error(400, message, code: code) }
    }

    /// The upload a value names: nil when it does not start with "upload:"
    /// (a path, as before); a value that does but is not "upload:" and an
    /// upload_id is refused, never read as a path.
    static func id(_ value: String) throws -> UUID? {
        guard value.hasPrefix(prefix) else { return nil }
        let token = String(value.dropFirst(prefix.count))
        guard token.utf8.count == 36, token.utf8.allSatisfy({ $0 < 128 }), let id = UUID(uuidString: token) else {
            throw Problem(message: "\"\(value)\" is not \"upload:\" followed by an upload_id from POST /api/uploads",
                          code: "malformed_upload_ref")
        }
        return id
    }

    /// Calls `visit` for every path a request of `kind` gives ("image" or
    /// "video"), with the field it is in and whether that field takes
    /// images, and puts back what it returns (nil keeps the value). The
    /// order of the paths and how often each is named stay as they are.
    static func visitPaths(_ json: [String: Any], kind: String,
                           _ visit: (_ value: String, _ field: String, _ takesImages: Bool) throws -> String?) throws -> [String: Any] {
        var body = json
        func one(_ value: Any?, _ field: String, takesImages: Bool = true) throws -> Any? {
            guard let text = value as? String else { return value }
            return try visit(text, field, takesImages) ?? text
        }
        func list(_ value: Any?, _ field: String) throws -> Any? {
            guard let items = value as? [Any] else { return value }
            var result: [Any] = []
            for (index, item) in items.enumerated() {
                if let text = item as? String {
                    result.append(try visit(text, "\(field)[\(index)]", true) ?? text)
                } else if var object = item as? [String: Any], let path = object["path"] as? String {
                    object["path"] = try visit(path, "\(field)[\(index)].path", true) ?? path
                    result.append(object)
                } else {
                    result.append(item)
                }
            }
            return result
        }
        if kind == "image" {
            if body["references"] != nil { body["references"] = try list(body["references"], "references") }
            return body
        }
        for key in ["first_frame_path", "last_frame_path"] where body[key] != nil {
            body[key] = try one(body[key], key)
        }
        if body["reference_paths"] != nil { body["reference_paths"] = try list(body["reference_paths"], "reference_paths") }
        if body["forced_audio_path"] != nil {
            body["forced_audio_path"] = try one(body["forced_audio_path"], "forced_audio_path", takesImages: false)
        }
        if let clips = body["clips"] as? [Any] {
            var result: [Any] = []
            for (index, item) in clips.enumerated() {
                guard var clip = item as? [String: Any] else { result.append(item); continue }
                for key in ["first_frame_path", "last_frame_path"] where clip[key] != nil {
                    clip[key] = try one(clip[key], "clips[\(index)].\(key)")
                }
                if clip["reference_paths"] != nil {
                    clip["reference_paths"] = try list(clip["reference_paths"], "clips[\(index)].reference_paths")
                }
                if clip["audio_path"] != nil {
                    clip["audio_path"] = try one(clip["audio_path"], "clips[\(index)].audio_path", takesImages: false)
                }
                result.append(clip)
            }
            body["clips"] = result
        }
        return body
    }

    /// The uploads a request names, each once, in the order first named.
    static func ids(in json: [String: Any], kind: String) throws -> [UUID] {
        var ids: [UUID] = []
        _ = try visitPaths(json, kind: kind) { value, field, takesImages in
            guard let id = try id(value) else { return nil }
            guard takesImages else {
                throw Problem(message: "\"\(field)\" takes an audio or video file; an upload is an image",
                              code: "upload_not_allowed")
            }
            if !ids.contains(id) { ids.append(id) }
            return nil
        }
        return ids
    }

    /// The request with each upload replaced by `paths[id]`.
    static func rewrite(_ json: [String: Any], kind: String, paths: [UUID: String]) throws -> [String: Any] {
        try visitPaths(json, kind: kind) { value, _, _ in try id(value).flatMap { paths[$0] } }
    }
}

extension GenerationViewModel {
    /// Every request names uploads as "upload:<id>", so each use is held:
    /// a path into the uploads folders is refused (as it is for every
    /// request on the way in, handleAPIRequest; again here for the fields
    /// an upload may stand in).
    private func uploadsFolderRefusal(_ json: [String: Any], kind: String) -> UploadReferences.Problem? {
        let snapshot = ProtectedPathSnapshot(uploadStore.protectedFolders)
        do {
            _ = try UploadReferences.visitPaths(json, kind: kind) { value, field, _ in
                guard !value.hasPrefix(UploadReferences.prefix) else { return nil }
                if let refusal = ProtectedPaths.refusal(snapshot.verdict(for: value), field: field) {
                    let object = (try? JSONSerialization.jsonObject(with: refusal.body)) as? [String: Any]
                    throw UploadReferences.Problem(message: object?["error"] as? String ?? "refused",
                                                   code: object?["code"] as? String ?? "upload_path_not_allowed")
                }
                return nil
            }
        } catch let problem as UploadReferences.Problem {
            return problem
        } catch {}
        return nil
    }

    /// The uploads a request names (none for most), or the refusal.
    private func namedUploads(_ json: [String: Any], kind: String) -> Result<[UUID], UploadReferences.Problem> {
        do {
            let ids = try UploadReferences.ids(in: json, kind: kind)
            if let problem = uploadsFolderRefusal(json, kind: kind) { return .failure(problem) }
            return .success(ids)
        } catch let problem as UploadReferences.Problem {
            return .failure(problem)
        } catch {
            return .failure(.init(message: "the request's paths could not be read", code: "malformed_upload_ref"))
        }
    }

    /// Copies the held uploads into the project's references folder, off
    /// the main actor (APFS makes each a clone): the copies' paths, by upload.
    private func copyUploads(_ paths: [UUID: String], into projectURL: URL) async throws -> [UUID: String] {
        let container = uploadStore.directory
        copyingUploads += 1
        defer { copyingUploads -= 1 }
        return try await Task.detached(priority: .userInitiated) {
            var copies: [UUID: String] = [:]
            for (id, path) in paths {
                copies[id] = try ProjectFiles.importReference(path, into: projectURL, inside: container)
            }
            return copies
        }.value
    }

    private func copyRefusal(_ error: Error) -> HTTPResponse {
        let code = (error as? POSIXError).map { $0.code.rawValue } ?? posixCode(of: error)
        if code == ENOSPC {
            return .error(507, "the uploaded images could not be copied into the project: the disk is full", code: "disk_full")
        }
        APIUploadStore.log.error("copying uploads into a project: \(String(describing: error), privacy: .public)")
        return .error(500, "the uploaded images could not be copied into the project", code: "copy_failed")
    }

    private func rewritten(_ request: HTTPRequest, _ json: [String: Any], kind: String,
                           paths: [UUID: String]) -> HTTPRequest? {
        guard let body = try? UploadReferences.rewrite(json, kind: kind, paths: paths),
              let data = try? JSONSerialization.data(withJSONObject: body) else { return nil }
        return HTTPRequest(method: request.method, path: request.path, query: request.query,
                           headers: request.headers, body: data)
    }

    /// POST /api/generate, with any uploads it names resolved.
    func handleGenerateWithUploads(_ request: HTTPRequest) async -> HTTPResponse {
        guard let json = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any] else {
            return handleGenerateWithJob(request)
        }
        let kind = (json["kind"] as? String) == "image" ? "image" : "video"
        let ids: [UUID]
        switch namedUploads(json, kind: kind) {
        case .success(let named): ids = named
        case .failure(let problem): return problem.response
        }
        guard !ids.isEmpty else { return handleGenerateWithJob(request) }
        // A retry of a request already accepted gets its job, even once its
        // uploads have gone.
        if let earlier = earlierJobResponse(json) { return earlier }
        guard !isGenerating else { return .error(409, "a generation is already running", code: "generation_running") }
        let held: UploadLease
        do {
            held = try uploadStore.acquire(ids)
        } catch let error as UploadStoreError {
            return error.response
        } catch {
            return UploadStoreError.io(String(describing: error)).response
        }
        defer { uploadStore.release(held) }
        var paths = held.paths
        if kind == "image" || project != nil {
            // An image always goes into a project (an untitled one when none
            // is open), so the uploads are copied before anything else.
            if project == nil { startUntitledProject() }
            guard let projectURL = project?.url else {
                return .error(500, projectMessage ?? "no project could be started for the images")
            }
            do {
                paths = try await copyUploads(paths, into: projectURL)
            } catch {
                return copyRefusal(error)
            }
            guard project?.url == projectURL else {
                return .error(409, "the open project changed while the uploaded images were copied into it; nothing was started",
                              code: "project_changed")
            }
        }
        guard let resolved = rewritten(request, json, kind: kind, paths: paths) else {
            return .error(400, "expected a JSON object body")
        }
        // Checks the client_request_id again: a retry may have got in
        // while the copies were made.
        return handleGenerateWithJob(resolved, hashing: json)
    }

    /// POST /api/validate (draft false) and /api/draft (draft true), with
    /// any uploads resolved. validate copies nothing; a draft into an open
    /// project gets copies there, as a generation would. What they answer
    /// names uploads as "upload:<id>" again.
    func handleValidateOrDraftWithUploads(_ request: HTTPRequest, draft: Bool) async -> HTTPResponse {
        guard let json = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any] else {
            return handleValidateOrDraft(request, draft: draft)
        }
        // validate answers a request it cannot take with 200 and valid: false.
        func refuse(_ response: HTTPResponse) -> HTTPResponse {
            guard !draft else { return response }
            let object = (try? JSONSerialization.jsonObject(with: response.body)) as? [String: Any] ?? [:]
            var reply: [String: Any] = ["valid": false, "status": response.status,
                                        "error": object["error"] as? String ?? "refused", "form_revision": formRevision]
            if let code = object["code"] { reply["code"] = code }
            return .json(200, reply)
        }
        let ids: [UUID]
        switch namedUploads(json, kind: "video") {
        case .success(let named): ids = named
        case .failure(let problem): return refuse(problem.response)
        }
        guard !ids.isEmpty else { return replacingUploadPaths(in: handleValidateOrDraft(request, draft: draft)) }
        let held: UploadLease
        do {
            held = try uploadStore.acquire(ids)
        } catch let error as UploadStoreError {
            return refuse(error.response)
        } catch {
            return refuse(UploadStoreError.io(String(describing: error)).response)
        }
        defer { uploadStore.release(held) }
        var paths = held.paths
        if draft, let projectURL = project?.url {
            // The checks handleValidateOrDraft makes first, so nothing is
            // copied for a draft it would refuse (it makes them again).
            guard !isGenerating else { return .error(409, "a generation is running; the form was not changed") }
            if let expected = json["expected_form_revision"] as? String, expected != formRevision {
                return .error(409, "the form changed since revision \(expected) (now \(formRevision)); nothing was changed")
            }
            do {
                paths = try await copyUploads(paths, into: projectURL)
            } catch {
                return copyRefusal(error)
            }
            guard project?.url == projectURL else {
                return .error(409, "the open project changed while the uploaded images were copied into it; the form was not changed",
                              code: "project_changed")
            }
        }
        guard let resolved = rewritten(request, json, kind: "video", paths: paths) else {
            return refuse(.error(400, "expected a JSON object body"))
        }
        return replacingUploadPaths(in: handleValidateOrDraft(resolved, draft: draft))
    }

    /// DELETE /api/uploads/{upload_id}: 204, or 404 (unknown, expired,
    /// already deleted), 409 (a job reads it) or 400 (not an upload_id).
    func handleUploadDelete(_ request: HTTPRequest) -> HTTPResponse {
        let rest = String(request.path.dropFirst("/api/uploads/".count))
        guard !rest.contains("/"), rest.utf8.count == 36, let id = UUID(uuidString: rest) else {
            return .error(400, "the path must be /api/uploads/<upload_id>", code: "malformed_upload_id")
        }
        do {
            try uploadStore.delete(id)
            return HTTPResponse(status: 204)
        } catch let error as UploadStoreError {
            return error.response
        } catch {
            return UploadStoreError.io(String(describing: error)).response
        }
    }

    /// The form's inputs a generation of `kind` reads: for a video the
    /// images of the 作り方 in use (as makeRequest picks them), the sound
    /// and, while a chain uses them, the custom clips' files; for an image
    /// its reference pictures. formInputPaths also has what the form keeps
    /// from another mode, which nothing reads: uploads named only there are
    /// neither required nor held.
    func activeFormInputPaths(kind: GenerationKind) -> [String] {
        if kind == .image { return imageEditReferences }
        return [effectiveFirstFramePath, effectiveLastFramePath, forcedAudioPath].compactMap { $0 }
            + effectiveReferenceImages.map(\.path) + (usesCustomClips ? customClips.flatMap(\.paths) : [])
    }

    /// Holds the uploads the form names (a draft made without a project)
    /// for the job just accepted, until it ends (releaseJobUploads).
    func holdFormUploads(forJob id: String, kind: GenerationKind) {
        let ids = uploadStore.ids(forPaths: activeFormInputPaths(kind: kind))
        guard !ids.isEmpty, let lease = try? uploadStore.acquire(ids, allowExpired: true) else { return }
        apiUploadLeases[id] = lease
    }

    /// For "from_form": a path in the form that reaches the uploads folders
    /// but is no kept upload's image (a staging file, the first design's
    /// folder), as the answer to give; nil when there is none.
    func formUploadsFolderRefusal(kind: GenerationKind) -> HTTPResponse? {
        let paths = activeFormInputPaths(kind: kind).filter { uploadStore.id(forPath: $0) == nil }
        guard !paths.isEmpty else { return nil }
        let snapshot = ProtectedPathSnapshot(uploadStore.protectedFolders)
        for path in paths {
            if let refusal = ProtectedPaths.refusal(snapshot.verdict(for: path)) { return refusal }
        }
        return nil
    }

    /// For "from_form": the uploads the form names, held while the
    /// generation starts (nil when it names none), or the 404 for one gone.
    func holdFormUploadsForRequest(kind: GenerationKind) -> Result<UploadLease?, UploadStoreError> {
        let ids = uploadStore.ids(forPaths: activeFormInputPaths(kind: kind))
        guard !ids.isEmpty else { return .success(nil) }
        do {
            return .success(try uploadStore.acquire(ids))
        } catch let error as UploadStoreError {
            return .failure(error)
        } catch {
            return .failure(.io(String(describing: error)))
        }
    }

    /// Every generation holds the uploads its form names while it runs,
    /// whether the API or the window started it: a draft made without a
    /// project leaves an upload's image in the form, and a generation
    /// started from the window then reads it from the uploads folder, where
    /// nothing else would keep it from being deleted or expiring meanwhile
    /// (DELETE gets 409 while it runs). Each is held on its own, so one that
    /// is gone leaves the others held (the engine then cannot read that
    /// one, as for any input file that is gone). Released once the
    /// generation has stopped and nothing began again at once (a batch's
    /// next video, a start after the references were copied).
    func holdFormUploadsWhileGenerating(_ generating: Bool) {
        generationHoldsUploads = generating
        if generating {
            guard generationUploadLeases.isEmpty else { return }
            generationUploadLeases = uploadStore.ids(forPaths: activeFormInputPaths(kind: generationKind)).compactMap {
                try? uploadStore.acquire([$0], allowExpired: true)
            }
        } else if !generationUploadLeases.isEmpty {
            Task { @MainActor [weak self] in
                guard let self, !self.generationHoldsUploads else { return }
                let leases = self.generationUploadLeases
                self.generationUploadLeases = []
                for lease in leases { self.uploadStore.release(lease) }
            }
        }
    }

    func releaseJobUploads(_ id: String) {
        if let lease = apiUploadLeases.removeValue(forKey: id) { uploadStore.release(lease) }
    }

    /// The answer with every path of an upload's image named as
    /// "upload:<id>" (GET /api/status, validate's normalized, draft's form).
    func replacingUploadPaths(in response: HTTPResponse) -> HTTPResponse {
        let store = uploadStore
        let folder = store.directory.path + "/"
        // Most answers name no upload: only those with an upload's file name are read.
        guard response.headers["Content-Type"] == "application/json",
              response.body.range(of: Data("upload-".utf8)) != nil,
              let object = try? JSONSerialization.jsonObject(with: response.body) else { return response }
        func walk(_ value: Any) -> Any {
            switch value {
            case let text as String:
                guard text.hasPrefix(folder), let id = store.id(forPath: text) else { return text }
                return UploadReferences.prefix + id.uuidString.lowercased()
            case let list as [Any]:
                return list.map(walk)
            case let dictionary as [String: Any]:
                return dictionary.mapValues(walk)
            default:
                return value
            }
        }
        var replaced = response
        replaced.body = (try? JSONSerialization.data(withJSONObject: walk(object), options: [.sortedKeys])) ?? response.body
        return replaced
    }

    /// GET /api/capabilities' "uploads".
    var uploadCapabilities: [String: Any] {
        let limits = uploadStore.limits
        return ["enabled": UploadFeature.unavailableReason == nil, "field": "file", "ref_prefix": UploadReferences.prefix,
                "allowed_content_types": limits.allowedContentTypes, "max_files": 1,
                "max_bytes": limits.maxBytes, "max_body_bytes": limits.maxBodyBytes, "max_pixels": limits.maxPixels,
                "max_concurrent": limits.maxConcurrent, "quota_bytes": limits.quotaBytes,
                "ttl_seconds": Int(limits.ttlSeconds), "idle_timeout_seconds": limits.idleTimeoutSeconds,
                "body_timeout_seconds": limits.bodyTimeoutSeconds, "requires_content_length": true,
                // How an image is kept (v1.1): a new RGBA8 PNG of its pixels.
                "max_stored_bytes": limits.maxStoredBytes, "stored_content_type": "image/png",
                "max_concurrent_decodes": limits.maxConcurrentDecodes,
                "normalization_profile": APIUploadRecord.profile,
                "fields": ["image": ["references"],
                           "video": ["first_frame_path", "last_frame_path", "reference_paths",
                                     "clips[].first_frame_path", "clips[].last_frame_path", "clips[].reference_paths"]]]
    }
}
