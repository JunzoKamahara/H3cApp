import Combine
import CryptoKit
import Foundation

// Jobs for the API (docs/plans/PROMPT_PLAN.ja.md 10, H5): every generation
// POST /api/generate accepts gets an ID, a record of what came of it and,
// when the client sent one, its "client_request_id". The same client ID
// with the same request returns the same job instead of a second
// generation; the same ID with another request is refused. A job can be
// followed (GET /api/jobs/<id>) and cancelled by its ID (POST /api/cancel
// {"job_id"}), which cancels nothing else. The record survives a restart;
// a job that was running when the app quit is "interrupted".

struct APIJob: Codable, Equatable {
    struct Output: Codable, Equatable {
        var file: String
        var path: String
        var joinedClips: Bool
    }
    var id: String
    var clientRequestID: String?
    var requestHash: String
    var kind: String
    var projectPath: String?
    /// accepted, running, completed, failed, cancelled, interrupted
    var state: String
    var message: String?
    var createdAt: Date
    var startedAt: Date?
    var finishedAt: Date?
    var outputs: [Output]
    var cancelRequested: Bool
    /// The project's files when the job was accepted (to find its own).
    var knownFiles: [String]
    /// A generation from text conditioning made elsewhere: what it was
    /// given (never the rows). Absent otherwise.
    var externalConditioning: ExternalConditioningRecord? = nil
    /// A prompt encoded by POST /api/encode/text: the rows it gave (never
    /// the prompt or the rows themselves). Absent otherwise.
    var encodedText: ExternalConditioningRecord? = nil
    /// Latents a job gave ("output": "latent") or decoded (POST
    /// /api/decode): what they were (never the values). Absent otherwise.
    var latents: LatentsRecord? = nil
    /// Pictures encoded into latents (POST /api/encode/video): what they
    /// were (never the pictures). Absent otherwise.
    var encodedFrom: MediaSourceRecord? = nil

    var isFinished: Bool { ["completed", "failed", "cancelled", "interrupted"].contains(state) }

    /// The video or image to show for it: a chain's joined video, else the last one.
    var resultPath: String? { (outputs.first(where: \.joinedClips) ?? outputs.last)?.path }

    func json() -> [String: Any] {
        let format = ISO8601DateFormatter()
        var item: [String: Any] = ["job_id": id, "kind": kind, "state": state,
                                   "created_at": format.string(from: createdAt),
                                   "outputs": outputs.map { ["file": $0.file, "path": $0.path,
                                                             "joined_clips": $0.joinedClips] as [String: Any] }]
        item["client_request_id"] = clientRequestID.map { $0 as Any } ?? NSNull()
        item["request_hash"] = requestHash
        item["project_path"] = projectPath.map { $0 as Any } ?? NSNull()
        item["message"] = message.map { $0 as Any } ?? NSNull()
        item["started_at"] = startedAt.map { format.string(from: $0) as Any } ?? NSNull()
        item["finished_at"] = finishedAt.map { format.string(from: $0) as Any } ?? NSNull()
        item["cancel_requested"] = cancelRequested
        if let externalConditioning { item["external_conditioning"] = externalConditioning.json }
        if let encodedText { item["conditioning"] = encodedText.json }
        if let latents { item["latents"] = latents.json }
        if let encodedFrom { item["source"] = encodedFrom.json }
        item["result"] = resultPath.map { $0 as Any } ?? NSNull()
        return item
    }
}

/// The record of the API's jobs, newest last, the last 200 kept, in
/// Application Support/H3cApp/api-jobs.json.
@MainActor
final class APIJobStore {
    static let limit = 200
    private(set) var jobs: [APIJob] = []
    var activeID: String?
    let fileURL: URL

    init(fileURL: URL = URL(fileURLWithPath: h3AppSupportDirectory + "/api-jobs.json")) {
        self.fileURL = fileURL
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        if let data = try? Data(contentsOf: fileURL), let saved = try? decoder.decode([APIJob].self, from: data) {
            // Whatever was still going when the app last quit did not finish here.
            jobs = saved.map { job in
                guard !job.isFinished else { return job }
                var interrupted = job
                interrupted.state = "interrupted"
                interrupted.message = "H3cApp quit before this job finished"
                interrupted.finishedAt = interrupted.finishedAt ?? Date()
                return interrupted
            }
        }
    }

    /// Writes the record; false when it could not be written.
    @discardableResult
    func save() -> Bool {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        if jobs.count > Self.limit { jobs.removeFirst(jobs.count - Self.limit) }
        guard let data = try? encoder.encode(jobs) else { return false }
        try? FileManager.default.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        return (try? data.write(to: fileURL, options: .atomic)) != nil
    }

    /// Adds a job only if the record with it can be written: false (and the
    /// job left out) otherwise, so nothing runs that the record lacks.
    func addSaved(_ job: APIJob) -> Bool {
        jobs.append(job)
        guard save() else {
            jobs.removeAll { $0.id == job.id }
            return false
        }
        return true
    }

    func job(_ id: String) -> APIJob? { jobs.first { $0.id == id } }
    func job(clientRequestID: String) -> APIJob? { jobs.last { $0.clientRequestID == clientRequestID } }

    func add(_ job: APIJob) {
        jobs.append(job)
        save()
    }

    func update(_ id: String, _ change: (inout APIJob) -> Void) {
        guard let index = jobs.firstIndex(where: { $0.id == id }) else { return }
        change(&jobs[index])
        save()
    }

    /// The request without the client's ID, keys sorted: the same request
    /// hashes the same however its keys were ordered.
    static func requestHash(_ json: [String: Any]) -> String {
        var body = json
        body.removeValue(forKey: "client_request_id")
        let data = (try? JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])) ?? Data()
        return SHA256.hash(data: data).prefix(16).map { String(format: "%02x", $0) }.joined()
    }
}

extension GenerationViewModel {
    /// The file names of the project's videos or images.
    private func projectFileNames(kind: String) -> [String] {
        kind == "image" ? projectImages.map { $0.url.lastPathComponent }
                        : projectVideos.map { $0.url.lastPathComponent }
    }

    /// The answer when the request's client_request_id was used before:
    /// the same job for the same request (a retry after a lost reply - no
    /// second generation), 409 for a different one; 400 for an ID that is
    /// not one. nil for a new request.
    func earlierJobResponse(_ json: [String: Any]) -> HTTPResponse? {
        guard let value = json["client_request_id"] else { return nil }
        guard let clientID = value as? String, !clientID.isEmpty, clientID.count <= 128 else {
            return .error(400, "\"client_request_id\" must be a string of 1 to 128 characters")
        }
        guard let earlier = apiJobs.job(clientRequestID: clientID) else { return nil }
        guard earlier.requestHash == APIJobStore.requestHash(json) else {
            return .error(409, "client_request_id \(clientID) was already used for a different request (job \(earlier.id))")
        }
        var body = earlier.json()
        body["ok"] = true
        body["duplicate"] = true
        return .json(200, body)
    }

    /// POST /api/generate with jobs around it. `original` is the body as
    /// the client sent it, when `request` is that body with its uploads
    /// resolved (GenerationViewModel+Uploads.swift): the job's request hash
    /// and the duplicate check use the body as sent.
    func handleGenerateWithJob(_ request: HTTPRequest, hashing original: [String: Any]? = nil) -> HTTPResponse {
        guard let parsed = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any] else {
            return handleGenerateRequest(request)
        }
        let json = original ?? parsed
        if let earlier = earlierJobResponse(json) { return earlier }
        let clientID = json["client_request_id"] as? String
        let hash = APIJobStore.requestHash(json)
        let kind = (json["kind"] as? String) == "image" ? "image" : "video"
        let jobKind: GenerationKind = kind == "image" ? .image : .video
        // "from_form": uploads a draft without a project left in the form
        // are held while the generation starts (404 for one gone); only
        // those of the inputs it reads, not what the form keeps from
        // another mode.
        var formHold: UploadLease?
        if (parsed["from_form"] as? NSNumber)?.boolValue == true {
            if let refusal = formUploadsFolderRefusal(kind: jobKind) { return refusal }
            switch holdFormUploadsForRequest(kind: jobKind) {
            case .success(let lease): formHold = lease
            case .failure(let error): return error.response
            }
        }
        defer { if let formHold { uploadStore.release(formHold) } }
        var forwarded = parsed
        forwarded.removeValue(forKey: "client_request_id")
        let known = projectFileNames(kind: kind)
        let body = (try? JSONSerialization.data(withJSONObject: forwarded)) ?? request.body
        let response = handleGenerateRequest(HTTPRequest(method: request.method, path: request.path,
                                                         query: request.query, headers: request.headers, body: body))
        guard response.status == 202 else { return response }
        let job = APIJob(id: UUID().uuidString, clientRequestID: clientID, requestHash: hash, kind: kind,
                         projectPath: project?.url.path, state: "accepted", message: nil, createdAt: Date(),
                         startedAt: nil, finishedAt: nil, outputs: [], cancelRequested: false, knownFiles: known)
        apiJobs.add(job)
        // Uploads the job reads from the uploads folder (no project to copy
        // them into) are held until it ends.
        holdFormUploads(forJob: job.id, kind: jobKind)
        watchJob(job.id)
        var reply = ((try? JSONSerialization.jsonObject(with: response.body)) as? [String: Any]) ?? ["ok": true]
        reply["job_id"] = job.id
        reply["state"] = apiJobs.job(job.id)?.state ?? "accepted"
        return .json(202, reply)
    }

    /// Follows the job just accepted: running while anything of it is busy
    /// (the generation, a chain's join, an enlargement); finished once all
    /// of that has been idle for 2 seconds (a batch starts its next video
    /// at once, so a short idle is not the end).
    private func watchJob(_ id: String) {
        if let previous = apiJobs.activeID, previous != id, apiJobs.job(previous)?.isFinished == false {
            finishJob(previous)
        }
        apiJobs.activeID = id
        apiJobFinish?.cancel()
        apiJobWatch = Publishers.CombineLatest3($isGenerating, $isJoiningChain, $isUpscalingVideo)
            .map { $0 || $1 || $2 }
            .removeDuplicates()
            .sink { [weak self] busy in
                MainActor.assumeIsolated { self?.jobBusyChanged(id, busy: busy) }
            }
    }

    private func jobBusyChanged(_ id: String, busy: Bool) {
        apiJobFinish?.cancel()
        if busy {
            apiJobs.update(id) { job in
                if job.state == "accepted" { job.state = "running"; job.startedAt = Date() }
            }
            return
        }
        // A job not yet started gets a minute to start (generate() may wait
        // for reference images being copied); a started one, 2 seconds.
        let wait: UInt64 = apiJobs.job(id)?.state == "accepted" ? 60_000_000_000 : 2_000_000_000
        apiJobFinish = Task { [weak self] in
            try? await Task.sleep(nanoseconds: wait)
            guard !Task.isCancelled, let self else { return }
            guard !self.isGenerating, !self.isJoiningChain, !self.isUpscalingVideo else { return }
            self.finishJob(id)
        }
    }

    func finishJob(_ id: String) {
        guard let job = apiJobs.job(id), !job.isFinished else { return }
        let known = Set(job.knownFiles)
        let sameProject = job.projectPath == project?.url.path
        var outputs: [APIJob.Output] = []
        if sameProject {
            if job.kind == "image" {
                outputs = projectImages.filter { !known.contains($0.url.lastPathComponent) }
                    .map { .init(file: $0.url.lastPathComponent, path: $0.url.path, joinedClips: false) }
            } else {
                outputs = projectVideos.filter { !known.contains($0.url.lastPathComponent) }
                    .map { .init(file: $0.url.lastPathComponent, path: $0.url.path,
                                 joinedClips: $0.url.deletingPathExtension().lastPathComponent.contains("_joined")) }
            }
        }
        let error = errorMessage
        apiJobs.update(id) { job in
            job.outputs = outputs
            job.finishedAt = Date()
            if job.cancelRequested {
                job.state = "cancelled"
            } else if let error {
                job.state = "failed"
                job.message = error
            } else if !outputs.isEmpty {
                job.state = "completed"
            } else {
                job.state = "failed"
                job.message = sameProject ? "no new file appeared in the project"
                                          : "the window's project changed while the job ran"
            }
        }
        if apiJobs.activeID == id {
            apiJobs.activeID = nil
            apiJobWatch = nil
        }
        releaseJobUploads(id)
    }

    /// GET /api/jobs (newest first; ?client_request_id=... for one) and
    /// GET /api/jobs/<id>.
    func handleJobsRequest(_ request: HTTPRequest) -> HTTPResponse {
        if request.path == "/api/jobs" {
            if let clientID = request.query["client_request_id"] {
                guard let job = apiJobs.job(clientRequestID: clientID) else {
                    return .error(404, "no job has client_request_id \(clientID)")
                }
                return .json(200, jobJSON(job))
            }
            let limit = request.query["limit"].flatMap(Int.init).map { max(1, min($0, APIJobStore.limit)) } ?? 50
            return .json(200, ["jobs": apiJobs.jobs.suffix(limit).reversed().map { jobJSON($0) },
                               "active_job": apiJobs.activeID.map { $0 as Any } ?? NSNull()])
        }
        let rest = String(request.path.dropFirst("/api/jobs/".count))
        if rest.hasSuffix("/result") {
            return jobResultResponse(id: String(rest.dropLast("/result".count)))
        }
        guard let job = apiJobs.job(rest) else { return .error(404, "no job \(rest)") }
        return .json(200, jobJSON(job))
    }

    /// GET /api/jobs/<id>/result: the job's result file itself (its MP4, or
    /// a picture's PNG), so a client on another machine can have it. 409
    /// until the job has completed; 410 once the file was moved, deleted or
    /// (a run without a project) replaced by the next result.
    func jobResultResponse(id: String) -> HTTPResponse {
        if let job = apiJobs.job(id), job.kind == APIJob.textEncodeKind {
            return encodedTextResponse(job)
        }
        if let job = apiJobs.job(id), job.kind == APIJob.latentKind || job.kind == APIJob.encodeVideoKind {
            return latentsResponse(job)
        }
        return Self.resultResponse(for: apiJobs.job(id), id: id)
    }

    nonisolated static func resultResponse(for job: APIJob?, id: String) -> HTTPResponse {
        guard let job else { return .error(404, "no job \(id)", code: "no_job") }
        guard job.state == "completed" else {
            return .json(409, ["error": "job \(id) is \(job.state); its result is there once it has completed",
                               "code": "job_not_completed", "state": job.state])
        }
        guard let path = job.resultPath, !path.isEmpty else {
            return .error(404, "job \(id) has no result file", code: "no_result")
        }
        guard let file = ResponseFile(path: path) else {
            return .error(410, "the result of job \(id) is no longer at \(path) (moved, deleted or replaced)",
                          code: "result_gone")
        }
        let name = (path as NSString).lastPathComponent
        let types = ["mp4": "video/mp4", "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"]
        let type = types[(name as NSString).pathExtension.lowercased()] ?? "application/octet-stream"
        let safeName = String(name.unicodeScalars.map { $0.isASCII && $0 != "\"" && $0 != "\\" && $0.value >= 0x20 ? Character($0) : "_" })
        var response = HTTPResponse(status: 200, headers: ["Content-Type": type,
                                                          "Content-Disposition": "attachment; filename=\"\(safeName)\"",
                                                          "X-H3cApp-Job": id])
        response.file = file
        return response
    }

    /// A job as the API shows it: while it is the one running, with
    /// "progress" - the window's progress bar (0 to 1), stage and the
    /// stage's detail (e.g. the step), elapsed and estimated remaining seconds.
    func jobJSON(_ job: APIJob) -> [String: Any] {
        var item = job.json()
        if job.kind == APIJob.textEncodeKind {
            if !job.isFinished, textEncodeJobID == job.id, let layers = textEncodeLayers, layers.total > 0 {
                item["progress"] = ["fraction": Double(layers.done) / Double(layers.total), "stage": "text encoder",
                                    "detail": "\(layers.done)/\(layers.total) layers"] as [String: Any]
            }
            return item
        }
        if job.kind == APIJob.encodeVideoKind {
            if !job.isFinished, encodeVideoJobID == job.id, let progress = encodeVideoProgress, progress.total > 0 {
                item["progress"] = ["fraction": max(0, min(1, Double(progress.done) / Double(progress.total))),
                                    "stage": progress.done < progress.total - 1 ? "video VAE" : "audio VAE",
                                    "detail": "\(progress.done)/\(progress.total)"] as [String: Any]
            }
            return item
        }
        if job.kind == APIJob.decodeKind {
            if !job.isFinished, decodeJobID == job.id, let progress = decodeProgress, progress.total > 0 {
                item["progress"] = ["fraction": max(0, min(1, Double(progress.done) / Double(progress.total))),
                                    "stage": progress.phase, "detail": "\(progress.done)/\(progress.total)"] as [String: Any]
            }
            return item
        }
        guard !job.isFinished, apiJobs.activeID == job.id, isGenerating else { return item }
        item["progress"] = [
            "fraction": progressBarFraction.map { max(0, min(1, $0)) as Any } ?? NSNull(),
            "stage": stageTitle, "detail": stageDetail,
            "elapsed_seconds": elapsedSeconds,
            "remaining_seconds": estimatedRemainingSeconds.map { $0 as Any } ?? NSNull(),
        ] as [String: Any]
        return item
    }

    /// POST /api/cancel: {"job_id"} cancels that job only, and only while it
    /// is the one running; without it, whatever runs (as before).
    func handleCancelRequest(_ request: HTTPRequest) -> HTTPResponse {
        let json = ((try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any]) ?? [:]
        guard let value = json["job_id"] else {
            if let active = apiJobs.activeID, isGenerating {
                apiJobs.update(active) { $0.cancelRequested = true }
            }
            if let encoding = textEncodeJobID { apiJobs.update(encoding) { $0.cancelRequested = true } }
            if let decoding = decodeJobID {
                apiJobs.update(decoding) { $0.cancelRequested = true }
                engine?.cancelCurrentGeneration()
            }
            if let encoding = encodeVideoJobID {
                apiJobs.update(encoding) { $0.cancelRequested = true }
                cancelMediaEncode?()
            }
            cancel()
            return .json(200, ["ok": true])
        }
        guard let id = value as? String, let job = apiJobs.job(id) else {
            return .error(404, "no job \(value)")
        }
        guard !job.isFinished else {
            return .error(409, "job \(id) is \(job.state); nothing was cancelled")
        }
        if job.kind == APIJob.textEncodeKind {
            // The text encoder is not stopped part-way: the job ends as
            // cancelled, and its rows are not kept, once it has run.
            apiJobs.update(id) { $0.cancelRequested = true }
            return .json(200, ["ok": true, "job_id": id,
                               "note": "the text encoder finishes its pass (seconds); the job then ends as cancelled without a result"])
        }
        if job.kind == APIJob.encodeVideoKind {
            guard encodeVideoJobID == id else {
                return .error(409, "job \(id) is not the one running; nothing was cancelled")
            }
            apiJobs.update(id) { $0.cancelRequested = true }
            cancelMediaEncode?()
            return .json(200, ["ok": true, "job_id": id,
                               "note": "the encoder stops at its next step; the job then ends as cancelled without a result"])
        }
        if job.kind == APIJob.decodeKind {
            guard decodeJobID == id else {
                return .error(409, "job \(id) is not the one running; nothing was cancelled")
            }
            apiJobs.update(id) { $0.cancelRequested = true }
            engine?.cancelCurrentGeneration()
            return .json(200, ["ok": true, "job_id": id])
        }
        guard apiJobs.activeID == id, isGenerating else {
            return .error(409, "job \(id) is not the one running; nothing was cancelled")
        }
        apiJobs.update(id) { $0.cancelRequested = true }
        cancel()
        return .json(200, ["ok": true, "job_id": id])
    }
}
