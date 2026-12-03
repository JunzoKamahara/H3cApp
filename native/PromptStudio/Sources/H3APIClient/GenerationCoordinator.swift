import Foundation
import StudioCore

/// One generation through H3cApp at a time (7.5): read what H3cApp has,
/// open the helper's own named project, send the request once, follow the
/// status, and tie the result to a file of that project by comparing its
/// lists before and after. There is no job ID in v0.13.1, so this assumes
/// nobody else generates in that window meanwhile; anything that does not
/// add up stops instead of guessing.
public final class GenerationCoordinator: @unchecked Sendable {
    public let api: H3API
    public var pollInterval: TimeInterval = 2

    public init(api: H3API) { self.api = api }

    public struct Progress: Sendable {
        public var fraction: Double?
        public var phase: String
        public var elapsed: Double?
    }

    // MARK: what H3cApp has

    public func environment() async throws -> H3Environment {
        let status = try await api.get("/api/status")
        let models = try await api.getList("/api/models")
        var video: H3Environment.VideoModel?
        if let active = models.first(where: { ($0["active"] as? Bool) == true }),
           let id = active["id"] as? String, let path = active["path"] as? String {
            let detail = try await api.get("/api/models/detail?id=\(id)")
            let family = detail["family"] as? String ?? "h3"
            var choices: [Int]?
            var range = 2...40
            if let list = detail["steps"] as? [Int] { choices = list }
            if let bounds = detail["steps"] as? [String: Any], let low = bounds["min"] as? Int,
               let high = bounds["max"] as? Int, low <= high { range = low...high }
            var isDirectory: ObjCBool = false
            let hasStandard = FileManager.default.fileExists(atPath: path + "/FL2VA/text_encoder",
                                                             isDirectory: &isDirectory) && isDirectory.boolValue
            video = .init(id: id, name: active["name"] as? String ?? id, path: path, family: family,
                          stepChoices: choices, stepRange: range, hasStandardEncoder: hasStandard)
        }
        var image: H3Environment.ImageModel?
        if let images = try? await api.getList("/api/image-models"),
           let active = images.first(where: { ($0["active"] as? Bool) == true }) {
            let name = active["name"] as? String ?? ""
            let path = active["path"] as? String ?? ""
            image = .init(name: name, isPH3: (name + " " + path).range(of: "P-H3", options: .caseInsensitive) != nil)
        }
        var ready = Set<TargetEncoder>()
        if let encoders = try? await api.get("/api/text-encoders"),
           let list = encoders["text_encoders"] as? [[String: Any]] {
            for item in list where (item["ready"] as? Bool) == true {
                if let id = item["id"] as? String, let encoder = TargetEncoder(rawValue: id) { ready.insert(encoder) }
            }
        }
        let project = try await api.get("/api/project")
        let open = project["open"] as? Bool ?? (project["path"] != nil)
        return H3Environment(
            engineReady: (status["engine_state"] as? String)?.hasPrefix("ready") == true,
            generating: (status["is_generating"] as? Bool) == true || (status["upscaling_video"] as? Bool) == true,
            videoModel: video, imageModel: image, readyEncoders: ready,
            projectPath: open ? project["path"] as? String : nil,
            projectUntitled: (project["untitled"] as? Bool) == true)
    }

    /// Opens the helper's project (the folder `<directory>/<name>`),
    /// creating it the first time. H3cApp's other projects are not touched;
    /// the window switches to this one, which the screen says before.
    public func openProject(directory: URL, name: String) async throws -> String {
        let folder = directory.appendingPathComponent(name, isDirectory: true)
        let current = try await api.get("/api/project")
        if let path = current["path"] as? String,
           URL(fileURLWithPath: path).standardizedFileURL == folder.standardizedFileURL {
            return path
        }
        if FileManager.default.fileExists(atPath: folder.path) {
            _ = try await api.post("/api/project/open", ["path": folder.path])
        } else {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            _ = try await api.post("/api/project/new", ["name": name, "directory": directory.path])
        }
        let opened = try await api.get("/api/project")
        guard let path = opened["path"] as? String,
              URL(fileURLWithPath: path).standardizedFileURL == folder.standardizedFileURL else {
            throw H3APIError(kind: .badReply, status: 200, message: "H3cApp が \(folder.path) を開きませんでした")
        }
        return path
    }

    // MARK: one generation

    static func files(_ project: [String: Any], _ kind: GenerationKind) -> [[String: Any]] {
        project[kind == .video ? "videos" : "images"] as? [[String: Any]] ?? []
    }

    /// Sends `request` (a body from H3RequestCompiler) into the open project
    /// `projectPath` and follows it to the end. Never sends twice.
    public func run(kind: GenerationKind, request: String, projectPath: String, modelName: String?,
                    progress: @escaping @Sendable (Progress) -> Void) async -> JobRecord {
        var job = JobRecord(kind: kind, request: request, projectPath: projectPath, modelName: modelName)
        let began = Date()
        func finish(_ state: JobRecord.State, _ message: String?) -> JobRecord {
            job.state = state
            job.message = message
            job.wallSeconds = Date().timeIntervalSince(began)
            return job
        }
        // Before: the project is ours and nothing is running.
        let before: [String: Any]
        do {
            let status = try await api.get("/api/status")
            if (status["is_generating"] as? Bool) == true {
                return finish(.failed, "H3cApp が別の生成をしています")
            }
            before = try await api.get("/api/project")
        } catch {
            return finish(.failed, (error as? LocalizedError)?.errorDescription ?? "\(error)")
        }
        guard let path = before["path"] as? String,
              URL(fileURLWithPath: path).standardizedFileURL == URL(fileURLWithPath: projectPath).standardizedFileURL else {
            return finish(.failed, "H3cApp で開いているプロジェクトが、生成先と違います")
        }
        let known = Set(Self.files(before, kind).compactMap { $0["file"] as? String })

        // Check first with POST /api/validate (H3cApp with API version 2,
        // plans/PROMPT_PLAN.ja.md H4): it reads the request as generate
        // would, runs the form's own checks, and changes nothing. An app
        // without it (404) goes on as before.
        if kind == .video {
            switch await validate(request) {
            case .problems(let problems):
                return finish(.failed, "H3cApp の検査: " + problems.joined(separator: " / "))
            case .valid, .unavailable:
                break
            }
        }

        // Send once.
        do {
            let (status, _) = try await api.postRaw("/api/generate", request)
            guard status == 202 || status == 200 else {
                return finish(.failed, "H3cApp が受け付けませんでした（\(status)）")
            }
        } catch let error as H3APIError {
            if error.kind == .unknownOutcome { return finish(.acceptanceUnknown, error.errorDescription) }
            // 400/409: H3cApp may have changed its form before refusing (2.4).
            return finish(.failed, (error.errorDescription ?? "") + "（H3cApp のフォームが変わっていることがあります）")
        } catch {
            return finish(.acceptanceUnknown, "\(error)")
        }
        job.state = .running

        // Follow it. Network errors while polling do not end the job.
        var last: [String: Any] = [:]
        var failures = 0
        while true {
            try? await Task.sleep(nanoseconds: UInt64(pollInterval * 1_000_000_000))
            do {
                let status = try await api.get("/api/status")
                failures = 0
                last = status
                progress(Progress(fraction: status["progress"] as? Double,
                                  phase: status["stage_title"] as? String ?? status["phase"] as? String ?? "",
                                  elapsed: status["elapsed_seconds"] as? Double))
                if (status["is_generating"] as? Bool) != true { break }
            } catch {
                failures += 1
                if failures >= 30 { return finish(.failed, "H3cApp の状態を取れなくなりました（生成は続いているかもしれません）") }
            }
        }
        if let message = last["error_message"] as? String, !message.isEmpty {
            return finish(.failed, "H3cApp: \(message)")
        }
        if (last["is_cancelling"] as? Bool) == true {
            return finish(.cancelled, "中止されました")
        }

        // Tie the result to one new file of the same project.
        do {
            let after = try await api.get("/api/project")
            guard let pathAfter = after["path"] as? String,
                  URL(fileURLWithPath: pathAfter).standardizedFileURL == URL(fileURLWithPath: projectPath).standardizedFileURL else {
                return finish(.failed, "生成のあいだに、H3cApp のプロジェクトが切り替わりました")
            }
            var new = Self.files(after, kind).filter { !known.contains($0["file"] as? String ?? "") }
            // A chain (custom clips) adds its joined video, which names the
            // clips it joined; take that one when there are several.
            if new.count > 1 {
                let joined = new.filter { $0["joined_clips"] != nil }
                if joined.count == 1 { new = joined }
            }
            guard new.count == 1, let file = new[0]["file"] as? String else {
                return finish(.failed, new.isEmpty ? "新しい\(kind == .video ? "動画" : "画像")が見つかりません（中止されたかもしれません）"
                                                    : "新しいファイルが \(new.count) つあり、どれか決められません")
            }
            let filePath = new[0]["path"] as? String
                ?? URL(fileURLWithPath: projectPath).appendingPathComponent(kind == .video ? "videos" : "images")
                    .appendingPathComponent(file).path
            let seed = (new[0]["seed"] as? String) ?? (new[0]["seed"] as? NSNumber)?.stringValue
            job.result = .init(file: file, path: filePath, seed: seed,
                               generationSeconds: new[0]["generation_seconds"] as? Double)
            return finish(.completed, nil)
        } catch {
            return finish(.failed, (error as? LocalizedError)?.errorDescription ?? "\(error)")
        }
    }

    public enum Validation: Equatable, Sendable {
        case valid
        case problems([String])
        case unavailable          // an H3cApp before validate (or not reachable for it)
    }

    /// POST /api/validate: whether H3cApp would take this video request
    /// now, without changing its form.
    public func validate(_ request: String) async -> Validation {
        do {
            let (_, body) = try await api.postRaw("/api/validate", request)
            guard let object = body as? [String: Any], let valid = object["valid"] as? Bool else { return .unavailable }
            if valid { return .valid }
            var problems = object["problems"] as? [String] ?? []
            if let error = object["error"] as? String { problems.insert(error, at: 0) }
            return .problems(problems.isEmpty ? ["H3cApp が受け付けません"] : problems)
        } catch {
            return .unavailable
        }
    }

    /// POST /api/draft: puts the request into H3cApp's form without
    /// generating, only if the form is still at the revision read just
    /// before (GET /api/status "form_revision"). Returns the problems the
    /// form reports, or throws (409 when the form changed meanwhile).
    public func draft(_ request: String) async throws -> [String] {
        let status = try await api.get("/api/status")
        guard let revision = status["form_revision"] as? String else {
            throw H3APIError(kind: .notFound, status: 404,
                             message: "この H3cApp には、生成せずにフォームへ反映する API（/api/draft）がありません")
        }
        guard var object = (try? JSONSerialization.jsonObject(with: Data(request.utf8))) as? [String: Any] else {
            throw H3APIError(kind: .badReply, status: 0, message: "bad request JSON")
        }
        object["expected_form_revision"] = revision
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        let (_, body) = try await api.postRaw("/api/draft", String(decoding: data, as: UTF8.self))
        return (body as? [String: Any])?["problems"] as? [String] ?? []
    }

    /// GET /api/capabilities, or nil from an H3cApp before it.
    public func capabilities() async -> [String: Any]? {
        try? await api.get("/api/capabilities")
    }

    /// Stops the generation this helper started (7.5: only when it is ours).
    public func cancel() async {
        _ = try? await api.post("/api/cancel", [:])
    }
}
