import CryptoKit
import Foundation

/// A model the helper can write with, as H3cApp's light text encoders keep
/// it (docs/plans/PROMPT_PLAN.ja.md 9.6): the publisher's files at a pinned
/// revision, in a folder named after the repository, with H3cApp's record
/// (H3_TEXT_ENCODER_PROVENANCE.json). The helper only reads these folders.
public struct PinnedModel: Sendable, Identifiable {
    public struct File: Sendable {
        public let path: String
        public let bytes: Int64
        public let sha256: String
    }
    public let id: String          // H3cApp's text-encoder id (GET /api/text-encoders), for text_encoder_setup
    public let label: String
    public let repo: String
    public let revision: String
    public let files: [File]

    public var folderName: String { String(repo.split(separator: "/").last ?? "") }
}

/// The two Qwen3-VL models of H3cApp v0.13.1's catalog
/// (TextEncoderCatalog.swift at the tag): the 4B (the first candidate) and
/// the 2B. The keys that map them to H3 are not listed: they are not models
/// and the helper never reads them.
public enum PinnedModels {
    public static let qwen3vl4b = PinnedModel(
        id: "qwen3vl-4b", label: "Qwen3-VL-4B-Instruct", repo: "Qwen/Qwen3-VL-4B-Instruct",
        revision: "ebb281ec70b05090aa6165b016eac8ec08e71b17", files: [
            .init(path: "config.json", bytes: 1505, sha256: "edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d"),
            .init(path: "model-00001-of-00002.safetensors", bytes: 4967229296, sha256: "30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9"),
            .init(path: "model-00002-of-00002.safetensors", bytes: 3908490048, sha256: "046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6"),
            .init(path: "model.safetensors.index.json", bytes: 64742, sha256: "58a7841d7bff2548dd91577d216274a83cf1b500bc6a534b809d6c1b1707cf2b"),
            .init(path: "tokenizer.json", bytes: 7032403, sha256: "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"),
            .init(path: "tokenizer_config.json", bytes: 10868, sha256: "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399"),
        ])
    public static let qwen3vl2b = PinnedModel(
        id: "qwen3vl-2b", label: "Qwen3-VL-2B-Instruct", repo: "Qwen/Qwen3-VL-2B-Instruct",
        revision: "89644892e4d85e24eaac8bacfd4f463576704203", files: [
            .init(path: "config.json", bytes: 1505, sha256: "bec4b3d446efa05807365c9e1cec03ac590836879d02f3a6da879971154bdd3b"),
            .init(path: "model.safetensors", bytes: 4255140312, sha256: "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"),
            .init(path: "tokenizer.json", bytes: 7032403, sha256: "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"),
            .init(path: "tokenizer_config.json", bytes: 10868, sha256: "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399"),
        ])
    public static let all = [qwen3vl4b, qwen3vl2b]
}

/// What was found for one pinned model in one folder.
public struct SharedModelStatus: Sendable, Identifiable {
    public enum State: Equatable, Sendable {
        case missing                 // no folder
        case incomplete([String])    // files absent or of the wrong size
        case recordMismatch(String)  // H3cApp's record names another revision or hash
        case ready                   // every file at its pinned size, the record agrees
    }
    public let model: PinnedModel
    public let directory: URL
    public let source: String       // where the folder came from
    public let state: State
    public var id: String { model.id + "@" + directory.path }
    public var isReady: Bool { state == .ready }
}

public enum SharedModelResolver {
    /// H3cApp's folder for light text encoders (H3_TEXT_ENCODER_DIR moves it).
    public static var appFolder: URL {
        if let path = ProcessInfo.processInfo.environment["H3_TEXT_ENCODER_DIR"], !path.isEmpty {
            return URL(fileURLWithPath: path, isDirectory: true)
        }
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return support.appendingPathComponent("H3cApp/TextEncoders", isDirectory: true)
    }

    /// Checks one model folder by size and by H3cApp's record. Reads no
    /// file's contents beyond the record (see verifyHashes for that).
    public static func status(of model: PinnedModel, in directory: URL, source: String) -> SharedModelStatus {
        let manager = FileManager.default
        var isDirectory: ObjCBool = false
        guard manager.fileExists(atPath: directory.path, isDirectory: &isDirectory), isDirectory.boolValue else {
            return SharedModelStatus(model: model, directory: directory, source: source, state: .missing)
        }
        var wrong: [String] = []
        for file in model.files {
            let size = (try? manager.attributesOfItem(atPath: directory.appendingPathComponent(file.path).path)[.size]) as? Int64
            if size != file.bytes { wrong.append(file.path) }
        }
        if !wrong.isEmpty {
            return SharedModelStatus(model: model, directory: directory, source: source, state: .incomplete(wrong))
        }
        let recordURL = directory.appendingPathComponent("H3_TEXT_ENCODER_PROVENANCE.json")
        guard let data = try? Data(contentsOf: recordURL),
              let record = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return SharedModelStatus(model: model, directory: directory, source: source,
                                     state: .recordMismatch("H3cApp の照合の記録がありません"))
        }
        if (record["revision"] as? String) != model.revision {
            return SharedModelStatus(model: model, directory: directory, source: source,
                                     state: .recordMismatch("記録の revision が違います"))
        }
        let files = record["files"] as? [String: Any] ?? [:]
        for file in model.files {
            let entry = files[file.path] as? [String: Any]
            if (entry?["sha256"] as? String) != file.sha256 {
                return SharedModelStatus(model: model, directory: directory, source: source,
                                         state: .recordMismatch("記録のハッシュが違います: \(file.path)"))
            }
        }
        return SharedModelStatus(model: model, directory: directory, source: source, state: .ready)
    }

    /// Every pinned model in H3cApp's folder and in the extra folders (each
    /// holding repository-named model folders, like H3cApp's).
    public static func scan(extraFolders: [URL] = [], appDirectories: [URL] = []) -> [SharedModelStatus] {
        var results: [SharedModelStatus] = []
        var seen = Set<String>()
        let roots = [(appFolder, "H3cApp")] + extraFolders.map { ($0, "追加のフォルダ") }
        for model in PinnedModels.all {
            var candidates = roots.map { ($0.0.appendingPathComponent(model.folderName, isDirectory: true), $0.1) }
            candidates += appDirectories.filter { $0.lastPathComponent == model.folderName }.map { ($0, "H3cApp の API") }
            for (directory, source) in candidates where !seen.contains(model.id + directory.standardizedFileURL.path) {
                seen.insert(model.id + directory.standardizedFileURL.path)
                let status = status(of: model, in: directory, source: source)
                if status.state != .missing || source == "H3cApp" { results.append(status) }
            }
        }
        return results
    }

    /// The model folders H3cApp reports (GET /api/text-encoders), when its
    /// API is on. Empty when it is not running or the API is off.
    public static func directoriesFromApp(port: Int = 8420) async -> [URL] {
        let tokenURL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("H3cApp/api-token")
        guard let token = try? String(contentsOf: tokenURL, encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines), !token.isEmpty,
              let url = URL(string: "http://127.0.0.1:\(port)/api/text-encoders") else { return [] }
        var request = URLRequest(url: url, timeoutInterval: 3)
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        guard let (data, response) = try? await URLSession.shared.data(for: request),
              (response as? HTTPURLResponse)?.statusCode == 200,
              let body = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let encoders = body["text_encoders"] as? [[String: Any]] else { return [] }
        var directories: [URL] = []
        for encoder in encoders {
            for component in encoder["components"] as? [[String: Any]] ?? [] {
                if let path = component["directory"] as? String {
                    directories.append(URL(fileURLWithPath: path, isDirectory: true))
                }
            }
        }
        return directories
    }

    /// Hashes every pinned file (several GB: seconds to a minute). For the
    /// first use, a change seen, or the user's request (9.6, step 2).
    public static func verifyHashes(_ model: PinnedModel, in directory: URL,
                                    progress: (@Sendable (String) -> Void)? = nil) throws -> [String] {
        var mismatched: [String] = []
        for file in model.files {
            progress?(file.path)
            let handle = try FileHandle(forReadingFrom: directory.appendingPathComponent(file.path))
            defer { try? handle.close() }
            var hasher = SHA256()
            while let chunk = try handle.read(upToCount: 16 << 20), !chunk.isEmpty {
                hasher.update(data: chunk)
            }
            let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
            if digest != file.sha256 { mismatched.append(file.path) }
        }
        return mismatched
    }
}
