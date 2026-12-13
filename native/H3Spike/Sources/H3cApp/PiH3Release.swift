import Foundation

// pi-H3 adapters for 制作設定ガイド (spec 2B §3): which version a file runs
// as, the distributed files the guide can fetch (pinned revision, size and
// SHA-256 from Hugging Face), and the one download of them for the app.

/// What the engine runs a pi-H3 file as.
enum PiH3Version: String, Equatable {
    case v1_0 = "1.0"
    case v1_5 = "1.5"

    /// The engine's own rule (src/core/h3_host.c, h3_pi_h3_version_for_path):
    /// a file name starting "pi_h3_1_5_" is 1.5; only the fixed Diffusers
    /// name defers to its folder; anything else runs as 1.0. A "1.5" in some
    /// other folder name or in the listed name does not count.
    static func engine(path: String) -> PiH3Version {
        let url = URL(fileURLWithPath: path)
        let base = url.lastPathComponent
        if base.hasPrefix("pi_h3_1_5_") { return .v1_5 }
        guard base == "diffusion_pytorch_model.safetensors" else { return .v1_0 }
        return url.deletingLastPathComponent().lastPathComponent.hasPrefix("pi_h3_1_5_") ? .v1_5 : .v1_0
    }
}

/// One distributed pi-H3 file (Lakonik/pi-H3, the int8 single files).
struct PiH3Release: Equatable {
    let version: PiH3Version
    let steps: Int
    let fileName: String
    let bytes: Int64
    let sha256: String

    static let repo = "Lakonik/pi-H3"
    /// The revision these sizes and digests were read from (2026-12-03).
    static let revision = "dc5e89e06d898f014f705e6b1108fa5b25f3b396"
    static let licenseURL = URL(string: "https://huggingface.co/Lakonik/pi-H3/blob/\(revision)/LICENSE.md")!
    static let sourceURL = URL(string: "https://huggingface.co/Lakonik/pi-H3/tree/\(revision)")!

    static let v15TwoStep = PiH3Release(version: .v1_5, steps: 2, fileName: "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors",
                                        bytes: 2_192_176_240, sha256: "486ec7a69badeafadc12876c6a45321f83dcbfb55775dd4f222e04657a3a9a5c")
    static let v15FourStep = PiH3Release(version: .v1_5, steps: 4, fileName: "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors",
                                         bytes: 2_192_176_240, sha256: "107f17aa1b6e4e228f0fdfd7620090546c6b23fdc6a90d515a33dcfff7b7f3a6")
    static let v10TwoStep = PiH3Release(version: .v1_0, steps: 2, fileName: "pi_h3_2step_dwd_adapter_int8_convrot.safetensors",
                                        bytes: 2_192_176_240, sha256: "ef98527409eee4eaec8183265f4ee22d265680524237fae7149dbc203e11e739")
    static let v10FourStep = PiH3Release(version: .v1_0, steps: 4, fileName: "pi_h3_4step_dwd_adapter_int8_convrot.safetensors",
                                         bytes: 2_192_176_240, sha256: "a2fa1caae2cd4a12f85cc3eccd2a360fe9dabf430623d47deca619605e96ee6d")
    static let all = [v15TwoStep, v15FourStep, v10TwoStep, v10FourStep]

    static func matching(sha256: String?) -> PiH3Release? {
        guard let sha256 else { return nil }
        return all.first { $0.sha256 == sha256.lowercased() }
    }

    /// The guide's own folder: the distributed name kept, apart from any
    /// file of the same name elsewhere (renamed files are never touched).
    static var directory: String { defaultLoRADirectory + "/Lakonik-pi-H3" }
    var localPath: String { Self.directory + "/" + fileName }
    var provenancePath: String { localPath + ".h3c-provenance.json" }

    var entry: HFFileEntry {
        var entry = HFFileEntry(path: fileName, size: bytes, repo: Self.repo)
        entry.revision = Self.revision
        entry.sha256 = sha256
        return entry
    }

    /// The file is here at its size with a record of its SHA-256 check.
    func verified(size: (String) -> Int64? = PiH3Release.fileSize,
                  record: (String) -> Data? = { FileManager.default.contents(atPath: $0) }) -> Bool {
        guard size(localPath) == bytes, let data = record(provenancePath),
              let saved = try? JSONDecoder().decode(Provenance.self, from: data) else { return false }
        return saved == Provenance(release: self)
    }

    struct Provenance: Codable, Equatable {
        var repo: String
        var revision: String
        var path: String
        var bytes: Int64
        var sha256: String

        init(release: PiH3Release) {
            repo = PiH3Release.repo
            revision = PiH3Release.revision
            path = release.fileName
            bytes = release.bytes
            sha256 = release.sha256
        }
    }

    static func fileSize(_ path: String) -> Int64? {
        (try? FileManager.default.attributesOfItem(atPath: path)[.size]) as? Int64
    }

    /// What fetching it takes where the guide puts it (screens ① ② ③).
    func estimate(probe: GuideDownloadEstimate.Probe = .live) -> GuideDownloadEstimate {
        GuideDownloadEstimate.make(files: [(fileName, bytes)], in: Self.directory, location: Self.directory, probe: probe)
    }
}

/// What a registered pi-H3 file is (spec 2B §3, 2B-2): the version it
/// runs as, its steps, and the distributed file it is when its digest
/// says so. Only a file that both runs as 1.5 and is the 1.5 release
/// counts as one; anything not told apart is held back with the reason.
struct PiH3Identity: Equatable {
    var version: PiH3Version
    var steps: Int?
    var release: PiH3Release?
    var problem: String?

    /// "2step" / "4step" in the file name, or in its folder for the fixed
    /// Diffusers name.
    static func steps(path: String) -> Int? {
        let url = URL(fileURLWithPath: path)
        var name = url.lastPathComponent
        if name == "diffusion_pytorch_model.safetensors" { name = url.deletingLastPathComponent().lastPathComponent }
        guard let match = name.lowercased().range(of: #"([24])[-_ ]?step"#, options: .regularExpression) else { return nil }
        return Int(String(name.lowercased()[match].prefix(1)))
    }

    static func of(path: String, sha256: String?) -> PiH3Identity {
        let version = PiH3Version.engine(path: path)
        var identity = PiH3Identity(version: version, steps: steps(path: path))
        guard let release = PiH3Release.matching(sha256: sha256) else {
            identity.problem = sha256 == nil
                ? String(localized: "版を確認できません（ファイルのSHA-256をまだ調べていません）。")
                : String(localized: "版を確認できません（配布元の記録にないファイルです）。")
            return identity
        }
        identity.release = release
        if release.version != version {
            identity.problem = release.version == .v1_5
                ? String(localized: "pi-H3 1.5の配布ファイルですが、名前が変わっているため1.0として動きます。")
                : String(localized: "pi-H3 1.0の配布ファイルですが、名前のせいで1.5として動きます。")
        } else if identity.steps != release.steps {
            identity.problem = String(localized: "\(release.steps)ステップ用の配布ファイルですが、名前からはそう読めません。")
        }
        return identity
    }

    /// Is the given release, running as it should.
    func `is`(_ release: PiH3Release) -> Bool { self.release == release && problem == nil }
}

/// Downloads and checks one pi-H3 release: one for the whole app, so it
/// goes on when the guide closes, and two starts never write one file.
@MainActor
final class PiH3Setup: ObservableObject {
    static let shared = PiH3Setup()

    enum Phase: Equatable {
        case idle
        case downloading
        case verifying(done: Int64, total: Int64)
        case failed(String)
        case done
    }

    @Published private(set) var phase: Phase = .idle
    @Published private(set) var release: PiH3Release?
    let downloader = ModelDownloader()
    private var task: Task<Void, Never>?
    /// Each start's number: a stopped run's late news is dropped.
    private var run = 0

    var isBusy: Bool {
        switch phase {
        case .downloading, .verifying: return true
        default: return false
        }
    }

    private static let licenseAcceptedKey = "h3c-app.piH3LicenseAcceptedAt"
    static var licenseAcceptedAt: Date? {
        get { UserDefaults.standard.object(forKey: licenseAcceptedKey) as? Date }
        set { UserDefaults.standard.set(newValue, forKey: licenseAcceptedKey) }
    }

    /// Records the license date (if new) as it starts: agreed and started.
    func start(_ release: PiH3Release) {
        guard !isBusy else { return }
        Self.licenseAcceptedAt = Self.licenseAcceptedAt ?? Date()
        self.release = release
        run += 1
        let mine = run
        let previous = task
        phase = .downloading
        task = Task {
            // A stopped run finishes writing before this one starts.
            await previous?.value
            await self.fetch(release, run: mine)
        }
    }

    func cancel() {
        task?.cancel()
        downloader.cancel()
        if isBusy { phase = .idle }
    }

    enum SetupError: LocalizedError {
        case mismatch(expected: String, actual: String)

        var errorDescription: String? {
            switch self {
            case .mismatch(let expected, let actual):
                return String(localized: "pi-H3のSHA-256（\(String(actual.prefix(16)))…）が配布元の記録（\(String(expected.prefix(16)))…）と一致しません。このファイルは削除しました。この部品をもう一度ダウンロードしてください。")
            }
        }
    }

    private func fetch(_ release: PiH3Release, run mine: Int) async {
        do {
            if !release.verified() {
                if (PiH3Release.fileSize(release.localPath) ?? 0) != release.bytes {
                    try FileManager.default.createDirectory(atPath: PiH3Release.directory, withIntermediateDirectories: true)
                    downloader.use([release.entry])
                    downloader.startDownload(destination: PiH3Release.directory)
                    try await finished()
                }
                try Task.checkCancellation()
                guard mine == run else { return }
                phase = .verifying(done: 0, total: release.bytes)
                try await Self.verify(release, file: release.localPath, record: release.provenancePath) { [weak self] done in
                    Task { @MainActor in
                        guard let self, mine == self.run, case .verifying = self.phase else { return }
                        self.phase = .verifying(done: done, total: release.bytes)
                    }
                }
            }
            guard mine == run, !Task.isCancelled else { return }
            phase = .done
        } catch is CancellationError {
            if mine == run, isBusy { phase = .idle }
        } catch {
            guard mine == run else { return }
            phase = Task.isCancelled ? .idle : .failed(error.localizedDescription)
        }
    }

    private func finished() async throws {
        for await state in downloader.$state.values {
            try Task.checkCancellation()
            switch state {
            case .completed: return
            case .failed(let message): throw NSError(domain: "PiH3Setup", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
            case .ready, .idle:
                // Stopped (中止 sets .ready again).
                if Task.isCancelled { throw CancellationError() }
            default: continue
            }
        }
    }

    /// The SHA-256 of the file on disk against the release; a file that
    /// does not match is deleted (fetched whole next time, never skipped
    /// again for having the right size), one that does gets its record.
    nonisolated static func verify(_ release: PiH3Release, file: String, record: String,
                                   onBytes: ((Int64) -> Void)? = nil) async throws {
        try await Task.detached(priority: .utility) {
            let actual = try FileHash.sha256(ofFile: file, onBytes: onBytes)
            guard actual == release.sha256 else {
                try? FileManager.default.removeItem(atPath: record)
                try? FileManager.default.removeItem(atPath: file)
                throw SetupError.mismatch(expected: release.sha256, actual: actual)
            }
            let data = try JSONEncoder().encode(PiH3Release.Provenance(release: release))
            try data.write(to: URL(fileURLWithPath: record), options: .atomic)
        }.value
    }
}
