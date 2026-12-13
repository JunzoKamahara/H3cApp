import Combine
import Foundation
import H3Engine

// 制作設定ガイド, screen ③ for a video setup (spec 2C): fetches the video
// model's files, checks them (SHA-256), imports them with the parts this
// Mac has into a new model folder and makes the int8 cache, each step
// resumable. The new model is NOT registered and no window is switched:
// the guide keeps a candidate (its folder, the id its cache was made for,
// what was checked), and applying it is a later, explicit step (stage 3),
// which registers it under the same id. A cache missing from a registered
// model is made the same way, under that model's own id.

/// One file a video setup downloads: its repository, revision, size and
/// SHA-256 (LFS files), and where it goes under the model folder.
struct GuideVideoFile: Codable, Equatable {
    enum Role: String, Codable { case dit, ref2va, textEncoder, vision, shared }
    var role: Role
    var repo: String
    var path: String
    var revision: String
    var bytes: Int64
    var sha256: String?
    /// Under the model folder (the import's own `.downloads` folder).
    var local: String

    init(role: Role, repo: String, path: String, revision: String, bytes: Int64, sha256: String?, local: String? = nil) {
        self.role = role
        self.repo = repo
        self.path = path
        self.revision = revision
        self.bytes = bytes
        self.sha256 = sha256
        self.local = local ?? importDownloadFolderName + "/" + (path as NSString).lastPathComponent
    }

    /// One of the shared parts (tokenizer, VAEs, configuration) as listed.
    init(shared entry: HFFileEntry) {
        self.init(role: .shared, repo: entry.repo, path: entry.path, revision: entry.revision, bytes: entry.size,
                  sha256: entry.sha256, local: importDownloadFolderName + "/base/" + entry.local)
    }

    var entry: HFFileEntry {
        var entry = HFFileEntry(path: path, size: bytes, repo: repo)
        entry.revision = revision
        entry.localPath = local
        entry.sha256 = sha256
        return entry
    }
}

/// The files the setups fetch, pinned to the revision their sizes and
/// digests were read from (2026-12-12).
enum GuideVideoSources {
    static let unsloth = "unsloth/MiniMax-H3-GGUF"
    static let unslothRevision = "babc040eff0084465460ead58fdb8ec44296f8dd"
    static let qwen = "Qwen/Qwen3-VL-32B-Instruct-GGUF"
    static let qwenRevision = "e3e1fe0c76de7ee58ea65db420c643adfe2e457c"
    static let licenseURL = URL(string: "https://huggingface.co/\(unsloth)/blob/\(unslothRevision)/LICENSE")!
    static let sourceURL = URL(string: "https://huggingface.co/\(unsloth)/tree/\(unslothRevision)")!

    static let ditQ4K = GuideVideoFile(role: .dit, repo: unsloth, path: "minimax_h3_fl2va_pruned-Q4_K.gguf",
                                       revision: unslothRevision, bytes: 11_420_663_904,
                                       sha256: "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10")
    static let ditQ8 = GuideVideoFile(role: .dit, repo: unsloth, path: "minimax_h3_fl2va_pruned-Q8_0.gguf",
                                      revision: unslothRevision, bytes: 21_437_786_208,
                                      sha256: "1c77759fd30e4b41dd4fb341d684518177f544428c6186fd9f5fd96f8ebf55d4")
    static let ref2vaQ8 = GuideVideoFile(role: .ref2va, repo: unsloth, path: "minimax_h3_ref2va_pruned-Q8_0.gguf",
                                         revision: unslothRevision, bytes: 21_414_002_784,
                                         sha256: "60f8a47434ec9a925f0aea41d9e0db9cb78ebc46791b7488d621dbd6905e5d89")
    /// unsloth's H3 text encoder, 50 layers with its vision part.
    static let encoderQ4KM = GuideVideoFile(role: .textEncoder, repo: unsloth, path: "qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
                                            revision: unslothRevision, bytes: 18_218_065_024,
                                            sha256: "11e6efe70a57ce7f4838c47bdbd1a1c4b8ce10e2b7747f1b065990b70f4b05fc")
    /// Qwen's own, 64 layers: the import writes it cut to 50.
    static let encoderQ8 = GuideVideoFile(role: .textEncoder, repo: qwen, path: "Qwen3VL-32B-Instruct-Q8_0.gguf",
                                          revision: qwenRevision, bytes: 34_817_720_352,
                                          sha256: "936dcdc564cf9f907af80cc581c53e01a275725b29d06ad753b923c1463f6751")
    static let mmprojF16 = GuideVideoFile(role: .vision, repo: qwen, path: "mmproj-Qwen3VL-32B-Instruct-F16.gguf",
                                          revision: qwenRevision, bytes: 1_196_795_040,
                                          sha256: "8617824839df91f84b4840ad5084dcf50a1403a435a1f4cfc4d8c84ce6cac2fc")
    /// unsloth's VAEs, checked by these digests whatever the listing says.
    static let videoVAE = (path: "vae/minimax_h3_video_vae_fp16.safetensors", bytes: Int64(5_207_808_496),
                           sha256: "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522")
    static let audioVAE = (path: "vae/minimax_h3_audio_vae_fp32.safetensors", bytes: Int64(605_254_808),
                           sha256: "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48")

    /// The shared parts as listed, unsloth's VAEs pinned to the revision
    /// and digests above (a size that differs is refused).
    static func pinned(_ files: [GuideVideoFile]) throws -> [GuideVideoFile] {
        try files.map { file in
            guard file.repo == unsloth else { return file }
            guard let known = [videoVAE, audioVAE].first(where: { $0.path == file.path }) else { return file }
            guard known.bytes == file.bytes else { throw GuidePrepareError.short(file.path) }
            var pinned = file
            pinned.revision = unslothRevision
            pinned.sha256 = known.sha256
            return pinned
        }
    }

    /// The shared parts are listed when the preparation starts (small
    /// files from the official repository, the VAEs from unsloth's); this
    /// is what screen ③ counts before that.
    static let sharedEstimate: Int64 = PresetSizes.vae
}

/// An int8 cache a model needs.
enum GuideCacheKind: String, Codable, CaseIterable {
    case fl2va, ref2va
    var fileName: String { self == .fl2va ? "dit_int8_v2.cache" : "dit_int8_v2_ref2va.cache" }
    var transformer: String { self == .fl2va ? "/FL2VA/transformer" : "/Ref2VA/transformer" }
}

/// One preparation, recorded as it goes so that it can resume.
struct GuideVideoJob: Codable, Equatable {
    enum Stage: String, Codable { case download, verify, importModel, cache, done }
    enum Kind: String, Codable {
        /// Downloads and parts of this Mac imported into a new folder.
        case newModel
        /// Only the cache of a registered model.
        case cacheOnly
    }

    /// A new id for every start or resume: progress from an older run is
    /// not shown for this one.
    var runID = UUID()
    var preset: String
    var kind: Kind
    var name: String
    /// The model folder.
    var root: String
    /// Its disk when the preparation started.
    var place: GuidePlace?
    /// The id the cache is made for, and the new model is registered under.
    var modelID: UUID
    var downloads: [GuideVideoFile] = []
    /// The shared parts come from the download (not a registered model):
    /// listed at the first start, then kept.
    var downloadsShared = false
    var sharedListed = false
    /// Parts taken from registered models (paths of their files).
    var localDiT: String?
    var localRef2VA: String?
    var localEncoder: String?
    var localVision: String?
    var baseModelPath: String?
    var baseModelName: String?
    var withoutTextEncoder = false
    var caches: [GuideCacheKind] = []
    var stage: Stage
    /// Downloaded files whose SHA-256 matched (local paths).
    var verified: [String] = []
    var cachesDone: [GuideCacheKind] = []
    var started = Date()
    var finished: Date?

    var cacheDirectory: String { modelCacheDirectory(path: root, id: modelID) }

    /// The same preparation (a resume keeps its files, checks and id).
    func continues(_ other: GuideVideoJob) -> Bool {
        preset == other.preset && kind == other.kind && root == other.root
            && (kind == .newModel || modelID == other.modelID)
    }
}

/// What the guide keeps: the preparation going on or stopped, and the
/// models it prepared that are not applied yet.
struct GuideVideoRecord: Codable, Equatable {
    var current: GuideVideoJob?
    var prepared: [GuideVideoJob] = []

    static var defaultPath: String { h3AppSupportDirectory + "/guide/video-preparation.json" }

    static func load(_ path: String) -> GuideVideoRecord {
        guard let data = FileManager.default.contents(atPath: path),
              let record = try? JSONDecoder().decode(GuideVideoRecord.self, from: data) else { return GuideVideoRecord() }
        return record
    }

    func save(_ path: String) {
        try? FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent,
                                                 withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(self) { try? data.write(to: URL(fileURLWithPath: path), options: .atomic) }
    }
}

enum GuidePrepareError: LocalizedError, Equatable {
    case place(GuidePlaceProblem)
    case mismatch(String)
    case short(String)
    case download(String)
    case baseIncomplete
    case importPlan(String)
    case busy

    var errorDescription: String? {
        switch self {
        case .place(let problem): return problem.message
        case .mismatch(let file):
            return String(localized: "「\(file)」の照合に失敗しました（SHA-256が配布元と一致しません）。このファイルを消しました。もう一度押すと、このファイルだけを取り直します。")
        case .short(let file):
            return String(localized: "「\(file)」の大きさが配布元と合いません。")
        case .download(let message): return message
        case .baseIncomplete: return String(localized: "共通部品（トークナイザー・VAE・設定）がそろっていません。")
        case .importPlan(let problems): return String(localized: "取り込めません：\(problems)")
        case .busy: return String(localized: "ほかの準備が進んでいます。終わってからもう一度押してください。")
        }
    }
}

/// The steps that touch files and the network (real, or given in a test).
@MainActor
protocol GuideVideoStages: AnyObject {
    func listShared() async throws -> [GuideVideoFile]
    func download(_ files: [GuideVideoFile], root: String, progress: @escaping (Int64, Int64) -> Void) async throws
    func sha256(_ path: String, progress: @escaping (Int64) -> Void) async throws -> String
    /// Fills `job.root` (left with its downloads only); the downloads go once it is done.
    func importModel(_ job: GuideVideoJob, progress: @escaping (String, Double?) -> Void) async throws
    func buildCache(transformer: String, output: String, progress: @escaping (Int, Int) -> Void) async throws
    /// Returns once the running step has stopped writing.
    func stop() async
    func checkPlace(_ path: String, recorded: GuidePlace?) -> (place: GuidePlace?, problem: GuidePlaceProblem?)
}

@MainActor
final class GuideVideoSetup: ObservableObject {
    static let shared = GuideVideoSetup(stages: LiveGuideVideoStages(), recordPath: GuideVideoRecord.defaultPath)

    enum Phase: Equatable {
        case idle
        case listing
        case downloading(done: Int64, total: Int64)
        case verifying(done: Int64, total: Int64)
        case importing(step: String, fraction: Double?)
        case caching(done: Int, total: Int)
        case done
        case stopped
        case failed(GuideVideoJob.Stage, String)
    }

    @Published private(set) var phase: Phase = .idle
    @Published private(set) var record: GuideVideoRecord
    let stages: GuideVideoStages
    let recordPath: String
    private var task: Task<Void, Never>?
    private var stopping = false

    init(stages: GuideVideoStages, recordPath: String) {
        self.stages = stages
        self.recordPath = recordPath
        record = GuideVideoRecord.load(recordPath)
        if record.current != nil { phase = .stopped }
    }

    var isBusy: Bool { task != nil }
    var current: GuideVideoJob? { record.current }

    /// Starts `job`, or resumes the recorded one when it is the same
    /// preparation (its files, checks and model id kept). Refused while
    /// a preparation runs: no second start.
    @discardableResult
    func start(_ job: GuideVideoJob) -> Bool {
        guard task == nil else { return false }
        var run = job
        if let was = record.current, was.continues(job) {
            run = was
        }
        run.runID = UUID()
        stopping = false
        record.current = run
        record.save(recordPath)
        phase = .idle
        task = Task { [weak self] in
            await self?.run(run)
            self?.task = nil
        }
        return true
    }

    /// Stops the running step; returns once it has stopped writing.
    func stop() async {
        guard let task else { return }
        stopping = true
        await stages.stop()
        task.cancel()
        await task.value
    }

    /// Given when a video model download starts (the MiniMax H3 Community License).
    private static let licenseAcceptedKey = "h3c-app.guideVideoModelLicenseAcceptedAt"
    static var licenseAcceptedAt: Date? {
        get { UserDefaults.standard.object(forKey: licenseAcceptedKey) as? Date }
        set { UserDefaults.standard.set(newValue, forKey: licenseAcceptedKey) }
    }

    /// The recorded preparation is given up (another place was chosen);
    /// its files stay where they are.
    func abandon() {
        guard task == nil else { return }
        record.current = nil
        record.save(recordPath)
        phase = .idle
    }

    /// Returns when the running preparation ends (stopped or not).
    func finished() async {
        await task?.value
    }

    /// A candidate is applied (stage 3) or given up: the guide forgets it.
    func forget(_ job: GuideVideoJob) {
        record.prepared.removeAll { $0.root == job.root && $0.modelID == job.modelID }
        record.save(recordPath)
    }

    /// Takes a progress report only from the run it belongs to.
    private func show(_ id: UUID, _ phase: Phase) {
        guard record.current?.runID == id else { return }
        self.phase = phase
    }

    private func keep(_ job: GuideVideoJob) {
        guard record.current?.runID == job.runID else { return }
        record.current = job
        record.save(recordPath)
    }

    private func run(_ start: GuideVideoJob) async {
        var job = start
        let id = job.runID
        // The step it stopped at (a mismatch sends the job back to download).
        var at = job.stage
        do {
            // The place, as it was when the preparation started.
            let checked = stages.checkPlace(job.root, recorded: job.place)
            if let problem = checked.problem { throw GuidePrepareError.place(problem) }
            if job.place == nil { job.place = checked.place; keep(job) }

            if job.stage == .download {
                at = .download
                if job.downloadsShared && !job.sharedListed {
                    show(id, .listing)
                    job.downloads += try await stages.listShared()
                    job.sharedListed = true
                    keep(job)
                }
                let total = job.downloads.reduce(Int64(0)) { $0 + $1.bytes }
                show(id, .downloading(done: 0, total: total))
                try await stages.download(job.downloads, root: job.root) { [weak self] done, total in
                    self?.show(id, .downloading(done: done, total: total))
                }
                try checkStopped()
                job.stage = .verify
                keep(job)
            }
            if job.stage == .verify {
                at = .verify
                let fm = FileManager.default
                for file in job.downloads {
                    let size = (try? fm.attributesOfItem(atPath: job.root + "/" + file.local)[.size] as? Int64) ?? nil
                    if size != file.bytes { throw GuidePrepareError.short(file.path) }
                }
                let checking = job.downloads.filter { $0.sha256 != nil && !job.verified.contains($0.local) }
                let total = checking.reduce(Int64(0)) { $0 + $1.bytes }
                var done: Int64 = 0
                show(id, .verifying(done: 0, total: total))
                for file in checking {
                    let path = job.root + "/" + file.local
                    let base = done
                    let digest = try await stages.sha256(path) { [weak self] bytes in
                        self?.show(id, .verifying(done: base + bytes, total: total))
                    }
                    try checkStopped()
                    guard digest.lowercased() == file.sha256?.lowercased() else {
                        try? fm.removeItem(atPath: path)
                        // Fetched again (only this file) at the next start.
                        job.stage = .download
                        keep(job)
                        throw GuidePrepareError.mismatch((file.path as NSString).lastPathComponent)
                    }
                    job.verified.append(file.local)
                    keep(job)
                    done += file.bytes
                }
                job.stage = .importModel
                keep(job)
            }
            if job.stage == .importModel {
                at = .importModel
                if job.kind == .newModel {
                    show(id, .importing(step: "", fraction: nil))
                    // An import stopped part-way left files: they are made again.
                    Self.clearImport(job.root)
                    try await stages.importModel(job) { [weak self] step, fraction in
                        self?.show(id, .importing(step: step, fraction: fraction))
                    }
                    try checkStopped()
                }
                job.stage = .cache
                keep(job)
            }
            if job.stage == .cache {
                at = .cache
                let fm = FileManager.default
                for kind in job.caches where !job.cachesDone.contains(kind) {
                    let output = job.cacheDirectory + "/" + kind.fileName
                    // Made under another name and renamed when complete: a
                    // file at the real name is a whole cache.
                    let partial = output + ".partial"
                    if !fm.fileExists(atPath: output) {
                        try fm.createDirectory(atPath: job.cacheDirectory, withIntermediateDirectories: true)
                        try? fm.removeItem(atPath: partial)
                        show(id, .caching(done: 0, total: 50))
                        try await stages.buildCache(transformer: job.root + kind.transformer, output: partial) { [weak self] done, total in
                            self?.show(id, .caching(done: done, total: total))
                        }
                        try checkStopped()
                        try fm.moveItem(atPath: partial, toPath: output)
                    }
                    job.cachesDone.append(kind)
                    keep(job)
                }
                job.stage = .done
            }
            job.finished = Date()
            guard record.current?.runID == id else { return }
            record.current = nil
            if job.kind == .newModel {
                record.prepared.removeAll { $0.root == job.root }
                record.prepared.append(job)
            }
            record.save(recordPath)
            phase = .done
        } catch {
            guard record.current?.runID == id else { return }
            if stopping || error is CancellationError || (error as? H3EngineError).map(Self.isCancel) == true {
                phase = .stopped
            } else {
                NSLog("H3cApp: guide video preparation stopped at %@: %@", at.rawValue, error.localizedDescription)
                phase = .failed(at, error.localizedDescription)
            }
        }
    }

    private func checkStopped() throws {
        if stopping || Task.isCancelled { throw CancellationError() }
    }

    private static func isCancel(_ error: H3EngineError) -> Bool {
        if case .cancelled = error { return true }
        return false
    }

    /// Everything in the model folder but its downloads.
    static func clearImport(_ root: String) {
        let fm = FileManager.default
        for name in (try? fm.contentsOfDirectory(atPath: root)) ?? [] where name != importDownloadFolderName {
            try? fm.removeItem(atPath: root + "/" + name)
        }
    }
}

// MARK: - From a setup's plan

extension GuideVideoJob {
    /// The files a setup downloads, when this Mac has none of its parts.
    static func files(for preset: CreationPreset) -> [GuideVideoFile] {
        switch preset {
        case .easyStart: return [GuideVideoSources.ditQ4K]
        case .speed: return [GuideVideoSources.ditQ8, GuideVideoSources.encoderQ4KM]
        case .quality: return [GuideVideoSources.ditQ8, GuideVideoSources.ref2vaQ8,
                               GuideVideoSources.encoderQ8, GuideVideoSources.mmprojF16]
        case .image: return []
        }
    }

    /// The preparation `plan` needs, or nil when there is nothing to make.
    /// `models`: the registered video models; `root`: where a new model goes.
    static func make(preset: CreationPreset, plan: PresetPlan, models: [H3ModelEntry], root: String) -> GuideVideoJob? {
        guard preset != .image, let video = plan.video else { return nil }
        let entry = { (id: UUID?) in id.flatMap { id in models.first { $0.id == id } } }
        let makesCache = video.computeMode == .attentionCache
        var caches: [GuideCacheKind] = []
        if makesCache {
            caches.append(.fl2va)
            if preset == .quality { caches.append(.ref2va) }
        }
        // Everything is in one registered model: only its caches, if any.
        if !plan.importsNewModel, plan.videoModelMissing == false, let model = entry(plan.local.dit) {
            let missing = caches.filter { kind in
                !FileManager.default.fileExists(atPath: modelCacheDirectory(path: model.path, id: model.id) + "/" + kind.fileName)
            }
            guard !missing.isEmpty else { return nil }
            return GuideVideoJob(preset: preset.rawValue, kind: .cacheOnly, name: model.name, root: model.path,
                                 modelID: model.id, caches: missing, stage: .cache)
        }
        var job = GuideVideoJob(preset: preset.rawValue, kind: .newModel, name: (root as NSString).lastPathComponent,
                                root: root, modelID: UUID(), caches: caches, stage: .download)
        job.withoutTextEncoder = video.encoder != .standard
        let wanted = files(for: preset)
        func local(_ id: UUID?, _ pick: (H3ModelEntry) -> String?) -> String? { entry(id).flatMap(pick) }
        job.localDiT = local(plan.local.dit) { transformerFile($0.path + "/FL2VA/transformer") }
        if preset == .quality {
            job.localRef2VA = local(plan.local.ref2va) { transformerFile($0.path + "/Ref2VA/transformer") }
        }
        if !job.withoutTextEncoder {
            job.localEncoder = local(plan.local.encoder) { encoderFile($0.path) }
            job.localVision = local(plan.local.vision) { visionFile($0.path) }
        }
        if let shared = entry(plan.local.shared), isUsableImportBase(shared) {
            job.baseModelPath = shared.path
            job.baseModelName = shared.name
        } else {
            job.downloadsShared = true
        }
        job.downloads = wanted.filter { file in
            switch file.role {
            case .dit: return job.localDiT == nil
            case .ref2va: return job.localRef2VA == nil
            case .textEncoder: return job.localEncoder == nil
            // An encoder taken from a model brings its vision part along.
            case .vision: return job.localVision == nil && job.localEncoder == nil
            case .shared: return false
            }
        }
        return job
    }

    static func folderBytes(_ folder: String) -> Int64 {
        guard let walker = FileManager.default.enumerator(atPath: folder) else { return 0 }
        var total: Int64 = 0
        for case let name as String in walker {
            total += (try? FileManager.default.attributesOfItem(atPath: folder + "/" + name)[.size] as? Int64) ?? 0
        }
        return total
    }

    /// The DiT file in a transformer folder.
    static func transformerFile(_ folder: String) -> String? {
        ModelDetail.files(folder, ".gguf").first ?? {
            let st = ModelDetail.files(folder, ".safetensors")
            return st.count == 1 ? st[0] : nil
        }()
    }

    static func encoderFile(_ model: String) -> String? {
        ModelDetail.files(model + "/FL2VA/text_encoder", ".gguf").first { !$0.hasSuffix("/mmproj.gguf") }
    }

    static func visionFile(_ model: String) -> String? {
        let mmproj = model + "/FL2VA/text_encoder/mmproj.gguf"
        return FileManager.default.fileExists(atPath: mmproj) ? mmproj : nil
    }

    /// What it writes, per place (screen ③ sums these per disk).
    func writes(probe: GuidePlaceProbe) -> [GuideWrite] {
        var writes: [GuideWrite] = []
        let fm = FileManager.default
        if stage == .download || stage == .verify {
            var remaining: Int64 = 0
            for file in downloads {
                let present = (try? fm.attributesOfItem(atPath: root + "/" + file.local)[.size] as? Int64) ?? nil
                remaining += file.bytes - ModelDownloader.reusableBytes(present: present, expected: file.bytes)
            }
            if downloadsShared && !sharedListed { remaining += GuideVideoSources.sharedEstimate }
            writes.append(GuideWrite(location: root + "/" + importDownloadFolderName, bytes: remaining, kind: .download))
        }
        if kind == .newModel && stage != .cache && stage != .done {
            func size(_ path: String?) -> Int64 {
                guard let path else { return 0 }
                return (try? fm.attributesOfItem(atPath: path)[.size] as? Int64) ?? 0
            }
            for path in [localDiT, localRef2VA, localEncoder, localVision].compactMap({ $0 }) {
                if let copy = GuideWrite.copy(size(path), from: path, into: root, probe: probe) { writes.append(copy) }
            }
            if let base = baseModelPath {
                let shared = Self.folderBytes(base + "/FL2VA/video_vae") + Self.folderBytes(base + "/FL2VA/audio_vae")
                if let copy = GuideWrite.copy(shared, from: base, into: root, probe: probe) { writes.append(copy) }
            }
            // Qwen's 64-layer encoder is written cut to 50 layers.
            if !withoutTextEncoder, localEncoder == nil,
               downloads.contains(where: { $0.path == GuideVideoSources.encoderQ8.path }) {
                writes.append(GuideWrite(location: root, bytes: PresetSizes.encoder32BQ8Cut, kind: .convert))
            }
        }
        for kind in caches where !cachesDone.contains(kind) {
            writes.append(GuideWrite(location: cacheDirectory, bytes: PresetSizes.int8Cache, kind: .cache))
        }
        return writes
    }
}

// MARK: - The real steps

@MainActor
final class LiveGuideVideoStages: GuideVideoStages {
    let downloader = ModelDownloader()
    private var importer: ModelImporter?
    private var cacheStop: H3CacheBuildStop?
    private var hashing: Task<String, Error>?

    func checkPlace(_ path: String, recorded: GuidePlace?) -> (place: GuidePlace?, problem: GuidePlaceProblem?) {
        GuidePlaceCheck.check(path, recorded: recorded, probe: .live)
    }

    func listShared() async throws -> [GuideVideoFile] {
        let choices = try await ImportDownloadChoice.list(.shared, repo: GuideVideoSources.unsloth)
        // unsloth's FP16 video VAE (what the setups' sizes count), not the
        // official F32 one the list starts with.
        guard let choice = choices.first(where: {
            $0.unsupported == nil && $0.id == "shared|" + GuideVideoSources.unsloth + "/" + GuideVideoSources.videoVAE.path
        }) else {
            throw GuidePrepareError.download(String(localized: "共通部品（トークナイザー・VAE・設定）の一覧を読めませんでした。"))
        }
        return try GuideVideoSources.pinned(choice.entries.map(GuideVideoFile.init(shared:)))
    }

    func download(_ files: [GuideVideoFile], root: String, progress: @escaping (Int64, Int64) -> Void) async throws {
        // A stopped run finishes writing before this one starts.
        await downloader.waitUntilStopped()
        try FileManager.default.createDirectory(atPath: root, withIntermediateDirectories: true)
        downloader.use(files.map(\.entry))
        let watch = downloader.$downloadedBytes.sink { [weak downloader] done in
            progress(done, downloader?.totalBytes ?? 0)
        }
        defer { watch.cancel() }
        downloader.startDownload(destination: root)
        for await state in downloader.$state.values {
            switch state {
            case .completed: return
            case .failed(let message): throw GuidePrepareError.download(message)
            case .ready, .idle: throw CancellationError()
            case .downloading, .listing: continue
            }
        }
    }

    func sha256(_ path: String, progress: @escaping (Int64) -> Void) async throws -> String {
        let task = Task.detached(priority: .userInitiated) {
            var read: Int64 = 0
            var shown: Int64 = 0
            return try FileHash.sha256(ofFile: path) { bytes in
                read += bytes
                // About every 256 MB, not every 8 MB chunk.
                if read - shown >= 256 << 20 {
                    shown = read
                    let now = read
                    Task { @MainActor in progress(now) }
                }
            }
        }
        hashing = task
        defer { hashing = nil }
        return try await task.value
    }

    func importModel(_ job: GuideVideoJob, progress: @escaping (String, Double?) -> Void) async throws {
        let downloads = job.root + "/" + importDownloadFolderName
        let base = job.baseModelPath.map { H3ModelEntry(name: job.baseModelName ?? "", path: $0) }
            ?? H3ModelEntry(name: String(localized: "ダウンロードした共通部品"), path: downloads + "/base")
        guard isUsableImportBase(base) else { throw GuidePrepareError.baseIncomplete }
        func downloaded(_ role: GuideVideoFile.Role) -> String? {
            job.downloads.first { $0.role == role }.map { job.root + "/" + $0.local }
        }
        var paths = [job.localDiT ?? downloaded(.dit)].compactMap { $0 }
        if !job.withoutTextEncoder {
            paths += [job.localEncoder ?? downloaded(.textEncoder), job.localVision ?? downloaded(.vision)].compactMap { $0 }
        }
        var ref2va: Set<String> = []
        if let ref = job.localRef2VA ?? downloaded(.ref2va) {
            paths.append(ref)
            ref2va.insert(ref)
        }
        let picks = await Task.detached { paths.map(ImportPick.init(path:)) }.value
        let plan = ImportPlan(files: picks, ref2vaPaths: ref2va, base: base,
                              availableBytes: ModelDownloader.freeDiskSpace(near: job.root),
                              withoutTextEncoder: job.withoutTextEncoder)
        guard let dit = plan.dit, plan.canImport else {
            throw GuidePrepareError.importPlan((plan.problems + plan.items.filter { $0.status == .missing }.map(\.title))
                .joined(separator: "、"))
        }
        let importer = ModelImporter()
        self.importer = importer
        defer { self.importer = nil }
        let watch = importer.$step.combineLatest(importer.$fraction).sink { step, fraction in progress(step, fraction) }
        defer { watch.cancel() }
        _ = try await importer.importNow(.init(name: job.name, dit: dit, ref2vaDit: plan.ref2vaDit,
                                               textEncoder: plan.textEncoder, vision: plan.vision, base: base,
                                               withoutTextEncoder: plan.withoutTextEncoder, outputPath: job.root))
        // As the GGUF wizard does: the downloads go to the Trash.
        try? FileManager.default.trashItem(at: URL(fileURLWithPath: downloads), resultingItemURL: nil)
    }

    func buildCache(transformer: String, output: String, progress: @escaping (Int, Int) -> Void) async throws {
        let stop = H3CacheBuildStop()
        cacheStop = stop
        defer { cacheStop = nil }
        for try await step in H3Engine.buildAttentionCache(transformerDirectory: transformer, outputPath: output, stop: stop) {
            progress(step.completedBlocks, step.totalBlocks)
        }
    }

    func stop() async {
        downloader.cancel()
        importer?.cancel()
        cacheStop?.stop()
        hashing?.cancel()
        await downloader.waitUntilStopped()
    }
}
