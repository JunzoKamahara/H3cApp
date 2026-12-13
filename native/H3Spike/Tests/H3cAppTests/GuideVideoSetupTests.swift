import XCTest
@testable import H3cApp

/// Spec 2C: a video model fetched, checked, imported and its cache made,
/// each step resumable, with small files standing in for the real ones.
@MainActor
final class GuideVideoSetupTests: XCTestCase {
    /// Steps on small files; each can be told to stop part-way once.
    final class FakeStages: GuideVideoStages {
        var contents: [String: Data] = [:]        // repo path -> bytes served
        var downloads: [[String]] = []
        var imports = 0
        var caches: [String] = []
        var failDownloadOnce = false
        var failImportOnce = false
        var failCacheOnce = false
        var serveWrongOnce: String?
        var placeProblem: GuidePlaceProblem?
        var hold: CheckedContinuation<Void, Never>?
        var holdDownload = false

        func checkPlace(_ path: String, recorded: GuidePlace?) -> (place: GuidePlace?, problem: GuidePlaceProblem?) {
            (GuidePlace(path: path, volumeUUID: "DISK", volumeName: "Disk"), placeProblem)
        }

        func listShared() async throws -> [GuideVideoFile] {
            [GuideVideoFile(role: .shared, repo: "r", path: "vae.bin", revision: "x", bytes: Int64(contents["vae.bin"]!.count),
                            sha256: FileHash.sha256(of: contents["vae.bin"]!), local: ".downloads/base/vae.bin")]
        }

        func download(_ files: [GuideVideoFile], root: String, progress: @escaping (Int64, Int64) -> Void) async throws {
            downloads.append(files.map(\.path))
            if holdDownload { await withCheckedContinuation { hold = $0 } }
            for file in files {
                let path = root + "/" + file.local
                try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent,
                                                        withIntermediateDirectories: true)
                var data = contents[file.path]!
                if serveWrongOnce == file.path {
                    serveWrongOnce = nil
                    data = Data(repeating: 0x55, count: data.count)
                }
                let present = (try? Data(contentsOf: URL(fileURLWithPath: path))) ?? Data()
                if present.count == data.count { continue }
                if failDownloadOnce {
                    failDownloadOnce = false
                    try data.prefix(data.count / 2).write(to: URL(fileURLWithPath: path))
                    throw GuidePrepareError.download("connection lost")
                }
                try data.write(to: URL(fileURLWithPath: path))
            }
        }

        func sha256(_ path: String, progress: @escaping (Int64) -> Void) async throws -> String {
            try FileHash.sha256(ofFile: path)
        }

        func importModel(_ job: GuideVideoJob, progress: @escaping (String, Double?) -> Void) async throws {
            imports += 1
            let fm = FileManager.default
            XCTAssertEqual(try fm.contentsOfDirectory(atPath: job.root).filter { $0 != ".downloads" }, [],
                           "an import starts from the downloads only")
            try fm.createDirectory(atPath: job.root + "/FL2VA/transformer", withIntermediateDirectories: true)
            try Data("dit".utf8).write(to: URL(fileURLWithPath: job.root + "/FL2VA/transformer/model.gguf"))
            if failImportOnce {
                failImportOnce = false
                throw GuidePrepareError.importPlan("stopped")
            }
            try Data("{}".utf8).write(to: URL(fileURLWithPath: job.root + "/h3c-import.json"))
        }

        func buildCache(transformer: String, output: String, progress: @escaping (Int, Int) -> Void) async throws {
            caches.append(output)
            if failCacheOnce {
                failCacheOnce = false
                try Data("half".utf8).write(to: URL(fileURLWithPath: output))
                throw GuidePrepareError.download("stopped")
            }
            try Data("cache".utf8).write(to: URL(fileURLWithPath: output))
        }

        func stop() async {
            hold?.resume()
            hold = nil
        }
    }

    private var folder: String!
    private var stages: FakeStages!

    override func setUp() async throws {
        folder = NSTemporaryDirectory() + "guide-video-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        stages = FakeStages()
        stages.contents = ["dit.gguf": Data(repeating: 1, count: 4096), "enc.gguf": Data(repeating: 2, count: 3000),
                           "vae.bin": Data(repeating: 3, count: 1000)]
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(atPath: folder)
    }

    private func file(_ path: String, _ role: GuideVideoFile.Role) -> GuideVideoFile {
        GuideVideoFile(role: role, repo: "r", path: path, revision: "x", bytes: Int64(stages.contents[path]!.count),
                       sha256: FileHash.sha256(of: stages.contents[path]!))
    }

    private func job(caches: [GuideCacheKind] = [.fl2va]) -> GuideVideoJob {
        var job = GuideVideoJob(preset: "speed", kind: .newModel, name: "New", root: folder + "/New",
                                modelID: UUID(), caches: caches, stage: .download)
        job.downloads = [file("dit.gguf", .dit), file("enc.gguf", .textEncoder)]
        job.downloadsShared = true
        return job
    }

    private func setup() -> GuideVideoSetup {
        GuideVideoSetup(stages: stages, recordPath: folder + "/record.json")
    }

    private func cacheFile(_ job: GuideVideoJob) -> String { job.cacheDirectory + "/dit_int8_v2.cache" }

    func testItRunsThroughAndKeepsACandidateUnderTheIdItsCacheWasMadeFor() async throws {
        let setup = setup()
        let job = job()
        defer { try? FileManager.default.removeItem(atPath: job.cacheDirectory) }
        XCTAssertTrue(setup.start(job))
        await setup.finished()
        XCTAssertEqual(setup.phase, .done)
        XCTAssertNil(setup.current)
        XCTAssertEqual(setup.record.prepared.count, 1)
        let candidate = setup.record.prepared[0]
        XCTAssertEqual(candidate.modelID, job.modelID)
        XCTAssertEqual(candidate.cacheDirectory, modelCacheDirectory(path: job.root, id: job.modelID))
        XCTAssertEqual(try String(contentsOfFile: cacheFile(job), encoding: .utf8), "cache")
        XCTAssertFalse(FileManager.default.fileExists(atPath: cacheFile(job) + ".partial"))
        XCTAssertEqual(Set(candidate.verified), [".downloads/dit.gguf", ".downloads/enc.gguf", ".downloads/base/vae.bin"])
        // Kept across a restart of the app.
        XCTAssertEqual(GuideVideoRecord.load(folder + "/record.json").prepared, [candidate])
    }

    func testADownloadStoppedPartWayResumesTheSamePreparation() async throws {
        let setup = setup()
        let job = job(caches: [])
        stages.failDownloadOnce = true
        setup.start(job)
        await setup.finished()
        guard case .failed(.download, _) = setup.phase else { return XCTFail("\(setup.phase)") }
        let stopped = try XCTUnwrap(setup.current)
        XCTAssertEqual(stopped.stage, .download)
        // Screen ③ makes a new job from the plan: the recorded one goes on.
        var again = self.job(caches: [])
        again.modelID = UUID()
        setup.start(again)
        await setup.finished()
        XCTAssertEqual(setup.phase, .done)
        XCTAssertEqual(setup.record.prepared.first?.modelID, job.modelID, "the id of the first start")
        XCTAssertNotEqual(setup.record.prepared.first?.runID, stopped.runID)
        XCTAssertEqual(stages.downloads.count, 2)
        XCTAssertEqual(stages.downloads[1], ["dit.gguf", "enc.gguf", "vae.bin"], "the same files, listed once")
        XCTAssertEqual(stages.imports, 1)
    }

    func testAMismatchDeletesThatFileOnlyAndFetchesItAgain() async throws {
        let setup = setup()
        let job = job(caches: [])
        stages.serveWrongOnce = "enc.gguf"
        setup.start(job)
        await setup.finished()
        guard case .failed(.verify, let message) = setup.phase else { return XCTFail("\(setup.phase)") }
        XCTAssertTrue(message.contains("enc.gguf"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: job.root + "/.downloads/enc.gguf"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: job.root + "/.downloads/dit.gguf"))
        XCTAssertEqual(setup.current?.verified, [".downloads/dit.gguf"])
        XCTAssertEqual(setup.current?.stage, .download)
        XCTAssertEqual(stages.imports, 0, "nothing imported from a file that failed its check")
        setup.start(job)
        await setup.finished()
        XCTAssertEqual(setup.phase, .done)
    }

    func testAnImportStoppedPartWayIsMadeAgainAndNeverKeptAsACandidate() async throws {
        let setup = setup()
        let job = job(caches: [])
        stages.failImportOnce = true
        setup.start(job)
        await setup.finished()
        guard case .failed(.importModel, _) = setup.phase else { return XCTFail("\(setup.phase)") }
        XCTAssertTrue(setup.record.prepared.isEmpty)
        XCTAssertTrue(FileManager.default.fileExists(atPath: job.root + "/FL2VA/transformer/model.gguf"), "left part-way")
        setup.start(job)
        await setup.finished()
        XCTAssertEqual(setup.phase, .done)
        XCTAssertEqual(stages.imports, 2)
        XCTAssertEqual(stages.downloads.count, 1, "the downloads are not fetched again")
    }

    func testACacheStoppedPartWayLeavesNoCacheAndResumesThere() async throws {
        let setup = setup()
        let job = job()
        defer { try? FileManager.default.removeItem(atPath: job.cacheDirectory) }
        stages.failCacheOnce = true
        setup.start(job)
        await setup.finished()
        guard case .failed(.cache, _) = setup.phase else { return XCTFail("\(setup.phase)") }
        XCTAssertFalse(FileManager.default.fileExists(atPath: cacheFile(job)), "only the part-way name")
        XCTAssertEqual(setup.current?.stage, .cache)
        setup.start(job)
        await setup.finished()
        XCTAssertEqual(setup.phase, .done)
        XCTAssertEqual(stages.imports, 1)
        XCTAssertEqual(stages.caches.count, 2)
        XCTAssertEqual(try String(contentsOfFile: cacheFile(job), encoding: .utf8), "cache")
    }

    func testNoSecondStartWhileOneRunsAndAStopEndsIt() async throws {
        let setup = setup()
        stages.holdDownload = true
        XCTAssertTrue(setup.start(job()))
        while stages.hold == nil { await Task.yield() }
        XCTAssertFalse(setup.start(job()), "pressed twice")
        await setup.stop()
        XCTAssertEqual(setup.phase, .stopped)
        XCTAssertFalse(setup.isBusy)
        XCTAssertEqual(stages.downloads.count, 1)
        XCTAssertTrue(setup.record.prepared.isEmpty)
        // Stopped and started again at once: one run, from where it was.
        stages.holdDownload = false
        XCTAssertTrue(setup.start(job()))
        await setup.finished()
        XCTAssertEqual(setup.phase, .done)
        try? FileManager.default.removeItem(atPath: setup.record.prepared[0].cacheDirectory)
    }

    func testAPlaceProblemStopsBeforeAnythingIsWritten() async {
        let setup = setup()
        stages.placeProblem = .notConnected("Ext")
        setup.start(job())
        await setup.finished()
        guard case .failed(.download, let message) = setup.phase else { return XCTFail("\(setup.phase)") }
        XCTAssertTrue(message.contains("Ext"))
        XCTAssertTrue(stages.downloads.isEmpty)
    }

    func testARecordFromAnEarlierRunResumesAfterARestart() async throws {
        let first = setup()
        stages.failDownloadOnce = true
        let job = job(caches: [])
        first.start(job)
        await first.finished()
        let restarted = setup()
        XCTAssertEqual(restarted.phase, .stopped)
        XCTAssertEqual(restarted.current?.modelID, job.modelID)
        restarted.start(self.job(caches: []))
        await restarted.finished()
        XCTAssertEqual(restarted.record.prepared.first?.modelID, job.modelID)
    }

    // MARK: From a setup's plan

    private let m5 = MacProfile(chipName: "Apple M5", hasTensorHardware: true, memoryGB: 24)

    func testANewModelDownloadsWhatThisMacLacks() throws {
        let speed = CreationPresetPlanner.plan(.speed, on: m5)
        let job = try XCTUnwrap(GuideVideoJob.make(preset: .speed, plan: speed, models: [], root: folder + "/A"))
        XCTAssertEqual(job.kind, .newModel)
        XCTAssertEqual(job.downloads.map(\.path), [GuideVideoSources.ditQ8.path, GuideVideoSources.encoderQ4KM.path])
        XCTAssertTrue(job.downloadsShared)
        XCTAssertFalse(job.withoutTextEncoder)
        XCTAssertEqual(job.caches, [.fl2va])

        let easy = CreationPresetPlanner.plan(.easyStart, on: m5)
        let light = try XCTUnwrap(GuideVideoJob.make(preset: .easyStart, plan: easy, models: [], root: folder + "/B"))
        XCTAssertEqual(light.downloads.map(\.path), [GuideVideoSources.ditQ4K.path])
        XCTAssertTrue(light.withoutTextEncoder)

        let quality = CreationPresetPlanner.plan(.quality, on: m5)
        let best = try XCTUnwrap(GuideVideoJob.make(preset: .quality, plan: quality, models: [], root: folder + "/C"))
        XCTAssertEqual(best.downloads.map(\.path), [GuideVideoSources.ditQ8.path, GuideVideoSources.ref2vaQ8.path,
                                                    GuideVideoSources.encoderQ8.path, GuideVideoSources.mmprojF16.path])
        XCTAssertEqual(best.caches, [.fl2va, .ref2va])
        // Resident on a 32 GB M5: no cache.
        let m5big = MacProfile(chipName: "Apple M5", hasTensorHardware: true, memoryGB: 32)
        let resident = GuideVideoJob.make(preset: .speed, plan: CreationPresetPlanner.plan(.speed, on: m5big), models: [],
                                          root: folder + "/D")
        XCTAssertEqual(resident?.caches, [])
    }

    func testOnlyACacheMissingIsMadeUnderTheRegisteredModelsId() throws {
        let entry = H3ModelEntry(name: "Mine", path: folder + "/Mine")
        var inventory = InstalledInventory()
        inventory.models = [InstalledInventory.VideoModel(id: entry.id, name: "Mine", fl2va: .init(rank: 1, curve: true),
                                                          vae: true, active: true, imported: true)]
        inventory.lightMissing = ["qwen3vl4b": 0, "h3_qwen3vl_keys": 0]
        inventory.piH3Adapter = "pi-H3"
        let plan = CreationPresetPlanner.plan(.easyStart, on: m5, have: inventory)
        XCTAssertEqual(plan.downloadBytes, 0, "nothing to download")
        XCTAssertFalse(plan.cachesToMake.isEmpty)
        let job = try XCTUnwrap(GuideVideoJob.make(preset: .easyStart, plan: plan, models: [entry], root: folder + "/X"))
        XCTAssertEqual(job.kind, .cacheOnly)
        XCTAssertEqual(job.modelID, entry.id)
        XCTAssertEqual(job.root, entry.path)
        XCTAssertEqual(job.stage, .cache)
        XCTAssertEqual(job.cacheDirectory, modelCacheDirectory(path: entry.path, id: entry.id))
    }

    // MARK: The candidate on screens ① ②

    func testACandidateIsReadUnderItsIdUntilItIsRegistered() throws {
        var job = self.job()
        job.stage = .done
        try FileManager.default.createDirectory(atPath: job.root, withIntermediateDirectories: true)
        try ModelImportManifest(importedAt: Date(), baseModel: "base", parts: [], family: nil).save(modelPath: job.root)
        let read = InstalledInventory.read(models: [], activeModel: nil, loras: [], imageModels: [], lightComponents: [],
                                           prepared: [job])
        XCTAssertEqual(read.models.map(\.id), [job.modelID])
        XCTAssertEqual(read.models.first?.prepared, true)
        XCTAssertEqual(read.models.first?.imported, true)
        // Registered (stage 3): the entry stands for it, once.
        let entry = H3ModelEntry(id: job.modelID, name: "New", path: job.root)
        let registered = InstalledInventory.read(models: [entry], activeModel: nil, loras: [], imageModels: [],
                                                 lightComponents: [], prepared: [job])
        XCTAssertEqual(registered.models.count, 1)
        XCTAssertEqual(registered.models.first?.prepared, false)
        // An import that did not finish is no candidate.
        try FileManager.default.removeItem(atPath: job.root + "/h3c-import.json")
        XCTAssertTrue(InstalledInventory.read(models: [], activeModel: nil, loras: [], imageModels: [], lightComponents: [],
                                              prepared: [job]).models.isEmpty)
    }

    func testASetupOnAPreparedModelNeedsNothingMoreAndSaysItIsNotRegistered() {
        var inventory = InstalledInventory()
        var model = InstalledInventory.VideoModel(id: UUID(), name: "Prepared", fl2va: .init(rank: 2, curve: true),
                                                  encoderRank: 1, vision: true, vae: true, fl2vaCache: true, imported: true)
        model.prepared = true
        inventory.models = [model]
        inventory.piH3Adapter = "pi-H3"
        let plan = CreationPresetPlanner.plan(.speed, on: m5, have: inventory)
        XCTAssertTrue(plan.hasEverything)
        XCTAssertTrue(plan.usesPreparedModel)
        XCTAssertEqual(plan.videoModel, "Prepared")
        XCTAssertTrue(plan.notes.contains { $0.contains("Prepared") })
        // Its cache not made yet: screen ③ makes it under the candidate's id.
        inventory.models[0].fl2vaCache = false
        let left = CreationPresetPlanner.plan(.speed, on: m5, have: inventory)
        XCTAssertEqual(left.downloadBytes, 0)
        XCTAssertEqual(left.cachesToMake.count, 1)
    }

    /// 2C-4: with only pi-H3 1.0 registered, 「まず試す」 still fetches 1.5
    /// (PiH3Setup, not this preparation), and preparing changes no LoRA.
    func testEasyStartDoesNotTakePiH3OneZeroForOneFive() throws {
        var inventory = InstalledInventory()
        inventory.piH3Older = "pi_h3_2step_dwd_adapter_int8_convrot.safetensors"
        inventory.piH3Estimate = GuideDownloadEstimate(fullBytes: PiH3Release.v15TwoStep.bytes, reusableBytes: 0, free: .max)
        let plan = CreationPresetPlanner.plan(.easyStart, on: m5, have: inventory)
        XCTAssertTrue(plan.guideFetches.contains { $0.source == .piH3 })
        XCTAssertTrue(plan.notes.contains { $0.contains("1.0") })
        let job = try XCTUnwrap(GuideVideoJob.make(preset: .easyStart, plan: plan, models: [], root: folder + "/E"))
        XCTAssertEqual(job.downloads.map(\.path), [GuideVideoSources.ditQ4K.path], "pi-H3 is not part of the video model")
        XCTAssertFalse(job.downloads.contains { $0.path.contains("pi_h3") })
    }

    /// The shared parts take unsloth's FP16 video VAE, pinned by digest.
    func testUnslothsVAEsArePinned() throws {
        let video = GuideVideoFile(role: .shared, repo: GuideVideoSources.unsloth, path: GuideVideoSources.videoVAE.path,
                                   revision: "main", bytes: GuideVideoSources.videoVAE.bytes, sha256: nil)
        let tokenizer = GuideVideoFile(role: .shared, repo: "MiniMaxAI/MiniMax-H3", path: "FL2VA/tokenizer/vocab.json",
                                       revision: "main", bytes: 10, sha256: nil)
        let pinned = try GuideVideoSources.pinned([video, tokenizer])
        XCTAssertEqual(pinned[0].sha256, GuideVideoSources.videoVAE.sha256)
        XCTAssertEqual(pinned[0].revision, GuideVideoSources.unslothRevision)
        XCTAssertEqual(pinned[1], tokenizer)
        var changed = video
        changed.bytes += 1
        XCTAssertThrowsError(try GuideVideoSources.pinned([changed]))
    }
}
