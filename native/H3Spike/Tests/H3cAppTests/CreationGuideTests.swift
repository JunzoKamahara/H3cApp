import XCTest
@testable import H3cApp

/// The table in docs/plans/CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md 2.3.
final class CreationGuideTests: XCTestCase {
    private func mac(_ m5: Bool, _ gb: Int) -> MacProfile {
        MacProfile(chipName: m5 ? "Apple M5" : "Apple M2", hasTensorHardware: m5, memoryGB: gb)
    }
    private func gb(_ preset: CreationPreset, _ mac: MacProfile) -> Double {
        (Double(CreationPresetPlanner.plan(preset, on: mac).totalBytes) / 1e8).rounded() / 10
    }
    private func internalGB(_ preset: CreationPreset, _ mac: MacProfile) -> Double {
        (Double(CreationPresetPlanner.plan(preset, on: mac).internalBytes) / 1e8).rounded() / 10
    }

    func testDiskSpaceMatchesTheSpec() {
        XCTAssertEqual(gb(.easyStart, mac(true, 32)), 28.7)
        XCTAssertEqual(gb(.speed, mac(true, 48)), 47.7)
        XCTAssertEqual(gb(.quality, mac(true, 64)), 111.7)
        XCTAssertEqual(gb(.image, mac(true, 24)), 29.5)
        XCTAssertEqual(gb(.easyStart, mac(true, 24)), 48.0)
        XCTAssertEqual(internalGB(.easyStart, mac(true, 24)), 19.3)
        XCTAssertEqual(gb(.speed, mac(true, 24)), 67.0)
        XCTAssertEqual(internalGB(.speed, mac(true, 24)), 19.3)
        XCTAssertEqual(gb(.quality, mac(true, 24)), 150.3)
        XCTAssertEqual(internalGB(.quality, mac(true, 24)), 38.6)
        XCTAssertEqual(gb(.easyStart, mac(true, 16)), 43.3)
        XCTAssertEqual(gb(.easyStart, mac(false, 32)), 28.7)
        XCTAssertEqual(gb(.easyStart, mac(false, 16)), 24.1)
        XCTAssertEqual(gb(.quality, mac(false, 128)), 111.7)
        XCTAssertEqual(internalGB(.quality, mac(false, 24)), 0)
    }

    func testWhatIsOffered() {
        for preset in CreationPreset.allCases {
            XCTAssertEqual(CreationPresetPlanner.plan(preset, on: mac(true, 8)).status, .notOffered)
            XCTAssertEqual(CreationPresetPlanner.plan(preset, on: mac(false, 8)).status, .notOffered)
        }
        XCTAssertEqual(CreationPresetPlanner.plan(.quality, on: mac(true, 16)).status, .notOffered)
        XCTAssertEqual(CreationPresetPlanner.plan(.quality, on: mac(false, 16)).status, .notOffered)
        XCTAssertEqual(CreationPresetPlanner.plan(.speed, on: mac(true, 24)).status, .checked)
        XCTAssertEqual(CreationPresetPlanner.plan(.quality, on: mac(true, 24)).status, .checked)
        XCTAssertEqual(CreationPresetPlanner.plan(.image, on: mac(true, 24)).status, .checked)
        // pi-H3 with a light encoder has not been run anywhere yet.
        XCTAssertEqual(CreationPresetPlanner.plan(.easyStart, on: mac(true, 32)).status, .unverified)
        // The 32B encoder is too heavy for 16 GB: 「まず試す」 instead.
        XCTAssertEqual(CreationPresetPlanner.plan(.speed, on: mac(true, 16)).status, .notOffered)
        XCTAssertEqual(CreationPresetPlanner.plan(.speed, on: mac(false, 16)).status, .notOffered)
        XCTAssertTrue(CreationPresetPlanner.plan(.speed, on: mac(true, 16)).notOfferedReason?.contains("まず試す") == true)
        XCTAssertTrue(CreationPresetPlanner.plan(.quality, on: mac(true, 16)).notOfferedReason?.contains("まず試す") == true)
        XCTAssertEqual(CreationPresetPlanner.plan(.speed, on: mac(false, 64)).status, .unverified)
        XCTAssertEqual(CreationPresetPlanner.plan(.image, on: mac(false, 64)).status, .unverified)
    }

    func testDeviceAdjustments() {
        XCTAssertTrue(CreationPresetPlanner.plan(.easyStart, on: mac(true, 16)).settings.contains { $0.contains("2B") })
        XCTAssertTrue(CreationPresetPlanner.plan(.easyStart, on: mac(true, 24)).settings.contains { $0.contains("Sol-Attn") })
        XCTAssertFalse(CreationPresetPlanner.plan(.easyStart, on: mac(false, 24)).settings.contains { $0.contains("Sol-Attn") })
        XCTAssertTrue(CreationPresetPlanner.plan(.speed, on: mac(true, 32)).settings.contains { $0.contains("常駐（int8") })
        XCTAssertTrue(CreationPresetPlanner.plan(.speed, on: mac(false, 64)).settings.contains { $0.contains("BF16") })
        XCTAssertTrue(CreationPresetPlanner.plan(.speed, on: mac(false, 48)).settings.contains { $0.contains("SSD") })
        XCTAssertFalse(CreationPresetPlanner.plan(.speed, on: mac(false, 48)).settings.contains { $0.contains("Sol-Attn") })
    }

    /// 速度優先: pi-H3 1.5 in 2 steps, Sol-Attn 速い on an M5, the standard
    /// encoder - the combination the measured time is for.
    func testSpeedIsPiH3OnTheStandardEncoder() {
        let video = CreationPresetPlanner.plan(.speed, on: mac(true, 24)).video
        XCTAssertEqual(video?.encoder, .standard)
        XCTAssertEqual(video?.piH3, true)
        XCTAssertEqual(video?.steps, 2)
        XCTAssertEqual(video?.attention, .sol)
        XCTAssertEqual(video?.solStrength, .strong)
        XCTAssertEqual(CreationPresetPlanner.plan(.speed, on: mac(false, 64)).video?.attention, .standard)
        XCTAssertTrue(CreationPresetPlanner.measuredTime(.speed, on: mac(true, 24))?.contains("95") == true)
        XCTAssertTrue(CreationPresetPlanner.measuredTime(.easyStart, on: mac(true, 24))?.contains("未計測") == true)
    }
}

/// What is subtracted for parts this Mac already has.
final class CreationGuideInventoryTests: XCTestCase {
    private let m5 = MacProfile(chipName: "Apple M5", hasTensorHardware: true, memoryGB: 24)
    private func gb(_ bytes: Int64) -> Double { (Double(bytes) / 1e8).rounded() / 10 }

    /// Like this Mac's "MiniMax-H3 GGUF": FL2VA and Ref2VA Q8_0 (curve
    /// form), the 32B Q4_K_M with its vision part, VAEs, both caches.
    private let gguf = InstalledInventory.VideoModel(
        id: UUID(), name: "MiniMax-H3 GGUF",
        fl2va: .init(rank: 2, curve: true), ref2va: .init(rank: 2, curve: true),
        encoderRank: 1, vision: true, vae: true, fl2vaCache: true, ref2vaCache: true, imported: true)

    func testEverythingHereNeedsNothing() {
        var inventory = InstalledInventory(models: [gguf])
        // Without pi-H3 1.5 only that is left to fetch.
        var plan = CreationPresetPlanner.plan(.speed, on: m5, have: inventory)
        XCTAssertFalse(plan.hasEverything)
        XCTAssertEqual(gb(plan.totalBytes), gb(PiH3Release.v15TwoStep.bytes))
        inventory.piH3Adapter = "pi_h3_1_5_2step_dwd_adapter_int8_convrot"
        plan = CreationPresetPlanner.plan(.speed, on: m5, have: inventory)
        XCTAssertTrue(plan.hasEverything)
        XCTAssertEqual(plan.videoModel, "MiniMax-H3 GGUF")
        XCTAssertFalse(plan.importsNewModel)
        XCTAssertEqual(gb(plan.fullBytes), 67.0)
    }

    func testEasyStartReusesTheModelAndCache() {
        var inventory = InstalledInventory(models: [gguf])
        // Light encoder and keys not downloaded, no pi-H3: those remain.
        var plan = CreationPresetPlanner.plan(.easyStart, on: m5, have: inventory)
        XCTAssertEqual(gb(plan.totalBytes), gb(PresetSizes.qwen3vl4b + PresetSizes.encoderKeys + PiH3Release.v15TwoStep.bytes))
        XCTAssertEqual(plan.internalBytes, 0)
        inventory.lightMissing = ["qwen3vl4b": 0, "h3_qwen3vl_keys": 0]
        inventory.piH3Older = "pi_h3_2step_dwd_adapter"
        plan = CreationPresetPlanner.plan(.easyStart, on: m5, have: inventory)
        XCTAssertEqual(gb(plan.totalBytes), gb(PiH3Release.v15TwoStep.bytes))
        XCTAssertTrue(plan.notes.contains { $0.contains("1.0") })
        inventory.piH3Adapter = "pi_h3_1_5_2step"
        plan = CreationPresetPlanner.plan(.easyStart, on: m5, have: inventory)
        XCTAssertTrue(plan.hasEverything)
    }

    func testQualityNeedsTheQ8EncoderAndANewImport() {
        let plan = CreationPresetPlanner.plan(.quality, on: m5, have: InstalledInventory(models: [gguf]))
        XCTAssertTrue(plan.importsNewModel)
        // Encoder Q8_0, its cut, the vision part; the caches are rebuilt for the new model.
        XCTAssertEqual(gb(plan.downloadBytes),
                       gb(PresetSizes.encoder32BQ8 + PresetSizes.encoder32BQ8Cut + PresetSizes.mmproj))
        XCTAssertEqual(gb(plan.internalBytes), 38.6)
    }

    func testHyperFlowAndDenseModelsDoNotCountForPiH3() {
        let hyperflow = InstalledInventory.VideoModel(id: UUID(), name: "HyperFlow",
                                                      fl2va: .init(rank: 1, curve: true, hyperflow: true), vae: true, imported: true)
        let dense = InstalledInventory.VideoModel(id: UUID(), name: "Dense Q4",
                                                  fl2va: .init(rank: 1, curve: false), vae: true, imported: true)
        let plan = CreationPresetPlanner.plan(.easyStart, on: m5, have: InstalledInventory(models: [hyperflow, dense]))
        XCTAssertNil(plan.videoModel)
        XCTAssertTrue(plan.importsNewModel)
        // The VAEs can still be cloned from a registered model.
        XCTAssertEqual(plan.parts.first { $0.name.contains("VAE") }?.missingBytes, 0)
    }

    func testStillImageModel() {
        let plan = CreationPresetPlanner.plan(.image, on: m5, have: InstalledInventory(stillImageModel: "P-H3-Image"))
        XCTAssertTrue(plan.hasEverything)
    }

    func testRanks() {
        XCTAssertEqual(InstalledInventory.rank(ofType: "Q4_K"), 1)
        XCTAssertEqual(InstalledInventory.rank(ofType: "Q8_0"), 2)
        XCTAssertEqual(InstalledInventory.rank(ofType: "BF16"), 3)
    }
}

final class CreationGuideModelChoiceTests: XCTestCase {
    func testPrefersTheModelInUseThenAnImportedOne() {
        let m5 = MacProfile(chipName: "Apple M5", hasTensorHardware: true, memoryGB: 24)
        func model(_ name: String, active: Bool = false, imported: Bool = false) -> InstalledInventory.VideoModel {
            .init(id: UUID(), name: name, fl2va: .init(rank: 2, curve: true), ref2va: .init(rank: 2, curve: true),
                  encoderRank: 1, vision: true, vae: true, fl2vaCache: true, ref2vaCache: true,
                  active: active, imported: imported)
        }
        var inventory = InstalledInventory(models: [model("GGUF", imported: true), model("Hand-registered")])
        XCTAssertEqual(CreationPresetPlanner.plan(.quality, on: m5, have: inventory).parts.first?.have, "GGUF")
        inventory.models.append(model("In use", active: true))
        XCTAssertEqual(CreationPresetPlanner.plan(.speed, on: m5, have: inventory).videoModel, "In use")
    }
}

final class CreationGuideHandRegisteredTests: XCTestCase {
    /// A hand-registered int8 hybrid (no import record) is not taken for
    /// the plain model unless it is the one in use.
    func testHandRegisteredFoldersCountOnlyInUse() {
        let m5 = MacProfile(chipName: "Apple M5", hasTensorHardware: true, memoryGB: 24)
        var hybrid = InstalledInventory.VideoModel(id: UUID(), name: "Hybrid", fl2va: .init(rank: 2, curve: true),
                                                   ref2va: nil, encoderRank: 1, vision: true, vae: true, fl2vaCache: true)
        var plan = CreationPresetPlanner.plan(.speed, on: m5, have: InstalledInventory(models: [hybrid]))
        XCTAssertNil(plan.videoModel)
        XCTAssertFalse(plan.hasEverything)
        hybrid.active = true
        plan = CreationPresetPlanner.plan(.speed, on: m5, have: InstalledInventory(models: [hybrid]))
        XCTAssertEqual(plan.videoModel, "Hybrid")
    }
}

final class CreationGuideApplyTests: XCTestCase {
    private let a = UUID(), b = UUID()
    private func entry(_ id: UUID) -> H3ModelEntry {
        H3ModelEntry(id: id, name: "P-H3-Image", path: "/tmp/ph3", addedThroughAPI: false, kind: GenerationKind.image.rawValue)
    }

    func testProposalIsTheImageSideWithTheStandardEncoder() {
        let now = ImageSetupState(kind: .video, imageModelID: a, encoder: .qwen3vl4bFourLayer)
        let p = ImageSetupProposal.make(from: now, entry: entry(b))
        XCTAssertEqual(p.proposed, ImageSetupState(kind: .image, imageModelID: b, encoder: .standard))
        XCTAssertEqual(p.before, now)
    }

    /// What applying changes is what screen ② showed as changing.
    func testReconcileChangesOnlyWhatScreenTwoShowed() {
        let before = ImageSetupState(kind: .video, imageModelID: a, encoder: .qwen3vl4bFourLayer)
        let p = ImageSetupProposal.make(from: before, entry: entry(b))
        XCTAssertEqual(p.reconcile(before), .apply([.kind, .imageModel, .encoder]))
        // Switched to images meanwhile: that row drops out.
        var now = before; now.kind = .image
        XCTAssertEqual(p.reconcile(now), .apply([.imageModel, .encoder]))
        // Everything as proposed already.
        XCTAssertEqual(p.reconcile(p.proposed), .nothing)
        // A third value chosen in the window: not overwritten.
        now = before; now.encoder = .qwen3vl2b
        XCTAssertEqual(p.reconcile(now), .revise([.encoder]))
        now = before; now.imageModelID = UUID()
        XCTAssertEqual(p.reconcile(now), .revise([.imageModel]))
    }

    /// Opening the same file again is another opening.
    func testEachProjectOpeningHasItsOwnID() {
        let url = URL(fileURLWithPath: "/tmp/a.h3cproj")
        let first = OpenProject(url: url, name: "A", createdAt: Date(timeIntervalSince1970: 0))
        let again = OpenProject(url: url, name: "A", createdAt: Date(timeIntervalSince1970: 0))
        XCTAssertNotEqual(first.openID, again.openID)
        var renamed = first; renamed.name = "B"
        XCTAssertEqual(renamed.openID, first.openID)
    }
}

final class CreationGuideTargetTests: XCTestCase {
    typealias Key = CreationGuideTarget.Key

    /// Opened from A, B in front: B's session is not A's.
    func testAnotherWindowIsNotTheTarget() {
        let project = UUID()
        let a = Key(session: UUID(), projectOpenID: project)
        XCTAssertTrue(CreationGuideTarget.matches(a, now: a))
        XCTAssertFalse(CreationGuideTarget.matches(a, now: Key(session: UUID(), projectOpenID: UUID())))
    }

    /// A closed (no session), or its file closed and opened again (in A or B).
    func testClosedOrReopenedIsGone() {
        let a = Key(session: UUID(), projectOpenID: UUID())
        XCTAssertFalse(CreationGuideTarget.matches(a, now: nil))
        XCTAssertFalse(CreationGuideTarget.matches(a, now: Key(session: a.session, projectOpenID: UUID())))
        XCTAssertFalse(CreationGuideTarget.matches(a, now: Key(session: UUID(), projectOpenID: UUID())))
    }
}

final class CreationGuideApplyDecisionTests: XCTestCase {
    private let all: Set<ImageSetupProposal.Field> = [.kind, .imageModel, .encoder]

    /// A job running in the target: wait, change nothing, ask nothing else.
    func testBusyWaitsAndChangesNothing() {
        var asked = 0
        let d = CreationGuideApplier.decide(targetLive: true, busy: true, reconciled: .apply(all),
                                            problem: { asked += 1; return nil })
        XCTAssertEqual(d.outcome, .busy)
        XCTAssertTrue(d.fields.isEmpty)
        XCTAssertEqual(asked, 0)
    }

    func testTargetFirstThenSettingsThenFiles() {
        XCTAssertEqual(CreationGuideApplier.decide(targetLive: false, busy: true, reconciled: .apply(all),
                                                   problem: { nil }).outcome, .targetGone)
        XCTAssertEqual(CreationGuideApplier.decide(targetLive: true, busy: false, reconciled: .revise([.encoder]),
                                                   problem: { "x" }).outcome, .revise)
        XCTAssertEqual(CreationGuideApplier.decide(targetLive: true, busy: false, reconciled: .nothing,
                                                   problem: { "x" }).outcome, .nothingToChange)
        let blocked = CreationGuideApplier.decide(targetLive: true, busy: false, reconciled: .apply(all), problem: { "gone" })
        XCTAssertEqual(blocked.outcome, .problem("gone"))
        XCTAssertTrue(blocked.fields.isEmpty)
        let ok = CreationGuideApplier.decide(targetLive: true, busy: false, reconciled: .apply([.kind]), problem: { nil })
        XCTAssertEqual(ok.outcome, .applied)
        XCTAssertEqual(ok.fields, [.kind])
    }
}

final class StillImagePreparationTests: XCTestCase {
    private var dir: String!

    override func setUpWithError() throws {
        dir = NSTemporaryDirectory() + "guide-prep-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(atPath: dir)
    }

    /// A sparse file of `size` bytes where the weight goes.
    private func place(_ weight: H3ImageModel.Weight, size: Int64) throws {
        let path = StillImagePreparation.directory(at: dir) + "/" + weight.localPath
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent,
                                                withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: path, contents: nil)
        let handle = try FileHandle(forWritingTo: URL(fileURLWithPath: path))
        try handle.truncate(atOffset: UInt64(size))
        try handle.close()
    }

    private func size(_ weight: H3ImageModel.Weight, at location: String) -> Int64? {
        (try? FileManager.default.attributesOfItem(atPath: StillImagePreparation.directory(at: location) + "/" + weight.localPath)[.size]) as? Int64
    }

    func testPartWayFilesCountOnlyTheirRest() throws {
        let model = StillImagePreparation.model
        XCTAssertEqual(StillImagePreparation.estimate(at: dir).remainingBytes, model.downloadBytes)
        let first = try XCTUnwrap(model.weights.first)
        try place(first, size: 1_000)
        XCTAssertEqual(StillImagePreparation.estimate(at: dir).remainingBytes, model.downloadBytes - 1_000)
        XCTAssertEqual(StillImagePreparation.estimate(at: dir).reusableBytes, 1_000)
        for weight in model.weights { try place(weight, size: weight.bytes) }
        XCTAssertEqual(StillImagePreparation.estimate(at: dir).remainingBytes, 0)
    }

    /// A disk that is not connected: no free space read from elsewhere,
    /// and nothing said about the files there (neither 0 nor all of it).
    func testMissingDiskCannotBeChecked() {
        let estimate = StillImagePreparation.estimate(at: "/Volumes/NoSuchDisk-\(UUID().uuidString)")
        XCTAssertNotNil(estimate.problem)
        XCTAssertNil(estimate.free)
        XCTAssertNil(estimate.remainingBytes)
        XCTAssertNil(estimate.requiredFree)
        XCTAssertFalse(estimate.fits)
    }

    func testAConnectedFolderReportsItsDisk() {
        let estimate = StillImagePreparation.estimate(at: dir)
        XCTAssertNil(estimate.problem)
        XCTAssertNotNil(estimate.free)
        XCTAssertEqual(estimate.requiredFree, StillImagePreparation.model.downloadBytes + ModelDownloader.spaceMargin)
    }

    /// 2B-11 on real folders: part of it at A, an empty B looked at as the
    /// new place, back to A, then A gone. Looking changes no file and no
    /// registered location.
    func testAnotherPlaceDoesNotMixInTheFirstPlacesFiles() throws {
        let model = StillImagePreparation.model
        let registered = model.location
        for (weight, bytes) in zip(model.weights, [Int64(717_087_459), 777_099_570, 651_072_469]) {
            try place(weight, size: min(bytes, weight.bytes))
        }
        let a = StillImagePreparation.estimate(at: dir)
        XCTAssertEqual(a.reusableBytes, 2_145_259_498)
        XCTAssertEqual(a.remainingBytes, model.downloadBytes - 2_145_259_498)

        let b = NSTemporaryDirectory() + "guide-prep-b-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: b, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: b) }
        XCTAssertEqual(StillImagePreparation.estimate(at: b).reusableBytes, 0)
        XCTAssertEqual(StillImagePreparation.estimate(at: b).remainingBytes, model.downloadBytes)

        XCTAssertEqual(StillImagePreparation.estimate(at: dir).remainingBytes, a.remainingBytes)
        XCTAssertEqual(model.weights.map { size($0, at: dir) }, [717_087_459, 777_099_570, 651_072_469])
        XCTAssertEqual(model.location, registered)
        XCTAssertFalse(FileManager.default.fileExists(atPath: StillImagePreparation.directory(at: b)))

        // A is unplugged (here: moved away).
        let away = dir + "-away"
        try FileManager.default.moveItem(atPath: dir, toPath: away)
        defer { try? FileManager.default.moveItem(atPath: away, toPath: dir) }
        let gone = StillImagePreparation.estimate(at: dir)
        XCTAssertNotNil(gone.problem)
        XCTAssertNil(gone.remainingBytes)
        XCTAssertFalse(gone.fits)
    }
}

/// The figures screens ① ② ③ and the start share (spec 2B §4.1, 4.2):
/// the lengths measured when P-H3-Image was stopped on 2026-12-12, fixed
/// here whatever the distributed version becomes.
final class GuideDownloadEstimateTests: XCTestCase {
    private static let expected: [(String, Int64)] = [
        ("transformer/dit.safetensors", 21_213_068_840),
        ("text_encoder/te.safetensors", 5_120_870_504),
        ("vae/vae.safetensors", 3_146_996_440),
    ]
    private static let stopped: [String: Int64] = [
        "/A/m/transformer/dit.safetensors": 717_087_459,
        "/A/m/text_encoder/te.safetensors": 777_099_570,
        "/A/m/vae/vae.safetensors": 651_072_469,
    ]

    private func estimate(sizes: [String: Int64] = stopped, at location: String = "/A", free: Int64?,
                          gone: Set<String> = []) -> GuideDownloadEstimate {
        let probe = GuideDownloadEstimate.Probe(
            size: { sizes[$0] },
            problem: { gone.contains($0) ? "not connected" : nil },
            free: { _ in free })
        return GuideDownloadEstimate.make(files: Self.expected.map { (path: $0.0, bytes: $0.1) },
                                          in: location + "/m", location: location, probe: probe)
    }

    /// 2B-10: after the stop, every screen and the start see the same
    /// bytes; exactly enough space starts, one byte less does not.
    func testStoppedStillImageFigures() {
        let required: Int64 = 29_483_159_934
        let e = estimate(free: required)
        XCTAssertEqual(e.fullBytes, 29_480_935_784)
        XCTAssertEqual(e.reusableBytes, 2_145_259_498)
        XCTAssertEqual(e.remainingBytes, 27_335_676_286)
        XCTAssertEqual(e.margin, 2_147_483_648)
        XCTAssertEqual(e.requiredFree, required)
        XCTAssertTrue(e.fits)
        XCTAssertFalse(estimate(free: required - 1).fits)
        XCTAssertEqual(guideGigabytes(e.remainingBytes!), "27.3 GB")
        XCTAssertEqual(guideGigabytes(e.requiredFree!), "29.5 GB")
        XCTAssertEqual(guideGigabytes(e.fullBytes), "29.5 GB")
        XCTAssertEqual(guideGigabytes(41_993_204), "42 MB")

        // Screens ① and ② (the plan) say the same as screen ③.
        let mac = MacProfile(chipName: "Apple M5", hasTensorHardware: true, memoryGB: 24)
        var inventory = InstalledInventory.empty
        inventory.stillImageEstimate = e
        let plan = CreationPresetPlanner.plan(.image, on: mac, have: inventory)
        XCTAssertEqual(plan.totalBytes, 27_335_676_286)
        XCTAssertEqual(plan.downloadBytes, 27_335_676_286)
        XCTAssertEqual(plan.reusedBytes, 2_145_259_498)
        XCTAssertEqual(plan.fullBytes, 29_480_935_784)
        // Room at its own place decides, not the internal disk.
        XCTAssertFalse(plan.short(internalFree: 0))
        inventory.stillImageEstimate = estimate(free: required - 1)
        XCTAssertTrue(CreationPresetPlanner.plan(.image, on: mac, have: inventory).short(internalFree: .max))
    }

    /// 2B-11 in figures: B does not count A's files; A again restores them;
    /// A unplugged cannot be checked (no 0, no full size, no parent disk).
    func testPlaceChangesAndAMissingDisk() {
        let b = estimate(at: "/B", free: 100_000_000_000)
        XCTAssertEqual(b.reusableBytes, 0)
        XCTAssertEqual(b.remainingBytes, 29_480_935_784)
        XCTAssertEqual(estimate(at: "/A", free: 100_000_000_000).remainingBytes, 27_335_676_286)
        let gone = estimate(at: "/A", free: 100_000_000_000, gone: ["/A"])
        XCTAssertNil(gone.remainingBytes)
        XCTAssertNil(gone.free)
        XCTAssertFalse(gone.fits)

        let mac = MacProfile(chipName: "Apple M5", hasTensorHardware: true, memoryGB: 24)
        var inventory = InstalledInventory.empty
        inventory.stillImageEstimate = gone
        let plan = CreationPresetPlanner.plan(.image, on: mac, have: inventory)
        XCTAssertNil(plan.storage?.remainingBytes)
        XCTAssertTrue(plan.short(internalFree: .max))
        XCTAssertTrue(plan.notes.contains("not connected"))
    }

    /// A file at its full size counts whole (it waits for its check); a
    /// longer one counts nothing (the downloader fetches it again).
    func testFullAndOverlongFiles() {
        var sizes = Self.stopped
        sizes["/A/m/vae/vae.safetensors"] = 3_146_996_440
        sizes["/A/m/transformer/dit.safetensors"] = 21_213_068_841
        let e = estimate(sizes: sizes, free: nil)
        XCTAssertEqual(e.reusableBytes, 777_099_570 + 3_146_996_440)
        XCTAssertFalse(e.fits)  // free space unknown: not started
        XCTAssertEqual(ModelDownloader.reusableBytes(present: nil, expected: 10), 0)
        XCTAssertEqual(ModelDownloader.reusableBytes(present: 11, expected: 10), 0)
        XCTAssertEqual(ModelDownloader.reusableBytes(present: 10, expected: 10), 10)
        XCTAssertTrue(ModelDownloader.fits(free: 5 + ModelDownloader.spaceMargin, remaining: 5))
        XCTAssertFalse(ModelDownloader.fits(free: 4 + ModelDownloader.spaceMargin, remaining: 5))
    }

    /// An installed model needs nothing, whatever files lie elsewhere.
    func testInstalledModelIgnoresTheEstimate() {
        let mac = MacProfile(chipName: "Apple M5", hasTensorHardware: true, memoryGB: 24)
        var inventory = InstalledInventory.empty
        inventory.stillImageModel = "P-H3-Image"
        inventory.stillImageEstimate = estimate(free: 0)
        let plan = CreationPresetPlanner.plan(.image, on: mac, have: inventory)
        XCTAssertTrue(plan.hasEverything)
        XCTAssertNil(plan.storage)
        XCTAssertFalse(plan.short(internalFree: 0))
    }
}

/// pi-H3 versions and releases (spec 2B §3, 2B-1, 2B-2, 2B-5).
final class PiH3ReleaseTests: XCTestCase {
    private let m5 = MacProfile(chipName: "Apple M5", hasTensorHardware: true, memoryGB: 24)

    /// The engine's rule: the file name, or the Diffusers file's folder.
    func testVersionTheEngineRuns() {
        XCTAssertEqual(PiH3Version.engine(path: "/m/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors"), .v1_5)
        XCTAssertEqual(PiH3Version.engine(path: "/m/pi_h3_1_5_2step_adapter/diffusion_pytorch_model.safetensors"), .v1_5)
        XCTAssertEqual(PiH3Version.engine(path: "/m/pi_h3_2step_adapter/diffusion_pytorch_model.safetensors"), .v1_0)
        // "1.5" only in a folder name, or in a folder that starts like 1.5.
        XCTAssertEqual(PiH3Version.engine(path: "/m/pi-H3 1.5/pi_h3_2step_dwd_adapter_int8_convrot.safetensors"), .v1_0)
        XCTAssertEqual(PiH3Version.engine(path: "/m/pi_h3_1_5_weights/pi_h3_2step_dwd_adapter_int8_convrot.safetensors"), .v1_0)
        XCTAssertEqual(PiH3Version.engine(path: "/m/fast-video.safetensors"), .v1_0)
    }

    func testIdentityByDigestAndName() {
        let r15 = PiH3Release.v15TwoStep
        let good = PiH3Identity.of(path: "/m/" + r15.fileName, sha256: r15.sha256)
        XCTAssertTrue(good.is(r15))
        XCTAssertEqual(good.steps, 2)

        // The 4-step 1.5 release does not stand in for the 2-step one.
        let four = PiH3Identity.of(path: "/m/" + PiH3Release.v15FourStep.fileName, sha256: PiH3Release.v15FourStep.sha256)
        XCTAssertTrue(four.is(.v15FourStep))
        XCTAssertFalse(four.is(r15))

        // Renamed 1.5: runs as 1.0, held back with the reason.
        let renamed = PiH3Identity.of(path: "/m/my-fast.safetensors", sha256: r15.sha256)
        XCTAssertEqual(renamed.version, .v1_0)
        XCTAssertFalse(renamed.is(r15))
        XCTAssertNotNil(renamed.problem)

        // A 1.0 file inside a folder named for 1.5 is 1.0, and says so.
        let older = PiH3Identity.of(path: "/m/pi-H3 1.5/" + PiH3Release.v10TwoStep.fileName, sha256: PiH3Release.v10TwoStep.sha256)
        XCTAssertTrue(older.is(.v10TwoStep))
        XCTAssertEqual(older.version, .v1_0)

        // Not told apart: held back.
        XCTAssertNotNil(PiH3Identity.of(path: "/m/" + r15.fileName, sha256: String(repeating: "0", count: 64)).problem)
        XCTAssertNotNil(PiH3Identity.of(path: "/m/" + r15.fileName, sha256: nil).problem)
    }

    /// 2B-1: the video model and its cache are here, only pi-H3 1.0 is
    /// registered: the light encoder and pi-H3 1.5 are what is fetched.
    func testEasyStartFetchesOnlyTheEncoderAndPiH3() {
        let gguf = InstalledInventory.VideoModel(
            id: UUID(), name: "MiniMax-H3 GGUF", fl2va: .init(rank: 2, curve: true), ref2va: .init(rank: 2, curve: true),
            encoderRank: 1, vision: true, vae: true, fl2vaCache: true, ref2vaCache: true, imported: true)
        var inventory = InstalledInventory(models: [gguf])
        inventory.piH3Older = "pi-H3 1.0"
        inventory.piH3Estimate = GuideDownloadEstimate(fullBytes: PiH3Release.v15TwoStep.bytes, reusableBytes: 1_000_000_000, free: .max)
        let plan = CreationPresetPlanner.plan(.easyStart, on: m5, have: inventory)
        let fetched = plan.parts.filter { $0.missingBytes > 0 }.map(\.name)
        XCTAssertEqual(fetched.count, 3)
        XCTAssertTrue(fetched.allSatisfy { $0.contains("軽量") || $0.contains("行列") || $0.contains("pi-H3") })
        XCTAssertEqual(plan.parts.first { $0.name.contains("pi-H3") }?.missingBytes, PiH3Release.v15TwoStep.bytes - 1_000_000_000)
        XCTAssertEqual(plan.video?.piH3, true)

        // Fetched and checked by the guide, not registered: nothing left.
        inventory.piH3Estimate = nil
        inventory.piH3Downloaded = true
        let after = CreationPresetPlanner.plan(.easyStart, on: m5, have: inventory)
        XCTAssertEqual(after.parts.first { $0.name.contains("pi-H3") }?.missingBytes, 0)
    }

    /// A file that does not match is deleted, so the same-size broken file
    /// is never skipped as done (2B-5); a matching one gets its record.
    func testVerifyDeletesAMismatchAndRecordsAMatch() async throws {
        let dir = NSTemporaryDirectory() + "pih3-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let file = dir + "/a.safetensors", record = file + ".h3c-provenance.json"
        let data = Data("pi-H3 test".utf8)
        FileManager.default.createFile(atPath: file, contents: data)
        let sha = try FileHash.sha256(ofFile: file)
        let release = PiH3Release(version: .v1_5, steps: 2, fileName: "a.safetensors", bytes: Int64(data.count), sha256: sha)
        try await PiH3Setup.verify(release, file: file, record: record)
        let saved = try JSONDecoder().decode(PiH3Release.Provenance.self, from: Data(contentsOf: URL(fileURLWithPath: record)))
        XCTAssertEqual(saved, PiH3Release.Provenance(release: release))

        let wrong = PiH3Release(version: .v1_5, steps: 2, fileName: "a.safetensors", bytes: Int64(data.count),
                                sha256: String(repeating: "0", count: 64))
        do {
            try await PiH3Setup.verify(wrong, file: file, record: record)
            XCTFail("a mismatch must throw")
        } catch {}
        XCTAssertFalse(FileManager.default.fileExists(atPath: file))
        XCTAssertFalse(FileManager.default.fileExists(atPath: record))
    }

    func testStepsFromNames() {
        XCTAssertEqual(PiH3Identity.steps(path: "/m/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"), 4)
        XCTAssertEqual(PiH3Identity.steps(path: "/m/pi_h3_2step_adapter/diffusion_pytorch_model.safetensors"), 2)
        XCTAssertNil(PiH3Identity.steps(path: "/m/fast.safetensors"))
    }
}
