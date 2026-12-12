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
        XCTAssertEqual(gb(.easyStart, mac(true, 32)), 28.6)
        XCTAssertEqual(gb(.balance, mac(true, 48)), 45.5)
        XCTAssertEqual(gb(.quality, mac(true, 64)), 111.7)
        XCTAssertEqual(gb(.image, mac(true, 24)), 29.5)
        XCTAssertEqual(gb(.easyStart, mac(true, 24)), 47.9)
        XCTAssertEqual(internalGB(.easyStart, mac(true, 24)), 19.3)
        XCTAssertEqual(gb(.balance, mac(true, 24)), 64.8)
        XCTAssertEqual(gb(.quality, mac(true, 24)), 150.3)
        XCTAssertEqual(internalGB(.quality, mac(true, 24)), 38.6)
        XCTAssertEqual(gb(.easyStart, mac(true, 16)), 43.3)
        XCTAssertEqual(gb(.easyStart, mac(false, 32)), 28.6)
        XCTAssertEqual(gb(.easyStart, mac(false, 16)), 24.0)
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
        XCTAssertEqual(CreationPresetPlanner.plan(.balance, on: mac(true, 24)).status, .checked)
        XCTAssertEqual(CreationPresetPlanner.plan(.quality, on: mac(true, 24)).status, .checked)
        XCTAssertEqual(CreationPresetPlanner.plan(.image, on: mac(true, 24)).status, .checked)
        // pi-H3 with a light encoder has not been run anywhere yet.
        XCTAssertEqual(CreationPresetPlanner.plan(.easyStart, on: mac(true, 32)).status, .unverified)
        XCTAssertEqual(CreationPresetPlanner.plan(.balance, on: mac(true, 16)).status, .unverified)
        XCTAssertEqual(CreationPresetPlanner.plan(.balance, on: mac(false, 64)).status, .unverified)
        XCTAssertEqual(CreationPresetPlanner.plan(.image, on: mac(false, 64)).status, .unverified)
    }

    func testDeviceAdjustments() {
        XCTAssertTrue(CreationPresetPlanner.plan(.easyStart, on: mac(true, 16)).settings.contains { $0.contains("2B") })
        XCTAssertTrue(CreationPresetPlanner.plan(.easyStart, on: mac(true, 24)).settings.contains { $0.contains("Sol-Attn") })
        XCTAssertFalse(CreationPresetPlanner.plan(.easyStart, on: mac(false, 24)).settings.contains { $0.contains("Sol-Attn") })
        XCTAssertTrue(CreationPresetPlanner.plan(.balance, on: mac(true, 32)).settings.contains { $0.contains("常駐（int8") })
        XCTAssertTrue(CreationPresetPlanner.plan(.balance, on: mac(false, 64)).settings.contains { $0.contains("BF16") })
        XCTAssertTrue(CreationPresetPlanner.plan(.balance, on: mac(false, 48)).settings.contains { $0.contains("SSD") })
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
        let inventory = InstalledInventory(models: [gguf])
        let plan = CreationPresetPlanner.plan(.balance, on: m5, have: inventory)
        XCTAssertTrue(plan.hasEverything)
        XCTAssertEqual(plan.videoModel, "MiniMax-H3 GGUF")
        XCTAssertFalse(plan.importsNewModel)
        XCTAssertEqual(gb(plan.fullBytes), 64.8)
    }

    func testEasyStartReusesTheModelAndCache() {
        var inventory = InstalledInventory(models: [gguf])
        // Light encoder and keys not downloaded, no pi-H3: those remain.
        var plan = CreationPresetPlanner.plan(.easyStart, on: m5, have: inventory)
        XCTAssertEqual(gb(plan.totalBytes), gb(PresetSizes.qwen3vl4b + PresetSizes.encoderKeys + PresetSizes.piH3))
        XCTAssertEqual(plan.internalBytes, 0)
        inventory.lightMissing = ["qwen3vl4b": 0, "h3_qwen3vl_keys": 0]
        inventory.piH3Older = "pi_h3_2step_dwd_adapter"
        plan = CreationPresetPlanner.plan(.easyStart, on: m5, have: inventory)
        XCTAssertEqual(gb(plan.totalBytes), gb(PresetSizes.piH3))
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
        XCTAssertEqual(CreationPresetPlanner.plan(.balance, on: m5, have: inventory).videoModel, "In use")
    }
}

final class CreationGuideHandRegisteredTests: XCTestCase {
    /// A hand-registered int8 hybrid (no import record) is not taken for
    /// the plain model unless it is the one in use.
    func testHandRegisteredFoldersCountOnlyInUse() {
        let m5 = MacProfile(chipName: "Apple M5", hasTensorHardware: true, memoryGB: 24)
        var hybrid = InstalledInventory.VideoModel(id: UUID(), name: "Hybrid", fl2va: .init(rank: 2, curve: false),
                                                   ref2va: nil, encoderRank: 1, vision: true, vae: true, fl2vaCache: true)
        var plan = CreationPresetPlanner.plan(.balance, on: m5, have: InstalledInventory(models: [hybrid]))
        XCTAssertNil(plan.videoModel)
        XCTAssertFalse(plan.hasEverything)
        hybrid.active = true
        plan = CreationPresetPlanner.plan(.balance, on: m5, have: InstalledInventory(models: [hybrid]))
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

    func testPartWayFilesCountOnlyTheirRest() throws {
        let model = StillImagePreparation.model
        XCTAssertEqual(StillImagePreparation.remainingBytes(at: dir), model.downloadBytes)
        let first = try XCTUnwrap(model.weights.first)
        try place(first, size: 1_000)
        XCTAssertEqual(StillImagePreparation.remainingBytes(at: dir), model.downloadBytes - 1_000)
        for weight in model.weights { try place(weight, size: weight.bytes) }
        XCTAssertEqual(StillImagePreparation.remainingBytes(at: dir), 0)
    }

    /// A disk that is not connected: no free space read from elsewhere.
    func testMissingDiskHasNoFreeSpace() {
        let space = StillImagePreparation.space(at: "/Volumes/NoSuchDisk-\(UUID().uuidString)", remaining: 1)
        XCTAssertNotNil(space.problem)
        XCTAssertNil(space.free)
        XCTAssertFalse(space.fits)
        XCTAssertEqual(space.needed, 1 + ModelDownloader.spaceMargin)
    }

    func testAConnectedFolderReportsItsDisk() {
        let space = StillImagePreparation.space(at: dir, remaining: 1)
        XCTAssertNil(space.problem)
        XCTAssertNotNil(space.free)
    }
}
