import XCTest
@testable import H3cApp

/// 制作設定ガイド stage 3: applying a video setup. Two creation windows
/// (A, the guide's target, and B), small files standing in for the model
/// and the pi-H3 adapter, and a model switch that does not read a model.
@MainActor
final class GuideVideoApplyTests: XCTestCase {
    private var root: URL!
    private var saved: [String: Any] = [:]
    private var a: GenerationViewModel!
    private var b: GenerationViewModel!
    private var target: CreationGuideTarget!
    private var sessions: [ObjectIdentifier: UUID] = [:]
    private let id = UUID()

    private static let keys = ["H3ModelLibrary.models", "H3ModelLibrary.activeModelID", "H3ModelLibrary.loras"]

    override func setUp() async throws {
        let defaults = UserDefaults.standard
        for key in Self.keys {
            saved[key] = defaults.object(forKey: key)
            defaults.removeObject(forKey: key)
        }
        ModelLibrary.heldFromOpenWindows = [:]
        GenerationViewModel.guideSharedChange = nil
        root = FileManager.default.temporaryDirectory.appendingPathComponent("guide-apply-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        a = GenerationViewModel()
        b = GenerationViewModel()
        b.steps = 20
        sessions = [ObjectIdentifier(a): UUID(), ObjectIdentifier(b): UUID()]
        let sessions = sessions
        target = CreationGuideTarget(sessionOf: { sessions[ObjectIdentifier($0)] })
        target.capture(a)
    }

    override func tearDown() async throws {
        let defaults = UserDefaults.standard
        for key in Self.keys {
            if let value = saved[key] { defaults.set(value, forKey: key) } else { defaults.removeObject(forKey: key) }
        }
        ModelLibrary.heldFromOpenWindows = [:]
        GenerationViewModel.guideSharedChange = nil
        try? FileManager.default.removeItem(at: root)
        try? FileManager.default.removeItem(atPath: modelCacheDirectory(path: modelPath, id: id))
    }

    private var modelPath: String { root.appendingPathComponent("MiniMax-H3（まず試す）").path }
    private var adapterPath: String { root.appendingPathComponent("pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors").path }

    /// A prepared model: its import record, and its cache under `id`.
    private func prepare(cache: Bool = true) throws {
        try FileManager.default.createDirectory(atPath: modelPath + "/FL2VA", withIntermediateDirectories: true)
        try ModelImportManifest(importedAt: Date(), baseModel: "base", parts: [], family: nil).save(modelPath: modelPath)
        if cache {
            let directory = modelCacheDirectory(path: modelPath, id: id)
            try FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
            try Data(repeating: 1, count: 16).write(to: URL(fileURLWithPath: directory + "/dit_int8_v2.cache"))
        }
        try Data(repeating: 2, count: 32).write(to: URL(fileURLWithPath: adapterPath))
    }

    private let easy = VideoProposal(encoder: .standard, piH3: true, steps: 2, speed: nil, computeMode: .attentionCache,
                                     attention: .sol, solStrength: .strong)

    private func proposal(_ video: VideoProposal? = nil) -> VideoSetupProposal {
        .make(from: VideoSetupState(of: a), video: video ?? easy,
              entry: H3ModelEntry(id: id, name: "MiniMax-H3（まず試す）", path: modelPath), registers: true)
    }

    /// The change screen ② would show: the new 1.5 adapter turned on.
    private func shared(steps: Int = 2) -> SharedChangeDiff {
        let others = [SharedChangeInput.OtherWork(name: "B", steps: b.steps)]
        return SharedChangePlanner.diff(SharedChangeInput(
            loras: a.library.loras, piH3: [:],
            adapter: .new(name: "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors", path: adapterPath, steps: steps),
            targetName: "A", targetSteps: a.steps, proposedSteps: steps, others: others))
    }

    private var switched: [UUID] = []
    private var switchModel: CreationGuideApplier.ModelSwitch {
        { [unowned self] model, entry in
            { model.library.selectModel(id: entry.id); self.switched.append(entry.id) }
        }
    }

    /// Lets list changes posted to the other windows arrive.
    private func settle() {
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
    }

    // MARK: Screen ② against the window

    func testOnlyTheFieldsTheSetupSetsAreCompared() {
        var p = proposal()
        XCTAssertEqual(p.fields, [.kind, .model, .encoder, .steps, .computeMode, .attention, .solStrength])
        p = proposal(VideoProposal(encoder: .standard, piH3: false, steps: 20, speed: .quality,
                                   computeMode: .attentionCache, attention: .standard, solStrength: nil))
        XCTAssertTrue(p.fields.contains(.speed))
        XCTAssertFalse(p.fields.contains(.solStrength))
    }

    func testReconcileKeepsWhatWasEditedMeanwhile() {
        let p = proposal()
        var now = p.before
        XCTAssertEqual(p.reconcile(now), .apply(Set(p.fields.filter { VideoSetupProposalTestValue.differs($0, p.before, p.proposed) })))
        now.steps = 2
        if case .apply(let fields) = p.reconcile(now) { XCTAssertFalse(fields.contains(.steps)) } else { XCTFail() }
        now = p.before
        now.steps = 8
        XCTAssertEqual(p.reconcile(now), .revise([.steps]))
        XCTAssertEqual(p.reconcile(p.proposed), .nothing)
    }

    // MARK: Applying

    func testApplyRegistersUnderTheCachesIDAndChangesOnlyTheTarget() throws {
        try prepare()
        let p = proposal(), diff = shared()
        let outcome = CreationGuideApplier.applyVideo(p, shared: diff, target: target, switchModel: switchModel)
        settle()
        XCTAssertEqual(outcome, .applied)
        // Registered under the id its cache was made for, and in use in A.
        XCTAssertEqual(a.library.models.map(\.id), [id])
        XCTAssertEqual(a.library.models.first?.path, modelPath)
        XCTAssertEqual(a.library.activeModelID, id)
        XCTAssertEqual(switched, [id])
        XCTAssertEqual(a.steps, 2)
        XCTAssertEqual(a.generationKind, .video)
        XCTAssertEqual(a.attentionMethod, .sol)
        XCTAssertEqual(a.solStrength, .strong)
        XCTAssertEqual(a.computeMode, .attentionCache)
        // The shared list: the adapter registered and on, in both windows.
        XCTAssertEqual(a.library.loras.map(\.path), [adapterPath])
        XCTAssertEqual(a.library.loras.map(\.enabled), [true])
        XCTAssertEqual(b.library.loras.map(\.enabled), [true])
        // B keeps its steps (the confirmation named it) and does not take
        // up the model the guide registered for A.
        XCTAssertEqual(b.steps, 20)
        XCTAssertNil(b.library.activeModelID)
        // A window opened later takes it as usual.
        let c = GenerationViewModel()
        XCTAssertEqual(c.library.activeModelID, id)
    }

    /// Without the guide, the windows follow a distilled LoRA's steps as
    /// before (the step following is held back only for the guide's change).
    func testManualChangesStillMoveOtherWindowsSteps() throws {
        try prepare()
        let entry = a.library.addLoRA(path: adapterPath)
        settle()
        a.library.setLoRAEnabled(id: entry, true)
        settle()
        XCTAssertEqual(b.steps, 2)
    }

    func testModelThatCannotBeReadChangesNothing() throws {
        try prepare()
        let before = VideoSetupState(of: a), steps = b.steps
        struct Unreadable: LocalizedError { var errorDescription: String? { "unreadable" } }
        let outcome = CreationGuideApplier.applyVideo(proposal(), shared: shared(), target: target,
                                                      switchModel: { _, _ in throw Unreadable() })
        settle()
        guard case .problem(let reason) = outcome else { return XCTFail("\(outcome)") }
        XCTAssertTrue(reason.contains("unreadable"))
        XCTAssertTrue(a.library.models.isEmpty)
        XCTAssertTrue(a.library.loras.isEmpty)
        XCTAssertTrue(b.library.loras.isEmpty)
        XCTAssertEqual(VideoSetupState(of: a), before)
        XCTAssertEqual(b.steps, steps)
    }

    func testMissingCacheOrFolderIsSaidAndNothingChanges() throws {
        try prepare(cache: false)
        var outcome = CreationGuideApplier.applyVideo(proposal(), shared: shared(), target: target, switchModel: switchModel)
        guard case .problem(let reason) = outcome else { return XCTFail("\(outcome)") }
        XCTAssertTrue(reason.contains("int8"))
        try FileManager.default.removeItem(atPath: modelPath)
        outcome = CreationGuideApplier.applyVideo(proposal(), shared: shared(), target: target, switchModel: switchModel)
        guard case .problem = outcome else { return XCTFail("\(outcome)") }
        XCTAssertTrue(a.library.models.isEmpty)
        XCTAssertTrue(a.library.loras.isEmpty)
        XCTAssertTrue(switched.isEmpty)
    }

    func testEditedMeanwhileOrListChangedShowsItAgain() throws {
        try prepare()
        let p = proposal(), diff = shared()
        a.steps = 8
        XCTAssertEqual(CreationGuideApplier.applyVideo(p, shared: diff, target: target, switchModel: switchModel), .revise)
        a.steps = p.before.steps
        // The list changed after the change was worked out.
        a.library.addLoRA(path: root.appendingPathComponent("style.safetensors").path)
        XCTAssertEqual(CreationGuideApplier.applyVideo(p, shared: diff, target: target, switchModel: switchModel), .revise)
        XCTAssertTrue(a.library.models.isEmpty)
        XCTAssertTrue(switched.isEmpty)
    }

    func testAnotherWindowInFrontOrClosedIsNotApplied() throws {
        try prepare()
        let p = proposal()
        sessions[ObjectIdentifier(a)] = nil
        let gone = CreationGuideTarget(sessionOf: { _ in nil })
        XCTAssertEqual(CreationGuideApplier.applyVideo(p, shared: shared(), target: gone, switchModel: switchModel), .targetGone)
        XCTAssertTrue(a.library.models.isEmpty)
    }

    func testAppliedTwiceTheSecondFindsNothing() throws {
        try prepare()
        let p = proposal(), diff = shared()
        XCTAssertEqual(CreationGuideApplier.applyVideo(p, shared: diff, target: target, switchModel: switchModel), .applied)
        settle()
        // The same press again (a double click): the list moved on, shown again;
        // without the shared change, everything is already as proposed.
        XCTAssertEqual(CreationGuideApplier.applyVideo(p, shared: diff, target: target, switchModel: switchModel), .revise)
        XCTAssertEqual(CreationGuideApplier.applyVideo(p, shared: nil, target: target, switchModel: switchModel), .nothingToChange)
        XCTAssertEqual(a.library.models.count, 1)
        XCTAssertEqual(a.library.loras.count, 1)
        XCTAssertEqual(switched, [id])
    }

    // MARK: A setup without pi-H3

    func testASetupWithoutPiH3TurnsEveryVersionOff() {
        let v10 = LoRAEntry(name: "pi_h3_1_0_2step", path: "/l/pi_h3_1_0_2step.safetensors", recommendedSteps: 2, enabled: true)
        let style = LoRAEntry(name: "style", path: "/l/style.safetensors", enabled: true)
        let turbo = LoRAEntry(name: "turbo_8step", path: "/l/turbo_8step.safetensors", recommendedSteps: 8, enabled: true)
        let diff = SharedChangePlanner.diff(SharedChangeInput(
            loras: [v10, style], piH3: [v10.id: .init(version: .v1_0, steps: 2)], adapter: .none,
            targetName: "A", targetSteps: 2, proposedSteps: 20,
            others: [.init(name: "B", steps: 2)]))
        XCTAssertEqual(diff.after.map(\.enabled), [false, true])
        XCTAssertEqual(diff.turnOff, ["pi-H3 1.0（2ステップ）"])
        XCTAssertTrue(diff.turnOn.isEmpty)
        XCTAssertTrue(diff.impacts.isEmpty)
        XCTAssertTrue(diff.blocked.isEmpty)
        // A distilled LoRA for another count is said, not turned off.
        let blocked = SharedChangePlanner.diff(SharedChangeInput(
            loras: [turbo], piH3: [:], adapter: .none, targetName: "A", targetSteps: 8, proposedSteps: 20))
        XCTAssertEqual(blocked.after.map(\.enabled), [true])
        XCTAssertEqual(blocked.blocked.count, 1)
        XCTAssertFalse(blocked.blocked[0].contains("pi-H3"))
    }
}

/// Which fields differ between two states (for the reconcile test).
enum VideoSetupProposalTestValue {
    static func differs(_ field: VideoSetupProposal.Field, _ x: VideoSetupState, _ y: VideoSetupState) -> Bool {
        switch field {
        case .kind: return x.kind != y.kind
        case .model: return x.modelID != y.modelID
        case .encoder: return x.encoder != y.encoder
        case .steps: return x.steps != y.steps
        case .speed: return x.speed != y.speed
        case .computeMode: return x.computeMode != y.computeMode
        case .attention: return x.attention != y.attention
        case .solStrength: return x.solStrength != y.solStrength
        }
    }
}
