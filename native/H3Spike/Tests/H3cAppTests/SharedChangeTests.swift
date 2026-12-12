import XCTest
@testable import H3cApp

/// 制作設定ガイド §5 and 2B-7 to 2B-9: the shared LoRA change, its
/// confirmation and the one use of the consent, through the test apply.
@MainActor
final class SharedChangeTests: XCTestCase {
    private let v10 = LoRAEntry(name: "pi_h3_1_0_2step", path: "/l/pi_h3_1_0_2step.safetensors", recommendedSteps: 2)
    private let v15 = LoRAEntry(name: "pi_h3_1_5_2step", path: "/l/pi_h3_1_5_2step.safetensors", recommendedSteps: 2)
    private let style = LoRAEntry(name: "style", path: "/l/style.safetensors", scaleText: "0.6", enabled: true)

    private func piH3(_ entries: [LoRAEntry]) -> [UUID: SharedChangeInput.PiH3] {
        var map: [UUID: SharedChangeInput.PiH3] = [:]
        for entry in entries {
            map[entry.id] = .init(version: PiH3Version.engine(path: entry.path), steps: PiH3Identity.steps(path: entry.path))
        }
        return map
    }

    private func on(_ entry: LoRAEntry, _ enabled: Bool = true) -> LoRAEntry {
        var entry = entry
        entry.enabled = enabled
        return entry
    }

    private func input(_ loras: [LoRAEntry], adapter: SharedChangeInput.Adapter, steps: Int = 20,
                       others: [SharedChangeInput.OtherWork] = []) -> SharedChangeInput {
        SharedChangeInput(loras: loras, piH3: piH3(loras.filter { $0.name.hasPrefix("pi_h3") }), adapter: adapter,
                          targetName: "海辺", targetSteps: steps, proposedSteps: 2, others: others)
    }

    private let newV15 = SharedChangeInput.Adapter.new(name: "pi_h3_1_5_2step.safetensors",
                                                       path: "/l/Lakonik-pi-H3/pi_h3_1_5_2step.safetensors", steps: 2)

    // MARK: The table in §5

    func testV10OffAndV15MissingTurnsOnlyV15On() {
        let diff = SharedChangePlanner.diff(input([on(v10, false), style], adapter: newV15))
        XCTAssertEqual(diff.turnOff, [])
        XCTAssertEqual(diff.turnOn, ["pi-H3 1.5（2ステップ）"])
        XCTAssertEqual(diff.added, "pi_h3_1_5_2step.safetensors")
        XCTAssertEqual(diff.after.map(\.enabled), [false, true, true])
        XCTAssertFalse(diff.sharedIsEmpty)
        XCTAssertTrue(diff.blocked.isEmpty)
    }

    func testV10OnSwitchesToV15AndSaysBoth() {
        let diff = SharedChangePlanner.diff(input([on(v10), v15, style], adapter: .registered(v15.id)))
        XCTAssertEqual(diff.turnOff, ["pi-H3 1.0（2ステップ）"])
        XCTAssertEqual(diff.turnOn, ["pi-H3 1.5（2ステップ）"])
        XCTAssertEqual(diff.sentences, ["ほかの制作画面でも、pi-H3 1.0（2ステップ）をオフにし、pi-H3 1.5（2ステップ）をオンにします。",
                                        "『海辺』は2ステップに変更します。"])
        // The unrelated LoRA keeps its state, place and strength.
        XCTAssertEqual(diff.after[2], diff.before[2])
        XCTAssertEqual(diff.after.map(\.name), diff.before.map(\.name))
    }

    func testV15OnWithOnlyTheTargetsStepsToChangeNeedsNoConfirmation() {
        let diff = SharedChangePlanner.diff(input([on(v15), style], adapter: .registered(v15.id), steps: 20))
        XCTAssertTrue(diff.sharedIsEmpty)
        XCTAssertEqual(diff.sentences, ["『海辺』は2ステップに変更します。"])
        let confirmation = SharedChangeConfirmation(applier: RecordingSharedChangeApplier(),
                                                    current: { .init(diff: diff, context: self.context([])) })
        XCTAssertEqual(confirmation.request(), .nothingShared)
        XCTAssertNil(confirmation.shown)
    }

    func testAnotherDistilledLoRAIsNotTurnedOffButSaid() {
        var turbo = LoRAEntry(name: "turbo8", path: "/l/turbo8.safetensors", recommendedSteps: 8)
        turbo.enabled = true
        let diff = SharedChangePlanner.diff(input([turbo, on(v10, false)], adapter: newV15))
        XCTAssertTrue(diff.after[0].enabled)
        XCTAssertEqual(diff.blocked.count, 1)
        XCTAssertTrue(diff.blocked[0].contains("turbo8"))
    }

    func testOtherWorksThatCannotKeepTheirStepsAreNamed() {
        let diff = SharedChangePlanner.diff(input([on(v10)], adapter: newV15,
                                                  others: [.init(name: "夜の駅", steps: 20), .init(name: "朝", steps: 2)]))
        XCTAssertEqual(diff.impacts, [.init(name: "夜の駅", steps: 20)])
        XCTAssertTrue(diff.sentences.last!.contains("夜の駅"))
    }

    // MARK: 2B-9 the limit, counted after the change

    func testLimitIsCountedAfterTheChange() {
        let others = (0..<7).map { LoRAEntry(name: "s\($0)", path: "/l/s\($0).safetensors", enabled: true) }
        // 7 others + 1.0 on = 8; replacing 1.0 with 1.5 stays at 8.
        let replace = SharedChangePlanner.diff(input(others + [on(v10), v15], adapter: .registered(v15.id)))
        XCTAssertEqual(replace.enabledAfter, 8)
        XCTAssertTrue(replace.blocked.isEmpty)
        XCTAssertEqual(replace.after.prefix(7).map(\.enabled), Array(repeating: true, count: 7))
        // 8 others on + adding 1.5 = 9: said, nothing unrelated turned off.
        let full = others + [LoRAEntry(name: "s7", path: "/l/s7.safetensors", enabled: true)]
        let add = SharedChangePlanner.diff(input(full, adapter: newV15))
        XCTAssertEqual(add.enabledAfter, 9)
        XCTAssertEqual(add.blocked.count, 1)
        XCTAssertEqual(add.after.prefix(8).map(\.enabled), Array(repeating: true, count: 8))
        let confirmation = SharedChangeConfirmation(applier: RecordingSharedChangeApplier(),
                                                    current: { .init(diff: add, context: self.context(full)) })
        XCTAssertEqual(confirmation.request(), .blocked)
        XCTAssertEqual(confirmation.accept(), .blocked)
        XCTAssertEqual((confirmation.applier as! RecordingSharedChangeApplier).calls.count, 0)
    }

    // MARK: 2B-7 back, Esc, accept, pressed twice

    private func context(_ loras: [LoRAEntry], openID: UUID? = nil, jobs: Int = 0,
                         session: UUID = UUID(uuidString: "00000000-0000-0000-0000-000000000001")!) -> SharedChangeContext {
        SharedChangeContext(loras: loras, target: .init(session: session, projectOpenID: openID),
                            dependency: "/l/pi|2192176240|", jobStarts: jobs)
    }

    private final class World {
        var loras: [LoRAEntry]
        var openID: UUID? = UUID(uuidString: "00000000-0000-0000-0000-0000000000AA")
        var jobs = 0
        var targetLive = true
        init(loras: [LoRAEntry]) { self.loras = loras }
    }

    private func confirmation(_ world: World) -> (SharedChangeConfirmation, RecordingSharedChangeApplier) {
        let applier = RecordingSharedChangeApplier()
        let confirmation = SharedChangeConfirmation(applier: applier) {
            guard world.targetLive else { return nil }
            let diff = SharedChangePlanner.diff(self.input(world.loras, adapter: self.newV15))
            return .init(diff: diff, context: self.context(world.loras, openID: world.openID, jobs: world.jobs))
        }
        return (confirmation, applier)
    }

    func testBackAndEscApplyNothing() {
        let world = World(loras: [on(v10), style])
        let (confirmation, applier) = confirmation(world)
        let before = world.loras
        XCTAssertEqual(confirmation.request(), .ignored)
        XCTAssertNotNil(confirmation.shown)
        confirmation.cancel() // 戻る and Esc both cancel
        XCTAssertNil(confirmation.shown)
        XCTAssertEqual(confirmation.accept(), .ignored)
        XCTAssertEqual(applier.calls.count, 0)
        XCTAssertEqual(world.loras, before)
    }

    func testAcceptAppliesOnceEvenPressedTwice() {
        let world = World(loras: [on(v10), style])
        let (confirmation, applier) = confirmation(world)
        _ = confirmation.request()
        XCTAssertEqual(confirmation.accept(), .applied)
        XCTAssertEqual(confirmation.accept(), .ignored)
        XCTAssertEqual(applier.calls.count, 1)
        XCTAssertEqual(applier.calls[0].turnOff, ["pi-H3 1.0（2ステップ）"])
        // The test apply changes nothing.
        XCTAssertEqual(world.loras, [on(v10), style])
    }

    // MARK: 2B-8 changes while it is shown

    func testListChangedElsewhereShowsTheNewDiffToAcceptAgain() {
        let world = World(loras: [on(v10), style])
        let (confirmation, applier) = confirmation(world)
        _ = confirmation.request()
        world.loras[1].enabled = false // another window turns the style LoRA off
        XCTAssertEqual(confirmation.accept(), .reconfirm([.loraList]))
        XCTAssertEqual(applier.calls.count, 0)
        XCTAssertEqual(confirmation.shown?.diff.after[1].enabled, false)
        XCTAssertEqual(confirmation.renewed, [.loraList])
        XCTAssertEqual(confirmation.accept(), .applied)
        XCTAssertEqual(applier.calls.count, 1)
    }

    func testStrengthChangedElsewhereVoidsTheConsentToo() {
        let world = World(loras: [on(v10), style])
        let (confirmation, applier) = confirmation(world)
        _ = confirmation.request()
        world.loras[1].scaleText = "0.9"
        XCTAssertEqual(confirmation.accept(), .reconfirm([.loraList]))
        XCTAssertEqual(applier.calls.count, 0)
    }

    func testTargetReopenedVoidsTheConsent() {
        let world = World(loras: [on(v10)])
        let (confirmation, applier) = confirmation(world)
        _ = confirmation.request()
        world.openID = UUID()
        XCTAssertEqual(confirmation.accept(), .reconfirm([.targetChanged]))
        XCTAssertEqual(applier.calls.count, 0)
    }

    func testJobStartedVoidsTheConsent() {
        let world = World(loras: [on(v10)])
        let (confirmation, applier) = confirmation(world)
        _ = confirmation.request()
        world.jobs += 1
        XCTAssertEqual(confirmation.accept(), .reconfirm([.jobStarted]))
        XCTAssertEqual(applier.calls.count, 0)
        XCTAssertEqual(confirmation.accept(), .applied)
        XCTAssertEqual(applier.calls.count, 1)
    }

    func testTargetGoneEndsTheConfirmation() {
        let world = World(loras: [on(v10)])
        let (confirmation, applier) = confirmation(world)
        _ = confirmation.request()
        world.targetLive = false
        XCTAssertEqual(confirmation.accept(), .targetGone)
        XCTAssertNil(confirmation.shown)
        XCTAssertEqual(applier.calls.count, 0)
    }

    func testDependencyReplacedVoidsTheConsent() {
        let shown = SharedChangeContext(loras: [], target: nil, dependency: "a|1|", jobStarts: 0)
        var now = shown
        now.target = .init(session: UUID(), projectOpenID: nil)
        now.dependency = "a|2|"
        XCTAssertTrue(shown.changes(to: now).contains(.dependency))
    }
}
