import Foundation
import os
import SwiftUI

// 制作設定ガイド §5: the change to the shared LoRA list (every creation
// window reads it) that a video setup needs, shown before anything is
// applied, and a consent bound to exactly that change, used once.
// 2B builds and checks it with a test apply that changes nothing; switching
// for real comes in stage 3.

/// One row of the shared list, before or after.
struct SharedLoRARow: Equatable, Identifiable {
    /// The registered entry; nil for a file the change registers.
    var entryID: UUID?
    var name: String
    var enabled: Bool
    /// The strength text as saved (empty = as trained).
    var strength: String
    var recommendedSteps: Int?
    var id: String { entryID?.uuidString ?? "new:" + name }
}

/// Everything the change is worked out from, as it is now.
struct SharedChangeInput: Equatable {
    /// The pi-H3 adapter to turn on.
    enum Adapter: Equatable {
        case registered(UUID)
        /// A verified file not registered yet: the change adds it last.
        case new(name: String, path: String, steps: Int)
        /// The setup runs without pi-H3: every pi-H3 adapter goes off.
        case none
    }

    /// A pi-H3 entry among the registered ones, with what it runs as.
    struct PiH3: Equatable {
        var version: PiH3Version
        var steps: Int?
    }

    /// Another creation window and the step count its form holds.
    struct OtherWork: Equatable {
        var name: String
        var steps: Int
    }

    var loras: [LoRAEntry]
    /// The registered entries that are pi-H3 adapters, by id.
    var piH3: [UUID: PiH3]
    var adapter: Adapter
    /// The guide's work; nil = this window has no project name.
    var targetName: String?
    var targetSteps: Int
    var proposedSteps: Int
    var others: [OtherWork] = []
}

/// The change, worked out: what the confirmation shows and the consent is
/// bound to.
struct SharedChangeDiff: Equatable {
    struct Impact: Equatable {
        var name: String
        var steps: Int
    }

    var before: [SharedLoRARow]
    var after: [SharedLoRARow]
    var turnOff: [String]
    var turnOn: [String]
    /// The adapter's file is registered by the change: its name and path.
    var added: String?
    var addedPath: String?
    var targetName: String?
    var stepsFrom: Int
    var stepsTo: Int
    /// Other windows that cannot generate at their steps after the change.
    var impacts: [Impact]
    /// Why it cannot be applied as it stands: the user changes the list
    /// first (nothing unrelated is turned off for them).
    var blocked: [String]
    var enabledAfter: Int

    /// Nothing shared changes: only the target's own settings, applied
    /// without the extra confirmation.
    var sharedIsEmpty: Bool { before == after }

    /// The confirmation's sentences, in the order shown.
    var sentences: [String] {
        var lines: [String] = []
        let off = turnOff.formatted(.list(type: .and))
        let on = turnOn.formatted(.list(type: .and))
        if !turnOff.isEmpty && !turnOn.isEmpty {
            lines.append(String(localized: "ほかの制作画面でも、\(off)をオフにし、\(on)をオンにします。"))
        } else if !turnOn.isEmpty {
            lines.append(String(localized: "ほかの制作画面でも、\(on)をオンにします。"))
        } else if !turnOff.isEmpty {
            lines.append(String(localized: "ほかの制作画面でも、\(off)をオフにします。"))
        }
        if let added {
            lines.append(String(localized: "「\(added)」を追加モデルに登録します。"))
        }
        if stepsFrom != stepsTo {
            lines.append(targetName.map { String(localized: "『\($0)』は\(stepsTo)ステップに変更します。") }
                         ?? String(localized: "この制作画面は\(stepsTo)ステップに変更します。"))
        }
        for impact in impacts {
            lines.append(String(localized: "『\(impact.name)』は\(impact.steps)ステップのままでは生成できません。その制作画面で、生成ステップ数を\(stepsTo)にしてください。"))
        }
        return lines
    }
}

enum SharedChangePlanner {
    /// What a pi-H3 entry is called in the confirmation: its version and
    /// steps as it runs, or its listed name when the steps are unknown.
    static func label(_ piH3: SharedChangeInput.PiH3?, name: String) -> String {
        guard let piH3 else { return name }
        guard let steps = piH3.steps else { return "pi-H3 \(piH3.version.rawValue)（\(name)）" }
        return String(localized: "pi-H3 \(piH3.version.rawValue)（\(steps)ステップ）")
    }

    private static func row(_ entry: LoRAEntry) -> SharedLoRARow {
        SharedLoRARow(entryID: entry.id, name: entry.name, enabled: entry.enabled, strength: entry.scaleText,
                      recommendedSteps: entry.recommendedSteps)
    }

    /// Turns the chosen adapter on and every other pi-H3 adapter off (the
    /// engine uses the first one on, in list order). Unrelated LoRAs keep
    /// their state, order and strength: when one cannot stay with pi-H3
    /// (another step count it was distilled for), or the stack would pass
    /// maxStackedLoRAs, it is said why and nothing is turned off for them.
    static func diff(_ input: SharedChangeInput) -> SharedChangeDiff {
        let before = input.loras.map(row)
        var after = before
        var turnOff: [String] = [], turnOn: [String] = []
        var added: String?
        var addedPath: String?
        var adapterID: UUID?
        switch input.adapter {
        case .registered(let id):
            adapterID = id
        case .new(let name, let path, let steps):
            added = name
            addedPath = path
            turnOn.append(label(.init(version: .v1_5, steps: steps), name: name))
            after.append(SharedLoRARow(entryID: nil, name: name, enabled: true, strength: "", recommendedSteps: steps))
        case .none:
            break
        }
        for index in after.indices {
            guard let id = after[index].entryID else { continue }
            let piH3 = input.piH3[id]
            if id == adapterID {
                if !after[index].enabled {
                    after[index].enabled = true
                    turnOn.append(label(piH3, name: after[index].name))
                }
            } else if piH3 != nil, after[index].enabled {
                after[index].enabled = false
                turnOff.append(label(piH3, name: after[index].name))
            }
        }
        var blocked: [String] = []
        let enabledAfter = after.filter(\.enabled).count
        if enabledAfter > maxStackedLoRAs {
            blocked.append(String(localized: "同時に有効にできる追加モデルは\(maxStackedLoRAs)件までです。変更後は\(enabledAfter)件になります。モデル管理で、使わない追加モデルをオフにしてから確かめ直してください。"))
        }
        // A distilled LoRA for another step count: the windows' steps
        // follow the first one on, and pi-H3 runs at its own count only.
        for entry in after where entry.enabled {
            guard let id = entry.entryID, id != adapterID, input.piH3[id] == nil,
                  let steps = entry.recommendedSteps, steps != input.proposedSteps else { continue }
            blocked.append(input.adapter == .none
                ? String(localized: "有効な追加モデル「\(entry.name)」は\(steps)ステップ用で、この設定（\(input.proposedSteps)ステップ）では使えません。モデル管理で「\(entry.name)」をオフにしてから確かめ直してください。")
                : String(localized: "有効な追加モデル「\(entry.name)」は\(steps)ステップ用で、pi-H3（\(input.proposedSteps)ステップ）と一緒には使えません。モデル管理で「\(entry.name)」をオフにするか、推奨ステップ数を確かめてから確かめ直してください。"))
        }
        // Windows at another count cannot run pi-H3 once it is on; turning
        // it off leaves them able to generate.
        let impacts = before == after || input.adapter == .none ? [] : input.others
            .filter { $0.steps != input.proposedSteps }
            .map { SharedChangeDiff.Impact(name: $0.name, steps: $0.steps) }
        return SharedChangeDiff(before: before, after: after, turnOff: turnOff, turnOn: turnOn, added: added,
                                addedPath: addedPath,
                                targetName: input.targetName, stepsFrom: input.targetSteps,
                                stepsTo: input.proposedSteps, impacts: impacts, blocked: blocked,
                                enabledAfter: enabledAfter)
    }
}

/// What a consent is checked against at the final press, besides the
/// diff: anything here changed since it was shown voids it.
struct SharedChangeContext: Equatable {
    var loras: [LoRAEntry]
    /// The guide's window and project opening; nil once it is gone.
    var target: CreationGuideTarget.Key?
    /// The adapter's file: its path, size and recorded digest.
    var dependency: String
    /// Generations started in any window (or for the API) so far.
    var jobStarts: Int

    enum Change: Equatable, Hashable {
        case targetGone, targetChanged, loraList, dependency, jobStarted
    }

    func changes(to now: SharedChangeContext) -> Set<Change> {
        var changes = Set<Change>()
        if now.target == nil { changes.insert(.targetGone) } else if now.target != target { changes.insert(.targetChanged) }
        if now.loras != loras { changes.insert(.loraList) }
        if now.dependency != dependency { changes.insert(.dependency) }
        if now.jobStarts != jobStarts { changes.insert(.jobStarted) }
        return changes
    }
}

/// Where an accepted change goes. Stage 3 applies it to the shared list
/// and the target; 2B only records the call.
@MainActor
protocol SharedChangeApplying: AnyObject {
    func apply(_ diff: SharedChangeDiff)
}

/// Records each call and changes nothing (2B, and the tests).
@MainActor
final class RecordingSharedChangeApplier: SharedChangeApplying {
    private(set) var calls: [SharedChangeDiff] = []
    private let log = Logger(subsystem: Bundle.main.bundleIdentifier ?? "H3cApp", category: "guide")

    func apply(_ diff: SharedChangeDiff) {
        calls.append(diff)
        log.notice("guide shared change: test apply called (\(self.calls.count, privacy: .public)); off \(diff.turnOff, privacy: .public), on \(diff.turnOn, privacy: .public), steps \(diff.stepsFrom, privacy: .public)->\(diff.stepsTo, privacy: .public); nothing changed")
    }
}

/// Stage 3: hands an accepted change to the guide's apply, which checks
/// everything again and changes all of it or nothing.
@MainActor
final class GuideSharedChangeApplier: SharedChangeApplying {
    /// Applies and says how it went; the confirmation's own button then
    /// finishes (closing the guide needs the view as it is then).
    var perform: ((SharedChangeDiff) -> CreationGuideApplier.Outcome)?
    private(set) var outcome: CreationGuideApplier.Outcome?

    func apply(_ diff: SharedChangeDiff) {
        outcome = perform?(diff)
    }

    /// The last apply's outcome, once.
    func takeOutcome() -> CreationGuideApplier.Outcome? {
        defer { outcome = nil }
        return outcome
    }
}

/// The confirmation's state: what is shown, and the one use of the consent
/// to it. Kept in memory only: never across a relaunch or a reopened
/// guide, and apart from the license consent records.
@MainActor
final class SharedChangeConfirmation: ObservableObject {
    struct Shown: Equatable {
        var diff: SharedChangeDiff
        var context: SharedChangeContext
    }

    enum Outcome: Equatable {
        case applied
        /// Nothing shared changes: the caller applies as usual.
        case nothingShared
        /// The change cannot be applied as it stands (diff.blocked).
        case blocked
        /// Something changed since it was shown: the new diff is shown and
        /// has to be accepted again.
        case reconfirm(Set<SharedChangeContext.Change>)
        /// The target is gone; nothing to confirm.
        case targetGone
        /// Pressed again after it was used, or with nothing shown.
        case ignored
    }

    @Published private(set) var shown: Shown?
    /// Why the shown change was renewed, for the dialog's top line.
    @Published private(set) var renewed: Set<SharedChangeContext.Change> = []
    let applier: SharedChangeApplying
    /// The diff and context as they are now; nil when there is no target.
    /// Screen ② sets it from what it shows.
    var current: () -> Shown?

    init(applier: SharedChangeApplying, current: @escaping () -> Shown?) {
        self.applier = applier
        self.current = current
    }

    /// 変更して適用 on screen ②: shows the confirmation, or says there is
    /// nothing shared to confirm.
    func request() -> Outcome {
        guard let now = current() else { return .targetGone }
        if now.diff.sharedIsEmpty { return .nothingShared }
        renewed = []
        shown = now
        return now.diff.blocked.isEmpty ? .ignored : .blocked
    }

    /// 戻る or Esc: the consent is dropped; nothing is applied.
    func cancel() {
        shown = nil
        renewed = []
    }

    /// 変更して適用 in the confirmation: applies once, if everything is as
    /// shown; otherwise shows the new change to accept again.
    func accept() -> Outcome {
        guard let shown else { return .ignored }
        guard let now = current() else {
            self.shown = nil
            return .targetGone
        }
        let changes = shown.context.changes(to: now.context)
        if !changes.isEmpty || now.diff != shown.diff {
            renewed = changes.isEmpty ? [.loraList] : changes
            self.shown = now
            return .reconfirm(renewed)
        }
        if !shown.diff.blocked.isEmpty { return .blocked }
        // Used once: a second press finds nothing shown.
        self.shown = nil
        renewed = []
        applier.apply(shown.diff)
        return .applied
    }
}

extension SharedChangeContext.Change {
    var reason: String {
        switch self {
        case .targetGone: return String(localized: "ガイドを開いた制作画面が閉じました。")
        case .targetChanged: return String(localized: "制作画面で、別のプロジェクトが開かれました。")
        case .loraList: return String(localized: "追加モデルの一覧が変わりました。")
        case .dependency: return String(localized: "pi-H3のファイルが変わりました。")
        case .jobStarted: return String(localized: "生成が始まりました。")
        }
    }
}

/// The confirmation: the change, 戻る (default, and Esc) and 変更して適用.
struct SharedChangeConfirmView: View {
    @ObservedObject var confirmation: SharedChangeConfirmation
    let accept: () -> Void

    var body: some View {
        if let shown = confirmation.shown {
            VStack(alignment: .leading, spacing: 12) {
                Text("ほかの制作画面にも反映される変更").font(.headline)
                if !confirmation.renewed.isEmpty {
                    Label(confirmation.renewed.map(\.reason).sorted().joined(separator: " ")
                          + String(localized: "新しい内容を確かめてください。"),
                          systemImage: "arrow.triangle.2.circlepath")
                        .foregroundStyle(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                }
                ForEach(shown.diff.sentences, id: \.self) { line in
                    Text(line).fixedSize(horizontal: false, vertical: true)
                }
                SharedLoRATable(diff: shown.diff)
                ForEach(shown.diff.blocked, id: \.self) { reason in
                    Label(reason, systemImage: "exclamationmark.triangle").foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true)
                }
                HStack {
                    Spacer()
                    Button("変更して適用", action: accept)
                        .disabled(!shown.diff.blocked.isEmpty)
                    Button(String(localized: "guide.sharedChange.goBack", defaultValue: "戻る")) { confirmation.cancel() }
                        .keyboardShortcut(.defaultAction)
                }
                // Esc goes back too.
                Button("") { confirmation.cancel() }
                    .keyboardShortcut(.cancelAction)
                    .frame(width: 0, height: 0).opacity(0)
                    .accessibilityHidden(true)
            }
            .font(.callout)
            .padding(20)
            .frame(width: 520)
        }
    }
}

/// The shared list before → after, unrelated entries included (unchanged).
struct SharedLoRATable: View {
    let diff: SharedChangeDiff

    private func state(_ row: SharedLoRARow?) -> String {
        guard let row else { return String(localized: "（未登録）") }
        return row.enabled ? String(localized: "オン") : String(localized: "オフ")
    }

    var body: some View {
        Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 10, verticalSpacing: 4) {
            GridRow {
                Text("追加モデル（上から順に使われます）")
                Text("いま")
                Text("")
                Text("変更後")
                Text("強さ")
            }
            .font(.caption).foregroundStyle(.secondary)
            ForEach(diff.after) { row in
                let old = diff.before.first { $0.entryID != nil && $0.entryID == row.entryID }
                let changes = old?.enabled != row.enabled
                GridRow {
                    Text(row.name).lineLimit(1).truncationMode(.middle)
                    Text(state(old))
                    Image(systemName: "arrow.right").foregroundStyle(changes ? .primary : .tertiary)
                    Text(state(row)).fontWeight(changes ? .semibold : .regular)
                        .foregroundStyle(changes ? Color.accentColor : .primary)
                    Text(row.strength.isEmpty ? "1.0" : row.strength).foregroundStyle(.secondary)
                }
            }
            GridRow {
                Text("有効な件数").foregroundStyle(.secondary)
                Text("\(diff.before.filter(\.enabled).count)")
                Image(systemName: "arrow.right").foregroundStyle(.tertiary)
                Text("\(diff.enabledAfter)／\(maxStackedLoRAs)")
                Text("")
            }
        }
        .font(.callout)
    }
}

// MARK: The app's input

extension SharedChangeConfirmation {

    /// The diff and context for the guide's target, from the inventory's
    /// pi-H3 entries and the library as it is now.
    static func current(target: CreationGuideTarget, inventory: InstalledInventory?, proposedSteps: Int,
                        piH3 usesPiH3: Bool = true) -> Shown? {
        guard let model = target.live, let session = AppModels.shared.session(of: model) else { return nil }
        let library = model.library
        var piH3: [UUID: SharedChangeInput.PiH3] = [:]
        for found in inventory?.piH3Entries ?? [] {
            piH3[found.id] = .init(version: found.identity.version, steps: found.identity.steps)
        }
        // Adapters the header read says are pi-H3 but the inventory missed
        // (registered since it was read): what they run as by name.
        for entry in library.loras where piH3[entry.id] == nil {
            if let info = try? library.loraInfo(for: entry)?.get(), info.piH3 != .none {
                piH3[entry.id] = .init(version: PiH3Version.engine(path: entry.path),
                                       steps: PiH3Identity.steps(path: entry.path))
            }
        }
        let release = PiH3Release.v15TwoStep
        let adapter: SharedChangeInput.Adapter
        let dependencyPath: String
        if !usesPiH3 {
            adapter = .none
            dependencyPath = ""
        } else if let id = inventory?.piH3AdapterID, let entry = library.loras.first(where: { $0.id == id }) {
            adapter = .registered(id)
            dependencyPath = entry.path
        } else {
            adapter = .new(name: release.fileName, path: release.localPath, steps: release.steps)
            dependencyPath = release.localPath
        }
        let size = PiH3Release.fileSize(dependencyPath) ?? -1
        let digest = library.loras.first { $0.path == dependencyPath }?.sha256 ?? ""
        let others = AppModels.shared.shownModels.filter { $0 !== model }.map {
            SharedChangeInput.OtherWork(name: $0.project?.name ?? String(localized: "名前のない制作画面"), steps: $0.steps)
        }
        let input = SharedChangeInput(loras: library.loras, piH3: piH3, adapter: adapter,
                                      targetName: model.project?.name, targetSteps: model.steps,
                                      proposedSteps: proposedSteps, others: others)
        let context = SharedChangeContext(loras: library.loras,
                                          target: .init(session: session, projectOpenID: model.project?.openID),
                                          dependency: "\(dependencyPath)|\(size)|\(digest)",
                                          jobStarts: GenerationViewModel.jobStarts)
        return Shown(diff: SharedChangePlanner.diff(input), context: context)
    }
}
