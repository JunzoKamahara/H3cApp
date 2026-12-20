import SwiftUI

// 制作設定ガイド's window: screen ① (choose one of four setups) and
// screen ② (what it would change and fetch). The still-image setup
// applies from screen ② to the window the guide was opened from; nothing
// is downloaded yet (screen ③ comes later).

struct CreationGuideView: View {
    let mac: MacProfile
    @ObservedObject private var target = CreationGuideTarget.shared
    @State private var selection: CreationPreset?
    @State private var reviewing: CreationPreset?
    /// Screen ③ (the still-image setup's preparation) over screen ②.
    @State private var preparing = false
    @State private var refreshes = 0
    @ObservedObject private var imageSetup = StillImagePreparation.setup
    @ObservedObject private var encoderSetup = TextEncoderSetup.shared
    @ObservedObject private var piH3Setup = PiH3Setup.shared
    @ObservedObject private var videoSetup = GuideVideoSetup.shared
    @State private var inventory: InstalledInventory?
    @State private var internalFree: Int64?

    init(mac: MacProfile = .current) { self.mac = mac }

    private func plan(_ preset: CreationPreset) -> PresetPlan {
        CreationPresetPlanner.plan(preset, on: mac, have: inventory ?? .empty)
    }

    var body: some View {
        Group {
            if let reviewing, preparing, reviewing == .image {
                StillImagePreparationView(back: {
                    preparing = false
                    refreshes += 1
                }, library: source.library)
            } else if let reviewing, preparing {
                VideoPreparationView(preset: reviewing, plan: plan(reviewing), models: source.library.models, back: {
                    preparing = false
                    refreshes += 1
                })
            } else if let reviewing {
                let model = source
                PresetReview(preset: reviewing, plan: plan(reviewing), mac: mac,
                             installedPiH3: inventory?.piH3Adapter, stillImageEntry: inventory?.stillImageEntry,
                             inventory: inventory,
                             internalFree: internalFree, back: { self.reviewing = nil },
                             prepare: { preparing = true },
                             model: model, library: model.library)
            } else {
                chooser
            }
        }
        .padding(20)
        .frame(width: 680)
        .task(id: [target.opening.uuidString, target.live.map { "\(ObjectIdentifier($0).hashValue)" } ?? "", "\(refreshes)"]) {
            await refresh()
        }
        .onChange(of: target.opening) {
            selection = nil
            reviewing = nil
            preparing = false
        }
        .onChange(of: imageSetup.phase) { _, phase in
            if phase == .done { refreshes += 1 }
        }
        // Stopped or failed: what is on disk now (part-way files) changes
        // screens ① ② as it does screen ③.
        .onChange(of: imageSetup.isBusy) { _, busy in
            if !busy { refreshes += 1 }
        }
        .onChange(of: encoderSetup.isBusy || piH3Setup.isBusy) { _, busy in
            if !busy { refreshes += 1 }
        }
        // A disk connected or removed changes the space and the places
        // shown on every screen.
        .onVolumesChange { refreshes += 1 }
    }

    @Environment(\.dismissWindow) private var dismissWindow

    /// No video or still-image model: まず試す is where to begin.
    private var nothingInstalled: Bool {
        source.library.models.isEmpty && source.library.imageModels.isEmpty
    }

    private func closeGuide() {
        dismissWindow(id: creationGuideWindowID)
    }

    /// The window the guide works for; the primary one to read from when
    /// there is none (nothing is applied then).
    private var source: GenerationViewModel { target.live ?? AppModels.shared.primary }

    private var chooser: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("このMacで何を作りますか？").font(.title2.bold())
                MacSummaryLine(mac: mac, internalFree: internalFree)
            }
            preparationBanner

            LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
                ForEach(CreationPreset.allCases) { preset in
                    PresetCard(preset: preset, plan: plan(preset), checkedParts: inventory != nil,
                               internalFree: internalFree, selected: selection == preset,
                               startHere: nothingInstalled && preset == .easyStart) {
                        selection = preset
                    }
                }
            }

            if let selection {
                PresetDetail(preset: selection, plan: plan(selection))
            } else {
                Text("選ぶと、使うモデルと設定、必要なディスク容量の内訳が出ます。")
                    .font(.callout).foregroundStyle(.secondary)
            }

            HStack {
                if inventory == nil {
                    ProgressView().controlSize(.small)
                    Text("手元のモデルを調べています…").font(.footnote).foregroundStyle(.secondary)
                } else {
                    Text("確かめて押すまで、何もダウンロード・変更しません。")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                Spacer()
                if target.openedAtLaunch {
                    Button("あとで") { closeGuide() }
                        .keyboardShortcut(.cancelAction)
                }
                Button("次へ") { reviewing = selection }
                    .keyboardShortcut(.defaultAction)
                    .disabled(selection.map { plan($0).status == .notOffered } ?? true)
            }
        }
    }

    /// Back to a preparation going on, or left part-way (also one started
    /// from the model's own sheet: it is the same download).
    @ViewBuilder private var preparationBanner: some View {
        let status = StillImagePreparation.status
        if status == .running || status == .resumable {
            banner(running: status == .running,
                   title: status == .running ? "静止画の準備中" : "静止画の準備が途中です") {
                selection = .image
                reviewing = .image
                preparing = true
            }
        }
        let video = VideoPreparation.status
        if video != .none {
            banner(running: video == .running,
                   title: video == .running ? "動画の準備中" : "動画の準備が途中です") {
                selection = VideoPreparation.preset
                reviewing = VideoPreparation.preset
                preparing = true
            }
        }
    }

    private func banner(running: Bool, title: LocalizedStringKey, open: @escaping () -> Void) -> some View {
        HStack {
            Image(systemName: running ? "arrow.down.circle" : "pause.circle")
            Text(title)
            Spacer()
            Button(running ? String(localized: "進み具合を見る") : String(localized: "準備を再開"), action: open)
        }
        .font(.callout)
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.accentColor.opacity(0.10)))
    }

    private func refresh() async {
        internalFree = Self.freeSpace(at: h3AppSupportDirectory)
        let library = source.library
        let models = library.models, active = library.activeModel?.id
        let loras = library.loras, images = library.imageModels, activeImage = library.activeImageModelID
        var components: [TextEncoderComponent] = []
        for choice in [TextEncoderChoice.qwen3vl4bFourLayer, .qwen3vl2b] {
            for component in choice.components where !components.contains(where: { $0.id == component.id }) {
                components.append(component)
            }
        }
        let prepared = GuideVideoSetup.shared.record.prepared
        let found = await Task.detached(priority: .userInitiated) {
            var inventory = InstalledInventory.read(models: models, activeModel: active, loras: loras, imageModels: images,
                                                    activeImageModel: activeImage, lightComponents: components,
                                                    prepared: prepared)
            if inventory.stillImageModel == nil {
                inventory.stillImageEstimate = StillImagePreparation.estimate(at: StillImagePreparation.model.location)
            }
            return inventory
        }.value
        // A newer refresh (another place, the download stopped) has started.
        guard !Task.isCancelled else { return }
        inventory = found
    }

    static func freeSpace(at path: String) -> Int64? {
        let values = try? URL(fileURLWithPath: path).resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage
    }
}

func guideGigabytes(_ bytes: Int64) -> String {
    // A few files left would read "0.0 GB".
    if bytes > 0 && bytes < 100_000_000 { return String(format: "%.0f MB", (Double(bytes) / 1_000_000).rounded(.up)) }
    return String(format: "%.1f GB", Double(bytes) / 1_000_000_000)
}


private struct MacSummaryLine: View {
    let mac: MacProfile
    let internalFree: Int64?

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "laptopcomputer")
            Text(mac.summary)
            if let internalFree {
                Text("・")
                Text("内蔵ディスクの空き \(guideGigabytes(internalFree))")
            }
        }
        .font(.callout).foregroundStyle(.secondary)
    }
}

// MARK: - Screen ①

private struct PresetCard: View {
    let preset: CreationPreset
    let plan: PresetPlan
    /// The Mac's own parts have been looked at (else sizes are for a new install).
    let checkedParts: Bool
    let internalFree: Int64?
    let selected: Bool
    /// Nothing is installed: the setup to begin with.
    var startHere = false
    let choose: () -> Void

    private var offered: Bool { plan.status != .notOffered }

    var body: some View {
        Button(action: choose) {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Image(systemName: preset.symbol).font(.title3)
                        .foregroundStyle(offered ? .primary : .tertiary)
                    Text(preset.title).font(.headline)
                        .foregroundStyle(offered ? .primary : .tertiary)
                    Spacer()
                    if startHere {
                        Text("まずはここから")
                            .font(.caption.bold())
                            .padding(.horizontal, 6).padding(.vertical, 2)
                            .background(Color.accentColor.opacity(0.2), in: Capsule())
                    }
                    if plan.status == .unverified {
                        Text("未確認")
                            .font(.caption.bold())
                            .padding(.horizontal, 6).padding(.vertical, 2)
                            .background(.orange.opacity(0.2), in: Capsule())
                    }
                }
                Text(preset.tagline).font(.callout)
                    .foregroundStyle(offered ? .primary : .tertiary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 2)
                if offered {
                    sizeLines
                } else if let reason = plan.notOfferedReason {
                    Label(reason, systemImage: "nosign").font(.callout)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, minHeight: 118, alignment: .topLeading)
            .padding(12)
            .contentShape(RoundedRectangle(cornerRadius: 10))
            .background(RoundedRectangle(cornerRadius: 10)
                .fill(selected ? Color.accentColor.opacity(0.12) : Color(nsColor: .controlBackgroundColor)))
            .overlay(RoundedRectangle(cornerRadius: 10)
                .strokeBorder(selected ? Color.accentColor : Color.secondary.opacity(0.25), lineWidth: selected ? 2 : 1))
        }
        .buttonStyle(.plain)
        .disabled(!offered)
        .accessibilityLabel(Text(preset.title))
    }

    @ViewBuilder private var sizeLines: some View {
        if checkedParts && plan.hasEverything {
            Label("このMacで準備できています", systemImage: "checkmark.circle.fill")
                .font(.callout).foregroundStyle(.green)
        } else {
            if let storage = plan.storage, storage.remainingBytes == nil {
                Text("追加で使う容量　保存先を確認できません")
                    .font(.callout)
            } else {
                Text("追加で使う容量 約\(guideGigabytes(plan.totalBytes))")
                    .font(.callout.monospacedDigit())
            }
            if checkedParts && plan.reusedBytes > 0 {
                Text("途中まで取得した約\(guideGigabytes(plan.reusedBytes))を使います（全体 約\(guideGigabytes(plan.fullBytes))）")
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else if checkedParts && plan.totalBytes < plan.fullBytes {
                Text("手元のモデルを使うので、新しく入れる場合（約\(guideGigabytes(plan.fullBytes))）より少なくなります")
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else if plan.internalBytes > 0 {
                Text("うち内蔵ディスクに \(guideGigabytes(plan.internalBytes))（高速化用）")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let warning = storageWarning(plan, internalFree: internalFree, long: false) {
                Label(warning, systemImage: "exclamationmark.triangle")
                    .font(.caption).foregroundStyle(.red)
            }
        }
    }
}

/// Why a setup does not fit, said on screen ① (short) or ② (long).
private func storageWarning(_ plan: PresetPlan, internalFree: Int64?, long: Bool) -> LocalizedStringKey? {
    guard plan.short(internalFree: internalFree) else { return nil }
    if let storage = plan.storage {
        if storage.problem != nil { return long ? "保存先を確認できません。画面③で場所を確かめるか、選び直してください。" : "保存先を確認できません" }
        return long ? "保存先のディスクには入りません。画面③でほかのディスクを選べます。" : "保存先のディスクには入りません（ほかのディスクを選べます）"
    }
    if plan.internalShort(internalFree: internalFree) {
        return long ? "内蔵ディスクの空きが足りません。キャッシュの要らない計算方式も選べます。" : "内蔵ディスクの空きが足りません"
    }
    return long ? "内蔵ディスクには入りません。モデルは外付けのディスクに置けます。" : "内蔵ディスクには入りません（外付けに置けます）"
}

/// The parts, with what this Mac has.
private struct PartList: View {
    let plan: PresetPlan

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            ForEach(plan.parts) { part in
                HStack(alignment: .firstTextBaseline) {
                    Image(systemName: part.have != nil ? "checkmark.circle.fill" : "arrow.down.circle")
                        .foregroundStyle(part.have != nil ? .green : .secondary)
                    VStack(alignment: .leading, spacing: 1) {
                        HStack(spacing: 4) {
                            Text(part.name)
                            if part.location == .internalDisk {
                                Text("（内蔵）").foregroundStyle(.secondary)
                            }
                        }
                        if let have = part.have {
                            Text("あり：\(have)").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    Text(part.have != nil ? String(localized: "0 GB") : guideGigabytes(part.missingBytes))
                        .monospacedDigit()
                        .foregroundStyle(part.have != nil ? .secondary : .primary)
                }
            }
        }
        .font(.callout)
    }
}

private struct PresetDetail: View {
    let preset: CreationPreset
    let plan: PresetPlan

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(preset.makes).font(.callout.bold())
            DisclosureGroup("なぜこの設定？") {
                VStack(alignment: .leading, spacing: 3) {
                    ForEach(plan.settings, id: \.self) { Text($0) }
                    Divider().padding(.vertical, 3)
                    PartList(plan: plan)
                }
                .font(.callout)
                .padding(.top, 4)
            }
            ForEach(plan.notes, id: \.self) { note in
                Label(note, systemImage: "info.circle").font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color(nsColor: .controlBackgroundColor)))
    }
}

// MARK: - Screen ②

private struct PresetReview: View {
    let preset: CreationPreset
    let plan: PresetPlan
    let mac: MacProfile
    let installedPiH3: String?
    let stillImageEntry: H3ModelEntry?
    let inventory: InstalledInventory?
    let internalFree: Int64?
    let back: () -> Void
    /// Screen ③: get what is missing (the still-image setup for now).
    let prepare: () -> Void
    /// The guide's target, or the primary model to show values from when
    /// there is none (nothing is applied then).
    @ObservedObject var model: GenerationViewModel
    @ObservedObject var library: ModelLibrary
    @ObservedObject private var target = CreationGuideTarget.shared
    @Environment(\.dismissWindow) private var dismissWindow
    @Environment(\.openWindow) private var openWindow
    /// What the table shows for the still-image setup, kept from when the
    /// screen opened: applying changes only what is still as shown.
    @State private var proposal: ImageSetupProposal?
    /// The same for a video setup (stage 3).
    @State private var videoProposal: VideoSetupProposal?
    /// The proposal the confirmation shown applies.
    @State private var appliedProposal: VideoSetupProposal?
    /// What the confirmation's apply came to, handled when its sheet is gone.
    @State private var sheetOutcome: CreationGuideApplier.Outcome?
    @State private var message: String?
    /// §5: the shared change's confirmation; accepting it applies.
    @StateObject private var confirmation: SharedChangeConfirmation
    /// The applier the confirmation calls. SwiftUI makes this view again on
    /// every update but keeps the state object from the first time, so the
    /// applier is always read from it, never kept apart: an applier made by
    /// a later init was not the one the confirmation called, and its apply
    /// came to nothing without a word.
    private var sharedApplier: GuideSharedChangeApplier {
        confirmation.applier as! GuideSharedChangeApplier
    }

    init(preset: CreationPreset, plan: PresetPlan, mac: MacProfile, installedPiH3: String?,
         stillImageEntry: H3ModelEntry?, inventory: InstalledInventory?, internalFree: Int64?,
         back: @escaping () -> Void, prepare: @escaping () -> Void,
         model: GenerationViewModel, library: ModelLibrary) {
        self.preset = preset
        self.plan = plan
        self.mac = mac
        self.installedPiH3 = installedPiH3
        self.stillImageEntry = stillImageEntry
        self.inventory = inventory
        self.internalFree = internalFree
        self.back = back
        self.prepare = prepare
        self.model = model
        self.library = library
        _confirmation = StateObject(wrappedValue: SharedChangeConfirmation(applier: GuideSharedChangeApplier(),
                                                                            current: { nil }))
    }

    /// The shared LoRA change the video setup needs, as it is now: pi-H3
    /// turned on (and any other version off), or off for a setup without it.
    private var sharedChange: SharedChangeConfirmation.Shown? {
        guard let video = plan.video, hasTarget else { return nil }
        return SharedChangeConfirmation.current(target: target, inventory: inventory, proposedSteps: video.steps,
                                                piH3: video.piH3)
    }

    private var hasTarget: Bool { target.live === model }

    /// What the main button does.
    private enum Action: Equatable {
        case apply, backToWindow, prepare, checkStorage, noTarget
    }

    private var action: Action {
        let short = plan.short(internalFree: internalFree)
        // Preparing needs no window to apply to: that is asked at the end.
        if preset == .image && !plan.hasEverything { return short ? .checkStorage : .prepare }
        // Video: anything to fetch, import or make goes through screen ③
        // (it checks the space per disk), a cache alone with nothing to
        // download included (2C-3).
        if preset != .image {
            if !plan.guideFetches.isEmpty || VideoPreparation.status != .none || plan.videoModelMissing
                || !plan.cachesToMake.isEmpty || GuideVideoSetup.shared.current != nil { return .prepare }
        }
        if !hasTarget { return .noTarget }
        if short { return .checkStorage }
        if !plan.hasEverything || plan.importsNewModel { return .prepare }
        if preset != .image {
            guard let videoProposal else { return .prepare }
            let sharedEmpty = sharedChange?.diff.sharedIsEmpty ?? true
            return videoProposal.reconcile(VideoSetupState(of: model)) == .nothing && sharedEmpty ? .backToWindow : .apply
        }
        guard let proposal else { return .prepare }
        return proposal.reconcile(ImageSetupState(of: model)) == .nothing ? .backToWindow : .apply
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Image(systemName: preset.symbol)
                    Text(preset.title)
                    if plan.status == .unverified {
                        Text("未確認")
                            .font(.caption.bold())
                            .padding(.horizontal, 6).padding(.vertical, 2)
                            .background(.orange.opacity(0.2), in: Capsule())
                    }
                }
                .font(.callout).foregroundStyle(.secondary)
                Text(preset.makes).font(.title2.bold())
                    .fixedSize(horizontal: false, vertical: true)
                if hasTarget {
                    Label(target.name.map { String(localized: "適用先　「\($0)」") } ?? String(localized: "適用先　この制作画面"),
                          systemImage: "macwindow")
                        .font(.callout).foregroundStyle(.secondary)
                }
            }

            figures

            ForEach(plan.notes, id: \.self) { note in
                Label(note, systemImage: "exclamationmark.circle").font(.callout)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let shared = sharedChange, !shared.diff.sharedIsEmpty {
                GroupBox("ほかの制作画面にも反映される変更") {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(shared.diff.sentences, id: \.self) { Text($0) }
                        ForEach(shared.diff.blocked, id: \.self) { reason in
                            Label(reason, systemImage: "exclamationmark.triangle").foregroundStyle(.red)
                        }
                    }
                    .font(.callout)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(4)
                }
            } else if plan.video?.piH3 == true, model.piH3Adapter == nil {
                Label("追加モデル（pi-H3）を有効にすると、ほかの制作画面にも反映されます。ステップ数などは、この制作画面だけが変わります。",
                      systemImage: "rectangle.on.rectangle")
                    .font(.callout)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if preset == .image, let proposal, proposal.before.imageModelID != proposal.proposed.imageModelID {
                Label("選んだ静止画モデルは、次に開く制作画面でも最初に選ばれます。", systemImage: "rectangle.on.rectangle")
                    .font(.callout)
                    .fixedSize(horizontal: false, vertical: true)
            }

            GroupBox("制作画面で変わる設定") {
                // With no window to apply to, there is no "now" to show.
                ChangeTable(rows: hasTarget ? changes : changes.map {
                    ChangeTable.Row(label: $0.label, current: "—", proposed: $0.proposed)
                })
                .padding(4)
            }

            DisclosureGroup("なぜこの設定？") {
                VStack(alignment: .leading, spacing: 3) {
                    ForEach(plan.settings, id: \.self) { Text($0) }
                    if plan.importsNewModel {
                        Text("手元の部品を組み合わせて、新しいモデルとして取り込みます（同じディスクなら容量は増えません）。")
                            .foregroundStyle(.secondary)
                    }
                    Divider().padding(.vertical, 3)
                    PartList(plan: plan)
                }
                .font(.callout)
                .padding(.top, 4)
            }

            if let message {
                Label(message, systemImage: "exclamationmark.triangle")
                    .font(.callout).foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if let note = actionNote {
                Text(note).font(.footnote).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .trailing)
                    .multilineTextAlignment(.trailing)
                    .fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                Button("戻る", action: back)
                    .keyboardShortcut(.cancelAction)
                Spacer()
                Button(actionTitle, action: perform)
                    .keyboardShortcut(.defaultAction)
                    .disabled(!actionEnabled)
            }
        }
        .onAppear(perform: propose)
        .onChange(of: stillImageEntry) { propose() }
        .onChange(of: plan) { propose() }
        .sheet(isPresented: Binding(get: { confirmation.shown != nil },
                                    set: { if !$0 { confirmation.cancel() } }),
               onDismiss: {
                   guard let outcome = sheetOutcome, let proposal = appliedProposal else { return }
                   sheetOutcome = nil
                   finishVideo(outcome, proposal)
               }) {
            SharedChangeConfirmView(confirmation: confirmation, accept: acceptShared)
        }
        .onChange(of: target.live.map(ObjectIdentifier.init)) { propose() }
    }

    private var actionEnabled: Bool {
        switch action {
        case .apply, .backToWindow: return true
        case .prepare: return true
        case .checkStorage: return preset == .image
        case .noTarget: return !target.waitingForWindow
        }
    }

    private func propose() {
        if preset == .image {
            guard let entry = stillImageEntry else { return }
            proposal = .make(from: ImageSetupState(of: model), entry: entry)
            return
        }
        videoProposal = nil
        guard let video = plan.video, hasTarget, plan.hasEverything, !plan.importsNewModel,
              let id = plan.local.dit else { return }
        if let entry = library.models.first(where: { $0.id == id }) {
            videoProposal = .make(from: VideoSetupState(of: model), video: video, entry: entry, registers: false)
        } else if let job = GuideVideoSetup.shared.record.prepared.first(where: { $0.modelID == id && $0.stage == .done }) {
            videoProposal = .make(from: VideoSetupState(of: model), video: video,
                                  entry: H3ModelEntry(id: job.modelID, name: job.name, path: job.root), registers: true)
        }
    }

    private var actionTitle: String {
        switch action {
        case .apply:
            return target.name.map { String(localized: "「\($0)」に適用") } ?? String(localized: "この制作画面に適用")
        case .backToWindow: return String(localized: "制作画面に戻る")
        case .prepare: return String(localized: "準備内容を確認")
        case .checkStorage: return String(localized: "保存先を確認")
        case .noTarget: return String(localized: "新しい制作画面を開く")
        }
    }

    private var actionNote: String? {
        switch action {
        case .apply, .backToWindow: return nil
        case .prepare, .checkStorage: return nil
        case .noTarget:
            return target.waitingForWindow
                ? String(localized: "制作画面が開くのを待っています…")
                : String(localized: "適用先の制作画面がありません。開いた制作画面が適用先になります（開いただけでは何も変えません）。")
        }
    }

    private func perform() {
        switch action {
        case .backToWindow:
            finish()
            return
        case .prepare, .checkStorage:
            prepare()
            return
        case .noTarget:
            target.awaitNewWindow()
            openWindow(id: mainWindowID)
            return
        case .apply:
            break
        }
        if preset != .image {
            applyVideo()
            return
        }
        guard let proposal else { return }
        show(CreationGuideApplier.applyImage(proposal, target: target))
    }

    private func show(_ outcome: CreationGuideApplier.Outcome) {
        switch outcome {
        case .applied, .nothingToChange:
            finish()
        case .targetGone:
            message = String(localized: "ガイドを開いた制作画面が閉じたか、別のプロジェクトに変わりました。何も変更していません。")
        case .busy:
            message = String(localized: "制作画面で生成や取り込みをしています。終わってから、もう一度押してください。")
        case .revise:
            propose()
            message = String(localized: "制作画面で設定が変わりました。新しい内容を確かめてから、もう一度押してください。")
        case .problem(let reason):
            message = reason
        }
    }

    /// Stage 3: a video setup. With a shared change, the confirmation
    /// comes first and accepting it applies; otherwise it applies now.
    private func applyVideo() {
        guard let proposal = videoProposal, let video = plan.video else { return }
        message = nil
        let target = target, inventory = inventory
        let current = {
            SharedChangeConfirmation.current(target: target, inventory: inventory, proposedSteps: video.steps,
                                             piH3: video.piH3)
        }
        guard let shown = current(), !shown.diff.sharedIsEmpty else {
            finishVideo(CreationGuideApplier.applyVideo(proposal, shared: nil, target: target), proposal)
            return
        }
        sharedApplier.perform = { diff in
            CreationGuideApplier.applyVideo(proposal, shared: diff, target: target)
        }
        appliedProposal = proposal
        confirmation.current = current
        if confirmation.request() == .targetGone {
            message = String(localized: "ガイドを開いた制作画面が閉じたか、別のプロジェクトに変わりました。何も変更していません。")
        }
    }

    private func acceptShared() {
        switch confirmation.accept() {
        case .applied:
            // The guide closes once the confirmation's sheet has gone
            // (a window with a sheet going away does not close).
            sheetOutcome = sharedApplier.takeOutcome()
        case .targetGone:
            message = String(localized: "ガイドを開いた制作画面が閉じたか、別のプロジェクトに変わりました。何も変更していません。")
        default:
            break
        }
    }

    private func finishVideo(_ outcome: CreationGuideApplier.Outcome, _ proposal: VideoSetupProposal) {
        if outcome == .applied, proposal.registers {
            let setup = GuideVideoSetup.shared
            if let job = setup.record.prepared.first(where: { $0.modelID == proposal.entry.id }) { setup.forget(job) }
        }
        show(outcome)
    }

    private func finish() {
        target.bringToFront()
        dismissWindow(id: creationGuideWindowID)
        // A guide window macOS restored at launch is not always closed by
        // that: close it by its own name too.
        DispatchQueue.main.async {
            for window in NSApp.windows where window.isVisible
                && (window.identifier?.rawValue.hasPrefix(creationGuideWindowID) == true
                    || window.frameAutosaveName == creationGuideWindowID) {
                window.close()
            }
        }
    }

    private var figures: some View {
        VStack(alignment: .leading, spacing: 6) {
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 6) {
                GridRow {
                    Text("残りのダウンロード").foregroundStyle(.secondary)
                    if let storage = plan.storage, storage.remainingBytes == nil {
                        Text("確認できません").bold()
                    } else if plan.reusedBytes > 0 {
                        Text("\(guideGigabytes(plan.downloadBytes))（取得済みの\(guideGigabytes(plan.reusedBytes))を使います）")
                            .font(.body.monospacedDigit().bold())
                    } else {
                        Text(guideGigabytes(plan.downloadBytes)).font(.body.monospacedDigit().bold())
                    }
                }
                if plan.internalBytes > 0 {
                    GridRow {
                        Text("高速化用のキャッシュ").foregroundStyle(.secondary)
                        Text("内蔵ディスクに約\(guideGigabytes(plan.internalBytes))を作ります")
                    }
                }
                GridRow {
                    Text("生成時間の目安").foregroundStyle(.secondary)
                    Text(CreationPresetPlanner.measuredTime(preset, on: mac) ?? String(localized: "この条件の実測はまだありません"))
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            if let warning = storageWarning(plan, internalFree: internalFree, long: true) {
                Label(warning, systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.red)
            }
        }
        .font(.callout)
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color(nsColor: .controlBackgroundColor)))
    }

    // MARK: Current → proposed

    private func kindLabel(_ kind: GenerationKind) -> String {
        kind == .image ? String(localized: "静止画") : String(localized: "動画")
    }

    private func imageModelName(_ id: UUID?) -> String {
        library.imageModels.first { $0.id == id }?.name ?? String(localized: "なし")
    }

    private var changes: [ChangeTable.Row] {
        guard let video = plan.video else {
            guard let proposal else {
                return [.init(label: String(localized: "作るもの"), current: kindLabel(model.generationKind),
                              proposed: kindLabel(.image)),
                        .init(label: String(localized: "静止画モデル"), current: imageModelName(library.activeImageModelID),
                              proposed: String(localized: "P-H3-Image（新しく入れる）"))]
            }
            // The rows applying compares with: as the screen opened.
            let before = proposal.before, after = proposal.proposed
            return [
                .init(label: String(localized: "作るもの"), current: kindLabel(before.kind), proposed: kindLabel(after.kind)),
                .init(label: String(localized: "静止画モデル"), current: imageModelName(before.imageModelID),
                      proposed: proposal.entry.name),
                .init(label: String(localized: "テキストエンコーダ"), current: before.encoder.label, proposed: after.encoder.label),
            ]
        }
        let none = String(localized: "なし")
        if let videoProposal { return rows(videoProposal, video) }
        var rows: [ChangeTable.Row] = [
            .init(label: String(localized: "動画モデル"),
                  current: library.activeModel?.name ?? none,
                  proposed: plan.importsNewModel ? String(localized: "新しく取り込むモデル") : (plan.videoModel ?? none)),
            .init(label: String(localized: "テキストエンコーダ"), current: model.textEncoder.label, proposed: video.encoder.label),
            .init(label: String(localized: "追加モデル（pi-H3）"),
                  current: model.piH3Adapter?.name ?? String(localized: "オフ"),
                  proposed: video.piH3 ? (installedPiH3 ?? String(localized: "pi-H3 1.5（2ステップ）")) : String(localized: "オフ")),
            .init(label: String(localized: "生成ステップ数"), current: "\(model.steps)", proposed: "\(video.steps)"),
        ]
        if let speed = video.speed {
            rows.append(.init(label: String(localized: "速度"), current: model.speedMode.label, proposed: speed.label))
        }
        rows.append(.init(label: String(localized: "計算方式"), current: model.computeMode.label, proposed: video.computeMode.label))
        rows.append(.init(label: String(localized: "注意の計算"), current: currentAttention, proposed: attentionLabel(video.attention, video.solStrength)))
        return rows
    }

    /// The rows applying compares with: as the screen opened.
    private func rows(_ proposal: VideoSetupProposal, _ video: VideoProposal) -> [ChangeTable.Row] {
        let before = proposal.before, after = proposal.proposed
        let modelName = library.models.first { $0.id == before.modelID }?.name ?? String(localized: "なし")
        var rows: [ChangeTable.Row] = [
            .init(label: String(localized: "動画モデル"), current: modelName, proposed: proposal.entry.name),
            .init(label: String(localized: "テキストエンコーダ"), current: before.encoder.label, proposed: after.encoder.label),
            .init(label: String(localized: "追加モデル（pi-H3）"),
                  current: model.piH3Adapter?.name ?? String(localized: "オフ"),
                  proposed: video.piH3 ? (installedPiH3 ?? String(localized: "pi-H3 1.5（2ステップ）")) : String(localized: "オフ")),
            .init(label: String(localized: "生成ステップ数"), current: "\(before.steps)", proposed: "\(after.steps)"),
        ]
        if proposal.fields.contains(.speed) {
            rows.append(.init(label: String(localized: "速度"), current: before.speed.label, proposed: after.speed.label))
        }
        rows.append(.init(label: String(localized: "計算方式"), current: before.computeMode.label, proposed: after.computeMode.label))
        rows.append(.init(label: String(localized: "注意の計算"),
                          current: attentionLabel(before.attention, before.attention == .sol ? before.solStrength : nil),
                          proposed: attentionLabel(after.attention, after.attention == .sol ? after.solStrength : nil)))
        return rows
    }

    private var currentAttention: String {
        attentionLabel(model.solAttention ? .sol : model.fastAttention ? .fast : .standard,
                       model.solAttention ? model.solStrength : nil)
    }

    private func attentionLabel(_ method: AttentionMethod, _ strength: SolStrength?) -> String {
        guard method == .sol, let strength else { return method.label }
        return method.label + "・" + strength.label
    }
}

private struct ChangeTable: View {
    struct Row: Identifiable {
        var label: String
        var current: String
        var proposed: String
        var id: String { label }
        var changes: Bool { current != proposed }
    }

    let rows: [Row]

    var body: some View {
        Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 10, verticalSpacing: 5) {
            GridRow {
                Text("")
                Text("いま").foregroundStyle(.secondary)
                Text("")
                Text("この設定").foregroundStyle(.secondary)
            }
            .font(.caption)
            ForEach(rows) { row in
                GridRow {
                    Text(row.label).foregroundStyle(.secondary)
                    Text(row.current)
                    Image(systemName: "arrow.right").foregroundStyle(row.changes ? .primary : .tertiary)
                    Text(row.proposed).fontWeight(row.changes ? .semibold : .regular)
                        .foregroundStyle(row.changes ? Color.accentColor : .primary)
                }
            }
        }
        .font(.callout)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
