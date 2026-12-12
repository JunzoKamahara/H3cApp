import Foundation
import H3Engine

// 制作設定ガイド, stage 3: applying a video setup to the window the guide
// was opened from. Everything is checked again at the press, the model's
// engine is made before anything changes, and then the model (registered
// under the id its cache was made for, when the guide prepared it), the
// shared LoRA list the user accepted and the window's own settings change
// together. Other windows keep their steps and their model selection.

/// The settings a video setup changes in the creation window.
struct VideoSetupState: Equatable {
    var kind: GenerationKind
    var modelID: UUID?
    var encoder: TextEncoderChoice
    var steps: Int
    var speed: SpeedMode
    var computeMode: ComputeMode
    var attention: AttentionMethod
    var solStrength: SolStrength
}

extension VideoSetupState {
    @MainActor init(of model: GenerationViewModel) {
        self.init(kind: model.generationKind, modelID: model.library.activeModelID, encoder: model.textEncoder,
                  steps: model.steps, speed: model.speedMode, computeMode: model.computeMode,
                  attention: model.attentionMethod, solStrength: model.solStrength)
    }
}

/// What screen ② showed for a video setup: the settings then, the ones
/// proposed, and the model they use.
struct VideoSetupProposal: Equatable {
    enum Field: Hashable, CaseIterable {
        case kind, model, encoder, steps, speed, computeMode, attention, solStrength
    }

    enum Reconciled: Equatable {
        case nothing
        case apply(Set<Field>)
        case revise(Set<Field>)
    }

    var before: VideoSetupState
    var proposed: VideoSetupState
    /// The video model: registered, or the one the guide prepared.
    var entry: H3ModelEntry
    /// The guide prepared it and has not registered it: applying registers
    /// it under entry.id, the id its cache was made for.
    var registers: Bool
    /// The fields the setup sets (the speed only when it gives one, the
    /// Sol-Attn strength only with Sol-Attn).
    var fields: Set<Field>

    static func make(from now: VideoSetupState, video: VideoProposal, entry: H3ModelEntry,
                     registers: Bool) -> VideoSetupProposal {
        var proposed = now
        proposed.kind = .video
        proposed.modelID = entry.id
        proposed.encoder = video.encoder
        proposed.steps = video.steps
        proposed.computeMode = video.computeMode
        proposed.attention = video.attention
        var fields: Set<Field> = [.kind, .model, .encoder, .steps, .computeMode, .attention]
        if let speed = video.speed {
            proposed.speed = speed
            fields.insert(.speed)
        }
        if video.attention == .sol, let strength = video.solStrength {
            proposed.solStrength = strength
            fields.insert(.solStrength)
        }
        return VideoSetupProposal(before: now, proposed: proposed, entry: entry, registers: registers, fields: fields)
    }

    private static func value(_ field: Field, _ state: VideoSetupState) -> AnyHashable {
        switch field {
        case .kind: return state.kind
        case .model: return state.modelID
        case .encoder: return state.encoder
        case .steps: return state.steps
        case .speed: return state.speed
        case .computeMode: return state.computeMode
        case .attention: return state.attention
        case .solStrength: return state.solStrength
        }
    }

    /// The settings now, against what screen ② showed: a field already as
    /// proposed drops out; one changed to a third value since (edited in
    /// the window meanwhile) is not overwritten, screen ② shows it again.
    func reconcile(_ now: VideoSetupState) -> Reconciled {
        var change = Set<Field>(), revised = Set<Field>()
        for field in fields {
            let value = Self.value(field, now)
            if value == Self.value(field, proposed) { continue }
            if value == Self.value(field, before) { change.insert(field) } else { revised.insert(field) }
        }
        if !revised.isEmpty { return .revise(revised) }
        return change.isEmpty ? .nothing : .apply(change)
    }
}

extension CreationGuideApplier {
    /// Why the setup's model, encoder or cache cannot be used now, if it
    /// cannot (asked of the proposal's model, not the window's).
    static func videoProblem(_ proposal: VideoSetupProposal, library: ModelLibrary) -> String? {
        let entry = proposal.entry
        let fm = FileManager.default
        if proposal.registers {
            if let listed = library.models.first(where: { $0.id == entry.id }) {
                // Registered meanwhile (in another window): the same folder only.
                if ModelLibrary.folderIdentity(listed.path) != ModelLibrary.folderIdentity(entry.path) {
                    return String(localized: "準備したモデル「\(entry.name)」と同じIDのモデルが、別の場所で登録されています。ガイドを開き直してください。")
                }
            } else if let other = library.models.first(where: {
                ModelLibrary.folderIdentity($0.path) == ModelLibrary.folderIdentity(entry.path)
            }) {
                return String(localized: "準備したモデルのフォルダは「\(other.name)」として登録されています。ガイドを開き直してください。")
            }
            guard fm.fileExists(atPath: entry.path + "/" + ModelImportManifest.fileName) else {
                return String(localized: "準備したモデル「\(entry.name)」が見つかりません（\(entry.path)）。保存先のディスクがつながっているか確かめてください。")
            }
        } else {
            guard let listed = library.models.first(where: { $0.id == entry.id }), listed.path == entry.path,
                  fm.fileExists(atPath: entry.path) else {
                return String(localized: "動画モデル「\(entry.name)」が見つかりません。モデル管理で確かめてください。")
            }
        }
        if !proposal.proposed.encoder.isReady {
            return String(localized: "テキストエンコーダ「\(proposal.proposed.encoder.label)」の準備ができていません。ガイドの準備内容を確かめてください。")
        }
        if proposal.fields.contains(.computeMode), proposal.proposed.computeMode == .attentionCache {
            let cache = modelCacheDirectory(path: entry.path, id: entry.id) + "/dit_int8_v2.cache"
            if ModelDetail.fileSize(cache) <= 0 {
                return String(localized: "「\(entry.name)」のint8キャッシュがありません。ガイドの準備内容を確かめてください。")
            }
        }
        return nil
    }

    /// The shared list as it is now, against what the change was worked
    /// out from: anything else changed means it is shown again.
    static func sharedListUnchanged(_ diff: SharedChangeDiff, library: ModelLibrary) -> Bool {
        library.loras.map(\.id) == diff.before.compactMap(\.entryID)
            && library.loras.map(\.enabled) == diff.before.map(\.enabled)
    }

    /// Applies a video setup to the guide's target, all of it or nothing.
    /// `shared` is the change the user accepted, when there is one.
    /// Makes the model's engine (which reads it) and returns how to switch
    /// the window to it; throws when the model cannot be read.
    typealias ModelSwitch = @MainActor (GenerationViewModel, H3ModelEntry) throws -> () -> Void

    nonisolated static let loadModel: ModelSwitch = { model, entry in
        let engine = try H3Engine(modelDirectory: entry.path)
        return { model.switchModel(to: entry.id, loaded: engine) }
    }

    static func applyVideo(_ proposal: VideoSetupProposal, shared: SharedChangeDiff?, target: CreationGuideTarget,
                           switchModel: ModelSwitch = loadModel) -> Outcome {
        guard let model = target.live else { return .targetGone }
        if busy(model) { return .busy }
        var fields: Set<VideoSetupProposal.Field>
        switch proposal.reconcile(VideoSetupState(of: model)) {
        case .revise: return .revise
        case .nothing: fields = []
        case .apply(let changed): fields = changed
        }
        let library = model.library
        let sharedChanges = shared.map { !$0.sharedIsEmpty } ?? false
        if let shared, sharedChanges {
            if !shared.blocked.isEmpty { return .problem(shared.blocked.joined(separator: "\n")) }
            if !sharedListUnchanged(shared, library: library) { return .revise }
            if let path = shared.addedPath, PiH3Release.fileSize(path) == nil {
                return .problem(String(localized: "pi-H3のファイルが見つかりません（\(path)）。ガイドの準備内容を確かめてください。"))
            }
        }
        if fields.isEmpty && !sharedChanges { return .nothingToChange }
        if let problem = videoProblem(proposal, library: library) { return .problem(problem) }

        // The model's engine before anything changes: a model that cannot
        // be read leaves the window, the list and the other windows as they were.
        let entry = proposal.entry
        var switchTo: (() -> Void)?
        if fields.contains(.model) {
            do {
                switchTo = try switchModel(model, entry)
            } catch {
                return .problem(String(localized: "動画モデル「\(entry.name)」を読み込めませんでした（\(error.localizedDescription)）。何も変更していません。"))
            }
        }

        if proposal.registers, !library.models.contains(where: { $0.id == entry.id }) {
            ModelLibrary.heldFromOpenWindows[entry.id] = Date()
            library.addModel(path: entry.path, name: entry.name, id: entry.id)
        }
        if let shared, sharedChanges { applyShared(shared, library: library, for: model) }
        switchTo?()
        let proposed = proposal.proposed
        if fields.contains(.kind) { model.generationKind = .video }
        if fields.contains(.encoder) { model.textEncoder = proposed.encoder }
        if fields.contains(.speed) { model.speedMode = proposed.speed }
        if fields.contains(.computeMode) { model.computeMode = proposed.computeMode }
        if fields.contains(.attention) { model.attentionMethod = proposed.attention }
        if fields.contains(.solStrength) { model.solStrength = proposed.solStrength }
        // Last: switching the model or the LoRA list may have moved them.
        model.steps = proposed.steps
        return .applied
    }

    /// The accepted list: the adapter registered when it is new, then
    /// exactly the entries the change leaves on. The other windows keep
    /// their steps (the confirmation named those that need another count).
    private static func applyShared(_ diff: SharedChangeDiff, library: ModelLibrary, for model: GenerationViewModel) {
        GenerationViewModel.guideSharedChange = (ObjectIdentifier(model), Date().addingTimeInterval(2))
        var enabled = Set(diff.after.filter(\.enabled).compactMap(\.entryID))
        if let path = diff.addedPath {
            enabled.insert(library.addLoRA(path: path))
        }
        library.setEnabledLoRAs(enabled)
    }
}
