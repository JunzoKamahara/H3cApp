import AppKit
import Combine
import SwiftUI

// 制作設定ガイド: which creation window a setup goes to, and applying it.
// The still-image setup applies straight from screen ②; video setups and
// anything to prepare come later (screen ③).

/// The creation window the guide was opened from, and the project open in
/// it then. A later window, or another project opened in the same window,
/// is not it: the guide then says so rather than picking another.
@MainActor
final class CreationGuideTarget: ObservableObject {
    static let shared = CreationGuideTarget()

    /// The window session showing a model (AppModels'; a test's own).
    private let sessionOf: @MainActor (GenerationViewModel) -> UUID?

    init(sessionOf: (@MainActor (GenerationViewModel) -> UUID?)? = nil) {
        self.sessionOf = sessionOf ?? { AppModels.shared.session(of: $0) }
    }

    /// The window and opening a target was captured at, against now.
    struct Key: Equatable {
        let session: UUID
        let projectOpenID: UUID?
    }

    /// The same window session showing the same opening of a project:
    /// not another window (B in front of A), not A closed, not the same
    /// file closed and opened again.
    nonisolated static func matches(_ captured: Key, now: Key?) -> Bool { captured == now }

    struct Target {
        weak var model: GenerationViewModel?
        let session: UUID
        let projectOpenID: UUID?
        let projectName: String?
    }

    @Published private(set) var target: Target?
    /// New each time the guide is chosen from the menu: it starts again
    /// from screen ① and reads the Mac's models again.
    @Published private(set) var opening = UUID()

    /// Opened by itself at launch: 「あとで」 closes it.
    @Published private(set) var openedAtLaunch = false

    func open(from model: GenerationViewModel?, atLaunch: Bool = false) {
        capture(model)
        openedAtLaunch = atLaunch
        opening = UUID()
    }

    /// From the menu: the frontmost creation window, when there is one.
    /// With none in front (the guide itself is), the earlier target stays.
    func capture(_ model: GenerationViewModel?) {
        guard let model, let session = sessionOf(model) else { return }
        awaitingWindow = nil
        waitingForWindow = false
        target = Target(model: model, session: session, projectOpenID: model.project?.openID,
                        projectName: model.project?.name)
    }

    /// The target's model while the same window shows the same project.
    var live: GenerationViewModel? {
        guard let target, let model = target.model else { return nil }
        let now = sessionOf(model).map { Key(session: $0, projectOpenID: model.project?.openID) }
        guard Self.matches(Key(session: target.session, projectOpenID: target.projectOpenID), now: now) else { return nil }
        return model
    }

    // MARK: A new window, when the target is gone

    /// 新しい制作画面を開く: the next window opened becomes the target once
    /// its project is open (a blank draft, an untitled project). Nothing
    /// is applied to it until the user presses the button again.
    @Published private(set) var waitingForWindow = false
    private var awaitingWindow: AnyCancellable?

    func awaitNewWindow() {
        waitingForWindow = true
    }

    /// From AppModels when a window takes a model.
    func windowOpened(_ model: GenerationViewModel) {
        guard waitingForWindow else { return }
        waitingForWindow = false
        awaitingWindow = model.$project
            .compactMap { $0 }
            .first()
            .receive(on: DispatchQueue.main)
            .sink { [weak self, weak model] _ in
                MainActor.assumeIsolated {
                    guard let self, let model else { return }
                    self.capture(model)
                }
            }
    }

    /// What the guide calls it: the project's name, or 「この制作画面」.
    var name: String? {
        guard live != nil else { return nil }
        return target?.projectName
    }

    func bringToFront() {
        guard let model = live else { return }
        AppModels.shared.window(of: model)?.makeKeyAndOrderFront(nil)
    }
}

/// The settings the still-image setup changes.
struct ImageSetupState: Equatable {
    var kind: GenerationKind
    var imageModelID: UUID?
    var encoder: TextEncoderChoice

    @MainActor init(of model: GenerationViewModel) {
        kind = model.generationKind
        imageModelID = model.library.activeImageModelID
        encoder = model.imageTextEncoder
    }

    init(kind: GenerationKind, imageModelID: UUID?, encoder: TextEncoderChoice) {
        self.kind = kind
        self.imageModelID = imageModelID
        self.encoder = encoder
    }
}

/// What screen ② showed: the settings then, and the ones proposed.
struct ImageSetupProposal: Equatable {
    enum Field: Hashable { case kind, imageModel, encoder }

    enum Reconciled: Equatable {
        /// Already as proposed: nothing to change.
        case nothing
        /// Change these (each still as screen ② showed it).
        case apply(Set<Field>)
        /// Something changed meanwhile to a third value: show screen ② again.
        case revise(Set<Field>)
    }

    var before: ImageSetupState
    var proposed: ImageSetupState
    /// The P-H3-Image entry proposed, checked again before applying.
    var entry: H3ModelEntry

    /// P-H3-Image reads the standard text encoder only.
    static func make(from now: ImageSetupState, entry: H3ModelEntry) -> ImageSetupProposal {
        ImageSetupProposal(before: now,
                           proposed: ImageSetupState(kind: .image, imageModelID: entry.id, encoder: .standard),
                           entry: entry)
    }

    /// The settings as they are now, against what screen ② showed: a field
    /// already as proposed drops out; one changed to something else since
    /// (edited in the window meanwhile) is not overwritten.
    func reconcile(_ now: ImageSetupState) -> Reconciled {
        var change = Set<Field>(), revised = Set<Field>()
        func check<T: Equatable>(_ field: Field, _ path: KeyPath<ImageSetupState, T>) {
            if now[keyPath: path] == proposed[keyPath: path] { return }
            if now[keyPath: path] == before[keyPath: path] { change.insert(field) } else { revised.insert(field) }
        }
        check(.kind, \.kind)
        check(.imageModel, \.imageModelID)
        check(.encoder, \.encoder)
        if !revised.isEmpty { return .revise(revised) }
        return change.isEmpty ? .nothing : .apply(change)
    }
}

@MainActor
enum CreationGuideApplier {
    enum Outcome: Equatable {
        case applied
        case nothingToChange
        /// The window closed or opened another project.
        case targetGone
        /// It is generating or importing: try again when it is done.
        case busy
        /// The settings changed meanwhile: screen ② shows them again.
        case revise
        /// The model cannot be used now; the reason, for the guide.
        case problem(String)
    }

    /// Why the window cannot take new settings now, if it cannot.
    static func busy(_ model: GenerationViewModel) -> Bool {
        model.isGenerating || model.isUpscalingVideo || model.isJoiningChain || model.isImportingImages
            || model.isImportingVideo || model.isExportingJoined
    }

    /// Why the proposed P-H3-Image cannot be used now, if it cannot: gone
    /// from the list, moved, not installed whole, or its text encoder
    /// unreadable (asked of this entry, not the window's current choice).
    static func imageProblem(_ entry: H3ModelEntry, in model: GenerationViewModel) -> String? {
        guard let listed = model.library.imageModels.first(where: { $0.id == entry.id }), listed.path == entry.path,
              H3ImageModel.installed(at: listed.path)?.kind == .ph3 else {
            return String(localized: "静止画モデル「\(entry.name)」が見つかりません。モデル管理で確かめてください。")
        }
        return GenerationViewModel.imageTextEncoderProblem(model: listed.path, name: listed.name,
                                                           videoModelPaths: model.videoModelPaths)
    }

    /// What applying does, from what was checked, in this order: the
    /// target first (nothing goes to another window), then a running job
    /// (wait, change nothing), then the settings, then the model's files.
    nonisolated static func decide(targetLive: Bool, busy: Bool, reconciled: ImageSetupProposal.Reconciled,
                       problem: () -> String?) -> (outcome: Outcome, fields: Set<ImageSetupProposal.Field>) {
        guard targetLive else { return (.targetGone, []) }
        if busy { return (.busy, []) }
        switch reconciled {
        case .nothing: return (.nothingToChange, [])
        case .revise: return (.revise, [])
        case .apply(let fields):
            if let problem = problem() { return (.problem(problem), []) }
            return (.applied, fields)
        }
    }

    /// Applies the still-image setup to the guide's target, after checking
    /// it all again. Only the kind, the image model and its text encoder
    /// change: prompts, references and the video side stay as they are.
    static func applyImage(_ proposal: ImageSetupProposal, target: CreationGuideTarget) -> Outcome {
        guard let model = target.live else { return .targetGone }
        let (outcome, fields) = decide(targetLive: true, busy: busy(model),
                                       reconciled: proposal.reconcile(ImageSetupState(of: model)),
                                       problem: { imageProblem(proposal.entry, in: model) })
        guard outcome == .applied else { return outcome }
        if fields.contains(.imageModel) { model.library.selectImageModel(id: proposal.entry.id) }
        if fields.contains(.encoder) { model.imageTextEncoder = proposal.proposed.encoder }
        if fields.contains(.kind) { model.generationKind = .image }
        return .applied
    }
}
