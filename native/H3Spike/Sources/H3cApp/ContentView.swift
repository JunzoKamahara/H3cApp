import SwiftUI

// The preview fills the window; the composer (作り方, prompt, shape / size /
// length, generate) floats in front of it at the bottom centre and can be
// dragged elsewhere or collapsed. 詳細設定 is a separate dialog. Each window
// has its own state (see AppModels): a new window starts like a fresh launch,
// from the preset used last, unless it picks up the primary model.
struct ContentView: View {
    @ObservedObject var viewModel: GenerationViewModel
    @Environment(\.openWindow) private var openWindow
    /// False when this window picks up the primary model where its last
    /// window left it.
    let fresh: Bool
    @State private var composerOffset: CGSize = .zero
    @State private var composerCollapsed = false
    @State private var presetName = ""
    /// This creation window, for its floating プロジェクトの動画 panel.
    @State private var hostWindow: NSWindow?
    @AppStorage("h3c-app.projectPanelWidth") private var projectPanelWidth = 380.0
    @State private var showingModelManager = false
    /// The window's content height, for 詳細設定's sheet: it must fit the
    /// window or its 閉じる and 既定に戻す buttons fall outside it.
    @State private var windowHeight: CGFloat = 0
    /// The section モデル管理 opens at when POST /api/window/show asks for one.
    @State private var modelManagerSection: String?
    @State private var showingDownloadWizard = false
    /// POST /api/window/show's "section" for the download wizard: a light
    /// text encoder to open it with, 32B left out (for a script that
    /// photographs it); nil otherwise.
    @State private var downloadWizardLight: TextEncoderChoice?
    // The download wizard and the guide open by themselves at most once
    // per launch, in one window (LaunchOffers): not on every relaunch
    // attempt via "もう一度試す", nor again after they are dismissed.

    /// モデル管理, as its own property: the body's chain of modifiers is as
    /// long as the type checker takes.
    private var modelManagerSheet: some View {
        ModelManagerView(library: viewModel.library, tutorial: viewModel.tutorial,
                         onActiveModelChange: { id in viewModel.switchModel(to: id) },
                         onModelFolderChanged: { GenerationViewModel.forgetModelFolderAnswersEverywhere() },
                         isGenerating: viewModel.isGenerating,
                         lorasUnused: !viewModel.modelFamily.can(.lora),
                         startingSection: modelManagerSection)
    }

    /// POST /api/window/show: the sheets this view owns.
    private func installPanelHook() {
        let manager = $showingModelManager
        let managerSection = $modelManagerSection
        let download = $showingDownloadWizard
        let downloadLight = $downloadWizardLight
        let model = viewModel
        model.showPanel = { [weak model] panel, section in
            guard let model else { return }
            if panel == .advancedSettings {
                // 詳細設定's tab (AdvancedSettingsTab), read by its @AppStorage.
                if let section, AdvancedSettingsTab(rawValue: section) != nil {
                    UserDefaults.standard.set(section, forKey: AdvancedSettingsTab.defaultsKey)
                }
            } else {
                managerSection.wrappedValue = section
            }
            model.showingAdvancedSettings = panel == .advancedSettings
            manager.wrappedValue = panel == .modelManager
            downloadLight.wrappedValue = panel == .modelDownload
                ? section.flatMap(TextEncoderChoice.init(rawValue:)).flatMap { $0 == .standard ? nil : $0 } : nil
            download.wrappedValue = panel == .modelDownload
            model.textEncoderSetupShown = panel == .textEncoderSetup
                ? TextEncoderChoice(rawValue: section ?? "") ?? .qwen3vl4b : nil
        }
    }

    private func syncProjectPanel() {
        ProjectPanelWindow.sync(viewModel, parent: hostWindow)
    }

    var body: some View {
        HStack(spacing: 0) {
        if viewModel.projectPanel == .docked, viewModel.project != nil {
            DockedProjectPanel(viewModel: viewModel)
        }
        GeometryReader { geometry in
            ZStack(alignment: .bottom) {
                PreviewPane(viewModel: viewModel,
                            bottomInset: composerCollapsed ? 60 : 260)

                CreationFormView(
                    viewModel: viewModel, library: viewModel.library,
                    showingModelManager: $showingModelManager,
                    offset: $composerOffset, isCollapsed: $composerCollapsed,
                    bounds: geometry.size
                )
                .offset(composerOffset)
                .onHover { viewModel.isPointerOverComposer = $0 }
                .padding(.bottom, 20)
            }
            .onAppear { windowHeight = geometry.size.height }
            .onChange(of: geometry.size.height) { _, height in windowHeight = height }
            .background {
                // ⌘, opens this window's 詳細設定 - a key only, with no menu
                // item, and working while the prompt panel is folded away
                // with its 詳細設定 button.
                Button("詳細設定を開く") { viewModel.showingAdvancedSettings = true }
                    .keyboardShortcut(",", modifiers: .command)
                    .opacity(0)
                    .accessibilityHidden(true)
            }
            .sheet(item: $viewModel.pendingVideoImport) { pending in
                ImportVideoSheet(viewModel: viewModel, pending: pending)
            }
            .background {
                // 動画ファイルを2倍に拡大… (a second sheet, on its own view).
                Color.clear.sheet(item: $viewModel.pendingUpscale) { pending in
                    UpscaleSheet(viewModel: viewModel, pending: pending) { viewModel.pendingUpscale = nil }
                }
                // 高解像度化… of a project image.
                Color.clear.sheet(item: $viewModel.pendingImageUpscale) { image in
                    ImageUpscaleSheet(viewModel: viewModel, image: image) { viewModel.pendingImageUpscale = nil }
                }
            }
            .overlay(alignment: .top) {
                // 動画ファイルの続きを作る: converting takes a little while.
                if viewModel.isImportingVideo || viewModel.isUpscalingVideo {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        if viewModel.isImportingVideo {
                            Text("動画を取り込んでいます（\(viewModel.importingVideoName)）…").font(.callout)
                        } else if viewModel.upscalingIsImage {
                            Text("画像を\(viewModel.upscalingFactor.label)に拡大しています（\(viewModel.upscalingVideoName)、\(Int((viewModel.upscaleProgress * 100).rounded()))%）…")
                                .font(.callout)
                                .monospacedDigit()
                            Button("中止") { viewModel.cancelUpscale() }
                                .controlSize(.small)
                        } else {
                            Text("動画を\(viewModel.upscalingFactor.label)に拡大しています（\(viewModel.upscalingVideoName)、\(Int((viewModel.upscaleProgress * 100).rounded()))%）…")
                                .font(.callout)
                                .monospacedDigit()
                            Button("中止") { viewModel.cancelUpscale() }
                                .controlSize(.small)
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(.regularMaterial, in: Capsule())
                    .padding(.top, 12)
                }
            }
        }
        }
        .background { WindowReader { window in if hostWindow !== window { hostWindow = window } } }
        .onChange(of: viewModel.projectPanel) { _, _ in syncProjectPanel() }
        .onChange(of: viewModel.projectPanelCollapsed) { _, _ in syncProjectPanel() }
        .onChange(of: viewModel.project == nil) { _, _ in syncProjectPanel() }
        .onDisappear { ProjectPanelWindow.close(viewModel) }
        .overlay(alignment: .top) { TutorialCard(controller: viewModel.tutorial) }
        .onReceive(viewModel.tutorial.$expandComposerRequest.dropFirst()) { _ in
            withAnimation(.easeInOut(duration: 0.15)) { composerCollapsed = false }
        }
        .task {
            let model = viewModel
            let modelManager = $showingModelManager
            // What the panel was making before a tour's step switched it.
            // A tour of the image side does not leave someone who was
            // making videos - a new user, above all - on the image side.
            var kindBeforeTour: GenerationKind?
            model.tutorial.reveal = { [weak model] what in
                guard let model, !model.isGenerating else { return }
                switch what {
                case .imageSide:
                    if kindBeforeTour == nil { kindBeforeTour = model.generationKind }
                    model.generationKind = .image
                case .videoFromImage:
                    if kindBeforeTour == nil { kindBeforeTour = model.generationKind }
                    model.generationKind = .video
                    model.creationMethod = .image
                case .projectList:
                    if model.project != nil { model.showingProjectVideos = true }
                case .advancedSettings:
                    model.showingAdvancedSettings = true
                case .modelManager:
                    modelManager.wrappedValue = true
                }
            }
            model.tutorial.restore = { [weak model] in
                guard let kind = kindBeforeTour else { return }
                kindBeforeTour = nil
                if let model, !model.isGenerating { model.generationKind = kind }
            }
            installPanelHook()
            // After the window has settled, and not over the model download
            // that a first launch opens.
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            while showingDownloadWizard || showingModelManager {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
            viewModel.tutorial.startPendingIfAny(
                isNewUser: viewModel.library.models.isEmpty && ProjectStore.shared.recents.isEmpty)
        }
        .frame(minWidth: 760 + DockedProjectPanel.occupied(by: viewModel, width: projectPanelWidth), minHeight: 600)
        // Once a generation starts (button, Return, ⌘Return or the HTTP
        // API), get the composer out of the way of the preview.
        .onChange(of: viewModel.isGenerating) { generating in
            if generating { withAnimation(.easeInOut(duration: 0.15)) { composerCollapsed = true } }
        }
        .alert("プリセットとして保存", isPresented: Binding(
            get: { viewModel.presetPendingName != nil },
            set: { if !$0 { viewModel.presetPendingName = nil } }
        )) {
            TextField("名前", text: $presetName)
            Button("保存") {
                if let preset = viewModel.presetPendingName {
                    viewModel.savePreset(preset, named: presetName)
                }
                presetName = ""
                viewModel.presetPendingName = nil
            }
            Button("キャンセル", role: .cancel) {
                presetName = ""
                viewModel.presetPendingName = nil
            }
        } message: {
            Text("形・大きさ・長さと詳細設定を保存します（プロンプトは含みません）。同じ名前のプリセットは上書きされます。")
        }
        .sheet(isPresented: $viewModel.showingAdvancedSettings) {
            AdvancedSettingsView(
                viewModel: viewModel, library: viewModel.library,
                showingModelManager: $showingModelManager,
                windowHeight: windowHeight
            )
        }
        // The window title (WindowGroup in H3cApp.swift) already names the
        // app; a toolbar title next to it showed the name twice.
        .toolbar {
            ToolbarItem(placement: .navigation) {
                ProjectMenu(viewModel: viewModel)
                    .tutorialAnchor(.projectMenu, viewModel.tutorial)
            }
            ToolbarItem(placement: .automatic) {
                Button {
                    showingModelManager = true
                } label: {
                    Label("モデル管理", systemImage: "square.stack.3d.up")
                }
            }
            ToolbarItem(placement: .automatic) {
                EngineStatusButton(
                    viewModel: viewModel, library: viewModel.library,
                    showingModelManager: $showingModelManager
                )
            }
        }
        .navigationTitle(viewModel.project.map { "\($0.name) — H3cApp" } ?? "H3cApp")
        .sheet(isPresented: $viewModel.showingNewProject) {
            NewProjectSheet(viewModel: viewModel, isPresented: $viewModel.showingNewProject)
        }
        .sheet(isPresented: $viewModel.showingSaveAsProject) {
            NewProjectSheet(viewModel: viewModel, isPresented: $viewModel.showingSaveAsProject, savingAs: true)
        }
        .sheet(isPresented: $viewModel.showingBatchProject) {
            BatchProjectSheet(viewModel: viewModel, store: ProjectStore.shared,
                              isPresented: $viewModel.showingBatchProject)
        }
        .alert("プロジェクト", isPresented: Binding(
            get: { viewModel.projectMessage != nil && !viewModel.showingNewProject
                && !viewModel.showingBatchProject && !viewModel.showingSaveAsProject },
            set: { if !$0 { viewModel.projectMessage = nil } }
        )) {
            if let file = viewModel.projectMessageFile {
                Button("Finderで表示") {
                    NSWorkspace.shared.activateFileViewerSelecting([file])
                    viewModel.projectMessage = nil
                }
            }
            Button("OK") { viewModel.projectMessage = nil }
        } message: {
            Text(viewModel.projectMessage ?? "")
        }
        .sheet(isPresented: $showingModelManager) { modelManagerSheet }
        .sheet(item: $viewModel.textEncoderSetupShown) { choice in
            TextEncoderSetupView(choice: choice) { viewModel.textEncoderSetupShown = nil }
        }
        .sheet(isPresented: $showingDownloadWizard, onDismiss: { downloadWizardLight = nil }) {
            ModelDownloadWizardView(
                suggestedDestination: viewModel.library.activeModel?.path ?? defaultH3ModelDownloadPath,
                onCompleted: { path, chosenByUser in
                    if let id = viewModel.library.activeModelID {
                        viewModel.library.setModelPath(id: id, path: path, chosenByUser: chosenByUser)
                        viewModel.switchModel(to: id)
                    } else {
                        viewModel.library.addModel(path: path)
                        if let newID = viewModel.library.activeModelID { viewModel.switchModel(to: newID) }
                    }
                    showingDownloadWizard = false
                },
                onCancelled: { showingDownloadWizard = false },
                library: viewModel.library,
                onImported: { path, use in
                    viewModel.library.addModel(path: path)
                    if use || viewModel.library.models.count == 1,
                       let entry = viewModel.library.models.first(where: { $0.path == path }) {
                        viewModel.switchModel(to: entry.id)
                    }
                    showingDownloadWizard = false
                },
                onTextEncoderChosen: { viewModel.textEncoder = $0 },
                startingLight: downloadWizardLight
            )
        }
        .focusedSceneObject(viewModel)
        .onAppear {
            let store = ProjectStore.shared
            if fresh { viewModel.loadModel() }
            if let action = store.pendingAction {
                // Opened from the menu bar's プロジェクト menu with no window.
                store.pendingAction = nil
                store.didReopenAtLaunch = true
                if fresh { viewModel.startBlankDraft() }
                switch action {
                case .new: viewModel.showingNewProject = true
                case .choose: DispatchQueue.main.async { viewModel.chooseAndOpenProject() }
                case .open(let url): viewModel.openProject(at: url)
                }
            } else if fresh && !viewModel.reopenLastProjectIfAny() {
                // The first window reopens the project open at the last
                // quit; otherwise the form starts blank on the default preset.
                viewModel.startBlankDraft()
            } else if !fresh && viewModel.project == nil && !viewModel.isGenerating {
                // The primary model again, its last window closed (which
                // closed its project): a new window still starts blank.
                viewModel.startBlankDraft()
            }
            // Every window has a project: without one of its own it starts
            // a 無題のプロジェクト (a project chosen above replaces it, and
            // an empty one goes when it does).
            if !viewModel.isGenerating { viewModel.startUntitledProject() }
            let library = viewModel.library
            let offer = LaunchOffers.shared.firstWindow(
                videoModels: library.models.count, imageModels: library.imageModels.count,
                opensGuideAtLaunch: UserDefaults.standard.bool(forKey: LaunchOffer.opensGuideKey))
            if case .guide = offer {
                // Once the window is up, so the guide's target is this window.
                DispatchQueue.main.async {
                    CreationGuideTarget.shared.open(from: viewModel, atLaunch: true)
                    openWindow(id: creationGuideWindowID)
                }
            }
        }
        // initial: the engine can already have failed (no model registered)
        // before this window's first frame.
        .onChange(of: viewModel.engineState, initial: true) { _, newValue in
            if case .failed = newValue,
               LaunchOffers.shared.downloadWizard(videoModels: viewModel.library.models.count, engineFailed: true) {
                showingDownloadWizard = true
            }
        }
    }
}

/// Calls `onClose` when the window holding this view is about to close.
struct WindowCloseObserver: NSViewRepresentable {
    /// The window the view went into.
    var onWindow: ((NSWindow) -> Void)? = nil
    let onClose: () -> Void

    func makeNSView(context: Context) -> ObserverView {
        let view = ObserverView()
        view.onWindow = onWindow
        view.onClose = onClose
        return view
    }

    func updateNSView(_ nsView: ObserverView, context: Context) {
        nsView.onWindow = onWindow
        nsView.onClose = onClose
    }

    final class ObserverView: NSView {
        var onWindow: ((NSWindow) -> Void)?
        var onClose: (() -> Void)?
        private var token: NSObjectProtocol?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            if let token { NotificationCenter.default.removeObserver(token) }
            token = nil
            guard let window else { return }
            onWindow?(window)
            token = NotificationCenter.default.addObserver(
                forName: NSWindow.willCloseNotification, object: window, queue: .main
            ) { [weak self] _ in
                MainActor.assumeIsolated { self?.onClose?() }
            }
        }

        deinit {
            if let token { NotificationCenter.default.removeObserver(token) }
        }
    }
}

/// In full screen, hides the window's toolbar (project menu and title) so
/// the preview takes the whole screen; moving the pointer to the top edge
/// shows it. SwiftUI's own setting: the app's presentation options
/// (autoHideToolbar) didn't hide SwiftUI's toolbar.
struct FullScreenToolbarAutoHide: ViewModifier {
    func body(content: Content) -> some View {
        content.windowToolbarFullScreenVisibility(.onHover)
    }
}
