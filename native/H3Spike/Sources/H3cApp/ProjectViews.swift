import AppKit
import AVFoundation
import SwiftUI

/// Toolbar menu: the open project's name, and everything to do with
/// projects (the same items as the menu bar's プロジェクト menu).
struct ProjectMenu: View {
    @ObservedObject var viewModel: GenerationViewModel

    var body: some View {
        Menu {
            ProjectMenuItems(viewModel: viewModel, store: ProjectStore.shared, inMenuBar: false)
        } label: {
            Label(viewModel.project?.name ?? String(localized: "プロジェクトなし"), systemImage: "folder")
        }
        .disabled(viewModel.isGenerating)
        .help("プロンプトと設定、参照ファイル、生成した動画をフォルダにまとめて保存します")
    }
}

/// The project items, shared by the toolbar menu and the menu bar.
struct ProjectMenuItems: View {
    @ObservedObject var viewModel: GenerationViewModel
    @ObservedObject var store: ProjectStore
    /// Shortcuts belong to the menu bar only, so they aren't registered twice.
    var inMenuBar = true

    var body: some View {
        Button("新規プロジェクト…") { viewModel.showingNewProject = true }
            .keyboardShortcut(inMenuBar ? KeyboardShortcut("n", modifiers: [.command, .shift]) : nil)
        Button("プロジェクトとして保存…") {
            viewModel.continueAfterSavingAsProject = false
            viewModel.showingSaveAsProject = true
        }
            .disabled(!(viewModel.project?.untitled ?? true) || viewModel.isMovingProjectFiles)
            .help(viewModel.project?.untitled == true
                  ? "無題のプロジェクトに名前を付けて、これまでに生成した動画ごと保存します"
                  : "今のプロンプトと設定、プレビューの動画を、名前を付けてプロジェクトとして保存します")
        Button("プロジェクトを開く…") { viewModel.chooseAndOpenProject() }
            .keyboardShortcut(inMenuBar ? KeyboardShortcut("o", modifiers: .command) : nil)
        let recents = store.existingRecents.filter { $0.standardizedFileURL != viewModel.project?.url.standardizedFileURL }
        Menu("最近のプロジェクト") {
            ForEach(recents, id: \.self) { url in
                Button(store.displayName(for: url)) { viewModel.openProject(at: url) }
            }
        }
        .disabled(recents.isEmpty)
        Divider()
        Button("プロジェクトの動画と画像…") { viewModel.showingProjectVideos = true }
            .disabled(viewModel.project == nil)
        Button("表示中の動画を参照に使う") {
            if let url = viewModel.resultURL { viewModel.useVideoAsReference(url) }
        }
        .disabled(viewModel.resultURL == nil)
        Button("表示中の動画の続きを作る") {
            if let video = viewModel.continuableDisplayedVideo { viewModel.continueFromProjectVideo(video) }
        }
        .disabled(viewModel.continuableDisplayedVideo == nil || viewModel.isGenerating)
        Button("動画ファイルの続きを作る…") { viewModel.pickVideoToContinue() }
            .disabled(viewModel.project == nil || viewModel.isGenerating || viewModel.isImportingVideo)
            .help("ほかで作った動画や撮影した動画を、今の大きさでプロジェクトに取り込み、その続きをつくります")
        Button("プロジェクトをFinderで表示") {
            if let url = viewModel.project?.url { NSWorkspace.shared.activateFileViewerSelecting([url]) }
        }
        .disabled(viewModel.project == nil)
        Divider()
        Button("プロジェクトを閉じる") { viewModel.closeProjectToUntitled() }
            .disabled(viewModel.project == nil || viewModel.closingProjectChangesNothing
                      || viewModel.isMovingProjectFiles)
    }
}

/// 新規プロジェクト, and プロジェクトとして保存 (`savingAs`): a 無題のプロジェクト
/// moves to the folder named here with its videos; with no project open,
/// the temp video shown in the preview moves in.
struct NewProjectSheet: View {
    @ObservedObject var viewModel: GenerationViewModel
    @Binding var isPresented: Bool
    var savingAs = false
    @State private var name = ""
    @State private var parent = ProjectStore.defaultParentDirectory

    private var savingUntitled: Bool { savingAs && viewModel.project?.untitled == true }

    private var folder: URL {
        let folderName = ProjectFiles.folderName(for: name)
        return parent.appendingPathComponent(folderName.isEmpty ? "…" : folderName)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: H3Spacing.md) {
            Text(savingAs ? "プロジェクトとして保存" : "新規プロジェクト").font(.headline)
            TextField("プロジェクト名", text: $name)
                .textFieldStyle(.roundedBorder)
            HStack(alignment: .firstTextBaseline) {
                Text("保存先").foregroundStyle(.secondary)
                Text(folder.path)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                Spacer()
                Button("変更…") { chooseParent() }
            }
            .font(.callout)
            Text(description)
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let message = viewModel.projectMessage {
                Text(message)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                if viewModel.isMovingProjectFiles {
                    ProgressView().controlSize(.small)
                    Text("保存しています…").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Button("キャンセル") {
                    viewModel.projectMessage = nil
                    isPresented = false
                }
                    .keyboardShortcut(.cancelAction)
                    .disabled(viewModel.isMovingProjectFiles)
                Button(savingAs ? "保存" : "作成") {
                    viewModel.projectMessage = nil
                    if savingUntitled {
                        Task {
                            if await viewModel.saveUntitledProject(name: name, parent: parent) { isPresented = false }
                        }
                    } else if savingAs {
                        viewModel.saveAsProject(name: name, parent: parent)
                        if viewModel.project != nil { isPresented = false }
                    } else {
                        viewModel.createProject(name: name, parent: parent)
                        if viewModel.project != nil { isPresented = false }
                    }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || viewModel.isMovingProjectFiles)
            }
        }
        .padding(H3Spacing.lg)
        .frame(width: 480)
    }

    private var description: String {
        guard savingAs else {
            return String(localized: "今のプロンプトと設定、参照ファイルがプロジェクトに入ります。生成した動画はこのフォルダに保存され、削除するまで残ります。")
        }
        if savingUntitled {
            return String(localized: "無題のプロジェクトに名前を付けて保存します。これまでに生成した動画（\(viewModel.projectVideos.count)本）と、その設定の記録・潜在ファイル、今のプロンプトと設定、参照ファイルが、このフォルダに移ります。")
        }
        if let pending = viewModel.savableTemporaryResult {
            return String(localized: "今のプロンプトと設定、参照ファイル、プレビューの動画（\(pending.url.lastPathComponent)）をプロジェクトとして保存します。これから生成する動画もこのフォルダに保存され、削除するまで残ります。")
        }
        return String(localized: "今のプロンプトと設定、参照ファイルをプロジェクトとして保存します（プレビューに保存できる動画はありません）。これから生成する動画はこのフォルダに保存され、削除するまで残ります。")
    }

    private func chooseParent() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.directoryURL = parent
        if panel.runModal() == .OK, let url = panel.url { parent = url }
    }
}

/// Generating several videos with no project open: the videos are kept in
/// a project, so this asks for a new or an existing one, then generates.
/// Cancelling goes back to the prompt without generating.
struct BatchProjectSheet: View {
    @ObservedObject var viewModel: GenerationViewModel
    @ObservedObject var store: ProjectStore
    @Binding var isPresented: Bool

    private enum Mode: Hashable { case new, existing }
    @State private var mode = Mode.new
    @State private var name = ""
    @State private var parent = ProjectStore.defaultParentDirectory
    @State private var selection: URL?
    @State private var chosenElsewhere: URL?
    @State private var overwriteTarget: URL?

    private var folder: URL {
        let folderName = ProjectFiles.folderName(for: name)
        return parent.appendingPathComponent(folderName.isEmpty ? "…" : folderName)
    }

    private var candidates: [URL] {
        var urls = store.existingRecents
        if let chosenElsewhere,
           !urls.contains(where: { $0.standardizedFileURL == chosenElsewhere.standardizedFileURL }) {
            urls.insert(chosenElsewhere, at: 0)
        }
        return urls
    }

    private var canConfirm: Bool {
        switch mode {
        case .new: return !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        case .existing: return selection != nil
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: H3Spacing.md) {
            Text("プロジェクトを選んで生成").font(.headline)
            Text(viewModel.isChained
                 ? String(localized: "つなげて生成するには、つなぐ前の動画とつないだ動画を保存するプロジェクトが必要です。新しいプロジェクトを作るか、既存のプロジェクトを選んでください。今のプロンプトと設定、参照ファイルはそのプロジェクトに保存されます。")
                 : String(localized: "複数本（\(viewModel.batchCount)本）を生成するには、できた動画を保存するプロジェクトが必要です。新しいプロジェクトを作るか、既存のプロジェクトを選んでください。今のプロンプトと設定、参照ファイルはそのプロジェクトに保存されます。"))
                .font(.callout)
                .fixedSize(horizontal: false, vertical: true)
            Picker("", selection: $mode) {
                Text("新しいプロジェクト").tag(Mode.new)
                Text("既存のプロジェクト").tag(Mode.existing)
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            switch mode {
            case .new:
                TextField("プロジェクト名", text: $name)
                    .textFieldStyle(.roundedBorder)
                HStack(alignment: .firstTextBaseline) {
                    Text("保存先").foregroundStyle(.secondary)
                    Text(folder.path)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer()
                    Button("変更…") { chooseParent() }
                }
                .font(.callout)
            case .existing:
                if candidates.isEmpty {
                    Text("最近のプロジェクトはありません。「ほかのプロジェクトを選ぶ…」でフォルダを選んでください。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else {
                    List(candidates, id: \.self, selection: $selection) { url in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(store.displayName(for: url))
                            Text(url.deletingLastPathComponent().path)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                    }
                    .frame(height: 150)
                }
                Button("ほかのプロジェクトを選ぶ…") { chooseExisting() }
            }

            if let message = viewModel.projectMessage {
                Text(message)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                Spacer()
                Button("キャンセル") {
                    viewModel.projectMessage = nil
                    isPresented = false
                }
                .keyboardShortcut(.cancelAction)
                Button(mode == .new ? "作成して生成" : "開いて生成") { confirm() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(!canConfirm)
            }
        }
        .padding(H3Spacing.lg)
        .frame(width: 520)
        .alert(Text("「\(overwriteTarget?.lastPathComponent ?? "")」の設定を上書きしますか？"),
               isPresented: Binding(get: { overwriteTarget != nil },
                                    set: { if !$0 { overwriteTarget = nil } })) {
            Button("上書きして生成") {
                if let url = overwriteTarget { openAndGenerate(url) }
                overwriteTarget = nil
            }
            Button("キャンセル", role: .cancel) { overwriteTarget = nil }
        } message: {
            Text("このプロジェクトに保存されているプロンプトと設定は、今のものと異なります。上書きすると、今のプロンプトと設定で生成し、プロジェクトに保存します。")
        }
    }

    private func confirm() {
        viewModel.projectMessage = nil
        switch mode {
        case .new:
            if viewModel.createProjectAndGenerate(name: name, parent: parent) { isPresented = false }
        case .existing:
            guard let selection else { return }
            // Ask before replacing a project's own prompt and settings.
            if viewModel.projectDraftDiffers(at: selection) {
                overwriteTarget = selection
            } else {
                openAndGenerate(selection)
            }
        }
    }

    private func openAndGenerate(_ url: URL) {
        if viewModel.openProjectAndGenerate(at: url) { isPresented = false }
    }

    private func chooseParent() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.directoryURL = parent
        if panel.runModal() == .OK, let url = panel.url { parent = url }
    }

    private func chooseExisting() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.directoryURL = ProjectStore.defaultParentDirectory
        guard panel.runModal() == .OK, let url = panel.url else { return }
        chosenElsewhere = url
        selection = url
    }
}

/// The open project's videos, newest first.
/// What the project's list shows: everything, or one kind.
enum GalleryFilter: String, CaseIterable, Identifiable {
    case all, videos, images
    var id: String { rawValue }

    var label: String {
        switch self {
        case .all: return String(localized: "すべて")
        case .videos: return String(localized: "動画")
        case .images: return String(localized: "画像")
        }
    }
}

/// Whose videos and images the list shows.
enum GalleryScope: String, CaseIterable, Identifiable {
    case project, all
    var id: String { rawValue }

    var label: String {
        switch self {
        case .project: return String(localized: "このプロジェクト")
        case .all: return String(localized: "ほかのプロジェクトも")
        }
    }
}

/// Another project's videos and images, for すべてのプロジェクト.
struct GalleryProject: Identifiable {
    let url: URL
    let name: String
    let images: [ProjectImage]
    let videos: [ProjectVideo]
    var id: String { url.path }
}

/// The project's videos and images in one list, newest first: a panel
/// that stays open beside the work, docked at the creation window's left
/// or floating as a tool window (ProjectPanelWindow).
struct ProjectVideosPanel: View {
    @ObservedObject var viewModel: GenerationViewModel
    let placement: ProjectPanelPlacement
    /// Narrow (docked, or a narrow floating panel): each row's buttons fold
    /// into its menu.
    @State private var compact = false
    @State private var pendingDelete: ProjectVideo?
    @State private var pendingImageDelete: ProjectImage?
    @State private var filter: GalleryFilter = .all
    @State private var scope: GalleryScope = .project
    /// The other projects, read when すべてのプロジェクト is chosen.
    @State private var otherProjects: [GalleryProject] = []
    @State private var loadingOthers = false
    /// ほかのプロジェクトも: the projects folded to their name.
    @State private var foldedProjects: Set<String> = []
    @State private var tree: [VideoNode] = []
    /// 2倍に拡大した動画をつくる…: shown from here, this being a sheet.
    @State private var upscaleRequest: GenerationViewModel.PendingUpscale?
    /// 別のプロジェクトに移動…: the video to move.
    @State private var moveRequest: ProjectVideo?
    @State private var moveImageRequest: ProjectImage?

    var body: some View {
        dialogs(observing(layout))
    }

    private var layout: some View {
        VStack(alignment: .leading, spacing: H3Spacing.md) {
            HStack(alignment: .top, spacing: H3Spacing.sm) {
                VStack(alignment: .leading, spacing: 1) {
                    Text(viewModel.project?.name ?? "").font(.headline)
                        .lineLimit(1).truncationMode(.middle)
                        .tutorialAnchor(.projectList, viewModel.tutorial)
                    Text("動画 \(viewModel.projectVideos.count)本 ・ 画像 \(viewModel.projectImages.count)枚")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Spacer(minLength: 4)
                ProjectPanelControls(viewModel: viewModel, placement: placement)
            }
            if !viewModel.projectPanelCollapsed {
                content
            }
        }
        .padding(placement == .docked ? H3Spacing.md : H3Spacing.lg)
        .frame(minWidth: 300, maxWidth: .infinity, maxHeight: viewModel.projectPanelCollapsed ? nil : .infinity,
               alignment: .topLeading)
        .background {
            GeometryReader { proxy in
                Color.clear
                    .onAppear { compact = proxy.size.width < 600 }
                    .onChange(of: proxy.size.width) { _, width in compact = width < 600 }
            }
        }
    }

    private func observing(_ view: some View) -> some View {
        view
        .onAppear {
            viewModel.reloadProjectVideos()
            tree = buildTree()
        }
        .onChange(of: viewModel.project?.url) { _, _ in
            viewModel.reloadProjectVideos()
            tree = buildTree()
            if scope == .all { otherProjects = []; loadOtherProjects() }
        }
        .onChange(of: viewModel.projectVideos) { _, _ in tree = buildTree() }
        .onChange(of: viewModel.projectImages) { _, _ in tree = buildTree() }
        .onChange(of: filter) { _, _ in tree = buildTree() }
        .onChange(of: scope) { _, scope in if scope == .all { loadOtherProjects() } }
    }

    private func dialogs(_ view: some View) -> some View {
        view
        .confirmationDialog("この画像を削除しますか？", isPresented: Binding(
            get: { pendingImageDelete != nil }, set: { if !$0 { pendingImageDelete = nil } }
        ), presenting: pendingImageDelete) { image in
            Button("ゴミ箱に移動", role: .destructive) { viewModel.deleteProjectImage(image) }
        } message: { _ in
            Text("画像と設定の記録をゴミ箱に移動します。")
        }
        .sheet(item: $upscaleRequest) { pending in
            UpscaleSheet(viewModel: viewModel, pending: pending) { upscaleRequest = nil }
        }
        .sheet(item: $moveRequest) { video in
            MoveVideoSheet(viewModel: viewModel, store: ProjectStore.shared, video: video) { moveRequest = nil }
        }
        .sheet(item: $moveImageRequest) { image in
            MoveVideoSheet(viewModel: viewModel, store: ProjectStore.shared, video: nil, image: image) {
                moveImageRequest = nil
            }
        }
        .confirmationDialog("この動画を削除しますか？", isPresented: Binding(
            get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }
        ), presenting: pendingDelete) { video in
            Button("ゴミ箱に移動", role: .destructive) { viewModel.deleteProjectVideo(video) }
        } message: { video in
            if let clips = video.record?.joinedClips, viewModel.chainFolder(of: video) != nil {
                Text("つないだ動画と、そのもとの\(clips.count)本の動画をゴミ箱に移動します。")
            } else {
                Text("動画と設定の記録をゴミ箱に移動します。")
            }
        }
    }

    /// The pickers and the list.
    @ViewBuilder private var content: some View {
            // One row when it fits, else the range above the filter.
            ViewThatFits(in: .horizontal) {
                HStack {
                    scopePicker
                    filterPicker
                    Spacer(minLength: 0)
                }
                VStack(alignment: .leading, spacing: H3Spacing.sm) {
                    scopePicker
                    filterPicker
                }
            }
            if scope == .all {
                allProjectsList
            } else if tree.isEmpty {
                Text(emptyText)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                // Joined videos lead; the clips they were joined from fold
                // under them (a joined video can itself be a clip of another).
                List(tree, children: \.children) { node in
                    if let image = node.image {
                        imageRow(image)
                    } else if let video = node.video {
                        row(video, clipIndex: node.clipIndex)
                    } else {
                        missingRow(node)
                    }
                }
            }
    }

    private var scopePicker: some View {
        // On the label and on the pop-up itself: a tooltip set on the row
        // around them does not reach the pop-up button.
        HStack(spacing: 6) {
            Text("表示する範囲").font(.caption).foregroundStyle(.secondary)
                .fixedSize()
                .help(scopeHelp)
            Picker("表示する範囲", selection: $scope) {
                ForEach(GalleryScope.allCases) { Text($0.label).tag($0) }
            }
            .labelsHidden()
            .fixedSize()
            .help(scopeHelp)
        }
    }

    private var scopeHelp: Text {
        Text("ほかのプロジェクトの動画・画像を、このプロジェクトで使えます（使うとこのプロジェクトにコピーされます）。ほかのプロジェクトは、最近開いたもの、既定の保存先（ムービー › H3cApp）にあるもの、無題のプロジェクトから探します")
    }

    private var filterPicker: some View {
        Picker("表示", selection: $filter) {
            ForEach(GalleryFilter.allCases) { Text($0.label).tag($0) }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .fixedSize()
    }

    private func row(_ video: ProjectVideo, clipIndex: Int?) -> some View {
        HStack(spacing: H3Spacing.md) {
            Button { show(video) } label: {
                VideoThumbnail(url: video.url, size: clipIndex == nil ? 72 : 56)
                    .overlay(alignment: .bottomTrailing) {
                        // A joined video is marked so it isn't mistaken for
                        // the continuation it ends with.
                        if video.record?.joinedClips != nil {
                            Image(systemName: "film.stack")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(.white)
                                .padding(4)
                                .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 4))
                                .padding(3)
                        }
                    }
            }
            .buttonStyle(.plain)
            .disabled(viewModel.isGenerating)
            .help(showHelp(video))
            VStack(alignment: .leading, spacing: 2) {
                if let record = video.record, let clips = record.joinedClips {
                    Label(String(localized: "つないだ動画（\(clips.count)本・\(actualLength(record))）"),
                          systemImage: "film.stack")
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(Color.accentColor)
                }
                if let clipIndex {
                    Text("\(clipIndex)本目").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                }
                Text(video.url.lastPathComponent)
                    .font(.callout.monospaced())
                    .lineLimit(1)
                    .truncationMode(.middle)
                if let record = video.record {
                    Text(summary(record)).font(.caption).foregroundStyle(.secondary)
                    if let previous = record.draft.continueFrom {
                        Label(String(localized: "\(URL(fileURLWithPath: previous).lastPathComponent) の続き"),
                              systemImage: "arrow.turn.down.right")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                    Text(record.shownPrompt)
                        .font(.caption)
                        .lineLimit(1)
                        .truncationMode(.tail)
                } else {
                    Text("設定の記録がありません").font(.caption).foregroundStyle(.secondary)
                }
            }
            Spacer()
            if compact {
                Menu {
                    Button("表示") { show(video) }
                        .disabled(viewModel.isGenerating)
                    Button("設定を戻す") { viewModel.restoreProjectVideo(video) }
                        .disabled(video.record == nil)
                    Divider()
                    videoMenuItems(video, clipIndex: clipIndex)
                } label: {
                    Image(systemName: "ellipsis.circle")
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                .help("表示・設定を戻す・その他の操作")
            } else {
            Button("表示") { show(video) }
                .disabled(viewModel.isGenerating)
                .help(showHelp(video))
            Button("設定を戻す") {
                viewModel.restoreProjectVideo(video)
            }
            .disabled(video.record == nil)
            .help("この動画のプロンプトと設定をシード固定でパネルに戻します。そのまま生成すると同じ動画になります")
            Menu("その他") {
                videoMenuItems(video, clipIndex: clipIndex)
            }
            .fixedSize()
            }
        }
        .padding(.vertical, 2)
    }

    @ViewBuilder
    private func videoMenuItems(_ video: ProjectVideo, clipIndex: Int?) -> some View {
                Button("この動画の続きを作る") {
                    viewModel.continueFromProjectVideo(video)
                }
                .disabled(!viewModel.canContinue(video) || viewModel.isGenerating)
                Button("ここまでをつないで書き出す") {
                    viewModel.exportJoined(endingAt: video)
                }
                .disabled(viewModel.continuationChain(endingAt: video) == nil || viewModel.isExportingJoined)
                Button("拡大した動画をつくる…") {
                    Task { upscaleRequest = await viewModel.upscaleRequest(for: video) }
                }
                .disabled(!viewModel.canUpscale(video))
                .help("この動画を拡大した動画（1.5〜4倍）を、プロジェクトに新しくつくります（音声はそのまま）")
                Divider()
                Button("参照に使う") {
                    viewModel.useVideoAsReference(video.url)
                }
                Button("Finderで表示") { NSWorkspace.shared.activateFileViewerSelecting([video.url]) }
                Button("別のプロジェクトに移動…") { moveRequest = video }
                    // A つなげて生成's clip moves only with its joined video.
                    .disabled(viewModel.projectFilesBusyReason != nil || (clipIndex != nil && !isInProjectFolder(video)))
                    .help("この動画を、設定の記録と潜在ファイルごと別のプロジェクトに移します")
                Divider()
                Button("削除…", role: .destructive) { pendingDelete = video }
    }

    // MARK: すべてのプロジェクト

    /// This project first, then the others, each under its name. Another
    /// project's items can be shown and handed to the form (they are copied
    /// into this project when used); changing them is done in their project.
    private var allProjectsList: some View {
        List {
            if !tree.isEmpty {
                Section {
                    if isOpen(viewModel.project?.url) {
                    OutlineGroup(tree, children: \.children) { node in
                        if let image = node.image {
                            imageRow(image)
                        } else if let video = node.video {
                            row(video, clipIndex: node.clipIndex)
                        } else {
                            missingRow(node)
                        }
                    }
                    }
                } header: {
                    projectHeader(viewModel.project?.name ?? "", url: viewModel.project?.url,
                                  count: tree.count)
                }
            }
            ForEach(otherProjects) { project in
                let images = filter == .videos ? [] : project.images
                let videos = filter == .images ? [] : project.videos
                if !images.isEmpty || !videos.isEmpty {
                    Section {
                        if isOpen(project.url) {
                            ForEach(images) { imageRow($0, foreign: true) }
                            ForEach(videos) { foreignVideoRow($0) }
                        }
                    } header: {
                        // An untitled one by its name and date: several share a name.
                        projectHeader(ProjectStore.isUntitledFolder(project.url)
                                      ? ProjectStore.shared.displayName(for: project.url) : project.name,
                                      url: project.url, count: images.count + videos.count)
                    }
                }
            }
            if loadingOthers {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("ほかのプロジェクトを調べています…").font(.caption).foregroundStyle(.secondary)
                }
            } else if tree.isEmpty && otherProjects.isEmpty {
                Text(emptyText).foregroundStyle(.secondary)
            }
        }
    }

    private func folderKey(_ url: URL?) -> String { url?.standardizedFileURL.path ?? "" }

    /// Each project's section folds to its name; all are open at first.
    private func isOpen(_ url: URL?) -> Bool { !foldedProjects.contains(folderKey(url)) }

    private func projectHeader(_ name: String, url: URL?, count: Int) -> some View {
        let open = isOpen(url)
        return Button {
            withAnimation(.easeInOut(duration: 0.15)) {
                let key = folderKey(url)
                if open { foldedProjects.insert(key) } else { foldedProjects.remove(key) }
            }
        } label: {
            HStack(spacing: 6) {
                Image(systemName: "chevron.right")
                    .font(.caption.weight(.semibold))
                    .rotationEffect(.degrees(open ? 90 : 0))
                    .frame(width: 12)
                Text(name).lineLimit(1).truncationMode(.middle)
                Spacer(minLength: 4)
                if !open {
                    Text("\(count)").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(open ? Text("このプロジェクトを折り畳みます") : Text("このプロジェクトを開きます"))
    }

    private func loadOtherProjects() {
        guard !loadingOthers else { return }
        let current = viewModel.project?.url.standardizedFileURL.path
        let folders = ProjectStore.shared.galleryProjectFolders().filter { $0.standardizedFileURL.path != current }
        loadingOthers = true
        Task {
            otherProjects = await Task.detached(priority: .userInitiated) {
                folders.compactMap { url -> GalleryProject? in
                    guard let file = try? ProjectFiles.read(url) else { return nil }
                    let images = ProjectFiles.images(in: url), videos = ProjectFiles.videos(in: url)
                    guard !images.isEmpty || !videos.isEmpty else { return nil }
                    return GalleryProject(url: url, name: file.name, images: images, videos: videos)
                }
            }.value
            loadingOthers = false
        }
    }

    /// A video of another project: it can be used as a reference here.
    private func foreignVideoRow(_ video: ProjectVideo) -> some View {
        HStack(spacing: H3Spacing.md) {
            VideoThumbnail(url: video.url, size: 56)
            VStack(alignment: .leading, spacing: 2) {
                Text(video.url.lastPathComponent)
                    .font(.callout.monospaced())
                    .lineLimit(1)
                    .truncationMode(.middle)
                if let record = video.record {
                    Text(summary(record)).font(.caption).foregroundStyle(.secondary)
                    Text(record.shownPrompt).font(.caption).lineLimit(1).truncationMode(.tail)
                }
            }
            Spacer()
            if compact {
                Menu {
                    Button("参照に使う") { viewModel.useVideoAsReference(video.url) }
                        .disabled(viewModel.isGenerating)
                    Button("Finderで表示") { NSWorkspace.shared.activateFileViewerSelecting([video.url]) }
                } label: {
                    Image(systemName: "ellipsis.circle")
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
            } else {
                Button("参照に使う") {
                    viewModel.useVideoAsReference(video.url)
                }
                .disabled(viewModel.isGenerating)
                .help("この動画を参照動画としてパネルに追加します（このプロジェクトにコピーされます）")
                Button("Finderで表示") { NSWorkspace.shared.activateFileViewerSelecting([video.url]) }
            }
        }
        .padding(.vertical, 2)
    }

    private var emptyText: String {
        switch filter {
        case .all: return String(localized: "まだ動画も画像もありません。生成した動画と画像はここに保存されます。")
        case .videos: return String(localized: "まだ動画はありません。生成した動画はここに保存されます。")
        case .images: return String(localized: "まだ画像はありません。生成した画像と、取り込んだ画像はここに保存されます。")
        }
    }

    /// `foreign`: an image of another project (すべてのプロジェクト).
    private func imageRow(_ image: ProjectImage, foreign: Bool = false) -> some View {
        HStack(spacing: H3Spacing.md) {
            Button { show(image) } label: {
                ImageThumbnail(url: image.url, size: 72)
                    .overlay(alignment: .bottomTrailing) {
                        // So a still is not taken for a video's thumbnail.
                        Image(systemName: "photo")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.white)
                            .padding(4)
                            .background(.black.opacity(0.7), in: RoundedRectangle(cornerRadius: 4))
                            .padding(3)
                    }
            }
            .buttonStyle(.plain)
            .disabled(viewModel.isGenerating)
            .help("この画像をプレビューに表示します")
            VStack(alignment: .leading, spacing: 2) {
                Text(image.url.lastPathComponent)
                    .font(.callout.monospaced())
                    .lineLimit(1)
                    .truncationMode(.middle)
                if let record = image.record {
                    Text(imageSummary(record)).font(.caption).foregroundStyle(.secondary)
                    if let prompt = record.prompt {
                        Text(prompt)
                            .font(.caption)
                            .lineLimit(1)
                            .truncationMode(.tail)
                    }
                } else {
                    Text("設定の記録がありません").font(.caption).foregroundStyle(.secondary)
                }
            }
            Spacer()
            if compact {
                Menu {
                    Button("表示") { show(image) }
                        .disabled(viewModel.isGenerating)
                    Button("動画を作る") { viewModel.makeVideo(from: image) }
                        .disabled(viewModel.isGenerating)
                    Divider()
                    imageMenuItems(image, foreign: foreign)
                } label: {
                    Image(systemName: "ellipsis.circle")
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                .help("表示・動画を作る・その他の操作")
            } else {
            Button("表示") { show(image) }
                .disabled(viewModel.isGenerating)
                .help("この画像をプレビューに表示します")
            Button("動画を作る") {
                viewModel.makeVideo(from: image)
            }
            .disabled(viewModel.isGenerating)
            .help("この画像を最初の画像にして、動画をつくる準備をします（生成は始めません）")
            Menu("その他") {
                imageMenuItems(image, foreign: foreign)
            }
            .fixedSize()
            }
        }
        .padding(.vertical, 2)
    }

    @ViewBuilder
    private func imageMenuItems(_ image: ProjectImage, foreign: Bool) -> some View {
                Button("この画像を編集") {
                    viewModel.editImage(image)
                }
                .disabled(viewModel.isGenerating || !viewModel.imageModelCanEdit)
                ImageHandoffButtons(viewModel: viewModel, image: image) {}
                Button("高解像度化…") { viewModel.pendingImageUpscale = image }
                .disabled(viewModel.isGenerating || viewModel.isUpscalingVideo || foreign)
                Button("設定を戻す") {
                    viewModel.restoreProjectImage(image)
                }
                .disabled(image.record?.draft == nil)
                Divider()
                Button("Finderで表示") { NSWorkspace.shared.activateFileViewerSelecting([image.url]) }
                if !foreign {
                    Button("別のプロジェクトに移動…") { moveImageRequest = image }
                        .disabled(viewModel.projectFilesBusyReason != nil)
                        .help("この画像を、設定の記録と潜在ファイルごと別のプロジェクトに移します")
                    Divider()
                    Button("削除…", role: .destructive) { pendingImageDelete = image }
                }
    }

    private func show(_ image: ProjectImage) {
        viewModel.showProjectImage(image)
    }

    private func imageSummary(_ record: ProjectImageRecord) -> String {
        var parts = [String(localized: "画像"), "\(record.width)×\(record.height)"]
        if let source = record.importedFrom {
            parts.append(String(localized: "取り込んだ画像: \(source)"))
        } else {
            if let model = record.model { parts.append(model.name) }
            if let count = record.references?.count, count > 0 { parts.append(String(localized: "参照\(count)枚を編集")) }
            if let seed = record.seed { parts.append(String(localized: "シード \(seed)")) }
            if let seconds = record.generationSeconds {
                parts.append(String(localized: "生成時間 \(formatElapsed(seconds))"))
            }
        }
        return parts.joined(separator: summarySeparator)
    }

    /// Whether the video sits in the project's own folder (not in chains/).
    private func isInProjectFolder(_ video: ProjectVideo) -> Bool {
        guard let project = viewModel.project else { return false }
        return video.url.deletingLastPathComponent().standardizedFileURL.path == project.url.standardizedFileURL.path
    }

    /// The list as a tree: videos no joined video includes, newest first,
    /// with each joined video's clips under it in order.
    private func buildTree() -> [VideoNode] {
        guard let project = viewModel.project else { return [] }
        let included = Set(viewModel.projectVideos.flatMap { $0.record?.joinedClips ?? [] })
        let videos = filter == .images ? [] : viewModel.projectVideos
            .filter { !included.contains(ProjectFiles.stored($0.url.path, in: project.url)) }
            .map { node(for: $0, path: $0.id, parentID: "", clipIndex: nil, depth: 0) }
        let images = filter == .videos ? [] : viewModel.projectImages.map {
            VideoNode(id: "image/" + $0.id, path: $0.id, video: nil, clipIndex: nil, children: nil, image: $0)
        }
        // Both are named by when they were made: one list, newest first.
        return (videos + images).sorted {
            URL(fileURLWithPath: $0.path).lastPathComponent > URL(fileURLWithPath: $1.path).lastPathComponent
        }
    }

    private func node(for video: ProjectVideo?, path: String, parentID: String,
                      clipIndex: Int?, depth: Int) -> VideoNode {
        let id = parentID + "/" + path
        // depth guards against a record that (wrongly) includes itself.
        let children = depth < 8 ? video?.record?.joinedClips?.enumerated().map { index, clip in
            node(for: viewModel.projectVideo(atStoredPath: clip), path: clip, parentID: id,
                 clipIndex: index + 1, depth: depth + 1)
        } : nil
        return VideoNode(id: id, path: path, video: video, clipIndex: clipIndex, children: children)
    }

    /// A clip a joined video lists but the project no longer has.
    private func missingRow(_ node: VideoNode) -> some View {
        HStack(spacing: H3Spacing.md) {
            if let clipIndex = node.clipIndex {
                Text("\(clipIndex)本目").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            }
            Text(URL(fileURLWithPath: node.path).lastPathComponent)
                .font(.caption.monospaced())
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer()
            Text("見つかりません").font(.caption).foregroundStyle(.secondary)
        }
    }

    /// Shows the video and puts its settings (seed pinned) into the form,
    /// so the window and the panel describe the same video.
    private func show(_ video: ProjectVideo) {
        viewModel.showProjectVideo(video)
        viewModel.restoreProjectVideo(video)
    }

    private func showHelp(_ video: ProjectVideo) -> String {
        video.record == nil
            ? String(localized: "この動画をプレビューに表示します")
            : String(localized: "この動画をプレビューに表示し、プロンプトと設定もシード固定でパネルに戻します")
    }

    /// The length a video really has, from its frames ("19.3秒").
    private func actualLength(_ record: ProjectVideoRecord) -> String {
        guard record.actualFrameCount > 0 else { return String(localized: "\(record.draft.seconds)秒") }
        return formatPlaybackSeconds(Double(record.actualFrameCount) / Double(max(record.fps, 1)))
    }

    private func summary(_ record: ProjectVideoRecord) -> String {
        let draft = record.draft
        var parts: [String] = []
        if let profile = SizeProfile(rawValue: draft.sizeProfile) { parts.append(profile.label) }
        // How long the video plays (from its frames: a 5秒 request plays
        // 5.2秒, and a joined video's draft is only its last clip's).
        parts.append(String(localized: "再生時間 \(actualLength(record))"))
        if let speed = SpeedMode(rawValue: draft.speedMode) { parts.append(speed.summaryLabel) }
        if draft.solTau != nil {
            parts.append(AttentionMethod.sol.label)
        } else if draft.fastAttention {
            parts.append(AttentionMethod.fast.label)
        }
        if draft.codecopsdCorrection == true {
            parts.append(String(localized: "参照を圧縮＋参照補正"))
        } else if draft.codecopsd == true || draft.codecopsdPika == true {
            parts.append(String(localized: "参照を圧縮"))
        }
        // A video decoded from latents has no seed (older ones recorded "0").
        parts.append(record.isDecodedFromLatents
                     ? String(localized: "潜在から復号")
                     : String(localized: "シード \(record.seed)"))
        parts.append(record.joinedClips != nil
                     ? String(localized: "生成時間 合計\(formatElapsed(record.generationSeconds))")
                     : String(localized: "生成時間 \(formatElapsed(record.generationSeconds))"))
        return parts.joined(separator: summarySeparator)
    }
}

/// 別のプロジェクトに移動…: picks the project a video moves to - a recent
/// one (also those open in other windows, untitled ones too) or any
/// project folder.
struct MoveVideoSheet: View {
    @ObservedObject var viewModel: GenerationViewModel
    @ObservedObject var store: ProjectStore
    /// What moves: a video, or (then nil) `image`.
    let video: ProjectVideo?
    var image: ProjectImage? = nil
    var close: () -> Void
    @State private var selection: URL?
    @State private var chosenElsewhere: URL?
    @State private var error: String?

    private var candidates: [URL] {
        let current = viewModel.project?.url.standardizedFileURL.path
        var urls = store.existingRecents.filter { $0.standardizedFileURL.path != current }
        if let chosenElsewhere,
           !urls.contains(where: { $0.standardizedFileURL == chosenElsewhere.standardizedFileURL }) {
            urls.insert(chosenElsewhere, at: 0)
        }
        return urls
    }

    /// What goes along besides the video, record and latent.
    private var note: String? {
        guard let video, let clips = video.record?.joinedClips, !clips.isEmpty else { return nil }
        return viewModel.chainFolder(of: video) != nil
            ? String(localized: "つなげて生成したもとの\(clips.count)本の動画も一緒に移ります。")
            : String(localized: "つないで書き出した動画です。もとの\(clips.count)本の動画は、このプロジェクトに残ります。")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: H3Spacing.md) {
            Text("別のプロジェクトに移動").font(.headline)
            if let video {
                Text("「\(video.url.lastPathComponent)」を、選んだプロジェクトに移します。設定の記録と潜在ファイル（続きの生成やOpen-H3 再生成に使います）も一緒に移り、使っている参照ファイルは移動先のプロジェクトにコピーします。")
                    .font(.callout)
                    .fixedSize(horizontal: false, vertical: true)
            } else if let image {
                Text("「\(image.url.lastPathComponent)」を、選んだプロジェクトに移します。設定の記録と潜在ファイルも一緒に移ります。この画像からつくった動画は、今のプロジェクトに残ります。")
                    .font(.callout)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let note {
                Text(note).font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if candidates.isEmpty {
                Text("ほかのプロジェクトはありません。「ほかのプロジェクトを選ぶ…」でフォルダを選んでください。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                List(candidates, id: \.self, selection: $selection) { url in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(store.displayName(for: url))
                        Text(ProjectStore.isUntitledFolder(url)
                             ? String(localized: "まだ名前を付けていないプロジェクト")
                             : url.deletingLastPathComponent().path)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }
                .frame(height: 170)
            }
            Button("ほかのプロジェクトを選ぶ…") { chooseElsewhere() }
            if let error {
                Text(error)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                if viewModel.isMovingProjectFiles {
                    ProgressView().controlSize(.small)
                    Text("移動しています…").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Button("キャンセル") { close() }
                    .keyboardShortcut(.cancelAction)
                    .disabled(viewModel.isMovingProjectFiles)
                Button("移動") { move() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(selection == nil || viewModel.isMovingProjectFiles)
            }
        }
        .padding(H3Spacing.lg)
        .frame(width: 520)
    }

    private func move() {
        guard let selection else { return }
        error = nil
        Task {
            var failure: String?
            if let video {
                failure = await viewModel.moveProjectVideo(video, to: selection)
            } else if let image {
                failure = await viewModel.moveProjectImage(image, to: selection)
            }
            if let failure { error = failure } else { close() }
        }
    }

    private func chooseElsewhere() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.directoryURL = ProjectStore.defaultParentDirectory
        guard panel.runModal() == .OK, let url = panel.url else { return }
        guard (try? ProjectFiles.read(url)) != nil else {
            error = ProjectError.notAProject(url.path).localizedDescription
            return
        }
        error = nil
        chosenElsewhere = url
        selection = url
    }
}

/// A still from one second into the video.
struct VideoThumbnail: View {
    let url: URL
    var size: CGFloat = 72
    @State private var image: NSImage?
    @State private var duration: Double?

    var body: some View {
        ZStack {
            Color.black
            if let image {
                Image(nsImage: image).resizable().scaledToFit()
            }
        }
        .frame(width: size, height: size)
        .clipShape(RoundedRectangle(cornerRadius: 6))
        .overlay(alignment: .bottomLeading) {
            // The playback length, read from the file itself.
            if let duration {
                Text(formatPlaybackSeconds(duration))
                    .font(.system(size: 10, weight: .semibold).monospacedDigit())
                    .foregroundStyle(.white)
                    .padding(.horizontal, 3)
                    .padding(.vertical, 1)
                    .background(.black.opacity(0.7), in: RoundedRectangle(cornerRadius: 3))
                    .padding(3)
            }
        }
        .task(id: url) {
            duration = try? await AVURLAsset(url: url).load(.duration).seconds
            image = await Self.thumbnail(for: url)
        }
    }

    private static func thumbnail(for url: URL) async -> NSImage? {
        let generator = AVAssetImageGenerator(asset: AVURLAsset(url: url))
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 216, height: 216)
        guard let (image, _) = try? await generator.image(at: CMTime(seconds: 1, preferredTimescale: 600)) else {
            return nil
        }
        return NSImage(cgImage: image, size: NSSize(width: image.width, height: image.height))
    }
}

/// A project image's small copy, cached in images/.thumbnails/ (made
/// again when missing or older than the image).
struct ImageThumbnail: View {
    let url: URL
    var size: CGFloat = 72
    @State private var image: NSImage?

    var body: some View {
        ZStack {
            Color.black
            if let image {
                Image(nsImage: image).resizable().scaledToFit()
            }
        }
        .frame(width: size, height: size)
        .clipShape(RoundedRectangle(cornerRadius: 6))
        .task(id: url) {
            let url = url
            image = await Task.detached(priority: .utility) { Self.thumbnail(for: url) }.value
        }
    }

    private nonisolated static func thumbnail(for url: URL) -> NSImage? {
        let cache = ProjectFiles.imageThumbnailURL(for: url)
        func modified(_ url: URL) -> Date? {
            (try? FileManager.default.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date
        }
        if let cached = modified(cache), let source = modified(url), cached >= source,
           let image = NSImage(contentsOf: cache) {
            return image
        }
        guard let small = ImageMetadata.thumbnail(at: url, maxSide: 216) else { return nil }
        if let jpeg = ImageMetadata.jpegData(small, quality: 0.8) {
            try? FileManager.default.createDirectory(at: cache.deletingLastPathComponent(),
                                                     withIntermediateDirectories: true)
            try? jpeg.write(to: cache, options: .atomic)
        }
        return NSImage(cgImage: small, size: NSSize(width: small.width, height: small.height))
    }
}

/// One row of the project's list: a video (with the clips it was joined
/// from under it; a missing clip has no video) or an image.
struct VideoNode: Identifiable {
    let id: String
    let path: String
    let video: ProjectVideo?
    let clipIndex: Int?
    let children: [VideoNode]?
    var image: ProjectImage? = nil
}

/// "5.2秒", "1分30.5秒".
func formatPlaybackSeconds(_ seconds: Double) -> String {
    let tenths = (seconds * 10).rounded() / 10
    guard tenths >= 60 else { return String(format: String(localized: "%.1f秒"), tenths) }
    let minutes = Int(tenths / 60)
    return String(format: String(localized: "%lld分%.1f秒"), minutes, tenths - Double(minutes * 60))
}
