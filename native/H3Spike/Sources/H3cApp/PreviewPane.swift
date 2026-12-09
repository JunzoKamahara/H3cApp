import AppKit
import H3Engine
import SwiftUI
import UniformTypeIdentifiers

struct PreviewPane: View {
    @ObservedObject var viewModel: GenerationViewModel
    /// So turning 途中の様子 on or off in 全体設定 shows here at once.
    @ObservedObject private var preferences = AppPreferences.shared
    // Room the floating composer takes at the bottom: the empty and
    // in-progress states centre their text above it. The finished video uses
    // the whole stage and the composer overlays it (its transport bar sits
    // on top for that reason).
    var bottomInset: CGFloat = 0
    @Environment(\.colorScheme) private var colorScheme
    private var palette: H3Palette { H3Palette(colorScheme) }

    var body: some View {
        VStack(alignment: .leading, spacing: H3Spacing.md) {
            header
            centerContent
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(.horizontal, H3Spacing.xl)
        .padding(.bottom, H3Spacing.xl)
        .padding(.top, H3Spacing.sm)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(palette.canvas)
    }

    private var header: some View {
        // The result actions sit up here: the bottom of the stage is where
        // the floating composer lives.
        HStack(alignment: .top) {
            // Tutorial bubbles about the stage hang from its title, below
            // it, rather than over the picture.
            Text("プレビュー").font(.system(size: 14, weight: .semibold)).foregroundStyle(palette.textPrimary)
                .tutorialAnchor(.preview, viewModel.tutorial)
            Text(statusLabel).font(.caption).foregroundStyle(palette.textSecondary)
            Spacer()
            if let image = shownImage {
                ImageActionsView(viewModel: viewModel, image: image)
                    .fixedSize()
                    .tutorialAnchor(.imageActions, viewModel.tutorial)
            } else if viewModel.resultURL != nil, !viewModel.isGeneratingImage,
                      let result = viewModel.lastResult {
                ResultActionsView(viewModel: viewModel, result: result)
                    .fixedSize()
            }
        }
    }

    /// The project image the stage shows, unless a generation is running.
    private var shownImage: ProjectImage? {
        viewModel.isGenerating ? nil : viewModel.displayedImage
    }

    private var statusLabel: String {
        if viewModel.isCancelling { return String(localized: "中止しています") }
        if viewModel.isGenerating {
            if let batch = viewModel.batchProgress {
                if viewModel.isGeneratingImage {
                    return String(localized: "画像を生成しています（\(batch.index)/\(batch.total)枚目）")
                }
                return batch.chained
                    ? String(localized: "つなげて生成しています（\(batch.index)/\(batch.total)本目）")
                    : String(localized: "動画を生成しています（\(batch.index)/\(batch.total)本目）")
            }
            return viewModel.isGeneratingImage ? String(localized: "画像を生成しています")
                                               : String(localized: "動画を生成しています")
        }
        if let image = shownImage {
            var parts = [image.url.lastPathComponent]
            if let record = image.record {
                parts.append("\(record.width)×\(record.height)")
                if let source = record.importedFrom { parts.append(String(localized: "取り込んだ画像: \(source)")) }
                if let run = record.codecopsdRun { parts.append(run.summary) }
            }
            return parts.joined(separator: summarySeparator)
        }
        if let url = viewModel.resultURL {
            var label = String(localized: "できあがりました")
            if let seconds = viewModel.lastResult?.generationSeconds {
                label = String(localized: "できあがりました ・ 生成時間 \(formatElapsed(seconds))")
            }
            if !viewModel.isTemporaryResult(url) {
                label += summarySeparator + url.lastPathComponent
            }
            return label
        }
        if let message = viewModel.errorMessage { return message }
        return ""
    }

    @ViewBuilder
    private var centerContent: some View {
        // An image being made shows its progress even when a video was left
        // in the preview (a video stays there until something replaces it).
        if viewModel.isGeneratingImage {
            generatingView
        } else if let image = shownImage {
            ImagePreviewView(url: image.url,
                             zoomsHere: { [weak viewModel] in !(viewModel?.isPointerOverComposer ?? false) })
                .id(image.url)
        } else if let url = viewModel.resultURL {
            ResultPlayerView(url: url, aspectRatio: viewModel.resultAspectRatio,
                             nativeSize: viewModel.lastResult.map {
                                 CGSize(width: CGFloat($0.sizeProfile.dimensions.width),
                                        height: CGFloat($0.sizeProfile.dimensions.height))
                             } ?? .zero,
                             zoomsHere: { [weak viewModel] in !(viewModel?.isPointerOverComposer ?? false) })
                // The player is created once per view; a new identity per
                // video makes showing another saved video (or a new result)
                // load it instead of keeping the previous one.
                .id(url)
        } else if viewModel.isGenerating {
            generatingView
        } else {
            emptyStateView
        }
    }

    private var emptyStateView: some View {
        VStack(spacing: H3Spacing.md) {
            Image(systemName: viewModel.generationKind.systemImage)
                .font(.system(size: 32))
                .foregroundStyle(palette.textSecondary)
            if viewModel.generationKind == .image {
                Text("ここに画像が表示されます").font(.body).foregroundStyle(palette.textSecondary)
                Text("下のパネルの「取り込む」で、手元の画像をプロジェクトに入れられます。")
                    .font(.caption)
                    .foregroundStyle(palette.textSecondary)
            } else {
                Text("ここに動画が表示されます").font(.body).foregroundStyle(palette.textSecondary)
                Text("下のパネルで内容を決めて、動画をつくりましょう。")
                    .font(.caption)
                    .foregroundStyle(palette.textSecondary)
            }
            if let error = viewModel.errorMessage {
                Text(error)
                    .font(.caption)
                    .foregroundStyle(palette.errorColor)
                    .multilineTextAlignment(.center)
                    .padding(.top, H3Spacing.sm)
            }
        }
        .padding(.bottom, bottomInset)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(palette.stage)
        .clipShape(RoundedRectangle(cornerRadius: H3Radius.stage))
    }

    private var generatingView: some View {
        GeometryReader { geometry in
            generatingStack(height: geometry.size.height)
                .frame(width: geometry.size.width, height: geometry.size.height)
        }
        .background(palette.stage)
        .clipShape(RoundedRectangle(cornerRadius: H3Radius.stage))
    }

    /// The preview picture gets what the progress text below it leaves of
    /// the stage (above the composer), so that text always stays in view.
    private func denoisePreviewHeight(stage height: CGFloat) -> CGFloat {
        let text: CGFloat = viewModel.batchProgress == nil ? 190 : 290
        return min(360, max(60, height - bottomInset - text))
    }

    private func generatingStack(height: CGFloat) -> some View {
        VStack(spacing: H3Spacing.md) {
            if let image = viewModel.denoisePreviewImage {
                denoisePreview(image, maxHeight: denoisePreviewHeight(stage: height))
            } else if viewModel.isGeneratingImage ? preferences.showImageDenoisePreview : viewModel.denoisePreviewActive {
                Text("途中の様子は、ノイズ除去が少し進むと表示されます")
                    .font(.caption)
                    .foregroundStyle(palette.textSecondary)
            }
            if let batch = viewModel.batchProgress, let timing = viewModel.batchTiming {
                batchTimingView(batch, timing)
            }
            ProgressView(value: viewModel.progressBarFraction)
                .frame(maxWidth: 260)

            VStack(spacing: 2) {
                Text(viewModel.stageTitle).font(.callout)
                Text(viewModel.stageDetail)
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(palette.textSecondary)
            }

            VStack(spacing: 2) {
                Text(viewModel.batchProgress == nil
                     ? String(localized: "経過 \(formatElapsed(viewModel.elapsedSeconds))")
                     : String(localized: "この1本の経過 \(formatElapsed(viewModel.elapsedSeconds))"))
                    .font(.caption)
                    .monospacedDigit()
                if let remaining = viewModel.estimatedRemainingSeconds,
                   let finishDate = viewModel.estimatedFinishDate {
                    Text(viewModel.batchProgress == nil
                         ? String(localized: "残り約 \(formatElapsed(remaining))（完了予定 \(formatClockTime(finishDate))）")
                         : String(localized: "この1本の残り約 \(formatElapsed(remaining))（完了予定 \(formatClockTime(finishDate))）"))
                        .font(.caption)
                        .monospacedDigit()
                        .foregroundStyle(palette.textSecondary)
                } else {
                    Text("残り時間を見積り中…")
                        .font(.caption)
                        .foregroundStyle(palette.textSecondary)
                }
            }
        }
        .padding(.bottom, bottomInset)
    }

    /// 途中の様子: the picture the video is turning into, from the model's
    /// estimate of the finished latent (Advanced Settings).
    private func denoisePreview(_ image: CGImage, maxHeight: CGFloat) -> some View {
        VStack(spacing: 4) {
            Image(decorative: image, scale: 1)
                .resizable()
                .aspectRatio(contentMode: .fit)
                .frame(maxWidth: 640, maxHeight: maxHeight)
                .clipShape(RoundedRectangle(cornerRadius: H3Radius.control))
            Text(viewModel.isGeneratingImage
                 ? String(localized: "途中の様子（ステップ \(viewModel.denoisePreviewStep)/\(viewModel.denoisePreviewSteps)）。できあがる画像とは細部が変わります。")
                 : String(localized: "途中の様子（ステップ \(viewModel.denoisePreviewStep)/\(viewModel.denoisePreviewSteps)）。できあがる動画とは細部が変わります。"))
                .font(.caption)
                .foregroundStyle(palette.textSecondary)
        }
        .padding(.horizontal, H3Spacing.lg)
    }

    /// Several videos or a つなげて生成: which one this is and when the whole
    /// run should end, above the current video's own progress.
    private func batchTimingView(_ batch: BatchProgress, _ timing: BatchTiming) -> some View {
        VStack(spacing: 4) {
            Text(batch.chained
                 ? String(localized: "つなげて生成：全\(batch.total)本中\(batch.index)本目を生成しています")
                 : String(localized: "全\(batch.total)本中\(batch.index)本目を生成しています"))
                .font(.callout.weight(.semibold))
            ProgressView(value: timing.fraction)
                .frame(maxWidth: 260)
            Text("全体の経過 \(formatElapsed(timing.elapsed))")
                .font(.caption)
                .monospacedDigit()
            if let remaining = timing.remaining, let finishDate = timing.finishDate {
                Text("全体の残り約 \(formatElapsed(remaining))（全体の完了予定 \(formatClockTime(finishDate))）")
                    .font(.caption)
                    .monospacedDigit()
            } else {
                Text("全体の残り時間を見積り中…")
                    .font(.caption)
                    .foregroundStyle(palette.textSecondary)
            }
            Divider().frame(maxWidth: 260).padding(.top, H3Spacing.sm)
        }
    }
}

/// A project image on the stage: fitted to it, at most 1:1, zoomed and moved
/// like the video (ZoomPanStage); the percentage in its corner resets it.
private struct ImagePreviewView: View {
    let url: URL
    var zoomsHere: () -> Bool = { true }
    @State private var image: NSImage?
    @State private var pixelSize: CGSize = .zero
    @State private var zoom: CGFloat = 1
    @State private var pan: CGSize = .zero
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        ZStack(alignment: .topTrailing) {
            H3Palette(colorScheme).stage
            if let image {
                ZoomPanStage(nativeSize: pixelSize, zoom: $zoom, pan: $pan, zoomsHere: zoomsHere) {
                    Image(nsImage: image)
                        .resizable()
                        .interpolation(zoom > 2 ? .medium : .high)
                }
                Button("\(Int((zoom * 100).rounded()))%") {
                    withAnimation(.easeInOut(duration: 0.15)) { zoom = 1; pan = .zero }
                }
                .buttonStyle(.borderless)
                .font(.caption)
                .monospacedDigit()
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(.regularMaterial, in: Capsule())
                .padding(10)
                .help("ピンチ・マウスホイールで拡大縮小、ドラッグで移動、ダブルクリックかここを押すと元の大きさ")
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: H3Radius.stage))
        .task(id: url) {
            let url = url
            let loaded = await Task.detached(priority: .userInitiated) {
                ImageMetadata.loadImage(at: url).map {
                    (NSImage(cgImage: $0, size: NSSize(width: $0.width, height: $0.height)),
                     CGSize(width: $0.width, height: $0.height))
                }
            }.value
            image = loaded?.0
            pixelSize = loaded?.1 ?? .zero
        }
    }
}

/// What can be done with the image on the stage: hand it to the video form.
private struct ImageActionsView: View {
    @ObservedObject var viewModel: GenerationViewModel
    let image: ProjectImage

    var body: some View {
        HStack(spacing: H3Spacing.sm) {
            Button("この画像から動画を作る") { viewModel.makeVideo(from: image) }
                .help("この画像を最初の画像にして、動画をつくる準備をします（生成は始めません）")
            Button("この画像を編集") { viewModel.editImage(image) }
                .disabled(viewModel.isGenerating || !viewModel.imageModelCanEdit)
                .help("この画像を参照にして、プロンプトの指示で直した画像をつくる準備をします（生成は始めません）")
            Button("高解像度化…") { viewModel.pendingImageUpscale = image }
                .disabled(viewModel.isGenerating || viewModel.isUpscalingVideo)
                .help("この画像を大きくして、新しい画像をつくります（画像モデルで描き直す、AI超解像など）")
                .tutorialAnchor(.upscaleButton, viewModel.tutorial)
            Menu("その他") {
                ImageHandoffButtons(viewModel: viewModel, image: image)
                Divider()
                Button("Finderで表示") { NSWorkspace.shared.activateFileViewerSelecting([image.url]) }
            }
            .fixedSize()
        }
    }
}

/// 最後の画像に使う / 参照画像に追加 (for a video) / 編集の参照に追加 (for an
/// image edit), shared by the preview and the list.
struct ImageHandoffButtons: View {
    @ObservedObject var viewModel: GenerationViewModel
    let image: ProjectImage
    var onDone: () -> Void = {}

    var body: some View {
        Button("最後の画像に使う") {
            viewModel.useImageAsLastFrame(image)
            onDone()
        }
        Button("参照画像に追加") {
            if !viewModel.addImageAsReference(image) {
                viewModel.projectMessage = String(localized: "参照画像を使うには、このモデルにRef2VAを追加する必要があります。モデル管理の「Ref2VAを追加…」から追加できます。画像は参照に入れてあります")
            }
            onDone()
        }
        Divider()
        Button("画像の編集の参照に追加") {
            viewModel.addImageAsEditReference(image)
            onDone()
        }
        .disabled(viewModel.isGenerating || viewModel.imageEditReferences.count >= viewModel.imageReferenceLimit)
    }
}

private struct ResultActionsView: View {
    @ObservedObject var viewModel: GenerationViewModel
    let result: ResolvedResult
    @State private var showingSettings = false
    @State private var exportConfirmation: String?
    @State private var lastExportedURL: URL?
    @State private var isExporting = false

    var body: some View {
        VStack(alignment: .leading, spacing: H3Spacing.xs) {
            HStack(spacing: H3Spacing.sm) {
                Button("動画を書き出す…") { exportVideo() }
                    .keyboardShortcut("s", modifiers: .command)
                    .disabled(isExporting)
                    .tutorialAnchor(.exportVideo, viewModel.tutorial)

                Button("使用した設定…") { showingSettings = true }
                    .popover(isPresented: $showingSettings) {
                        SettingsDetailView(viewModel: viewModel, result: result) {
                            showingSettings = false
                        }
                    }

                if let url = viewModel.resultURL {
                    Button("参照に使う") { viewModel.useVideoAsReference(url) }
                        .help("この動画を参照動画としてパネルに追加します")
                        .tutorialAnchor(.useAsReference, viewModel.tutorial)
                    if !viewModel.isTemporaryResult(url) {
                        Button("Finderで表示") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                    }
                }
            }
            if let exportConfirmation {
                HStack(spacing: H3Spacing.sm) {
                    Text(exportConfirmation).font(.caption).foregroundStyle(.secondary)
                    if let lastExportedURL {
                        Button("書き出したファイルをFinderで表示") {
                            NSWorkspace.shared.activateFileViewerSelecting([lastExportedURL])
                        }
                        .font(.caption)
                    }
                }
            }
        }
    }

    private static let exportDirectoryKey = "h3c-app.lastExportDirectory"

    /// The folder the last export went to, or ~/Downloads the first time
    /// (and whenever that folder no longer exists).
    private static var initialExportDirectory: URL? {
        var isDirectory: ObjCBool = false
        if let path = UserDefaults.standard.string(forKey: exportDirectoryKey),
           FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory),
           isDirectory.boolValue {
            return URL(fileURLWithPath: path, isDirectory: true)
        }
        return FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
    }

    /// Saves the video somewhere of the user's choosing, saying it is
    /// AI-generated: always in its metadata, and in the picture's lower
    /// right unless the save panel's switch is off (AIDisclosure).
    private func exportVideo() {
        guard let sourceURL = viewModel.resultURLForExport else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = sourceURL.lastPathComponent
        panel.allowedContentTypes = [.mpeg4Movie]
        panel.directoryURL = Self.initialExportDirectory
        let options = ExportOptionsAccessory()
        panel.accessoryView = options.view
        let guardDelegate = ExportPanelDelegate(source: sourceURL)
        panel.delegate = guardDelegate
        let response = panel.runModal()
        panel.delegate = nil
        guard response == .OK, let destination = panel.url else { return }
        AIDisclosure.addsLabel = options.addsLabel
        AIDisclosure.exportsH264 = options.makesH264
        VideoQuality.export = options.quality
        GenerationMetadata.exportsSettings = options.includesSettings
        let made = viewModel.recordForExport(sourceURL)
        isExporting = true
        exportConfirmation = String(localized: "書き出しています…")
        Task {
            do {
                try await AIDisclosure.export(sourceURL, to: destination, withLabel: options.addsLabel,
                                              h264: options.makesH264, quality: options.quality)
                if let made {
                    GenerationMetadata.tag(destination, record: made.record, clips: made.clips,
                                           includeSettings: options.includesSettings)
                }
                // Remembered only once something was actually saved there.
                UserDefaults.standard.set(destination.deletingLastPathComponent().path,
                                          forKey: Self.exportDirectoryKey)
                lastExportedURL = destination
                exportConfirmation = options.addsLabel
                    ? String(localized: "保存しました: \(destination.lastPathComponent)")
                    : String(localized: "保存しました: \(destination.lastPathComponent)（公開するときは、投稿先のAI生成ラベルや説明欄で、AIで生成したことを示してください）")
            } catch {
                exportConfirmation = String(localized: "選んだ場所に保存できませんでした（詳細: \(error.localizedDescription)）")
            }
            isExporting = false
        }
    }
}

/// Keeps the save panel open, with a dialog, when the file chosen is the
/// video being exported itself: it is read while the export is written.
/// AIDisclosure.export refuses it too, for any other way in.
private final class ExportPanelDelegate: NSObject, NSOpenSavePanelDelegate {
    private let source: URL

    init(source: URL) {
        self.source = source
    }

    func panel(_ sender: Any, validate url: URL) throws {
        guard VideoUpscale.isSameFile(source, url) else { return }
        throw NSError(domain: NSCocoaErrorDomain, code: NSFileWriteNoPermissionError, userInfo: [
            NSLocalizedDescriptionKey: String(localized: "同じファイルには書き出せません"),
            NSLocalizedRecoverySuggestionErrorKey:
                String(localized: "書き出す動画そのものが選ばれています。別の名前か別の場所を選んでください。"),
        ])
    }
}

/// The save panel's switches: the AI label (AIDisclosure), the settings in
/// the file (GenerationMetadata), H.264 for players without HEVC, and the
/// quality a re-encoded export is written at. AppKit controls, not SwiftUI: the panel
/// shows its accessory view from another process (NSAccessoryViewWindow),
/// and SwiftUI checkboxes there don't take clicks - they stayed on.
private final class ExportOptionsAccessory: NSObject {
    let view: NSStackView
    private let labelBox: NSButton
    private let settingsBox: NSButton
    private let h264Box: NSButton
    private let qualityMenu: NSPopUpButton
    private let labelNote: NSTextField

    var addsLabel: Bool { labelBox.state == .on }
    var includesSettings: Bool { settingsBox.state == .on }
    var makesH264: Bool { h264Box.state == .on }
    var quality: VideoQuality { VideoQuality.allCases[max(qualityMenu.indexOfSelectedItem, 0)] }

    private static func labelNoteText(_ addsLabel: Bool) -> String {
        addsLabel
            ? String(localized: "MiniMax H3のライセンスでは、生成した動画を公開するときに、AIで生成したことをはっきり示す必要があります。ファイルの情報（メタデータ）にも、いつも記録します。")
            : String(localized: "公開するときは、投稿先のAI生成ラベルや説明欄で、AIで生成したことを示してください（例：AI-generated video created with MiniMax H3）。ファイルの情報（メタデータ）には記録します。")
    }

    private static func caption(_ text: String) -> NSTextField {
        let field = NSTextField(wrappingLabelWithString: text)
        field.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        field.textColor = .secondaryLabelColor
        field.preferredMaxLayoutWidth = 460
        field.widthAnchor.constraint(equalToConstant: 460).isActive = true
        return field
    }

    override init() {
        labelBox = NSButton(checkboxWithTitle: String(localized: "AI生成の表示を入れる（右下に「\(AIDisclosure.label)」）"),
                            target: nil, action: nil)
        labelBox.state = AIDisclosure.addsLabel ? .on : .off
        settingsBox = NSButton(checkboxWithTitle: String(localized: "プロンプトと生成の設定をファイルに記録する"),
                               target: nil, action: nil)
        settingsBox.state = GenerationMetadata.exportsSettings ? .on : .off
        labelNote = Self.caption(Self.labelNoteText(AIDisclosure.addsLabel))
        let settingsNote = Self.caption(String(localized: "動画の情報（XMP）に、IPTCの標準の項目でプロンプトと使ったモデルを、あわせて作り直すための設定を記録します。外すと、AIで生成したことと使ったモデルだけを記録します。"))
        h264Box = NSButton(checkboxWithTitle: String(localized: "H.264で書き出す（互換性重視）"), target: nil, action: nil)
        h264Box.state = AIDisclosure.exportsH264 ? .on : .off
        let h264Note = Self.caption(String(localized: "動画はHEVCで保存しています。古いWindowsなど、HEVCを再生できない相手に渡すときにオンにすると、H.264に変換して書き出します（画質は少し下がり、ファイルは大きくなることがあります）。"))
        qualityMenu = NSPopUpButton(frame: .zero, pullsDown: false)
        qualityMenu.addItems(withTitles: VideoQuality.allCases.map(\.label))
        qualityMenu.selectItem(at: VideoQuality.allCases.firstIndex(of: VideoQuality.export) ?? 1)
        let qualityRow = NSStackView(views: [NSTextField(labelWithString: String(localized: "書き出しの画質:")), qualityMenu])
        qualityRow.spacing = 6
        let qualityNote = Self.caption(String(localized: "AI生成の表示を入れるときと、H.264に変換するときに、この画質で書き直します。どちらもしないときは、保存した動画をそのまま写します。"))
        view = NSStackView(views: [labelBox, labelNote, settingsBox, settingsNote, h264Box, h264Note,
                                   qualityRow, qualityNote])
        view.orientation = .vertical
        view.alignment = .leading
        view.spacing = 4
        view.setCustomSpacing(8, after: labelNote)
        view.setCustomSpacing(8, after: settingsNote)
        view.setCustomSpacing(8, after: h264Note)
        view.edgeInsets = NSEdgeInsets(top: 12, left: 12, bottom: 12, right: 12)
        super.init()
        labelBox.target = self
        labelBox.action = #selector(labelChanged)
        // Tall enough for the longer of the label's two notes, so switching
        // it never clips the text.
        let shown = labelNote.stringValue
        var size = NSSize.zero
        for text in [Self.labelNoteText(true), Self.labelNoteText(false)] {
            labelNote.stringValue = text
            let fitting = view.fittingSize
            size = NSSize(width: max(size.width, fitting.width), height: max(size.height, fitting.height))
        }
        labelNote.stringValue = shown
        view.frame = NSRect(origin: .zero, size: size)
    }

    @objc private func labelChanged() {
        labelNote.stringValue = Self.labelNoteText(addsLabel)
    }
}

private extension GenerationViewModel {
    // Export needs the still-live temp file, which is intentionally not
    // otherwise exposed as a stable public URL (design spec: distinguish
    // the engine's temp output from a user-chosen save location).
    var resultURLForExport: URL? { resultURL }

    /// The record of the video at `url` (the .json next to it, or the temp
    /// result's), and for a joined video its clips' records.
    func recordForExport(_ url: URL) -> (record: ProjectVideoRecord, clips: [ProjectVideoRecord])? {
        func load(_ video: URL) -> ProjectVideoRecord? {
            (try? Data(contentsOf: video.deletingPathExtension().appendingPathExtension("json")))
                .flatMap { try? ProjectFiles.decoder.decode(ProjectVideoRecord.self, from: $0) }
        }
        func realPath(_ path: String) -> String? {
            path.withCString { raw in
                guard let real = realpath(raw, nil) else { return nil }
                defer { free(real) }
                return String(cString: real)
            }
        }
        guard let record = load(url)
            ?? temporaryResultRecord.flatMap({ $0.video == url.lastPathComponent ? $0 : nil }) else { return nil }
        let projectURL = project?.url
        // The record can name any path (absolute, "../", through a symbolic
        // link), and what is read here goes into the exported file: only a
        // clip's record that is in this project, once links are resolved, is
        // read - one anywhere else is left out. The file is opened once and
        // that descriptor is what is checked and read, so swapping the path
        // afterwards changes nothing.
        let projectRoot = projectURL.flatMap { realPath($0.path) }
            .map { $0.hasSuffix("/") ? $0 : $0 + "/" }
        let clips = (record.joinedClips ?? []).compactMap { stored -> ProjectVideoRecord? in
            guard let projectURL, let projectRoot else { return nil }
            let video = URL(fileURLWithPath: ProjectFiles.resolved(stored, in: projectURL))
            let fd = open(video.deletingPathExtension().appendingPathExtension("json").path,
                          O_RDONLY | O_NONBLOCK | O_CLOEXEC)
            guard fd >= 0 else { return nil }
            let file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
            var info = stat()
            var real = [CChar](repeating: 0, count: Int(MAXPATHLEN))
            guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
                  fcntl(fd, F_GETPATH, &real) == 0, String(cString: real).hasPrefix(projectRoot),
                  let data = try? file.readToEnd() else { return nil }
            return try? ProjectFiles.decoder.decode(ProjectVideoRecord.self, from: data)
        }
        return (record, clips)
    }
}

private struct SettingsDetailView: View {
    @ObservedObject var viewModel: GenerationViewModel
    let result: ResolvedResult
    var close: () -> Void = {}

    var body: some View {
        VStack(alignment: .leading, spacing: H3Spacing.sm) {
            Text("使用した設定").font(.headline)
            ScrollView {
                Text(result.settingsSummaryText)
                    .font(.caption)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxHeight: 260)

            HStack {
                Button("フォームに戻す") {
                    viewModel.applyDraft(from: result)
                    close()
                }
                .help("この動画のプロンプトと設定をパネルに戻します")
                Button("プリセットとして保存…") {
                    viewModel.presetPendingName = viewModel.presetFromResult(result)
                    close()
                }
                .help("この動画の設定（プロンプト以外）に名前を付けて保存します")
                Spacer()
                Menu("その他") {
                    Button("設定をテキストでコピー") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(result.settingsSummaryText, forType: .string)
                    }
                    Button("同じシードを使う") { viewModel.useSameSeed(from: result) }
                }
                .fixedSize()
            }
        }
        .padding(H3Spacing.lg)
        // A fixed width: the summary's prompt line would otherwise set the
        // popover's width and push it past the window's edges.
        .frame(width: 440)
    }
}
