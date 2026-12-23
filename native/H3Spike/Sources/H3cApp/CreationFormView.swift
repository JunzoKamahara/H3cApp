import H3Engine
import QuickLook
import SwiftUI

// Shown in grey while the prompt is empty; Tab turns it into real text.
// One is picked at random, and a new one each time the prompt is cleared.
private let promptSuggestions = [
    // The site's examples (index, joined example, enlarging comparison).
    "A small orange cat plays with a ball of yarn on a wooden floor in soft afternoon light. Static camera, gentle movement. Soft room ambience, no speech, no music.",
    "A street musician plays an acoustic guitar in a quiet stone plaza at dusk, warm lights in the windows behind him. Slow push-in camera. Gentle guitar melody, distant footsteps, no speech.",
    "A fluffy orange cat sits on a wooden windowsill, watching the garden outside. The cat slowly turns its head and gently moves its ears. Soft afternoon sunlight, a calm atmosphere, a fixed camera, realistic video. Quiet outdoor ambience and birds chirping. No speech, no subtitles.",
    "A young woman with long dark hair and freckles, wearing a chunky knitted sweater, turns her head toward the camera and smiles while the wind moves her hair, soft daylight, photorealistic",
    "Anime style, hand-drawn look. A girl with short pink hair in a blue school uniform runs along a seaside road, her hair and skirt flowing, bright summer clouds behind her.",
    "A cat playing with a ball of yarn.",
    // Short ones.
    "A red fox walks through fresh snow in a pine forest.",
    "Waves crash against a rocky shore at sunset.",
    "A street musician plays the violin on a rainy night in Paris.",
    "A hummingbird hovers beside a bright red flower.",
    "A steam train crosses a stone bridge in the mountains.",
    "A barista pours latte art into a cup of coffee.",
    "Children laugh as they run through a field of sunflowers.",
    "A campfire crackles under a sky full of stars.",
    "A golden retriever splashes into a lake to fetch a stick.",
]

// The same for the image side.
private let imagePromptSuggestions = [
    "A portrait photograph of an elderly potter in a sunlit workshop, shaping a clay bowl on a wheel, shelves of glazed ceramics behind him, shallow depth of field, natural window light.",
    "A yellow enamel teapot and a white cup on a blue wooden table, with a small handwritten sign that reads \"OPEN\" leaning against the teapot.",
    "A red fox standing in fresh snow at the edge of a pine forest, soft morning light, photorealistic.",
    "Anime style, hand-drawn look. A girl with short pink hair in a blue school uniform stands on a seaside road, bright summer clouds behind her.",
    "A lighthouse on a rocky cliff at sunset, long exposure, waves blurred into mist.",
    "A bowl of ramen on a wooden counter, steam rising, seen from above.",
]

private func randomPromptSuggestion(for kind: GenerationKind = .video, excluding current: String? = nil) -> String {
    let suggestions = kind == .image ? imagePromptSuggestions : promptSuggestions
    return suggestions.filter { $0 != current }.randomElement() ?? suggestions[0]
}

struct CreationFormView: View {
    @ObservedObject var viewModel: GenerationViewModel
    @ObservedObject var library: ModelLibrary
    @Binding var showingModelManager: Bool
    @ObservedObject private var presetStore = PresetStore.shared
    // Floating-panel placement, owned by ContentView: offset from the
    // bottom-centre home position, clamped to `bounds` (the window).
    @Binding var offset: CGSize
    @Binding var isCollapsed: Bool
    var bounds: CGSize
    @Environment(\.colorScheme) private var colorScheme
    @State private var dragBase: CGSize?
    /// The panel's own height, so moving it (and opening it once moved)
    /// keeps all of it inside the window.
    @State private var panelHeight: CGFloat = 0
    /// The input file shown in Quick Look (clicking its name).
    @State private var quickLookURL: URL?
    @State private var showingClipEditor = false
    @State private var showingCorrectionSetup = false
    @ObservedObject private var correction = CodecOPSDCorrection.shared
    /// The image model whose setup sheet is open.
    @State private var imageModelSetup: H3ImageModel?
    @State private var showingImageSeed = false
    @State private var showingCustomImageSize = false
    @State private var showingCustomVideoSize = false
    /// 「RefModとして保存…」 for this reference (RefModExtractSheet).
    @State private var refModSources: RefModSources?
    @State private var promptSuggestion = randomPromptSuggestion()
    /// The input method is converting text not yet in the prompt
    /// (PromptTextView.onComposingChange): the suggestion is hidden.
    @State private var promptComposing = false

    private var palette: H3Palette { H3Palette(colorScheme) }

    static let panelWidth: CGFloat = 640

    var body: some View {
        VStack(alignment: .leading, spacing: H3Spacing.md) {
            dragHandle
            if !isCollapsed {
                topRow
                // The image side has none of these: no input images,
                // continuation, lip sync or clips.
                if viewModel.generationKind == .video {
                    if viewModel.creationMethod == .image {
                        imageInputSection
                    }
                    if viewModel.continuation != nil {
                        continuationSection
                    }
                    lipSyncSection
                    if viewModel.isChained {
                        ClipPromptsSection(viewModel: viewModel, showingEditor: $showingClipEditor)
                    }
                } else if !viewModel.imageEditReferences.isEmpty {
                    imageEditSection
                }
                promptSection
            }
            bottomBar
        }
        .padding(.horizontal, H3Spacing.lg)
        .padding(.bottom, H3Spacing.lg)
        .padding(.top, 6)
        .frame(width: Self.panelWidth)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(palette.border, lineWidth: 1))
        .shadow(color: .black.opacity(0.25), radius: 18, y: 6)
        .background(GeometryReader { geometry in
            Color.clear
                .onAppear { panelHeight = geometry.size.height }
                .onChange(of: geometry.size.height) { _, height in panelHeight = height }
        })
        // Opened (taller) or the window made smaller: back inside.
        .onChange(of: panelHeight) { _, _ in offset = clamped(offset) }
        .onChange(of: bounds) { _, _ in offset = clamped(offset) }
        // Here, not beside the references: Pika-H3-Flex is planned for too.
        .task(id: viewModel.generationPlanKey) { await viewModel.refreshGenerationPlan() }
        .quickLookPreview($quickLookURL)
        .sheet(item: $imageModelSetup) { model in
            H3ImageModelSetupView(library: library, model: model, busy: viewModel.isGeneratingImage) {
                imageModelSetup = nil
            }
        }
        .sheet(isPresented: $showingCustomImageSize) {
            CustomImageSizeSheet(viewModel: viewModel) { showingCustomImageSize = false }
        }
        .sheet(isPresented: $showingCustomVideoSize) {
            CustomVideoSizeSheet(viewModel: viewModel) { showingCustomVideoSize = false }
        }
        .sheet(isPresented: $showingClipEditor) {
            CustomClipsSheet(viewModel: viewModel, library: library, isPresented: $showingClipEditor)
        }
        .sheet(item: $refModSources) { sources in
            RefModExtractSheet(sources: sources.references, viewModel: viewModel, library: library, isPresented: Binding(
                get: { refModSources != nil }, set: { if !$0 { refModSources = nil } }))
        }
        .sheet(item: $viewModel.pendingRefModBundle) { choice in
            RefModMemberPickerSheet(choice: choice, onCancel: { viewModel.pendingRefModBundle = nil }) { members in
                for member in members {
                    viewModel.referenceImages.append(
                        H3ReferenceInput(kind: .refmod, path: choice.path, member: Int32(member)))
                }
                viewModel.pendingRefModBundle = nil
            }
        }
    }

    // MARK: 移動・折りたたみ

    /// Drag to move the panel anywhere over the preview; double-click to
    /// put it back at the bottom centre.
    private var dragHandle: some View {
        ZStack {
            Capsule()
                .fill(palette.textSecondary.opacity(0.45))
                .frame(width: 44, height: 5)
            // Collapsed, the bottom row is the (much larger) open target.
            if !isCollapsed {
                HStack {
                    Spacer()
                    Button {
                        withAnimation(.easeInOut(duration: 0.15)) { isCollapsed = true }
                    } label: {
                        Image(systemName: "chevron.down")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(palette.textSecondary)
                            .frame(width: 40, height: 22)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help("パネルを折りたたむ")
                }
            }
        }
        .frame(maxWidth: .infinity)
        .frame(height: 22)
        .contentShape(Rectangle())
        .gesture(
            // Measured in the window: in the handle's own space the
            // translation shrinks as the panel moves under the pointer,
            // and the panel falls behind it.
            DragGesture(minimumDistance: 2, coordinateSpace: .global)
                .onChanged { value in
                    let base = dragBase ?? offset
                    dragBase = base
                    offset = clamped(CGSize(width: base.width + value.translation.width,
                                            height: base.height + value.translation.height))
                }
                .onEnded { _ in dragBase = nil }
        )
        .onTapGesture(count: 2) { withAnimation { offset = .zero } }
        .help("ドラッグで移動、ダブルクリックで元の位置へ")
    }

    /// The panel sits 20 pt above the window's bottom edge (ContentView);
    /// it may go up until its top is 8 pt below the window's top.
    private func clamped(_ proposed: CGSize) -> CGSize {
        let maxX = max(0, (bounds.width - Self.panelWidth) / 2 - 8)
        let height = panelHeight > 0 ? panelHeight : 140
        let maxUp = max(0, bounds.height - 20 - height - 8)
        return CGSize(width: min(max(proposed.width, -maxX), maxX),
                      height: min(max(proposed.height, -maxUp), 0))
    }

    // MARK: 作り方・プリセット・詳細設定

    private var presetMenu: some View {
        Menu {
            if presetStore.presets.isEmpty {
                Text("保存したプリセットはありません")
            } else {
                ForEach(presetStore.presets) { preset in
                    let name = preset.id == presetStore.defaultID
                        ? String(localized: "\(preset.name)（デフォルト）") : preset.name
                    Button {
                        viewModel.applyPreset(preset)
                    } label: {
                        if preset.id == viewModel.activePresetID {
                            Label(name, systemImage: "checkmark")
                        } else {
                            Text(name)
                        }
                    }
                }
            }
            Divider()
            Button("現在の設定をプリセットとして保存…") {
                viewModel.presetPendingName = viewModel.presetFromCurrentSettings()
            }
            if !presetStore.presets.isEmpty {
                // New windows without a project start from the default, and
                // 詳細設定's "変更あり" is measured against it.
                Menu("デフォルトにする") {
                    ForEach(presetStore.presets) { preset in
                        Toggle(preset.name, isOn: Binding(
                            get: { presetStore.defaultID == preset.id },
                            set: { presetStore.setDefault(id: $0 ? preset.id : nil) }))
                    }
                    Divider()
                    Toggle("なし（アプリの既定値）", isOn: Binding(
                        get: { presetStore.defaultID == nil || presetStore.defaultPreset == nil },
                        set: { if $0 { presetStore.setDefault(id: nil) } }))
                }
                Menu("削除") {
                    ForEach(presetStore.presets) { preset in
                        Button(preset.name) { viewModel.deletePreset(id: preset.id) }
                    }
                }
            }
        } label: {
            // The preset in use, marked when the form has moved off it.
            if let active = viewModel.activePreset {
                Label(active.modified ? String(localized: "\(active.preset.name)・変更あり") : active.preset.name,
                      systemImage: "square.stack")
            } else {
                Label("プリセット", systemImage: "square.stack")
            }
        }
        .fixedSize()
        .help("形・大きさ・長さと詳細設定をまとめて保存・適用します（プロンプトは含みません）")
    }

    /// What is made (videos or images) leads; the rest is the video's: its
    /// 作り方, and the presets and 詳細設定, which hold the video's settings.
    /// (The prompt box's own row has no room for the switch: with it, the
    /// video's chips and 続きを生成 no longer fit the panel.)
    private var topRow: some View {
        HStack(spacing: H3Spacing.sm) {
            kindMenu
            if viewModel.generationKind == .video {
                Picker("作り方", selection: $viewModel.creationMethod) {
                    ForEach(CreationMethod.allCases) { method in
                        Text(method.label).tag(method)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 170)

                Spacer(minLength: 0)

                presetMenu

                Button {
                    viewModel.showingAdvancedSettings = true
                } label: {
                    Label(viewModel.hasSettingsChanges ? String(localized: "詳細設定・変更あり") : String(localized: "詳細設定"),
                          systemImage: "slider.horizontal.3")
                }
                .help("詳細設定を開く（⌘,）")
            } else {
                Button {
                    viewModel.chooseImageEditReferences()
                } label: {
                    Label("参照画像を追加…", systemImage: "photo.badge.plus")
                }
                .disabled(viewModel.isGenerating || viewModel.imageEditReferences.count >= viewModel.imageReferenceLimit
                          || !viewModel.imageModelCanEdit)
                .help(viewModel.imageModelCanEdit
                      ? String(localized: "手元の画像を参照にして、プロンプトの指示で直した画像をつくります（画像の編集）。プロジェクトの画像は一覧やプレビューの「この画像を編集」から選べます")
                      : String(localized: "この画像モデルは、まだ画像の編集に対応していません"))
                .tutorialAnchor(.editReferences, viewModel.tutorial)
                Spacer(minLength: 0)
                imageSeedButton
            }
        }
    }

    // MARK: 画像のシード

    /// The image side's seed: drawn anew for every image, or given. With
    /// several images only the first uses a given seed.
    private var imageSeedButton: some View {
        Button {
            showingImageSeed = true
        } label: {
            Label(viewModel.imageSeedFixed
                    ? (UInt64(viewModel.imageSeedText) != nil ? String(localized: "シード \(viewModel.imageSeedText)")
                                                            : String(localized: "シード（未入力）"))
                    : String(localized: "シード: 毎回変える"),
                  systemImage: "dice")
                .lineLimit(1)
        }
        .disabled(viewModel.isGenerating)
        .help("画像のランダムさを決める値（シード）です。固定すると、同じ設定で同じ画像ができます")
        .popover(isPresented: $showingImageSeed, arrowEdge: .bottom) {
            VStack(alignment: .leading, spacing: H3Spacing.sm) {
                Text("ランダムさ").font(.caption).foregroundStyle(palette.textSecondary)
                Picker("ランダムさ", selection: Binding(
                    get: { !viewModel.imageSeedFixed },
                    set: { useRandom in viewModel.imageSeedFixed = !useRandom }
                )) {
                    Text("毎回変える").tag(true)
                    Text("固定する").tag(false)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 240)
                if viewModel.imageSeedFixed {
                    TextField("シード値", text: $viewModel.imageSeedText)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 240)
                    if UInt64(viewModel.imageSeedText) == nil {
                        Text(viewModel.imageSeedText.isEmpty
                             ? String(localized: "シード値を入力してください")
                             : String(localized: "シード値は0〜18446744073709551615の整数にしてください"))
                            .font(.caption).foregroundStyle(palette.errorColor)
                    }
                    if viewModel.imageCount > 1 {
                        Text("複数枚をつくるときは、1枚目だけがこのシードを使います。")
                            .font(.caption).foregroundStyle(palette.textSecondary)
                    }
                }
                if let seed = viewModel.displayedImage?.record?.seed {
                    Button("表示中の画像のシードを使う（\(seed)）") {
                        viewModel.imageSeedFixed = true
                        viewModel.imageSeedText = seed
                    }
                    .font(.caption)
                }
            }
            .padding(H3Spacing.md)
            .frame(width: 272, alignment: .leading)
        }
    }

    // MARK: 画像の編集（参照画像）

    /// The pictures an image is edited from, in the order the prompt
    /// numbers them.
    private var imageEditSection: some View {
        VStack(alignment: .leading, spacing: H3Spacing.sm) {
            HStack(alignment: .firstTextBaseline) {
                Text("画像の編集").font(.caption.weight(.semibold))
                Spacer()
                Button("参照をすべて取り除く", systemImage: "xmark.circle") {
                    viewModel.removeAllImageEditReferences()
                }
                .font(.caption)
                .disabled(viewModel.isGenerating)
                .help("参照画像をすべて外して、プロンプトだけで画像をつくる形に戻します")
            }
            Text("参照画像をもとに、プロンプトの指示で直した画像をつくります。プロンプトでは <Picture 1> のように番号で呼びます（例: Edit <Picture 1>. Replace the cup with a bird. Keep everything else.）。")
                .font(.caption)
                .foregroundStyle(palette.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(alignment: .top, spacing: H3Spacing.sm) {
                    ForEach(Array(viewModel.imageEditReferences.enumerated()), id: \.element) { index, path in
                        EditReferenceTile(
                            number: index + 1, path: path, count: viewModel.imageEditReferences.count,
                            preview: { quickLookURL = $0 },
                            insertTag: { viewModel.appendPictureTag(index + 1) },
                            move: { viewModel.moveImageEditReference(at: index, by: $0) },
                            remove: { viewModel.removeImageEditReference(at: index) })
                    }
                }
            }
            .disabled(viewModel.isGenerating)
            imageCodecopsdToggle
            if let plan = viewModel.currentImagePlan {
                imagePlanView(plan)
            }
        }
        .task(id: viewModel.imagePlanKey) { await viewModel.refreshImagePlan() }
        .padding(H3Spacing.md)
        .background(palette.surfaceMuted)
        .clipShape(RoundedRectangle(cornerRadius: H3Radius.control))
    }

    /// 参照を圧縮（実験的）on an edit: off by default; greyed out, with the
    /// reason, for P-H3-Image.
    private var imageCodecopsdToggle: some View {
        VStack(alignment: .leading, spacing: 2) {
            // Shown off while it cannot be used, as on the video form.
            Toggle("参照を圧縮（実験的）", isOn: Binding(
                get: { viewModel.useImageCodecOPSD },
                set: { viewModel.compressImageReferences = $0 }))
                .disabled(viewModel.isGenerating || viewModel.imageCodecopsdUnavailableReason != nil)
                .help("参照画像を解析し、細かい模様の少ない部分を生成の計算から外します。参照が多く大きいほど速くなりますが、外した部分が参照どおりにならないことがあります。")
            if let reason = viewModel.imageCodecopsdUnavailableReason {
                Text(reason)
                    .font(.caption)
                    .foregroundStyle(palette.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .font(.caption)
    }

    /// What the edit's references add (h3_image_plan), and whether it fits.
    private func imagePlanView(_ plan: H3GenerationPlan) -> some View {
        let gib = 1024.0 * 1024.0 * 1024.0
        let peak = String(format: "%.1f", Double(plan.peakBytes) / gib)
        let memory = String(format: "%.0f", Double(plan.memoryBytes) / gib)
        return VStack(alignment: .leading, spacing: 2) {
            Text("参照で増えるトークン: \(plan.ditReferenceTokens + plan.visionTokens)（参照が多く大きいほど、時間がかかります）")
            Text("必要なメモリの目安: 約\(peak) GB（このMacは\(memory) GB）")
            switch plan.verdict {
            case .ok:
                EmptyView()
            case .tight:
                Text("メモリに余裕がありません。スワップが起きて、かなり遅くなる見込みです")
                    .foregroundStyle(palette.errorColor)
            case .tooLarge:
                Text(plan.textTokens > plan.textTokenLimit
                     ? String(localized: "参照画像が多すぎて生成できません。参照の数を減らしてください")
                     : String(localized: "このMacのメモリでは生成できない大きさです。参照の数を減らすか、サイズを下げてください"))
                    .foregroundStyle(palette.errorColor)
            }
        }
        .font(.caption)
        .foregroundStyle(palette.textSecondary)
        .fixedSize(horizontal: false, vertical: true)
    }

    // MARK: 画像入力

    private var imageInputSection: some View {
        VStack(alignment: .leading, spacing: H3Spacing.sm) {
            // Here rather than next to 文章から・画像から: both segmented
            // pickers plus プリセット and 詳細設定 were wider than the panel,
            // and the fixed-size row pushed out past both edges.
            Picker("画像の使い方", selection: $viewModel.imageInputMode) {
                ForEach(ImageInputMode.allCases) { mode in
                    Text(mode.label).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .fixedSize()
            .tutorialAnchor(.imageInput, viewModel.tutorial)
            switch viewModel.imageInputMode {
            case .firstLastFrame:
                Text("この画像から動き始めます。").font(.caption).foregroundStyle(palette.textSecondary)
                ImagePickerRow(label: String(localized: "最初の画像"), path: $viewModel.firstFramePath,
                               choose: viewModel.pickFirstFrame) { quickLookURL = $0 }
                if viewModel.lastFramePath != nil {
                    ImagePickerRow(label: String(localized: "最後の画像"), path: $viewModel.lastFramePath,
                                   choose: viewModel.pickLastFrame) { quickLookURL = $0 }
                } else {
                    Button("最後の画像も指定…") { viewModel.pickLastFrame() }
                        .font(.caption)
                }

            case .referenceImage:
                Text("画像・動画・音声の特徴を参考にして動画をつくります。最初のフレームが同じになるとは限りません。音声だけを参照にすることはできないので、画像か動画と組み合わせて追加してください。保存済みのRefMod（符号化した参照）も加えられます。")
                    .font(.caption)
                    .foregroundStyle(palette.textSecondary)
                HStack {
                    Text("参照画像・動画・音声").font(.caption).foregroundStyle(palette.textSecondary)
                    Spacer()
                    Menu("RefModを追加…") {
                        ForEach(library.refmods) { entry in
                            Button(entry.name) { viewModel.addReference(path: entry.path) }
                        }
                        if !library.refmods.isEmpty { Divider() }
                        Button("ファイルを選ぶ…") {
                            if let path = chooseFile(allowedContentTypes: safetensorsTypes, startingIn: defaultRefModDirectory) {
                                viewModel.addReference(path: path)
                            }
                        }
                    }
                    .fixedSize()
                    .help("保存済みのRefMod（符号化した参照）を参照に加えます。モデル管理のRefModに一覧があります。")
                    Button("ファイルを選ぶ…") { viewModel.addReferenceImages() }
                }
                if !viewModel.referenceImages.isEmpty {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(Array(viewModel.referenceImages.enumerated()), id: \.element.id) { index, reference in
                            if reference.kind == .refmod {
                                RefModReferenceRow(
                                    library: library, path: reference.path, member: reference.member,
                                    strength: Binding(
                                        get: { reference.strength },
                                        set: { viewModel.setReferenceStrength(id: reference.id, $0) }),
                                    number: index + 1,
                                    onRemove: { viewModel.removeReferenceImages(at: IndexSet(integer: index)) })
                            } else {
                                HStack {
                                    Image(systemName: referenceIcon(for: reference.kind))
                                        .foregroundStyle(palette.textSecondary)
                                    Text(verbatim: "\(index + 1).").font(.caption)
                                    FileLink(path: reference.path) { quickLookURL = $0 }
                                    Spacer()
                                    if reference.kind == .video {
                                        Toggle("音も使う", isOn: Binding(
                                            get: { reference.includeEmbeddedAudio },
                                            set: { viewModel.setReferenceSound(id: reference.id, $0) }))
                                            .toggleStyle(.checkbox)
                                            .font(.caption)
                                            // Can always be turned off again.
                                            .disabled(!reference.includeEmbeddedAudio
                                                      && ReferenceMedia.seconds(of: reference.path)?.sound == nil)
                                            .help("動画の音も参照にします。プロンプトでは、「音も使う」をオンにした動画と音声ファイルを、上から順に<Audio 1>、<Audio 2>と呼びます。")
                                    }
                                    Button("RefModとして保存…") { refModSources = RefModSources(references: [reference]) }
                                        .font(.caption)
                                        .help("この参照を一度だけ符号化してRefModファイルに保存します。")
                                    Button("取り除く") {
                                        viewModel.removeReferenceImages(at: IndexSet(integer: index))
                                    }
                                    .font(.caption)
                                }
                            }
                        }
                    }
                    let images = viewModel.referenceImages.filter { $0.kind == .image }
                    if images.count > 1 {
                        Button("画像をまとめてRefModに…") { refModSources = RefModSources(references: images) }
                            .font(.caption)
                            .help("参照の画像を1つのRefModにまとめます（1枚ずつ符号化して並べる、ComfyUI-MiniMaxH3Modの「stack」と同じ形）。同じキャラクターを何枚か写した画像に向きます。")
                    }
                    codecopsdToggle
                    if let plan = viewModel.currentGenerationPlan {
                        referencePlanView(plan)
                    }
                }
            }
        }
        .padding(H3Spacing.md)
        .background(palette.surfaceMuted)
        .clipShape(RoundedRectangle(cornerRadius: H3Radius.control))
    }

    /// 参照を圧縮（実験的）(CodecOPSD.swift): off by default; greyed out,
    /// with the reason, where it was not verified.
    private var codecopsdToggle: some View {
        VStack(alignment: .leading, spacing: 2) {
            // Shown off while it cannot be used: the stored choice comes
            // back when the form allows it again.
            Toggle("参照を圧縮（実験的）", isOn: Binding(
                get: { viewModel.useCodecOPSD },
                set: { viewModel.codecopsdChoice = $0 }))
                .disabled(viewModel.codecopsdUnavailableReason != nil)
                .help("参照の画像・動画を解析し、動きや細かい模様の少ない部分を生成の計算から外します。参照動画が長いほど速くなりますが、外した部分（動かない背景など）が参照どおりにならないことがあります。")
            Group {
                if let reason = viewModel.codecopsdUnavailableReason {
                    Text(reason)
                } else if let note = viewModel.codecopsdNote {
                    Text(note)
                }
            }
            .font(.caption)
            .foregroundStyle(palette.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
            if viewModel.codecopsdCorrectionOffered {
                codecopsdCorrectionToggle
                    .padding(.leading, H3Spacing.md)
                    .padding(.top, 4)
            }
        }
        .sheet(isPresented: $showingCorrectionSetup) {
            CodecOPSDCorrectionSetupView { showingCorrectionSetup = false }
        }
    }

    /// 参照補正（実験的）(CodecOPSDCorrection.swift), under 参照を圧縮 with
    /// Pika-H3-Flex: off by default, and off again when compression is.
    private var codecopsdCorrectionToggle: some View {
        VStack(alignment: .leading, spacing: 2) {
            Toggle("参照補正を使う（実験的）", isOn: Binding(
                get: { viewModel.useCodecOPSDCorrection },
                set: { viewModel.correctReferences = $0 }))
                .disabled(viewModel.codecopsdCorrectionUnavailableReason != nil)
                .help("圧縮で残した参照の行だけを、専用の追加モデル（CodecOPSD-H3-Ref2VA）で補います。")
            Group {
                if let reason = viewModel.codecopsdCorrectionUnavailableReason {
                    Text(reason)
                } else {
                    Text("圧縮後に人物や構図が崩れたときにお試しください。生成時間が長くなり、人物の見た目が変わる場合があります。")
                }
            }
            .font(.caption)
            .foregroundStyle(palette.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
            if viewModel.useCodecOPSDCorrection, correction.state.path == nil {
                if let problem = correction.state.problem, correction.state != .none {
                    Text(problem)
                        .font(.caption)
                        .foregroundStyle(palette.errorColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if correction.state != .checking {
                    Button("参照補正モデルを入手（約\(guideGigabytes(CodecOPSDCorrectionRelease.bytes))）…") {
                        showingCorrectionSetup = true
                    }
                    .controlSize(.small)
                    .disabled(viewModel.isGenerating)
                }
            }
        }
    }

    /// What the references add (h3_plan_generation), and whether it fits.
    private func referencePlanView(_ plan: H3GenerationPlan) -> some View {
        let gib = 1024.0 * 1024.0 * 1024.0
        let ratio = String(format: "%.1f", plan.ditCostRatio)
        let peak = String(format: "%.1f", Double(plan.peakBytes) / gib)
        let memory = String(format: "%.0f", Double(plan.memoryBytes) / gib)
        return VStack(alignment: .leading, spacing: 2) {
            if plan.referenceVideoFrames > 0 {
                Text("参照動画は最初の\(plan.referenceVideoFrames)コマを\(plan.referenceVideoWidth)×\(plan.referenceVideoHeight)で使います")
            }
            Text("参照で増えるトークン: \(plan.ditReferenceTokens)（生成の計算は参照なしの約\(ratio)倍）")
            Text("テキストエンコーダー: \(plan.textTokens)トークン（上限 \(plan.textTokenLimit)）")
            Text("必要なメモリの目安: 約\(peak) GB（このMacは\(memory) GB）")
            switch plan.verdict {
            case .ok:
                EmptyView()
            case .tight:
                Text("メモリに余裕がありません。スワップが起きて、かなり遅くなる見込みです")
                    .foregroundStyle(palette.errorColor)
            case .tooLarge where plan.codecopsd?.needsMask == true:
                Text("圧縮しない場合の見積もりではメモリが足りません。参照を読んで圧縮の量が決まってから判断します")
                    .foregroundStyle(palette.errorColor)
            case .tooLarge:
                Text(plan.textTokens > plan.textTokenLimit
                     ? String(localized: "テキストエンコーダーの上限を超えるので生成できません。参照動画を短くするか、参照の数を減らしてください")
                     : String(localized: "このMacのメモリでは生成できません。参照動画を短くするか、サイズや秒数を下げてください"))
                    .foregroundStyle(palette.errorColor)
            }
        }
        .font(.caption)
        .foregroundStyle(palette.textSecondary)
        .fixedSize(horizontal: false, vertical: true)
    }

    // MARK: 続きを作る (continuation)

    @ViewBuilder
    private var continuationSection: some View {
        if let continuation = viewModel.continuation {
            VStack(alignment: .leading, spacing: H3Spacing.sm) {
                Text("この動画の続きをつくります。最後の\(continuation.frames)コマ（約0.9秒）を引き継ぐので、できる動画の最初の部分は元の動画の終わりと同じになります。つなぐときは「プロジェクトの動画」の「ここまでをつないで書き出す」を使います。")
                    .font(.caption)
                    .foregroundStyle(palette.textSecondary)
                if let enlargement = continuation.enlargement {
                    Text("拡大した動画の続きです。続きは元の大きさでつくってから、同じように\(enlargement.factor.label)に拡大します（\(enlargement.upscaler.label)）。")
                        .font(.caption)
                        .foregroundStyle(palette.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                HStack {
                    Image(systemName: "arrow.turn.down.right").foregroundStyle(palette.textSecondary)
                        .tutorialAnchor(.continuation, viewModel.tutorial)
                    Text("続き").font(.caption)
                    FileLink(path: continuation.videoURL.path) { quickLookURL = $0 }
                    Spacer()
                    Button("取り除く") { viewModel.continuation = nil }
                }
            }
            .padding(H3Spacing.md)
            .background(palette.surfaceMuted)
            .clipShape(RoundedRectangle(cornerRadius: H3Radius.control))
        }
    }

    // MARK: 音声に合わせる (lip sync)

    /// Forced audio: the chosen file's audio becomes the soundtrack and the
    /// picture is generated to match it. A one-line button until a file is
    /// chosen, so the panel stays as small as before for everyone else.
    @ViewBuilder
    private var lipSyncSection: some View {
        if let path = viewModel.forcedAudioPath {
            VStack(alignment: .leading, spacing: H3Spacing.sm) {
                Text("この音声に合わせて、口の動きなどの映像をつくります。動画の音は、この音声そのものになります。")
                    .font(.caption)
                    .foregroundStyle(palette.textSecondary)
                HStack {
                    Image(systemName: "waveform").foregroundStyle(palette.textSecondary)
                    Text("音声").font(.caption)
                    FileLink(path: path) { quickLookURL = $0 }
                    Spacer()
                    TextField("開始位置", value: $viewModel.forcedAudioOffset,
                              format: .number.precision(.fractionLength(0 ... 2)))
                        .textFieldStyle(.roundedBorder)
                        .multilineTextAlignment(.trailing)
                        .frame(width: 64)
                        .help("音声の何秒目から使うか")
                    Text("秒から").font(.caption)
                        .tutorialAnchor(.lipSync, viewModel.tutorial)
                    Button("変更…") { viewModel.pickForcedAudio() }
                    Button("取り除く") { viewModel.forcedAudioPath = nil }
                }
            }
            .padding(H3Spacing.md)
            .background(palette.surfaceMuted)
            .clipShape(RoundedRectangle(cornerRadius: H3Radius.control))
        } else {
            Button {
                viewModel.pickForcedAudio()
            } label: {
                Label("音声に合わせる（リップシンク）…", systemImage: "waveform")
            }
            .font(.caption)
            .help("音声ファイルを選ぶと、その音声に合わせた映像をつくります")
        }
    }

    private func referenceIcon(for kind: H3ReferenceKind) -> String {
        switch kind {
        case .video, .videoAudio: return "video"
        case .audio: return "waveform"
        case .image: return "photo"
        case .refmod: return "cube"
        }
    }

    // MARK: 動画の内容 (プロンプト)

    private var promptSection: some View {
        VStack(alignment: .leading, spacing: H3Spacing.sm) {
            // Composer layout: the basic shape/size/length choices and the
            // generate button live in a toolbar along the bottom edge of the
            // prompt box. Return generates, Shift+Return starts a new line.
            VStack(spacing: 0) {
                ZStack(alignment: .topLeading) {
                    // Each side has its own prompt, kept while the other is used.
                    PromptTextView(text: viewModel.generationKind == .image ? $viewModel.imagePrompt : $viewModel.prompt,
                                   suggestion: promptSuggestion,
                                   onSubmit: { viewModel.requestGenerate() },
                                   onComposingChange: { promptComposing = $0 })
                    .frame(height: 84)
                    .tutorialAnchor(.prompt, viewModel.tutorial)
                    .onChange(of: shownPrompt.isEmpty) { wasEmpty, isEmpty in
                        if isEmpty && !wasEmpty {
                            promptSuggestion = randomPromptSuggestion(for: viewModel.generationKind, excluding: promptSuggestion)
                        }
                    }
                    .onChange(of: viewModel.generationKind) { _, kind in
                        promptSuggestion = randomPromptSuggestion(for: kind)
                    }
                    if shownPrompt.isEmpty && !promptComposing {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(promptSuggestion)
                                .font(.body)
                                .lineLimit(3)
                            Text("Tabで入力 ・ Enterで生成 ・ Shift+Enterで改行")
                                .font(.caption)
                        }
                        .foregroundStyle(palette.textSecondary.opacity(0.75))
                        .padding(.horizontal, 11)
                        .padding(.vertical, 8)
                        .allowsHitTesting(false)
                    }
                }
                HStack(spacing: H3Spacing.sm) {
                    if viewModel.generationKind == .image {
                        // The video's model is in the window's toolbar.
                        imageModelMenu
                        imageAspectMenu
                        imageSizeMenu
                        imageCountMenu
                        Spacer(minLength: 0)
                        importImagesButton
                    } else {
                        aspectMenu
                        sizeMenu
                        durationMenu
                        // Several videos are kept in a project: without one,
                        // generating asks for it (BatchProjectSheet).
                        batchMenu
                        Spacer(minLength: 0)
                        continueButtons
                    }
                    generateButton
                }
                .padding(.horizontal, 8)
                .padding(.bottom, 8)
            }
            .background(palette.surface)
            .clipShape(RoundedRectangle(cornerRadius: H3Radius.editor))
            .overlay(
                RoundedRectangle(cornerRadius: H3Radius.editor)
                    .stroke(palette.border, lineWidth: 1)
            )

        }
    }

    /// The prompt the box shows: the video's or the image's.
    private var shownPrompt: String {
        viewModel.generationKind == .image ? viewModel.imagePrompt : viewModel.prompt
    }

    // MARK: 動画・画像の切り替えと画像モデル

    private var kindMenu: some View {
        Menu {
            Picker("つくるもの", selection: $viewModel.generationKind) {
                ForEach(GenerationKind.allCases) { kind in
                    Label(kind.label, systemImage: kind.systemImage).tag(kind)
                }
            }
            .pickerStyle(.inline)
        } label: {
            composerChip(systemImage: viewModel.generationKind.systemImage, text: viewModel.generationKind.label)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .disabled(viewModel.isGenerating)
        .help("動画をつくるか、画像をつくるかを切り替えます。それぞれのプロンプトと設定は別々に保たれます")
        .tutorialAnchor(.kind, viewModel.tutorial)
    }

    /// The image model in use. Without one, the way to add it.
    private var imageModelMenu: some View {
        let active = library.activeImageModel
        return Menu {
            if !library.imageModels.isEmpty {
                Picker("画像モデル", selection: Binding(
                    get: { active?.id },
                    set: { id in if let id { library.selectImageModel(id: id) } }
                )) {
                    ForEach(library.imageModels) { model in
                        Text(model.name).tag(Optional(model.id))
                    }
                }
                .pickerStyle(.inline)
                Divider()
            }
            // The text encoder MiniMax H3 Image reads: the shared 32B or a
            // light one (P-H3-Image has its own).
            Picker("テキストエンコーダ", selection: $viewModel.imageTextEncoder) {
                ForEach(TextEncoderChoice.allCases) { choice in
                    Text(choice.isReady ? choice.label : String(localized: "\(choice.label)（未準備）")).tag(choice)
                }
            }
            .pickerStyle(.inline)
            if viewModel.imageTextEncoder != .standard {
                Button(viewModel.imageTextEncoder.isReady ? String(localized: "テキストエンコーダの管理…")
                                                          : String(localized: "テキストエンコーダの準備…")) {
                    viewModel.textEncoderSetupShown = viewModel.imageTextEncoder
                }
            }
            Divider()
            Button("画像モデルをダウンロード（MiniMax H3 Image）…") { imageModelSetup = .h3 }
            Button("画像モデルをダウンロード（P-H3-Image）…") { imageModelSetup = .ph3 }
            Button("画像モデルをダウンロード（P-H3-Image、動画モデルを使う）…") { imageModelSetup = .ph3LoRA }
            Button("画像モデルのフォルダを追加…") { viewModel.chooseAndAddImageModel() }
            if let active {
                Button("「\(active.name)」を一覧から外す") { library.removeImageModel(id: active.id) }
                    .help("一覧から外すだけで、フォルダは削除しません")
            }
        } label: {
            composerChip(systemImage: "cube",
                         text: active.map { shortModelName($0.name) } ?? String(localized: "画像モデルを追加"))
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .disabled(viewModel.isGenerating)
        .help(active.map { String(localized: "画像モデル: \($0.name)") }
              ?? String(localized: "画像をつくるモデルがまだありません。ダウンロードするか、モデルのフォルダを選んで追加します"))
        .tutorialAnchor(.imageModel, viewModel.tutorial)
    }

    /// A model's name cut to fit the chip (the full one is in its help).
    private func shortModelName(_ name: String) -> String {
        name.count > 14 ? name.prefix(13) + "…" : name
    }

    // MARK: 画像の形・大きさ・枚数

    private var imageAspectMenu: some View {
        Menu {
            Picker("画面の形", selection: Binding(
                get: { viewModel.imageSizeProfile.shape },
                set: { shape in
                    // Keep 標準/大, or the video canvas, when the shape changes;
                    // a カスタム size turns between landscape and portrait.
                    let current = viewModel.imageSizeProfile
                    let size = current.dimensions
                    if current.tier == nil, !current.isVideoCanvas, current.shape != .square, shape != .square {
                        viewModel.imageSizeProfile = .custom(width: size.height, height: size.width)
                    } else {
                        viewModel.imageSizeProfile = current.tier.map { .preset(shape, $0) } ?? .videoCanvas(shape)
                    }
                }
            )) {
                ForEach(AspectShape.allCases) { shape in
                    Label(shape.label, systemImage: shape.systemImage).tag(shape)
                }
            }
            .pickerStyle(.inline)
        } label: {
            composerChip(systemImage: viewModel.imageSizeProfile.shape.systemImage,
                         text: viewModel.imageSizeProfile.shape.label)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("画面の形")
    }

    private var imageSizeMenu: some View {
        Menu {
            let current = viewModel.imageSizeProfile
            Picker("大きさ", selection: $viewModel.imageSizeProfile) {
                ForEach(ImageSizeTier.allCases) { tier in
                    let profile = ImageSizeProfile.preset(current.shape, tier)
                    Text("\(tier.label)（\(profile.resolutionLabel)）").tag(profile)
                }
                // The video's own canvas: such an image starts a video of
                // the same size as it is.
                let video = ImageSizeProfile.videoCanvas(current.shape)
                Text("動画用（\(video.resolutionLabel)）").tag(video)
                if current.tier == nil && !current.isVideoCanvas {
                    Text("カスタム（\(current.resolutionLabel)）").tag(current)
                }
            }
            .pickerStyle(.inline)
            Divider()
            Button("カスタム…") { showingCustomImageSize = true }
        } label: {
            composerChip(systemImage: "arrow.up.left.and.arrow.down.right", text: viewModel.imageSizeProfile.tierLabel)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("大きさ（\(viewModel.imageSizeProfile.label)）")
        .tutorialAnchor(.imageSize, viewModel.tutorial)
    }

    private var imageCountMenu: some View {
        Menu {
            Picker("枚数", selection: $viewModel.imageCount) {
                ForEach([1, 2, 3, 4, 5, 6, 8, 10, 15, 20], id: \.self) { value in
                    Text("\(value) 枚").tag(value)
                }
            }
            .pickerStyle(.inline)
        } label: {
            composerChip(systemImage: "square.stack.3d.down.right",
                         text: String(localized: "\(viewModel.imageCount)枚"))
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("同じプロンプトと設定で、シードを変えて続けて生成し、プロジェクトに保存します")
    }

    /// Image files into the project's images, without generating.
    private var importImagesButton: some View {
        Button {
            viewModel.chooseAndImportImages()
        } label: {
            composerChip(systemImage: "square.and.arrow.down", text: String(localized: "取り込む"), menu: false)
        }
        .buttonStyle(.plain)
        .fixedSize()
        .disabled(viewModel.isImportingImages || viewModel.isGenerating)
        .help("手元の画像ファイルをプロジェクトの画像として取り込みます（PNGに変換して保存します）")
    }

    // MARK: 画面の形・長さ (プロンプト欄の下端)

    private var aspectMenu: some View {
        Menu {
            Picker("画面の形", selection: Binding(
                get: { viewModel.sizeProfile.shape },
                set: { shape in
                    // Keep 小/中/大 and the upscale when the shape changes; a
                    // custom size goes back to the presets at 中.
                    let current = viewModel.sizeProfile
                    viewModel.sizeProfile = .preset(shape, current.tier ?? .medium,
                                                    upscaled: current.upscaled)
                }
            )) {
                ForEach(AspectShape.allCases) { shape in
                    Label(shape.label, systemImage: shape.systemImage).tag(shape)
                }
            }
            .pickerStyle(.inline)
        } label: {
            composerChip(systemImage: viewModel.sizeProfile.shape.systemImage,
                         text: viewModel.sizeProfile.shape.label)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("画面の形")
    }

    private var sizeMenu: some View {
        Menu {
            let current = viewModel.sizeProfile
            Picker("大きさ", selection: Binding(
                get: { current.tier },
                set: { tier in
                    guard let tier else { return }
                    viewModel.sizeProfile = .preset(current.shape, tier, upscaled: current.upscaled)
                }
            )) {
                ForEach(SizeTier.allCases) { tier in
                    let profile = SizeProfile.preset(current.shape, tier, upscaled: current.upscaled)
                    Text("\(tier.label)（\(profile.resolutionLabel)）").tag(Optional(tier))
                }
                if current.isCustom {
                    Text("カスタム（\(current.resolutionLabel)）").tag(SizeTier?.none)
                }
            }
            .pickerStyle(.inline)
            Divider()
            Toggle(isOn: Binding(
                get: { current.upscaled },
                set: { viewModel.sizeProfile = viewModel.sizeProfile.withUpscale($0) }
            )) {
                Text("2倍に拡大（\(current.canvasLabel)で生成）")
            }
            Button("カスタム…") { showingCustomVideoSize = true }
        } label: {
            composerChip(systemImage: "arrow.up.left.and.arrow.down.right", text: sizeChipText)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("大きさ（\(viewModel.sizeProfile.label)）")
    }

    private var sizeChipText: String {
        let profile = viewModel.sizeProfile
        let name = profile.tier?.label ?? String(localized: "カスタム")
        return profile.upscaled ? String(localized: "\(name) ×2") : name
    }

    /// 1-15 s in one generation, and つなげて生成: 15 s of equal clips, or
    /// カスタムクリップ laid out clip by clip.
    private var durationMenu: some View {
        Menu {
            Picker("1回で生成", selection: durationSelection) {
                ForEach(secondsRange, id: \.self) { value in
                    Text("\(value) 秒").tag("single-\(value)")
                }
            }
            .pickerStyle(.inline)
            Picker("つなげて生成", selection: durationSelection) {
                Text("つないで15秒").tag("chain-\(chainedSecondsRange.lowerBound)")
            }
            .pickerStyle(.inline)
            // A toggle, for the menu's check mark while it is in use.
            Toggle("カスタムクリップ…", isOn: Binding(
                get: { viewModel.usesCustomClips },
                set: { _ in
                    viewModel.beginEditingClips()
                    showingClipEditor = true
                }))
        } label: {
            composerChip(systemImage: viewModel.isChained ? "film.stack" : "clock",
                         text: viewModel.durationLabel)
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("長さ")
    }

    /// After a generation: carry on from the video in the preview, or join
    /// a continuation with what it continues.
    @ViewBuilder
    private var continueButtons: some View {
        if let video = viewModel.joinableDisplayedVideo {
            Button {
                viewModel.exportJoined(endingAt: video)
            } label: {
                composerChip(systemImage: "film.stack", text: String(localized: "つないで書き出す"), menu: false)
            }
            .buttonStyle(.plain)
            .help("この動画と、その前の動画（続きの元）を、重なりでつないで1本にします")
        }
        if viewModel.canContinueDisplayedVideo {
            Button {
                viewModel.continueDisplayedVideo()
            } label: {
                composerChip(systemImage: "arrow.turn.down.right", text: String(localized: "続きを生成"), menu: false)
            }
            .buttonStyle(.plain)
            .help(viewModel.project == nil
                  ? String(localized: "表示中の動画の続きをつくります。先に、この動画を入れるプロジェクトを作ります")
                  : String(localized: "表示中の動画の続きをつくります（最後の約0.9秒を引き継ぎます）"))
        }
    }

    private var durationSelection: Binding<String> {
        Binding(
            get: {
                viewModel.usesCustomClips ? "custom"
                    : (viewModel.isChained ? "chain-" : "single-") + String(viewModel.seconds)
            },
            set: { tag in
                let parts = tag.split(separator: "-")
                guard parts.count == 2, let value = Int(parts[1]) else { return }
                viewModel.setDuration(seconds: value, chained: parts[0] == "chain")
            })
    }

    private var batchMenu: some View {
        Menu {
            Picker("本数", selection: $viewModel.batchCount) {
                ForEach([1, 2, 3, 4, 5, 6, 8, 10, 15, 20], id: \.self) { value in
                    Text("\(value) 本").tag(value)
                }
            }
            .pickerStyle(.inline)
        } label: {
            composerChip(systemImage: "square.stack.3d.down.right",
                         text: String(localized: "\(viewModel.batchCount)本"))
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .disabled(viewModel.isChained)
        .help(viewModel.isChained
              ? String(localized: "つなげて生成では1本ずつ作ります")
              : String(localized: "同じプロンプトと設定で、シードを変えて続けて生成し、プロジェクトに保存します（シード固定のときは1本目だけ固定し、2本目以降はランダム）。プロジェクトがないときは、生成するときに作成または選択します"))
    }

    private func composerChip(systemImage: String, text: String, menu: Bool = true) -> some View {
        HStack(spacing: 5) {
            Image(systemName: systemImage)
            Text(text).lineLimit(1)
            if menu {
                Image(systemName: "chevron.down").font(.system(size: 9, weight: .semibold))
            }
        }
        .font(.callout)
        .foregroundStyle(palette.textPrimary)
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(palette.surfaceMuted)
        .clipShape(Capsule())
    }

    // MARK: 下部固定領域

    private var bottomBar: some View {
        HStack(spacing: H3Spacing.sm) {
            if isCollapsed {
                // Collapsed, the whole row (all but the generate button)
                // opens the panel - the chevron alone was too small a target.
                Button(action: expand) {
                    HStack(spacing: H3Spacing.sm) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(collapsedPromptLine)
                                .font(.callout)
                                .foregroundStyle(viewModel.promptIsEmpty ? palette.textSecondary : palette.textPrimary)
                                .lineLimit(1)
                            statusText.lineLimit(1)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        Image(systemName: "chevron.up")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(palette.textSecondary)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("クリックでパネルを広げる")

                // The prompt box (and its buttons) is hidden while collapsed;
                // 続きを生成 shows here too, as a finished video collapses it.
                if viewModel.generationKind == .video { continueButtons }
                generateButton
            } else {
                statusText
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private var statusText: some View {
        Group {
            // An empty prompt already shows its grey suggestion; no need
            // for a red error line as well.
            if let message = viewModel.validationMessage, !viewModel.promptIsEmpty {
                Text(message).foregroundStyle(palette.errorColor)
            } else {
                Text(([viewModel.draftSummaryText] + [viewModel.draftEstimateText].compactMap { $0 })
                    .joined(separator: summarySeparator))
                    .foregroundStyle(palette.textSecondary)
                    .help("このMacでの目安は、いまの設定とこれまでの生成実績から計算しています")
            }
        }
        .font(.caption)
    }

    private var collapsedPromptLine: String {
        let firstLine = shownPrompt
            .split(whereSeparator: \.isNewline)
            .first { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
        return firstLine.map(String.init) ?? String(localized: "プロンプトを入力")
    }

    private func expand() {
        withAnimation(.easeInOut(duration: 0.15)) { isCollapsed = false }
    }

    /// Round icon at the prompt's bottom-right: generate, or stop while a
    /// generation runs. ⌘Return also generates.
    private var generateButton: some View {
        Button {
            if viewModel.isGenerating { viewModel.cancel() } else { viewModel.requestGenerate() }
        } label: {
            Image(systemName: viewModel.isGenerating ? "stop.fill" : "arrow.up")
                .font(.system(size: 14, weight: .bold))
                .foregroundStyle(.white)
                .frame(width: 30, height: 30)
                .background(Circle().fill(generateEnabled ? palette.accent : palette.textSecondary.opacity(0.4)))
        }
        .buttonStyle(.plain)
        .disabled(!generateEnabled)
        .keyboardShortcut(.return, modifiers: .command)
        .help(viewModel.isGenerating ? String(localized: "中止")
              : viewModel.generationKind == .image ? String(localized: "画像をつくる（Enter / ⌘Return）")
              : String(localized: "動画をつくる（Enter / ⌘Return）"))
        .accessibilityLabel(viewModel.isGenerating ? String(localized: "中止")
                            : viewModel.generationKind == .image ? String(localized: "画像をつくる") : String(localized: "動画をつくる"))
        .tutorialAnchor(.generate, viewModel.tutorial)
    }

    private var generateEnabled: Bool {
        viewModel.isGenerating ? !viewModel.isCancelling : viewModel.canGenerate
    }
}

/// One reference of an image edit: the picture, its number in the prompt
/// and what can be done with it. The picture is not cached anywhere (it
/// may be a file outside any project).
private struct EditReferenceTile: View {
    let number: Int
    let path: String
    let count: Int
    let preview: (URL) -> Void
    let insertTag: () -> Void
    let move: (Int) -> Void
    let remove: () -> Void
    @State private var image: NSImage?

    private var tag: String { GenerationViewModel.pictureTag(number) }

    var body: some View {
        VStack(spacing: 4) {
            Button {
                preview(URL(fileURLWithPath: path))
            } label: {
                ZStack(alignment: .topLeading) {
                    Color.black
                    if let image {
                        Image(nsImage: image).resizable().scaledToFit()
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                    Text(verbatim: "\(number)")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Color.black.opacity(0.65), in: Capsule())
                        .padding(3)
                }
                .frame(width: 72, height: 72)
                .clipShape(RoundedRectangle(cornerRadius: 6))
            }
            .buttonStyle(.plain)
            .help("\(URL(fileURLWithPath: path).lastPathComponent)（クリックで内容を確認）")
            Button(action: insertTag) {
                Text(verbatim: tag).font(.caption2).lineLimit(1)
            }
            .buttonStyle(.link)
            .help("プロンプトの末尾に \(tag) を入れます")
        }
        .contextMenu {
            Button("\(tag) をプロンプトに入れる", action: insertTag)
            Button("前へ") { move(-1) }.disabled(number == 1)
            Button("後ろへ") { move(1) }.disabled(number == count)
            Divider()
            Button("取り除く", action: remove)
        }
        .overlay(alignment: .topTrailing) {
            // Large enough to find and hit at a glance (it was a 13-pt
            // mark that people did not notice).
            Button(action: remove) {
                Image(systemName: "xmark.circle.fill")
                    .font(.system(size: 18))
                    .symbolRenderingMode(.palette)
                    .foregroundStyle(.white, Color.black.opacity(0.75))
                    .shadow(color: .black.opacity(0.4), radius: 1.5)
            }
            .buttonStyle(.plain)
            .padding(2)
            .help("この参照画像を取り除く")
        }
        .task(id: path) {
            let url = URL(fileURLWithPath: path)
            image = await Task.detached(priority: .utility) {
                ImageMetadata.thumbnail(at: url, maxSide: 216).map {
                    NSImage(cgImage: $0, size: NSSize(width: $0.width, height: $0.height))
                }
            }.value
        }
    }
}

private struct ImagePickerRow: View {
    let label: String
    @Binding var path: String?
    let choose: () -> Void
    let preview: (URL) -> Void

    var body: some View {
        HStack {
            Text(label).font(.caption).frame(width: 84, alignment: .leading)
            if let path {
                FileLink(path: path, preview: preview)
            } else {
                Text("未選択").font(.caption)
            }
            Spacer()
            Button("変更…", action: choose)
            if path != nil {
                Button("取り除く") { path = nil }
            }
        }
    }
}

/// An input file's name as a link: clicking it shows the file in Quick
/// Look (image, video or audio) without leaving the app.
private struct FileLink: View {
    let path: String
    let preview: (URL) -> Void
    @State private var hovering = false

    var body: some View {
        Button {
            preview(URL(fileURLWithPath: path))
        } label: {
            Text(URL(fileURLWithPath: path).lastPathComponent)
                .font(.caption)
                .underline(hovering)
                .foregroundStyle(Color.accentColor)
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .buttonStyle(.plain)
        .onHover { inside in
            hovering = inside
            if inside { NSCursor.pointingHand.push() } else { NSCursor.pop() }
        }
        .help("クリックで内容を確認")
    }
}

