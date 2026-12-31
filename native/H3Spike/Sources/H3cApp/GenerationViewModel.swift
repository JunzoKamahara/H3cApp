import AppKit
import AVFoundation
import Combine
import Foundation
import H3Engine

let secondsRange = 1 ... 15
// From 2: the engine takes 2 and up, and a pi-H3 2-step adapter samples in 2.
let stepsRange = 2 ... 40
// h3.c rejects anything outside [1, 3] ("denoise reuse must be in [1, 3]");
// gui/server.py's looser 1-6 check just let the engine reject 4+ later.
let reuseRange = 1 ... 3
// The real, existing engine defaults (H3GenerationParams / H3_DEFAULT_STEPS)
// - used only to detect whether "詳細設定" has been changed from them, not
// as a claim that these are the only valid values.
private let defaultSteps = 20
// 2 = the validated fast path (h3.h), as the old web GUI defaulted to; 1 is
// the close-reference path. Also the HTTP API's default when "reuse" is
// omitted.
let defaultReuse = 2
// h3.h: H3_MIN_DIT_LAYERS ... H3_DEFAULT_DIT_LAYERS. Fewer than 50 drops the
// lowest-gate DiT blocks; 45 was found to break the audio (2026-10-01).
let ditLayersRange = 35 ... 50
let defaultDitLayers = 50
let defaultSizeProfile: SizeProfile = .square

extension Comparable {
    func clamped(to range: ClosedRange<Self>) -> Self {
        min(max(self, range.lowerBound), range.upperBound)
    }
}

// Mirrors DEFAULT_ATTENTION_CACHE / REF2VA_ATTENTION_CACHE in gui/server.py,
// but under this user's Application Support instead of a dev checkout path -
// these 19GB caches can't be bundled into a distributable .app, and a path
// under a specific developer's home directory would never resolve on any
// other machine. Each registered model gets its own cache subdirectory (see
// GenerationViewModel.attentionCacheDirectory(for:)) now that ModelLibrary
// allows more than one - validationMessage below just reports a cache
// missing until one is built with build_attention_cache, in-app, or dropped
// in by hand.
// Not private: ModelLibrary.swift (same module, different file) also needs
// this base path to build the default download destination it suggests to
// brand-new installs - see defaultH3ModelDownloadPath there.
let h3AppSupportDirectory: String = {
    let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first?.path
        ?? (NSHomeDirectory() + "/Library/Application Support")
    let current = base + "/H3cApp"
    migrateAppSupportDirectory(from: base + "/h3c-app", to: current)
    return current
}()

/// Up to v0.5 the folder was named after the repository's old name,
/// h3c-app. Renamed once to H3cApp (same disk, so instant), with the paths
/// saved under it - registered models, LoRAs, anything else in this app's
/// settings - rewritten to match. Runs before ModelLibrary reads them (see
/// H3cApp.init).
private func migrateAppSupportDirectory(from legacy: String, to current: String) {
    let fm = FileManager.default
    guard fm.fileExists(atPath: legacy), !fm.fileExists(atPath: current) else { return }
    do {
        try fm.moveItem(atPath: legacy, toPath: current)
    } catch {
        NSLog("H3cApp: could not rename %@ to %@: %@", legacy, current, error.localizedDescription)
        return
    }
    guard let domain = Bundle.main.bundleIdentifier,
          let settings = UserDefaults.standard.persistentDomain(forName: domain) else { return }
    func rewrite(_ value: Any) -> Any {
        switch value {
        case let text as String:
            return text == legacy ? current : text.hasPrefix(legacy + "/") ? current + text.dropFirst(legacy.count) : text
        case let list as [Any]: return list.map(rewrite)
        case let table as [String: Any]: return table.mapValues(rewrite)
        default: return value
        }
    }
    for (key, value) in settings {
        // Lists saved as JSON data (the model and LoRA libraries).
        if let data = value as? Data, let json = try? JSONSerialization.jsonObject(with: data),
           json is [Any] || json is [String: Any] {
            let updated = rewrite(json)
            if !(updated as AnyObject).isEqual(json),
               let encoded = try? JSONSerialization.data(withJSONObject: updated) {
                UserDefaults.standard.set(encoded, forKey: key)
            }
        } else if value is String || value is [Any] || value is [String: Any] {
            let updated = rewrite(value)
            if !(updated as AnyObject).isEqual(value) { UserDefaults.standard.set(updated, forKey: key) }
        }
    }
}
// Paired with legacyDefaultH3ModelPath (ModelLibrary.swift) - moved
// alongside it, from h3AppSupportDirectory + "/cache" to ~/models/cache, so
// this dev's ~36GB of caches live next to the model instead of in
// ~/Library.
private let legacyCacheDirectory = NSHomeDirectory() + "/models/cache"

/// Where a model's int8 caches and AdaLN curves live (see
/// GenerationViewModel.attentionCacheDirectory(for:)).
/// Whether a transformer folder holds weights: a .gguf or .safetensors file
/// (one file or diffusers shards) that is not empty, its links followed.
func transformerFolderHasWeights(_ folder: String) -> Bool {
    let fm = FileManager.default
    guard let names = try? fm.contentsOfDirectory(atPath: folder) else { return false }
    return names.contains { name in
        guard name.hasSuffix(".gguf") || name.hasSuffix(".safetensors") else { return false }
        // A dangling link resolves to itself: a link, not a file.
        let path = (folder + "/" + name as NSString).resolvingSymlinksInPath
        guard let attributes = try? fm.attributesOfItem(atPath: path),
              attributes[.type] as? FileAttributeType == .typeRegular else { return false }
        return ((attributes[.size] as? NSNumber)?.int64Value ?? 0) > 0
    }
}

func modelCacheDirectory(path: String, id: UUID) -> String {
    if path == legacyDefaultH3ModelPath, FileManager.default.fileExists(atPath: legacyCacheDirectory) {
        return legacyCacheDirectory
    }
    return h3AppSupportDirectory + "/cache/" + id.uuidString
}

enum EngineState: Equatable {
    case loading
    case ready
    case failed(String)
}

/// Keep the existing UI text and identify work that can finish on its own.
/// The API can then classify a refusal without inspecting the translation.
enum GenerationValidationIssue {
    case busy(String)
    case other(String)

    var message: String {
        switch self {
        case .busy(let text), .other(let text): return text
        }
    }
}

@MainActor
final class GenerationViewModel: ObservableObject {
    // MARK: Engine readiness (separate from job state and results - design
    // spec invariant: "エンジン準備状態・生成ジョブ状態・前回結果は別々に保持する")
    @Published private(set) var engineState: EngineState = .loading
    @Published private(set) var deviceLine: String = String(localized: "モデルを準備しています…")
    @Published private(set) var modelDirectory: String = ""
    let library = ModelLibrary()
    /// This window's チュートリアル (Tutorial.swift).
    let tutorial = TutorialController()

    // MARK: Draft - editable settings, never overwritten by a running job or
    // a past result (design spec invariant #1).
    // Starts empty: the composer shows a suggestion in grey that Tab turns
    // into real text.
    @Published var prompt: String = ""
    @Published var creationMethod: CreationMethod = .text
    @Published var imageInputMode: ImageInputMode = .firstLastFrame
    @Published var sizeProfile: SizeProfile = defaultSizeProfile
    @Published var seconds: Int = 5
    @Published var steps: Int = defaultSteps
    // The user's reuse setting. A speed preset runs with reuse 1 instead
    // (effectiveDenoiseReuse) without overwriting this, so going back to
    // 標準 uses it again.
    @Published var denoiseReuse: Int = defaultReuse
    @Published var ditLayers: Int = defaultDitLayers
    @Published var ditLayerOrder: DitLayerOrder = .hyperflow
    // See ComputeMode: cache, resident and SSD streaming are mutually
    // exclusive; LoRA works with all three.
    @Published var computeMode: ComputeMode = .attentionCache
    // The int8 path (and so the cache) needs the Metal 4 hardware tensor
    // units first shipped in M5 - h3_gpu.m enables tensor ops based on the
    // device's actual supportsFamily: capability (H3DeviceInfo.hasTensorHardware),
    // not its marketing name. Set from the real device in loadModel().
    @Published private(set) var supportsInt8Cache = true
    var defaultComputeMode: ComputeMode { supportsInt8Cache ? .attentionCache : .ssdStreaming }
    /// What the active model's transformer is (set in loadModel()).
    /// HyperFlow H3 Flash samples only in 4, 6 or 8 steps with its own
    /// schedule and takes no LoRA, speed preset, re-noise, denoiser reuse,
    /// layer count or attention cache - the form keeps its settings but
    /// sends HyperFlow-safe ones (effective* below) and shows why.
    @Published private(set) var modelFamily: H3ModelFamily = .h3
    var isHyperFlow: Bool { modelFamily == .hyperflow }
    /// The step choices for the active model, for the 詳細設定 picker.
    var availableSteps: [Int] { fixedSteps ?? Array(stepsRange) }
    /// The step counts the active model samples in, when it only takes some
    /// (the engine's table, H3ModelFamily.stepChoices).
    var fixedSteps: [Int]? { modelFamily.stepChoices.isEmpty ? nil : modelFamily.stepChoices }
    /// Steps sent to the engine: HyperFlow's nearest allowed count.
    var effectiveSteps: Int {
        guard let choices = fixedSteps else { return steps.clamped(to: stepsRange) }
        return choices.min { abs($0 - steps) < abs($1 - steps) } ?? modelFamily.defaultSteps
    }
    /// HyperFlow has no int8 attention cache: the cache choice runs it
    /// resident (int8, about 17 GiB measured at 672x384 5 s on M5) where
    /// the Mac has at least 24 GB, else streamed from the SSD (about 9 GiB).
    var effectiveComputeMode: ComputeMode {
        guard !modelFamily.can(.attentionCache), computeMode == .attentionCache else { return computeMode }
        let physicalGiB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        return supportsInt8Cache && physicalGiB >= 23.5 ? .resident : .ssdStreaming
    }
    /// The custom-size limit on the generated canvas here and now: it
    /// follows the effective compute mode (SizeProfile.customLimit), so
    /// switching to SSD streaming can put a custom size over it, which is
    /// then flagged and blocked like any over-limit size.
    var customMaxPixels: Int {
        SizeProfile.customLimit(physicalMemory: ProcessInfo.processInfo.physicalMemory,
                                tensorOps: supportsInt8Cache, computeMode: effectiveComputeMode)
    }
    /// Steps the user had before a HyperFlow model moved them to 6, restored
    /// when a plain H3 model is loaded again.
    private var stepsBeforeHyperFlow: Int?
    @Published var speedMode: SpeedMode = .quality
    /// 全体設定 > 生成 (curve-form AdaLN, 途中の様子), shared with every
    /// other window.
    let preferences = AppPreferences.shared
    /// The latest preview picture of the running generation and its step.
    @Published private(set) var denoisePreviewImage: CGImage?
    @Published private(set) var denoisePreviewStep: Int = 0
    @Published private(set) var denoisePreviewSteps: Int = 0
    private let denoisePreviewRenderer = DenoisePreviewRenderer()
    private let imageDenoisePreviewRenderer = ImageDenoisePreviewRenderer()

    /// A still image's 途中の様子 (ImageDenoisePreview.swift).
    func showImageLatentPreview(_ preview: H3LatentPreview, isPH3: Bool) {
        imageDenoisePreviewRenderer.render(preview, isPH3: isPH3) { [weak self] image in
            guard let self, self.isGeneratingImage, let image else { return }
            self.denoisePreviewImage = image
            self.denoisePreviewStep = preview.step
            self.denoisePreviewSteps = preview.steps
        }
    }
    /// On, and the decoder is there.
    var denoisePreviewActive: Bool { preferences.showDenoisePreview && DenoisePreviewWeights.isPresent }
    /// A pi-H3 adapter among the LoRAs that are on, told from its file's
    /// header (read in the background: nil until that is in). The engine
    /// evaluates each of its 2 or 4 steps whole - no core reuse, token
    /// reduction (which breaks the pixel head's picture) or denoiser reuse.
    /// The form keeps its own settings, sends none of these, says so and
    /// records what ran; a step count the adapter has no schedule for is
    /// refused up front (PiH3Rules).
    var piH3Adapter: LoRAEntry? {
        guard modelFamily.can(.lora) else { return nil }
        return library.enabledLoRAs.first { entry in
            guard let info = try? library.loraInfo(for: entry)?.get() else { return false }
            return info.piH3 != .none
        }
    }
    var usesPiH3: Bool { piH3Adapter != nil }
    /// The adapter's pixel head makes the frames (no video VAE decode).
    var usesPixelHead: Bool {
        guard let adapter = piH3Adapter, let info = try? library.loraInfo(for: adapter)?.get() else { return false }
        return info.piH3 == .pixels
    }
    /// The LoRAs that are on include an adapter whose every step is
    /// evaluated whole: pi-H3 or Pika-H3-Flex (PikaFlex.swift).
    var runsStepsWhole: Bool { usesPiH3 || usesPikaFlex }
    /// Whether the speed presets and the denoiser reuse apply to the next
    /// generation: not for HyperFlow, and not with such an adapter.
    var stepReuseApplies: Bool { modelFamily.can(.stepReuse) && !runsStepsWhole }
    /// Reuse actually sent to the engine: the 高速/最速 presets rely on core
    /// reuse, which the engine won't combine with denoiser reuse, and were
    /// measured at reuse 1 - so they run at 1 whatever denoiseReuse holds.
    /// The re-noise step rule evaluates every step, so it runs at 1 too.
    var effectiveDenoiseReuse: Int {
        guard stepReuseApplies else { return 1 }
        return speedMode == .quality && !samplingSettings.renoise ? denoiseReuse.clamped(to: reuseRange) : 1
    }

    struct SamplingSettings: Equatable {
        var renoise = false
        /// 0 = the engine's default audio shift (3).
        var audioShift: Float = 0
        /// Pika-H3-Flex's own six-step grid; the two above are not used.
        var pikaFlex = false
    }

    /// The step rule and audio shift for the next generation: what the
    /// enabled LoRAs ask for - each entry's own setting in モデル管理, else
    /// what its file's metadata declares (DMAD records "re-noise step rule"
    /// and "audio shift 2") - else the engine's Euler rule and default
    /// shift. Re-noise wins if any enabled LoRA asks for it; the first
    /// audio shift in stack order wins. An API request can override either
    /// for one generation (A/B tests).
    var samplingSettings: SamplingSettings {
        var settings = SamplingSettings()
        // HyperFlow: its own Euler schedule, audio shift fixed at 3.
        guard modelFamily.can(.renoise) else { return settings }
        // Pika-H3-Flex's step rule and shifts are part of its grid.
        if usesPikaFlex {
            settings.pikaFlex = true
            return settings
        }
        for entry in library.enabledLoRAs {
            let wanted = library.sampling(for: entry)
            if wanted.renoise { settings.renoise = true }
            if settings.audioShift == 0, let shift = wanted.audioShift { settings.audioShift = shift }
        }
        if let override = samplingOverride {
            if let renoise = override.renoise { settings.renoise = renoise }
            if let shift = override.audioShift { settings.audioShift = shift }
        }
        return settings
    }

    /// Set by POST /api/generate's "sampler"/"audio_shift" and cleared once
    /// that generation's request is built; nil fields keep the LoRA's choice.
    struct SamplingOverride {
        var renoise: Bool?
        var audioShift: Float?
    }
    var samplingOverride: SamplingOverride?
    // Opt-in fast mode (experimental): ccv's int8 attention, M5 only. Off by
    // default, offered only where the engine reports it can run, and kept
    // separate from speedMode - no speed preset turns it on.
    @Published var fastAttention = false
    // Opt-in Sol-Attn (experimental): ccv's int8 block-sparse attention,
    // same machines as fastAttention and never together with it - the
    // form's 注意の計算 (attentionMethod) sets one or neither.
    @Published var solAttention = false
    @Published var solStrength = SolStrength.moderate
    /// 詳細設定's テキストエンコーダ: H3's own, or a light one (text to
    /// video only; TextEncoderSetup.swift).
    @Published var textEncoder = TextEncoderChoice.standard
    /// 参照を圧縮（実験的）, beside the references (CodecOPSD.swift): the
    /// form's switch; useCodecOPSD is whether a generation would use it.
    @Published var compressReferences = false
    /// The same switch for Pika-H3-Flex (codecopsdChoice), kept apart.
    @Published var compressPikaReferences = false
    /// 参照補正（実験的） under Pika-H3-Flex (useCodecOPSDCorrection).
    @Published var correctReferences = false
    /// 参照を圧縮 on an image edit (MiniMax H3 Image).
    @Published var compressImageReferences = false
    // The 詳細設定 dialog, opened from the composer's button.
    /// Opening 詳細設定 asks the disk again about the model folder first,
    /// so its first drawing already sees weights or Ref2VA added since.
    @Published var showingAdvancedSettings = false {
        didSet { if showingAdvancedSettings && !oldValue { forgetModelFolderAnswers() } }
    }
    /// A sheet POST /api/window/show puts up over this window, or takes
    /// down (none) - for a script that photographs the window for the
    /// documentation or a check. ContentView, which owns the sheets, sets
    /// showPanel; the string is モデル管理's section ("loras", ...).
    enum WindowPanel: String {
        case none
        case advancedSettings = "advanced_settings"
        case modelManager = "model_manager"
        /// テキストエンコーダを準備 for the choice named by "section".
        case textEncoderSetup = "text_encoder_setup"
        /// モデルをダウンロード (the download wizard).
        case modelDownload = "model_download"
    }
    /// The テキストエンコーダを準備 sheet over the window (POST
    /// /api/window/show; 詳細設定 opens its own).
    @Published var textEncoderSetupShown: TextEncoderChoice?
    var showPanel: (WindowPanel, String?) -> Void = { _, _ in }
    // Settings presets live in PresetStore (shared by all windows); this
    // window's active one, and one waiting for a name in the save dialog.
    @Published var activePresetID: UUID?
    @Published var presetPendingName: SettingsPreset?
    let fastAttentionAvailable = H3Engine.fastAttentionAvailable

    struct SpeedSettings {
        var ditLayers: Int32 = 50
        var ditLayerOrder: Int32 = 0
        var coreReuse: Int32 = 1
        var tokenReduction = false
    }

    /// The engine options behind speedMode for the current draft. The
    /// presets keep all 50 DiT blocks: dropping to 45 (the earlier preset,
    /// judged on video only) turned the audio into loud broadband noise with
    /// tonal bands - on 2026-10-01 (5 s, seed 7) 45 layers alone reproduced
    /// it, while core reuse, token reduction and denoiser reuse 2 didn't add
    /// such noise. DiT-phase time there (512x512, 124 frames, 20 steps, not
    /// the whole generation): 557 s standard, 204 s with core reuse 4 (高速,
    /// ~2.7x), 189 s adding token reduction (最速, ~2.9x).
    /// Stacking the engine's most aggressive values (40 layers, core reuse
    /// 6, token reduction, int8 row FC2) visibly smeared the subject.
    ///
    /// Core reuse refreshes the transformer core only every N steps, so it's
    /// scaled to the step count (a 4-step Turbo run has nothing to reuse
    /// across) and dropped when the separate whole-velocity reuse is on -
    /// the engine rejects combining the two.
    var speedSettings: SpeedSettings {
        var settings = SpeedSettings()
        guard modelFamily.can(.stepReuse) else { return settings } // all blocks, every step
        // The layer count is its own advanced setting, not part of a preset.
        settings.ditLayers = Int32(ditLayers.clamped(to: ditLayersRange))
        settings.ditLayerOrder = ditLayerOrder.engineValue
        guard speedMode != .quality, !runsStepsWhole else { return settings }
        settings.coreReuse = Int32(max(1, min(4, steps.clamped(to: stepsRange) / 5)))
        settings.tokenReduction = speedMode == .fastest
        return settings
    }
    // Whether the seed is pinned is its own state, not "seedText is
    // non-empty": the field must survive being cleared while typing.
    @Published var seedFixed = false {
        didSet {
            // Switching to 固定する starts from the seed actually used last
            // (also when that one was random), not from 0.
            if seedFixed && !oldValue, let last = Self.lastUsedSeed {
                seedText = String(last)
            }
        }
    }
    @Published var seedText: String = GenerationViewModel.lastUsedSeed.map(String.init) ?? "" {
        didSet {
            let digitsOnly = seedText.filter(\.isNumber)
            if digitsOnly != seedText { seedText = digitsOnly }
        }
    }
    /// The seed the last generation actually ran with, kept across launches.
    static var lastUsedSeed: UInt64? {
        get {
            (UserDefaults.standard.object(forKey: "h3c-app.lastUsedSeed") as? String)
                .flatMap { UInt64($0) }
        }
        set {
            UserDefaults.standard.set(newValue.map(String.init), forKey: "h3c-app.lastUsedSeed")
        }
    }
    // Not cleared on mode switches - design spec section 6: "モード切替では
    // 画像を消さない...画像からに戻すと復元する。" generate() below decides
    // which of these actually reach the engine based on the *current* mode.
    @Published var firstFramePath: String?
    @Published var lastFramePath: String?
    @Published var referenceImages: [H3ReferenceInput] = []
    /// A RefMod bundle just picked: the form asks which members to add
    /// (RefModMemberPickerSheet), then appends one row per member.
    @Published var pendingRefModBundle: RefModBundleChoice?
    /// A RefMod being made (extractRefMod): shown in the sheet and GET
    /// /api/status.
    @Published private(set) var refModExtraction: RefModExtractionState?
    /// Lip sync (h3_params.forced_audio_path): this file's audio, from
    /// forcedAudioOffset seconds on, is the video's soundtrack, and only the
    /// picture is generated - to match it. Works with every creation method.
    @Published var forcedAudioPath: String?
    @Published var forcedAudioOffset: Double = 0
    /// この動画の続きを作る (Continuation.swift): the project video the next
    /// generation carries on from.
    @Published var continuation: ContinuationSource?
    @Published var isExportingJoined = false
    /// つなげて生成 (ChainGeneration.swift): a length of 15-90 s made by
    /// joining clips of chainClipLength.
    @Published var chained = false
    @Published var chainClipLength: ChainClipLength = defaultChainClipLength
    /// What each clip of a chain adds to the prompt (chainClipPrompt).
    @Published var clipPrompts: [String] = []
    /// Whether each clip of a chain uses the reference images (missing:
    /// yes) - off for a scene the people don't appear in.
    @Published var clipReferences: [Bool] = []
    /// カスタムクリップ (CustomClips.swift): while chainCustom, a chained
    /// length is made of customClips.
    @Published var chainCustom = false
    @Published var customClips: [ChainClipSpec] = []
    /// The pointer is over the floating composer: the preview's pinch and
    /// scroll-wheel zoom leave it alone (ContentView, ResultPlayerView).
    var isPointerOverComposer = false
    /// 動画ファイルの続きを作る is converting a video (ExternalContinuation).
    @Published var isImportingVideo = false
    var importingVideoName = ""
    /// 2倍に拡大した動画をつくる is enlarging a project video (VideoUpscale).
    @Published var isUpscalingVideo = false
    /// The enlargement running is of a project image (高解像度化), not a
    /// video: the banner says so. isUpscalingVideo is set as well, so
    /// everything that waits for an enlargement waits for this one too.
    @Published var upscalingIsImage = false
    /// 高解像度化…: the image whose sheet is open.
    @Published var pendingImageUpscale: ProjectImage?
    var upscalingVideoName = ""
    var upscalingFactor = UpscaleFactor.two
    /// The share of frames enlarged so far (the banner), and its 中止.
    @Published var upscaleProgress = 0.0
    let upscaleCancel = UpscaleCancel()
    /// 動画ファイルを2倍に拡大…: a chosen file waiting for its upscaler.
    @Published var pendingUpscale: PendingUpscale?
    /// Continuations of enlarged copies made in this run, to enlarge once
    /// it ends (enlargeContinuations).
    var pendingEnlargements: [PendingEnlargement] = []
    /// A chosen video waiting for its size to be picked (ImportVideoSheet).
    @Published var pendingVideoImport: PendingVideoImport?
    /// The form before カスタムクリップ's editor opened (its キャンセル).
    var clipEditSnapshot: ClipEditSnapshot?
    /// The つなげて生成 running now: kept past a cancel, so the clips made so
    /// far are still joined.
    var chainRun: ChainRun?
    /// True while a つなげて生成's clips are being joined after its last
    /// clip (finishChain): the API's job is not done until then.
    @Published var isJoiningChain = false
    /// The API's jobs (GenerationViewModel+APIJobs.swift): their record,
    /// and the watch on the one running now.
    let apiJobs = APIJobStore()
    /// The GPU lock shared with H3cApp Prompt Helper's local LLM (GPULease.swift).
    let gpuLease = GPULease()
    var gpuLeaseWatch: AnyCancellable?
    var apiJobWatch: AnyCancellable?
    var apiJobFinish: Task<Void, Never>?
    /// POST /api/encode/text (GitHub issue #19, Phase 1b): the job whose
    /// prompt is being encoded, the layers done so far, and the files made,
    /// kept in memory only (GenerationViewModel+TextEncode.swift).
    @Published var textEncodeJobID: String?
    var textEncodeLayers: (done: Int, total: Int)?
    var encodedTexts = EncodedTextStore()
    /// GitHub issue #19 Phase 2 (GenerationViewModel+Latents.swift): the
    /// POST /api/decode job running and its progress, and the latent files
    /// of "output": "latent" jobs, kept in memory only.
    @Published var decodeJobID: String?
    var decodeProgress: (phase: String, done: Int, total: Int)?
    /// POST /api/encode/video (P2-5, MediaEncode.swift): the job running,
    /// its steps, and how to stop it.
    @Published var encodeVideoJobID: String?
    var encodeVideoProgress: (done: Int, total: Int)?
    var cancelMediaEncode: (() -> Void)?
    var latentFiles = LatentFileStore()
    /// 続きを生成 on a video outside any project: continue it once
    /// プロジェクトとして保存 has moved it into the new project.
    var continueAfterSavingAsProject = false

    /// The LoRA stack is chosen from ModelLibrary's registered library
    /// (entries switched on there or in the form) and applies in every
    /// compute mode.
    var effectiveLoRAs: [ResolvedLoRA] {
        guard modelFamily.can(.lora) else { return [] }
        return library.enabledLoRAs.map { ResolvedLoRA(name: $0.name, path: $0.path, strength: $0.strength) }
    }

    /// Where the active model's attention cache files live. Isolated per
    /// registered model (by id) so switching models never risks streaming
    /// one model's cache against another's weights. The one exception: the
    /// very first model this app ever used didn't have this isolation and
    /// already has real ~19 GiB caches built at the flat legacy path -
    /// reuse that path for exactly that entry so upgrading doesn't demand
    /// rebuilding them.
    private func attentionCacheDirectory(for model: H3ModelEntry) -> String {
        modelCacheDirectory(path: model.path, id: model.id)
    }

    /// The int8 cache this job would use - which one depends on whether it
    /// runs the Ref2VA (reference image) transformer, and on the active
    /// model's own cache directory.
    var currentAttentionCachePath: String {
        attentionCachePath(usesReferences: creationMethod == .image && imageInputMode == .referenceImage)
    }

    func attentionCachePath(usesReferences: Bool) -> String {
        guard let model = library.activeModel else { return "" }
        let directory = attentionCacheDirectory(for: model)
        return directory + (usesReferences ? "/dit_int8_v2_ref2va.cache" : "/dit_int8_v2.cache")
    }

    /// The transformer directory currentAttentionCachePath would be built
    /// from - same reference-mode check, matching build_attention_cache's
    /// own FL2VA/Ref2VA convention (h3_dit.c's detect_model_kind()).
    var currentTransformerDirectory: String {
        let usesReferences = creationMethod == .image && imageInputMode == .referenceImage
        return modelDirectory + (usesReferences ? "/Ref2VA/transformer" : "/FL2VA/transformer")
    }

    /// Whether a model is chosen: without one there is no cache path and
    /// no transformer to look at, so 詳細設定 says to pick a model instead
    /// of offering a cache build or the cacheless switch.
    var hasActiveModel: Bool { library.activeModel != nil && !modelDirectory.isEmpty }

    /// Whether this job's transformer folder holds weights to build a cache
    /// from: a non-empty .gguf or .safetensors file (one file or diffusers
    /// shards), followed through links. A folder with only config.json,
    /// or none, does not count.
    /// The answer is kept per folder (the form asks on every redraw, and a
    /// model can be on an external disk or a NAS); forgotten with the other
    /// answers about the model folder (forgetModelFolderAnswers).
    var currentTransformerHasWeights: Bool {
        let folder = currentTransformerDirectory
        if let known = transformerWeights[folder] { return known }
        let found = transformerFolderHasWeights(folder)
        transformerWeights[folder] = found
        return found
    }

    /// Whether the active model has a Ref2VA folder at all (Model Manager's
    /// Ref2VAを追加… is offered only without one). Kept like
    /// currentTransformerHasWeights.
    var modelHasRef2VAFolder: Bool {
        guard !modelDirectory.isEmpty else { return false }
        let folder = modelDirectory + "/Ref2VA"
        if let known = transformerWeights[folder] { return known }
        let found = FileManager.default.fileExists(atPath: folder)
        transformerWeights[folder] = found
        return found
    }

    /// currentTransformerHasWeights and modelHasRef2VAFolder by path.
    private var transformerWeights: [String: Bool] = [:]

    /// Asks the disk again next time for everything kept about the model
    /// folder: the int8 stream sources, the AdaLN form and the weights
    /// checks. Called when an engine is installed, when 詳細設定 opens and
    /// (through forgetModelFolderAnswersEverywhere) when Ref2VA is added,
    /// so a transformer added while the app runs is seen in full.
    func forgetModelFolderAnswers() {
        objectWillChange.send()
        ggufInt8StreamAvailability = [:]
        curveFormTransformers = [:]
        transformerWeights = [:]
    }

    /// forgetModelFolderAnswers in every window's view model and the
    /// primary one the HTTP API uses: Ref2VA added from one window (or the
    /// API) changes a folder that others may have asked about.
    static func forgetModelFolderAnswersEverywhere() {
        for model in AppModels.shared.allModels { model.forgetModelFolderAnswers() }
    }

    var attentionCacheMissing: Bool {
        !FileManager.default.fileExists(atPath: currentAttentionCachePath)
    }

    /// Whether this job runs the Ref2VA transformer (reference images).
    var currentUsesReferences: Bool { creationMethod == .image && imageInputMode == .referenceImage }

    /// What H3Engine.int8StreamSource said for the active model's
    /// FL2VA/Ref2VA transformer, by model directory: it reads the tensor
    /// tables, and the form asks on every redraw. Emptied when an engine is
    /// installed.
    private var ggufInt8StreamAvailability: [String: H3Engine.Int8StreamSource?] = [:]
    /// transformerIsCurveForm per model folder and transformer.
    private var curveFormTransformers: [String: Bool] = [:]
    func transformerIsCurveForm(usesReferences: Bool) -> Bool {
        guard !modelDirectory.isEmpty else { return false }
        let key = "\(modelDirectory)|\(usesReferences)"
        if let known = curveFormTransformers[key] { return known }
        let curve = H3Engine.transformerIsCurveForm(modelDirectory: modelDirectory, usesReferences: usesReferences)
        curveFormTransformers[key] = curve
        return curve
    }

    /// Where the active model's int8 blocks can come from without a cache
    /// file (AppPreferences.useGGUFInt8Stream), on a GPU with int8 tensor
    /// ops: a plain H3 model whose transformer is a Q4_K/Q8_0 GGUF, or a
    /// ComfyUI int8 (ConvRot) safetensors; nil when neither.
    func int8StreamSource(usesReferences: Bool) -> H3Engine.Int8StreamSource? {
        guard supportsInt8Cache, modelFamily.can(.attentionCache), !modelDirectory.isEmpty else { return nil }
        let key = "\(modelDirectory)|\(usesReferences)"
        if let known = ggufInt8StreamAvailability[key] { return known }
        let source = H3Engine.int8StreamSource(modelDirectory: modelDirectory, usesReferences: usesReferences)
        ggufInt8StreamAvailability[key] = source
        return source
    }

    /// The API's name for int8StreamSource: "gguf", "comfy_int8" or nil.
    func int8StreamSourceName(usesReferences: Bool) -> String? {
        switch int8StreamSource(usesReferences: usesReferences) {
        case .gguf?: return "gguf"
        case .comfyInt8?: return "comfy_int8"
        case nil: return nil
        }
    }

    /// Whether the active model can stream its int8 blocks with no cache
    /// file one way or the other (int8StreamSource).
    func ggufInt8StreamAvailable(usesReferences: Bool) -> Bool {
        int8StreamSource(usesReferences: usesReferences) != nil
    }

    /// The API's answer for the form (POST /api/generate, /api/validate,
    /// /api/draft "gguf_int8_stream"), over the setting; nil: the setting.
    /// Set from each such body, as compute_mode is; 詳細設定's switch
    /// clears it.
    var ggufInt8StreamOverride: Bool?

    /// Whether the form asks for int8 made from the GGUF.
    var ggufInt8StreamChoice: Bool { ggufInt8StreamOverride ?? preferences.useGGUFInt8Stream }

    /// Whether a job on the int8 cache choice makes its int8 blocks from
    /// the GGUF instead of reading the cache file: `choice` (the form's
    /// when nil) where the model allows it.
    func usesGGUFInt8Stream(usesReferences: Bool, choice: Bool? = nil) -> Bool {
        (choice ?? ggufInt8StreamChoice) && ggufInt8StreamAvailable(usesReferences: usesReferences)
    }

    /// The same for the form as it is now.
    var currentUsesGGUFInt8Stream: Bool {
        effectiveComputeMode == .attentionCache && usesGGUFInt8Stream(usesReferences: currentUsesReferences)
    }

    /// 詳細設定's switch for AppPreferences.useGGUFInt8Stream: through the
    /// view model, so the form (its plan and messages) redraws with it. It
    /// shows what the form asks for (an API body's answer included) and
    /// sets the setting.
    var useGGUFInt8Stream: Bool {
        get { ggufInt8StreamChoice }
        set {
            objectWillChange.send()
            ggufInt8StreamOverride = nil
            preferences.useGGUFInt8Stream = newValue
        }
    }

    /// Where the DiT's weights come from for `mode` (WeightSourceRule):
    /// the SSD streaming, the int8 cache file, or - on the int8 cache
    /// choice, where the setting asks and the model allows - int8 without
    /// a cache file. `streamChoice`: whether to ask for that, when not the
    /// form's; the job's own adapters, layers and 参照補正 decide whether
    /// it can run. Returns the decision, whose problem the caller reports.
    @discardableResult
    func applyComputeMode(_ mode: ComputeMode, usesReferences: Bool, streamChoice: Bool? = nil,
                          adapterCount: Int, allLayers: Bool, codecopsdCorrection: Bool,
                          openH3: Bool = false,
                          to params: inout H3GenerationParams) -> WeightSourceDecision {
        let decision = weightSourceDecision(mode: mode, usesReferences: usesReferences,
                                            streamChoice: streamChoice, adapterCount: adapterCount,
                                            allLayers: allLayers, codecopsdCorrection: codecopsdCorrection,
                                            openH3: openH3)
        decision.apply(to: &params)
        return decision
    }

    /// What a generation started now would actually request.
    var useFastAttention: Bool { fastAttention && !solAttention && fastAttentionAvailable }
    var useSolAttention: Bool { solAttention && fastAttentionAvailable }

    /// 注意の計算 in 詳細設定: one choice over fastAttention/solAttention.
    var attentionMethod: AttentionMethod {
        get { solAttention ? .sol : fastAttention ? .fast : .standard }
        set {
            fastAttention = newValue == .fast
            solAttention = newValue == .sol
        }
    }

    var hasAdvancedChanges: Bool {
        hasBasicSettingsChanges || hasSpeedSettingsChanges || hasLoRASettingsChanges
    }

    /// 詳細設定's 基本 tab: size (shown there), steps, seed, clip length.
    var hasBasicSettingsChanges: Bool {
        sizeProfile != defaultSizeProfile || steps != defaultSteps || seedFixed
            || chainClipLength != defaultChainClipLength || textEncoder != .standard
    }

    /// 詳細設定's 速さ tab.
    var hasSpeedSettingsChanges: Bool {
        denoiseReuse != defaultReuse || ditLayers != defaultDitLayers || ditLayerOrder != .hyperflow
            || computeMode != defaultComputeMode || speedMode != .quality || fastAttention
            || solAttention
    }

    /// 詳細設定's 追加モデル tab.
    var hasLoRASettingsChanges: Bool { !library.enabledLoRAs.isEmpty }

    /// Max-resolution + long duration + SSD streaming measured as
    /// impractically slow on a 24GB M5 Mac: the run pushed past physical
    /// memory into swap (SSD streaming's own disk reads then compete with
    /// OS paging on the same disk), and a single denoise step never
    /// finished in over two and a half hours at 1344x768/15s. Smaller
    /// canvases (e.g. 512x512-class) complete in the expected few minutes
    /// with no swapping, so this only warns at the largest profiles with a
    /// double-digit duration - not a precise model, just a conservative
    /// flag for the one combination actually observed to be this bad, now
    /// covering every size above the 512x512 DiT canvas or with an output
    /// as large as 1344x768.
    var isHeavySsdStreamingConfig: Bool {
        guard computeMode == .ssdStreaming else { return false }
        let isLarge = sizeProfile.ditPixels > 512 * 512 || sizeProfile.outputPixels >= 1344 * 768
        return isLarge && seconds >= 10
    }

    /// The whole generation as the progress estimator would predict it
    /// before starting, from this Mac's past runs (TimingCalibration).
    var draftEstimatedSeconds: Double? {
        if isChained { return chainEstimatedSeconds }
        return draftEstimatedSeconds(for: sizeProfile)
    }

    /// draftEstimatedSeconds at another size, for the custom size sheet
    /// before it is applied: one generation at the current length (nil for
    /// a つなげて生成 at another size), with the current memory plan's cost
    /// ratio, which was worked out for the current size.
    func draftEstimatedSeconds(for sizeProfile: SizeProfile) -> Double? {
        if sizeProfile == self.sizeProfile && isChained { return chainEstimatedSeconds }
        if isChained { return nil }
        let frames = Int(h3AlignedFrameCount(seconds: Double(seconds.clamped(to: secondsRange))))
        let calibration = TimingCalibration.load(for: effectiveComputeMode, speed: stepReuseApplies ? speedMode : .quality,
                                                 fastAttention: useFastAttention,
                                                 solTau: useSolAttention ? solStrength.tau : nil,
                                                 ditLayers: modelFamily.can(.layerSkip) ? ditLayers.clamped(to: ditLayersRange) : defaultDitLayers,
                                                 family: modelFamily, pixelHead: usesPixelHead)
        let shape = progressShape(sizeProfile: sizeProfile, frames: frames,
                                  steps: effectiveSteps, reuse: effectiveDenoiseReuse,
                                  plan: currentGenerationPlan)
        let now = Date()
        return ProgressEstimator(shape: shape, calibration: calibration, start: now)
            .snapshot(now: now).remaining
    }

    /// "目安 約25分" for the summary under the prompt: how long the current
    /// settings should take on this Mac, once there is a prompt to run: for
    /// a つなげて生成, all its clips (their number after it); for a batch of
    /// several, one video's with "×3本" after it. A つなげて生成 makes one
    /// video whatever 本数 holds (its menu is off then).
    var draftEstimateText: String? {
        guard generationKind == .video, !promptIsEmpty, !isGenerating, let seconds = draftEstimatedSeconds else { return nil }
        let minutes = max(Int((seconds / 60).rounded(.up)), 1)
        let hours = minutes / 60, rest = minutes % 60
        var text = minutes < 60 ? String(localized: "目安 約\(minutes)分")
            : rest == 0 ? String(localized: "目安 約\(hours)時間")
            : String(localized: "目安 約\(hours)時間\(rest)分")
        if isChained {
            text += String(localized: "（\(currentChainPlan.count)クリップ）")
        } else if batchCount > 1 {
            text += String(localized: "×\(batchCount)本")
        }
        return text
    }

    /// Estimates past this are flagged in 詳細設定.
    static let longGenerationSeconds = 60.0 * 60

    /// `plan`: a reference job's plan, whose DiT cost ratio scales the
    /// denoise units (its rows join every step's attention) and whose
    /// reference video adds its encode time to setup.
    func progressShape(sizeProfile: SizeProfile, frames: Int, steps: Int, reuse: Int,
                       plan: H3GenerationPlan? = nil) -> ProgressEstimator.Shape {
        // Both use the canvas the DiT runs at: an upscaled size is also
        // decoded at that canvas, and the 2x upscale per chunk (vImage) adds
        // ~0.1 s for a 5 s clip, so output pixels would overstate it 4x.
        ProgressEstimator.Shape(
            steps: steps,
            reuse: reuse,
            totalFrames: frames,
            ditUnits: Double(frames) * Double(sizeProfile.ditPixels) * (plan?.ditCostRatio ?? 1),
            decodeUnits: Double(frames) * Double(sizeProfile.ditPixels),
            extraSetup: (plan?.referencePixelFrames ?? 0) * Self.referenceClipEncodeSecondsPerPixelFrame)
    }

    /// Resident mode holds every DiT block in memory at once (h3_dit.c's
    /// load_block() path, no streaming) - on a tensor-capable GPU that's
    /// int8-quantized (comparable to the ~18 GiB attention-cache file, just
    /// not written to disk); on any other GPU it stays the full ~37 GiB
    /// BF16 checkpoint. Both are on top of the text encoder and VAEs this
    /// process already holds - a rough, unmeasured threshold (unlike
    /// isHeavySsdStreamingConfig's benchmarked one) just to steer a
    /// memory-constrained Mac back to attentionCache/ssdStreaming instead.
    var isLowMemoryForResident: Bool {
        guard computeMode == .resident else { return false }
        let physicalGiB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        // HyperFlow's blocks are smaller: about 17 GiB in all measured
        // resident int8 on a 24 GB M5 (2026-11-09); ~27 GB of BF16 weights
        // elsewhere.
        if isHyperFlow { return physicalGiB < (supportsInt8Cache ? 23.5 : 48.0) }
        return physicalGiB < (supportsInt8Cache ? 32.0 : 64.0)
    }

    // MARK: Generation plan (h3_plan_generation): what the references add,
    // worked out before generating so a request that cannot run is caught
    // in the form rather than after minutes of encoding - or by the Mac
    // running out of memory.

    @Published private(set) var generationPlan: H3GenerationPlan?
    private var generationPlanInputs: String?

    /// Everything the plan depends on, as CreationFormView's .task(id:);
    /// nil when there is nothing to plan: neither references nor
    /// Pika-H3-Flex (whose LoRA is the largest the app offers), a
    /// Pika-H3-Flex adapter that cannot run the form (pikaFlexProblem), or a
    /// つなげて生成 (its clips have their own lengths - the engine still
    /// checks each).
    var generationPlanKey: String? {
        let references = creationMethod == .image && imageInputMode == .referenceImage && !referenceImages.isEmpty
        guard let engine, generationKind == .video, references || usesPikaFlex, pikaFlexProblem == nil,
              !isChained else { return nil }
        let params = planParams()
        // 参照補正: whether it is asked for and which file (as it is now).
        let correctionKey = useCodecOPSDCorrection
            ? "correction|" + (codecopsdCorrectionPath.flatMap { LoRAFileStamp.of(path: $0).map { "\($0.stamp)" } } ?? "none")
            : ""
        let inputs = [params.firstFrame, params.lastFrame].map { $0 ?? "" }
            + params.loras.map { "\($0.path)|\($0.strength)" } + ["\(params.pikaFlex)"]
        let referenceKeys = params.references.map {
            "\($0.kind)|\($0.path)|\($0.audioPath ?? "")|\($0.includeEmbeddedAudio)|\($0.strength)|\($0.member)"
        }
        // The engine too: another model has its own tokenizer.
        return (["\(ObjectIdentifier(engine).hashValue)", prompt, "\(params.width)x\(params.height)", "\(params.renderWidth)x\(params.renderHeight)",
                 "\(params.frames)", "\(params.ssdStreaming)", "\(params.ggufInt8Stream)", params.attentionCachePath ?? "",
                 params.continueLatentPath ?? "",
                 "\(params.continueFrames)", "\(params.codecopsd)", correctionKey] + inputs + referenceKeys).joined(separator: "\n")
    }

    /// The plan while it still describes the form, else nil.
    var currentGenerationPlan: H3GenerationPlan? {
        guard let key = generationPlanKey, key == generationPlanInputs else { return nil }
        return generationPlan
    }

    /// The part of makeRequest's params the plan reads.
    private func planParams() -> H3GenerationParams {
        let dimensions = sizeProfile.dimensions
        let requestedSeconds = seconds.clamped(to: currentSecondsRange)
        var params = H3GenerationParams()
        params.width = dimensions.width
        params.height = dimensions.height
        params.renderWidth = dimensions.renderWidth
        params.renderHeight = dimensions.renderHeight
        params.frames = h3AlignedFrameCount(seconds: Double(min(requestedSeconds, secondsRange.upperBound)))
        params.steps = Int32(effectiveSteps)
        if creationMethod == .image {
            switch imageInputMode {
            case .firstLastFrame: (params.firstFrame, params.lastFrame) = (firstFramePath, lastFramePath)
            case .referenceImage: params.references = referenceImages
            }
        }
        params.loras = effectiveLoRAs.map { H3LoRAInput(path: $0.path, strength: $0.strength) }
        params.pikaFlex = samplingSettings.pikaFlex
        applyComputeMode(effectiveComputeMode, usesReferences: currentUsesReferences,
                         adapterCount: params.loras.count,
                         allLayers: speedSettings.ditLayers >= Int32(defaultDitLayers),
                         codecopsdCorrection: useCodecOPSDCorrection, to: &params)
        params.continueLatentPath = continuation?.latentURL.path
        params.continueFrames = Int32(clamping: continuation?.frames ?? continuationFrames)
        params.codecopsd = useCodecOPSD
        params.codecopsdAdapterPath = codecopsdCorrectionPath
        return params
    }

    /// Plans the form's current settings off the main thread (the engine
    /// reads the references' headers and loads its tokenizer, ~0.2 s).
    /// Waits a moment first, so typing a prompt does not plan every key.
    func refreshGenerationPlan() async {
        guard let key = generationPlanKey, let engine else { return }
        if key == generationPlanInputs { return }
        try? await Task.sleep(nanoseconds: 300_000_000)
        if Task.isCancelled { return }
        let params = planParams()
        let prompt = self.prompt
        let plan = await Task.detached(priority: .userInitiated) {
            engine.plan(prompt: prompt, params: params)
        }.value
        if Task.isCancelled || generationPlanKey != key { return }
        generationPlan = plan
        generationPlanInputs = key
    }

    /// The reference video's VAE encode, measured on a 24 GB M5 at 14 µs
    /// per pixel-frame (243 frames at 1120x640 took 41 minutes): the part
    /// of a reference job's setup that earlier runs without one don't
    /// predict.
    static let referenceEncodeSecondsPerPixelFrame = 14.2e-6
    /// The engine encodes a reference video in 17-frame clips with 2D
    /// convolutions (H3_REFERENCE_VIDEO_CLIPS=0 brings back the one pass): about a quarter of the time (124 frames
    /// at 672x384 on a 24 GB M5, 140 s against 552 s;
    /// docs/plans/CODECOPSD_VERIFY.ja.md §10).
    static let referenceClipEncodeSecondsPerPixelFrame = referenceEncodeSecondsPerPixelFrame * 140 / 552

    // MARK: Attention cache build - separate from generation job state,
    // same invariant as engine/job/result: none of these overwrite each
    // other. Triggered from the "int8キャッシュが見つかりません" message
    // above instead of just telling the user to go run a CLI tool.
    @Published private(set) var isBuildingCache = false
    @Published private(set) var cacheBuildProgress: Double?
    @Published var cacheBuildError: String?
    private var cacheBuildTask: Task<Void, Never>?

    func buildMissingAttentionCache() {
        guard let engine, !isBuildingCache, let model = library.activeModel,
              !AppWork.shared.isClosingForUpdate else { return }
        isBuildingCache = true
        cacheBuildProgress = nil
        cacheBuildError = nil
        try? FileManager.default.createDirectory(
            atPath: attentionCacheDirectory(for: model), withIntermediateDirectories: true)
        let transformerDirectory = currentTransformerDirectory
        let outputPath = currentAttentionCachePath
        cacheBuildTask = Task {
            do {
                for try await progress in engine.buildAttentionCache(
                    transformerDirectory: transformerDirectory, outputPath: outputPath) {
                    self.cacheBuildProgress = Double(progress.completedBlocks) /
                        Double(max(progress.totalBlocks, 1))
                }
            } catch is CancellationError {
                // user-initiated - no error text needed
            } catch {
                if case H3EngineError.cancelled = error {
                    // user-initiated - no error text needed
                } else {
                    self.cacheBuildError = String(localized: "キャッシュの作成に失敗しました。（詳細: \(error.localizedDescription)）")
                }
            }
            self.isBuildingCache = false
            self.cacheBuildProgress = nil
        }
    }

    func cancelCacheBuild() {
        engine?.cancelCurrentCacheBuild()
        cacheBuildTask?.cancel()
    }

    // MARK: Job state
    @Published private(set) var isGenerating = false {
        // However it started (the window, the API), a generation holds the
        // uploads its form names while it runs (GenerationViewModel+Uploads.swift).
        didSet { if isGenerating != oldValue { holdFormUploadsWhileGenerating(isGenerating) } }
    }
    @Published private(set) var isCancelling = false
    @Published var phase: String = ""
    @Published var errorMessage: String?

    // MARK: Timing / progress - all derived by ProgressEstimator from the
    // engine's real phase events plus previously measured timings.
    @Published private(set) var elapsedSeconds: Double = 0
    @Published private(set) var estimatedRemainingSeconds: Double?
    @Published private(set) var estimatedFinishDate: Date?
    @Published private(set) var progressBarFraction: Double?
    @Published private(set) var stageTitle: String = ""
    @Published private(set) var stageDetail: String = ""

    private var estimator: ProgressEstimator?
    private var elapsedTimerTask: Task<Void, Never>?

    // MARK: Result - immutable once set, independent of the live draft.
    // Set from Projects.swift too (showing a saved project video).
    @Published var resultURL: URL? {
        // The preview shows one thing: a video takes the image's place.
        didSet { if resultURL != nil { displayedImage = nil } }
    }
    @Published var resultAspectRatio: CGFloat = 1
    @Published var lastResult: ResolvedResult?

    // MARK: Still images (see GenerationViewModel+Images.swift)
    /// What the composer makes. The video form keeps its state while images
    /// are being made, and the other way round.
    @Published var generationKind: GenerationKind = .video
    @Published var imagePrompt: String = ""
    /// Editing: the pictures the image prompt calls <Picture 1>, ... (file
    /// paths, in order). Empty: an image from the prompt alone.
    @Published var imageEditReferences: [String] = []
    @Published var imageSizeProfile: ImageSizeProfile = .default
    @Published var imageSeedFixed = false
    @Published var imageSeedText: String = ""
    /// 枚数: images per press of generate.
    @Published var imageCount: Int = 1
    /// The image side's text encoder (MiniMax H3 Image only): the shared
    /// Qwen3-VL-32B, or a light one as the video side offers.
    @Published var imageTextEncoder = TextEncoderChoice.standard
    @Published var projectImages: [ProjectImage] = []
    /// The project image in the preview (instead of a video).
    @Published var displayedImage: ProjectImage?
    /// Image files are being brought into the project (importImages).
    @Published var isImportingImages = false
    /// The generation that is running makes images (isGenerating is set too).
    @Published private(set) var isGeneratingImage = false
    /// The image engine: made when the first image is asked for, and again
    /// when another image model is chosen. Apart from `engine` (the video one).
    var imageEngine: H3ImageEngine?
    var imageGenerationTask: Task<Void, Never>?
    /// Stops the images still to come when one is cancelled.
    var imageBatchStopped = false
    /// One request's own answer to "use the frames' latents" (the API's
    /// "frame_latents"), over the preference; nil: the preference.
    var frameLatentsOverride: Bool?
    /// The same for one image edit asked through the API: whether a
    /// reference's own latent is used ("reference_latents") and the size
    /// limit of the references ("reference_short_edge"). Taken, and
    /// cleared, when the generation starts.
    var imageReferenceLatentsOverride: Bool?
    var imageReferenceShortEdgeOverride: Int?
    /// What the image form's edit will take (H3ImageEngine.plan), and the
    /// form it was worked out for (imagePlanKey).
    @Published var imagePlan: H3GenerationPlan?
    var imagePlanInputs: String?
    private var imageStartedAt: Date?

    // MARK: Project (see Projects.swift) - nil: results are temp files.
    @Published var project: OpenProject?
    @Published var projectVideos: [ProjectVideo] = []
    /// 本数: videos per press of generate. Several need a project to keep
    /// them in; without one, generating asks for it (BatchProjectSheet).
    @Published var batchCount: Int = 1
    @Published var batchProgress: BatchProgress?
    @Published private(set) var batchTiming: BatchTiming?
    @Published var projectMessage: String? {
        didSet { projectMessageFile = nil }
    }
    /// A file the message is about (an enlarged video, in the project or
    /// a file), for the alert's Finderで表示. Set after projectMessage.
    @Published var projectMessageFile: URL?
    // The new-project dialog and the video list, opened from the toolbar
    // menu and from the menu bar's プロジェクト menu.
    @Published var showingNewProject = false
    /// プロジェクトの動画と画像: a panel kept open beside the work, docked
    /// at the window's left (the default) or floating as a tool window;
    /// nil while closed.
    @Published var projectPanel: ProjectPanelPlacement?
    /// Folded to a strip (docked) or to its header (floating).
    @Published var projectPanelCollapsed = false
    /// Opening the list (menus, the tour) opens the panel where it was last.
    var showingProjectVideos: Bool {
        get { projectPanel != nil }
        set {
            if newValue {
                if projectPanel == nil { projectPanel = ProjectPanelPlacement.preferred }
                projectPanelCollapsed = false
            } else {
                projectPanel = nil
            }
        }
    }

    /// Docks or floats the panel, and remembers the choice for next time.
    func placeProjectPanel(_ placement: ProjectPanelPlacement) {
        ProjectPanelPlacement.preferred = placement
        projectPanelCollapsed = false
        projectPanel = placement
    }
    /// Asked for when generating several videos with no project open.
    @Published var showingBatchProject = false
    /// プロジェクトとして保存 (no project open, or a 無題のプロジェクト): the
    /// form, and the temp video in the preview or the untitled project's
    /// videos.
    @Published var showingSaveAsProject = false
    /// Saving a 無題のプロジェクト under a name, or moving a video to another
    /// project: its files are on their way, so nothing else writes them.
    @Published var isMovingProjectFiles = false
    /// The record of a video finished with no project open (its `video` is
    /// the temp file's name), so saving as a project can keep it.
    var temporaryResultRecord: ProjectVideoRecord?
    var projectAutosave: AnyCancellable?
    var lastSavedProjectFile: ProjectFile?
    /// An untitled project's form as it was made or opened (UpdateKeep).
    var untitledBaseline: (draft: ProjectDraft, image: ImageDraft?)?
    /// This untitled project was kept by an update and opened again.
    var untitledHeldInput = false
    /// Outside references being copied into the project (startReferenceImport).
    var referenceImportTask: Task<Void, Never>?
    /// "project path\nfile path" of copies that failed (e.g. a source in a
    /// folder the app was denied): not retried automatically, since every
    /// autosave would otherwise retry and re-raise the error once a second.
    var failedReferenceImports: Set<String> = []
    /// Input paths that a file on disk put into the form (project.json, a
    /// video's record, a storyboard) rather than the user picking them, and
    /// the folder each was named for. Such a file can be anyone's, so one of
    /// these is copied into a project only from inside that folder
    /// (ProjectFiles.isInside); picking the file again makes it the user's.
    var fileNamedInputs: [String: URL] = [:]
    /// Images uploaded through the API (POST /api/uploads) that an API job
    /// reads from the uploads folder, held until the job ends, by job ID.
    var apiUploadLeases: [String: UploadLease] = [:]
    /// The uploads the form named when the generation running now began,
    /// held until it has stopped (holdFormUploadsWhileGenerating).
    var generationUploadLeases: [UploadLease] = []
    /// isGenerating as holdFormUploadsWhileGenerating was last told it.
    var generationHoldsUploads = false
    /// Uploaded images being copied into the project for a request.
    var copyingUploads = 0
    /// Where POST /api/uploads keeps the images (the tests give their own).
    var uploadStore: APIUploadStore = .shared
    private var batchState: BatchState?
    /// Whether a batch (or a single video run as one) is under way.
    var isRunningBatch: Bool { batchState != nil }

    private(set) var engine: H3Engine?
    private var generationTask: Task<Void, Never>?

    // MARK: Local automation API (see GenerationViewModel+API.swift) -
    // replaces the old Python gui/server.py entirely: while this app runs,
    // the same job/state a person drives through the form is also reachable
    // over HTTP, with no separate process or dependency to install. One
    // server for the app (APIHost); this is what it says about this window,
    // set when a window shows this model (AppModels).
    @Published var apiServerStatus: String = String(localized: "起動しています…")
    private var closingWatch: AnyCancellable?

    init() {
        // Hold the GPU lock (shared) while anything here uses the GPU, so
        // the helper's LLM worker does not start meanwhile (GPULease.swift).
        gpuLeaseWatch = Publishers.CombineLatest4($isGenerating, $isJoiningChain, $isUpscalingVideo,
                                                  Publishers.CombineLatest4($refModExtraction, $textEncodeJobID, $decodeJobID,
                                                                            $encodeVideoJobID)
                                                      .map { $0 != nil || $1 != nil || $2 != nil || $3 != nil })
            .map { $0 || $1 || $2 || $3 }
            .removeDuplicates()
            .sink { [weak self] busy in
                guard let self else { return }
                if busy { self.gpuLease.holdShared() } else { self.gpuLease.release() }
            }
        // 作業中の保護: the forms say why nothing starts while the app is
        // getting ready to update and restart.
        closingWatch = AppWork.shared.$isClosingForUpdate
            .removeDuplicates()
            .dropFirst()
            .sink { [weak self] _ in self?.objectWillChange.send() }
        // Sweep anything a previous run left behind (crash, force quit) -
        // generated previews are meant to be throwaway unless the user
        // explicitly exports, which copies them out.
        // Once per launch: a window opened later must not take the files of
        // a run going on in another window.
        if !Self.sweptStaleTempFiles {
            Self.sweptStaleTempFiles = true
            Self.sweepStaleTempFiles()
        }
        NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification, object: nil, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.saveProjectIfChanged()
                self?.deleteTemporaryPreview()
                APIHost.shared.stop()
            }
        }
        followTurboLoRASteps()
        loadWhenFirstModelArrives()
    }

    private var turboStepsSubscription: AnyCancellable?
    private var firstModelSubscription: AnyCancellable?

    /// With no model loaded (none was registered), the first one to appear
    /// - added in this window, another window, the import wizard or the
    /// API - is loaded right away, so the window does not keep saying that
    /// no model is registered while the list shows one in use.
    private func loadWhenFirstModelArrives() {
        firstModelSubscription = library.$activeModelID
            .combineLatest(library.$models)
            .dropFirst() // launch loads the model itself
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _, _ in
                guard let self, self.modelDirectory.isEmpty, !self.isGenerating,
                      self.library.activeModel != nil else { return }
                self.loadModel()
            }
    }

    /// A distilled Turbo LoRA only works at the step count it was trained
    /// for, and base-model quality collapses at that count once the LoRA is
    /// gone - so the draft's steps follow the stack: enabling one with
    /// recommendedSteps adopts them (the first such entry in list order
    /// wins), and disabling it restores the default if the user hadn't
    /// changed them. Also runs at launch, since steps aren't persisted but
    /// the stack is.
    private func followTurboLoRASteps() {
        turboStepsSubscription = library.$loras
            .map { loras -> Int? in
                loras.first { $0.enabled && $0.recommendedSteps != nil }?.recommendedSteps
            }
            .removeDuplicates()
            .scan((previous: Int?.none, current: Int?.none)) { ($0.current, $1) }
            .sink { [weak self] change in
                guard let self, self.modelFamily.can(.lora) else { return }
                // The creation guide's shared change sets its own window's
                // steps; the other windows keep theirs (its confirmation
                // said which of them then need another count).
                if let guide = Self.guideSharedChange, guide.target != ObjectIdentifier(self) { return }
                if let steps = change.current {
                    self.steps = steps
                } else if let previous = change.previous, self.steps == previous {
                    self.steps = defaultSteps
                }
            }
    }

    /// Set while the creation guide applies a shared LoRA change for one
    /// window: the others do not follow its step count.
    static var guideSharedChange: (target: ObjectIdentifier, until: Date)? {
        get { guideChange.flatMap { $0.until > Date() ? $0 : nil } }
        set { guideChange = newValue }
    }
    private static var guideChange: (target: ObjectIdentifier, until: Date)?

    /// The videos a run without a project left in the temp folder, and the
    /// latents written next to them (also by a run that was stopped or
    /// quit before its video was written). Once at launch, before anything runs.
    private static var sweptStaleTempFiles = false

    nonisolated static func sweepStaleTempFiles(in directory: String = NSTemporaryDirectory()) {
        let directory = directory.hasSuffix("/") ? directory : directory + "/"
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: directory) else { return }
        // (h3c-app_ is the name before v0.6.)
        for name in names where (name.hasPrefix("H3cApp_") || name.hasPrefix("h3c-app_"))
            && (name.hasSuffix(".mp4") || name.hasSuffix(".h3lt")) {
            try? FileManager.default.removeItem(atPath: directory + name)
        }
    }

    /// Deletes the shown result if it is a temp file; a video saved in a
    /// project stays until the user deletes it.
    func deleteTemporaryPreview() {
        if let resultURL, isTemporaryResult(resultURL) {
            try? FileManager.default.removeItem(at: resultURL)
            try? FileManager.default.removeItem(at: ProjectFiles.latentURL(for: resultURL))
        }
    }

    /// Reloads the engine against the active model - called at launch and
    /// whenever ModelManagerView changes which registered model is active.
    func loadModel() {
        guard let active = library.activeModel else {
            engine = nil // lets go of the removed model's files
            modelDirectory = ""
            deviceLine = String(localized: "モデルが登録されていません")
            engineState = .failed(String(localized: "「モデル管理」からMiniMax-H3のフォルダを追加してください。"))
            return
        }
        let modelDir = active.path
        modelDirectory = modelDir
        engineState = .loading
        deviceLine = String(localized: "モデルを準備しています…")
        do {
            install(try H3Engine(modelDirectory: modelDir), modelDirectory: modelDir)
        } catch {
            deviceLine = String(localized: "モデルの読み込みに失敗しました")
            engineState = .failed(error.localizedDescription)
        }
    }

    /// The model the engine has loaded, for the records of what it makes.
    var loadedModelRecord: GenerationModelRecord? {
        guard engine != nil, !modelDirectory.isEmpty else { return nil }
        let entry = library.models.first { $0.path == modelDirectory }
        return GenerationModelRecord(name: entry?.name ?? URL(fileURLWithPath: modelDirectory).lastPathComponent,
                                     id: entry?.id.uuidString, path: modelDirectory, family: modelFamily)
    }

    private func install(_ engine: H3Engine, modelDirectory modelDir: String) {
        self.engine = engine
        // The folder may hold other files than when it was last asked about.
        forgetModelFolderAnswers()
        adoptModelFamily(H3ModelFamily.detect(modelDirectory: modelDir))
        if let device = engine.device {
            deviceLine = "\(device.name) · \(device.architecture)"
            supportsInt8Cache = device.hasTensorHardware
            if !supportsInt8Cache { computeMode = .ssdStreaming }
        } else {
            deviceLine = String(localized: "モデルは読み込めましたが、GPU情報が取得できませんでした")
        }
        engineState = .ready
    }

    /// The creation guide's apply: the model `id`, whose engine was made
    /// (and so checked) before anything was changed.
    func switchModel(to id: UUID, loaded engine: H3Engine) {
        guard let entry = library.models.first(where: { $0.id == id }) else { return }
        library.selectModel(id: id)
        modelDirectory = entry.path
        install(engine, modelDirectory: entry.path)
    }

    /// Moves the draft's steps onto the new model's choices: a HyperFlow
    /// model starts at its default 6 (remembering the previous count), and a
    /// plain model gets that count back if the steps were not changed since.
    private func adoptModelFamily(_ family: H3ModelFamily) {
        let previous = modelFamily
        modelFamily = family
        guard family != previous else { return }
        if !family.stepChoices.isEmpty {
            if !family.stepChoices.contains(steps) {
                stepsBeforeHyperFlow = steps
                steps = family.defaultSteps
            }
        } else if !previous.stepChoices.isEmpty {
            if let before = stepsBeforeHyperFlow, steps == previous.defaultSteps {
                steps = before
            }
            stepsBeforeHyperFlow = nil
        }
    }

    /// Switches ModelLibrary's active model (when `id` is non-nil) and
    /// reloads the engine against it - always reloads even if `id` is
    /// already active, since a caller may have just changed that same
    /// entry's path (e.g. ModelDownloadWizardView finishing a download into
    /// it). `id` is nil when ModelManagerView just removed the active model
    /// and needs a reload to reflect whatever (possibly nothing) is active
    /// now. Callers that want to skip a redundant reload for an unchanged
    /// selection (a plain row tap) should check that themselves first.
    func switchModel(to id: UUID?) {
        if let id {
            library.selectModel(id: id)
        }
        loadModel()
    }

    // MARK: Image pickers

    func pickFirstFrame() {
        if let path = chooseFile(allowedContentTypes: imageTypes) {
            noteInputsChosen([path])
            firstFramePath = path
        }
    }

    func pickLastFrame() {
        if let path = chooseFile(allowedContentTypes: imageTypes) {
            noteInputsChosen([path])
            lastFramePath = path
        }
    }

    func pickForcedAudio() {
        if let path = chooseFile(allowedContentTypes: forcedAudioTypes) {
            noteInputsChosen([path])
            if path != forcedAudioPath { forcedAudioOffset = 0 }
            forcedAudioPath = path
        }
    }

    func addReferenceImages() {
        for path in chooseFiles(allowedContentTypes: referenceMediaTypes) {
            addReference(path: path)
        }
    }

    /// Adds one picked file: a RefMod bundle asks which members to use
    /// (pendingRefModBundle), anything else becomes one row.
    func addReference(path: String) {
        noteInputsChosen([path])
        let kind = referenceKind(forPath: path)
        if kind == .refmod, let info = try? H3RefModInfo.inspect(path: path), info.isBundle {
            pendingRefModBundle = RefModBundleChoice(path: path, info: info)
            return
        }
        referenceImages.append(H3ReferenceInput(kind: kind, path: path))
    }

    func removeReferenceImages(at offsets: IndexSet) {
        referenceImages.remove(atOffsets: offsets)
    }

    func setReferenceStrength(id: UUID, _ strength: Float) {
        guard let index = referenceImages.firstIndex(where: { $0.id == id }) else { return }
        referenceImages[index].strength = min(max(strength, 0.05), 1)
    }

    // MARK: RefMod extraction (RefModSheets.swift, POST /api/refmods/extract)

    struct RefModExtractionState: Equatable {
        var name: String
        var kind: H3RefModKind
        var phase = ""
        var completed = 0
        var total = 1
        /// A stack: the image being encoded (1-based) and how many there
        /// are, kept while the encoder reports its own progress.
        var image = 0
        var images = 0
    }

    /// Makes a RefMod file with the engine (after any generation in
    /// flight), registers it in the library and returns its path. One at a
    /// time per window.
    func extractRefMod(_ request: H3RefModExtractRequest) async throws -> String {
        guard let engine else {
            throw H3EngineError.refModExtractFailed(String(localized: "エンジンの準備ができていません"))
        }
        guard refModExtraction == nil else {
            throw H3EngineError.refModExtractFailed(String(localized: "別のRefModを作成しています"))
        }
        if let busy = GPULease.heldElsewhereMessage() { throw H3EngineError.refModExtractFailed(busy) }
        refModExtraction = RefModExtractionState(name: request.name, kind: request.kind)
        defer { refModExtraction = nil }
        for try await event in engine.extractRefMod(request) {
            if case .progress(let phase, let completed, let total) = event {
                refModExtraction?.phase = phase
                refModExtraction?.completed = completed
                refModExtraction?.total = total
                if phase == "refmod stack" {
                    refModExtraction?.image = min(completed + 1, total)
                    refModExtraction?.images = total
                }
            }
        }
        library.forgetRefModInfo(path: request.outputPath)
        library.addRefMod(path: request.outputPath, name: request.name.isEmpty ? nil : request.name)
        return request.outputPath
    }

    func cancelRefModExtraction() {
        engine?.cancelCurrentRefModExtract()
    }

    func moveReferenceImages(from source: IndexSet, to destination: Int) {
        referenceImages.move(fromOffsets: source, toOffset: destination)
    }

    /// 既定に戻す: the default preset's settings (length and つなげて生成
    /// stay), or the app's own defaults when no preset is the default.
    func resetAdvancedSettings() {
        if let preset = PresetStore.shared.defaultPreset {
            let (keptSeconds, keptChained) = (seconds, chained)
            applyPreset(preset)
            chained = keptChained
            seconds = keptSeconds.clamped(to: currentSecondsRange)
            return
        }
        sizeProfile = defaultSizeProfile
        steps = defaultSteps
        denoiseReuse = defaultReuse
        ditLayers = defaultDitLayers
        ditLayerOrder = .hyperflow
        computeMode = defaultComputeMode
        speedMode = .quality
        fastAttention = false
        solAttention = false
        solStrength = .moderate
        textEncoder = .standard
        seedFixed = false
        chainClipLength = defaultChainClipLength
        library.setEnabledLoRAs([])
    }

    // MARK: Validation (UI-07: block generation with a locatable reason
    // instead of a generic disabled button)

    /// Of the prompt the composer shows: the video's or the image's.
    var promptIsEmpty: Bool {
        (generationKind == .image ? imagePrompt : prompt)
            .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// The seed field's own error, shown next to it in 詳細設定 whatever
    /// else is wrong with the form.
    var seedValidationMessage: String? {
        guard seedFixed && UInt64(seedText) == nil else { return nil }
        return seedText.isEmpty ? String(localized: "シード値を入力してください")
                                : String(localized: "シード値は0〜18446744073709551615の整数にしてください")
    }

    var validationMessage: String? { validationIssue?.message }

    var validationIssue: GenerationValidationIssue? {
        if generationKind == .image { return imageValidationIssue }
        if let closing = AppWork.closingMessage { return .other(closing) }
        guard case .ready = engineState else { return nil } // covered by engine status instead
        return videoIssueWhenReady
    }

    var videoIssueWhenReady: GenerationValidationIssue? {
        if !isGenerating, let busy = GPULease.heldElsewhereMessage() { return .busy(busy) }
        // The form is set to continue the video only once it is in.
        if isImportingVideo {
            return .busy(String(localized: "動画を取り込んでいます。終わると、その続きをつくれます"))
        }
        if isUpscalingVideo { return .busy(upscaleBusyMessage) }
        return videoInputProblem.map(GenerationValidationIssue.other)
    }

    var upscaleBusyMessage: String {
        upscalingIsImage ? String(localized: "画像を拡大しています。終わってから生成してください")
                         : String(localized: "動画を拡大しています。終わってから生成してください")
    }

    private var videoInputProblem: String? {
        if promptIsEmpty {
            return String(localized: "動画の内容を入力してください")
        }
        if let seedValidationMessage { return seedValidationMessage }
        if !sizeProfile.isWithinCustomLimit(maxPixels: customMaxPixels) {
            return String(localized: "カスタムサイズの生成サイズが上限（\(customMaxPixels)ピクセル）を超えています。「大きさ」の「カスタム…」で小さくするか、2倍の拡大を使ってください")
        }
        if creationMethod == .image {
            switch imageInputMode {
            case .firstLastFrame:
                if firstFramePath == nil { return String(localized: "最初の画像を選んでください") }
            case .referenceImage:
                if referenceImages.isEmpty { return String(localized: "参照画像・動画・音声を選んでください") }
                // h3.c rejects this combination outright ("reference audio
                // requires an image or video reference") - an audio file
                // can season a visual reference but can't carry a
                // generation on its own.
                let hasVisualReference = referenceImages.contains { $0.kind == .image || $0.kind == .video || $0.kind == .refmod }
                if !hasVisualReference {
                    return String(localized: "音声だけの参照はできません。画像か動画の参照も追加してください")
                }
                if let referenceSoundProblem { return referenceSoundProblem }
            }
        }
        if let continuationValidationMessage { return continuationValidationMessage }
        if let textEncoderValidationMessage { return textEncoderValidationMessage }
        // With 参照を圧縮 the engine may find, once it has read the
        // references, that the masks bring a too-large plan in.
        if let plan = currentGenerationPlan, plan.verdict == .tooLarge, plan.codecopsd?.needsMask != true {
            return plan.textTokens > plan.textTokenLimit
                ? String(localized: "参照が多すぎて生成できません。参照動画を短くするか、参照の数を減らしてください")
                : plan.ditReferenceTokens == 0
                ? String(localized: "このMacのメモリでは生成できない大きさです。サイズや秒数を下げてください")
                : String(localized: "このMacのメモリでは生成できない大きさです。参照動画を短くするか、サイズや秒数を下げてください")
        }
        if let customClipsValidationMessage { return customClipsValidationMessage }
        if let forcedAudioPath, !FileManager.default.fileExists(atPath: forcedAudioPath) {
            return String(localized: "合わせる音声のファイルが見つかりません: \(URL(fileURLWithPath: forcedAudioPath).lastPathComponent)")
        }
        for lora in library.enabledLoRAs where modelFamily.can(.lora) {
            if !FileManager.default.fileExists(atPath: lora.path) {
                return String(localized: "追加モデル「\(lora.name)」のファイルが見つかりません。モデル管理で確認してください")
            }
            if case .failure? = library.loraInfo(for: lora) {
                return String(localized: "追加モデル「\(lora.name)」はMiniMax-H3用として読み込めません。モデル管理で確認してください")
            }
        }
        if let adapter = piH3Adapter,
           let problem = PiH3Rules.problem(adapterName: adapter.name, steps: effectiveSteps,
                                           adapterSteps: adapter.recommendedSteps) {
            return problem
        }
        if let pikaFlexProblem { return pikaFlexProblem }
        if let denseAdaLNProblem { return denseAdaLNProblem }
        if let codecopsdCorrectionProblem { return codecopsdCorrectionProblem }
        // Where the weights come from, by the rule every path uses
        // (WeightSourceRule); for つなげて生成, every clip's, before the
        // first starts.
        if isChained {
            if let chainWeightSourceProblem { return chainWeightSourceProblem }
        } else if let problem = currentWeightSource.problem {
            return problem.message
        }
        return nil
    }

    var canGenerate: Bool {
        if generationKind == .image { return canGenerateImage }
        return engineState == .ready && !isGenerating && !isBuildingCache && !isImportingVideo
            && !isMovingProjectFiles && decodeJobID == nil && encodeVideoJobID == nil && validationMessage == nil
    }

    // MARK: Summary text shown above the primary button, and in "設定を見る"

    var draftSummaryText: String {
        if generationKind == .image { return imageDraftSummaryText }
        var parts = [sizeProfile.label, durationLabel]
        if textEncoder != .standard { parts.append(textEncoder.label) }
        if usesCustomClips {
            let total = String(format: "%.1f", customClipsTotalSeconds)
            parts.append(String(localized: "\(customClips.count)本をつなぐ（計\(total)秒）"))
        } else if isChained {
            parts.append(String(localized: "\(currentChainPlan.count)本をつなぐ（1本\(chainClipLength.label)）"))
        }
        if hasAdvancedChanges && isHyperFlow {
            // What HyperFlow runs: its own steps and compute mode, without
            // the speed, reuse, layer or LoRA settings (the form keeps them
            // for a plain H3 model). LoRAs left on are said to be unused,
            // not named as if they applied.
            parts.append("Steps \(effectiveSteps)")
            if effectiveComputeMode != defaultComputeMode { parts.append(effectiveComputeMode.summaryLabel) }
            if fastAttention && !solAttention { parts.append(AttentionMethod.fast.label) }
            if solAttention { parts.append(AttentionMethod.sol.label) }
            if seedFixed { parts.append(String(localized: "シード固定")) }
            if !library.enabledLoRAs.isEmpty {
                parts.append(String(localized: "追加モデル（LoRA）はHyperFlowでは使いません"))
            }
        } else if hasAdvancedChanges {
            // Clamped like the engine params, so this shows what will run.
            parts.append("Steps \(steps.clamped(to: stepsRange))")
            // A pi-H3 or Pika-H3-Flex adapter runs every step whole,
            // whatever speed and reuse the form holds.
            if runsStepsWhole {
                if defaultReuse != 1 { parts.append("reuse 1") }
            } else if speedMode == .quality && denoiseReuse != defaultReuse {
                parts.append("reuse \(denoiseReuse)")
            }
            if ditLayers != defaultDitLayers {
                parts.append(ditLayerOrder == .hyperflow ? String(localized: "層 \(ditLayers)")
                                                         : String(localized: "層 \(ditLayers)（\(ditLayerOrder.label)）"))
            }
            if computeMode != defaultComputeMode { parts.append(computeMode.summaryLabel) }
            if speedMode != .quality && !runsStepsWhole { parts.append(speedMode.summaryLabel) }
            if fastAttention && !solAttention { parts.append(AttentionMethod.fast.label) }
            if solAttention { parts.append(AttentionMethod.sol.label) }
            if seedFixed { parts.append(String(localized: "シード固定")) }
            let loras = library.enabledLoRAs
            if !loras.isEmpty {
                let names = loras.map(\.name).joined(separator: " + ")
                parts.append(String(localized: "追加モデル: \(names)"))
            }
        }
        return parts.joined(separator: summarySeparator)
    }

    // MARK: Generation

    /// Everything one generation needs, captured from the form once: a
    /// batch reuses it for every video, changing only the seed, so editing
    /// the form mid-batch doesn't change the rest of the batch.
    struct GenerationRequest {
        var params: H3GenerationParams
        /// The model family that runs it (from the draft it records).
        var family: H3ModelFamily { H3ModelFamily(rawValue: draft.modelFamily ?? "") ?? .h3 }
        /// A pi-H3 adapter's pixel head makes the frames (its own timing history).
        var pixelHead = false
        var prompt: String
        var creationMethod: CreationMethod
        var imageInputMode: ImageInputMode?
        var sizeProfile: SizeProfile
        var requestedSeconds: Int
        var requestedFrames: Int
        var steps: Int
        var denoiseReuse: Int
        var effectiveDenoiseReuse: Int
        var ditLayers: Int
        var ditLayerOrder: DitLayerOrder
        var computeMode: ComputeMode
        var speedMode: SpeedMode
        var loras: [ResolvedLoRA]
        var sampling: SamplingSettings
        var pikaFlex: PikaFlexRecord? = nil
        var referenceNames: [String]
        var deviceLine: String
        var shape: ProgressEstimator.Shape
        /// Where the videos go: the project open when the batch started.
        var projectURL: URL?
        /// The form for the video records (paths relative to the project).
        var draft: ProjectDraft
        /// Where in the project the video goes (a つなげて生成's clip folder),
        /// nil for the project's own folder.
        var storeFolder: URL? = nil
        /// How late the video's sound will run (ProjectVideoRecord.soundLateness).
        var soundLateness: Double = 0
        /// Continuing an enlarged copy: how to enlarge the new clip after.
        var enlargeAfter: ContinuationSource.Enlargement? = nil
        /// An API job that follows this generation itself (external
        /// conditioning, GitHub issue #19): its output is recorded from the
        /// saved video, not found among the project's files.
        var jobID: String? = nil
        /// Text conditioning made elsewhere: what the record says of it.
        var externalConditioning: ExternalConditioningRecord? = nil
        /// "output": "latent": the generation stops at its latents (no
        /// video), which become the job's result.
        var latentOutput = false
        /// The latents it regenerates from (P2-4), written for the engine;
        /// removed when the generation ends.
        var initialLatentFile: URL? = nil
        /// The model it runs on (ProjectVideoRecord.model).
        var model: GenerationModelRecord? = nil
    }

    private struct BatchState {
        var total: Int
        /// The fixed seed of the first video, or nil for a random one. The
        /// videos after the first always get a new random seed, so a pinned
        /// seed (e.g. from 設定を戻す) doesn't repeat or crowd one region.
        var firstSeed: UInt64?
        var request: GenerationRequest
        let startedAt = Date()
        /// Each video's estimate before the batch started (nil: no timings
        /// on this Mac yet), and how long the finished ones really took.
        var planned: [Double]?
        var actual: [Double] = []
    }

    /// Starts generating. With a project open, `count` videos (default: the
    /// form's 本数) are made one after another with the same request and
    /// different seeds; without one, a single video.
    /// Generations started in any window or for the API: a consent to a
    /// shared change shown before one started is not used (制作設定ガイド).
    static private(set) var jobStarts = 0

    func generate(count: Int? = nil) {
        guard engine != nil, canGenerate else { return }
        Self.jobStarts += 1
        // A project first gets copies of the references and the form saved,
        // so the request points at files inside it. Copying runs in the
        // background; wait for it rather than block the window.
        saveProjectIfChanged()
        // The enabled LoRAs' headers are read in the background (see
        // ModelLibrary.loraInfo); 自動 sampling and the file check need them.
        let pendingLoRAs = library.enabledLoRAs.filter { library.isLoRAInfoPending($0) }
        let copying = referenceImportTask
        let kind = generationKind
        if copying != nil || !pendingLoRAs.isEmpty {
            isGenerating = true
            isCancelling = false
            phase = copying != nil ? String(localized: "参照ファイルをプロジェクトにコピーしています")
                                   : String(localized: "追加モデルのファイルを確認しています")
            Task {
                await copying?.value
                await self.library.loadLoRAInfo(for: pendingLoRAs)
                let cancelled = self.isCancelling
                self.isGenerating = false
                self.isCancelling = false
                self.phase = ""
                // isGenerating keeps the window's kind controls (and the API)
                // from switching while it waits; a switch anyway makes no job.
                if cancelled || self.generationKind != kind {
                    self.samplingOverride = nil
                } else if let message = self.validationMessage {
                    // The headers refused it (a file, dense AdaLN): said,
                    // not dropped without a word.
                    self.samplingOverride = nil
                    self.errorMessage = message
                } else {
                    self.startGenerating(count: count)
                }
            }
            return
        }
        startGenerating(count: count)
    }

    /// Runs one prepared request, made without the form (an API job with
    /// external conditioning): the same run as a one-video batch.
    func startPreparedRequest(_ request: GenerationRequest, seed: UInt64?) {
        guard engine != nil, !isGenerating else { return }
        Self.jobStarts += 1
        chainRun = nil
        batchState = BatchState(total: 1, firstSeed: seed, request: request, planned: nil)
        samplingOverride = nil
        runBatchItem(index: 1)
    }

    private func startGenerating(count: Int?) {
        guard engine != nil, canGenerate else { return }
        saveProjectIfChanged(importingReferences: false)
        var total = project == nil ? 1 : (count ?? batchCount).clamped(to: batchCountRange)
        let request = makeRequest()
        chainRun = nil
        if isChained, let project {
            let run = ChainRun(plans: chainClipPlans(), projectURL: project.url,
                               fixedSeed: seedFixed ? UInt64(seedText) : nil, request: request)
            // Every clip's source now, from the same settings as the
            // request; validationMessage has said none of them is refused.
            run.weightSources = chainWeightSources(run.clipPlans)
            if let refused = run.weightSources.firstIndex(where: { $0.problem != nil }) {
                errorMessage = chainWeightSourceProblem
                    ?? String(localized: "\(refused + 1)本目を生成できません")
                return
            }
            chainRun = run
            total = run.plan.count
        }
        var planned: [Double]?
        if let chain = chainRun {
            planned = chainClipEstimates(plan: chain.plan)
        } else if total > 1 {
            let now = Date()
            let calibration = TimingCalibration.load(for: request.computeMode, speed: request.speedMode,
                                                     fastAttention: request.params.fastAttention,
                                                     solTau: request.params.solTau,
                                                     ditLayers: request.ditLayers, family: request.family,
                  pixelHead: request.pixelHead)
            planned = ProgressEstimator(shape: request.shape, calibration: calibration, start: now)
                .snapshot(now: now).remaining.map { Array(repeating: $0, count: total) }
        }
        batchState = BatchState(total: total, firstSeed: seedFixed ? UInt64(seedText) : nil,
                                request: request, planned: planned)
        samplingOverride = nil
        // Items after the first reuse the AdaLN schedule (released below
        // when the batch ends).
        if total > 1 { engine?.setBatchReuse(true) }
        runBatchItem(index: 1)
    }

    // Design spec invariant #4: only the image state matching the
    // *current* mode reaches the engine - the rest stays in the draft,
    // untouched, for if the user switches back.
    var effectiveFirstFramePath: String? {
        creationMethod == .image && imageInputMode == .firstLastFrame ? firstFramePath : nil
    }
    var effectiveLastFramePath: String? {
        creationMethod == .image && imageInputMode == .firstLastFrame ? lastFramePath : nil
    }
    var effectiveReferenceImages: [H3ReferenceInput] {
        creationMethod == .image && imageInputMode == .referenceImage ? referenceImages : []
    }

    private func makeRequest() -> GenerationRequest {
        let dimensions = sizeProfile.dimensions
        let requestedSeconds = seconds.clamped(to: currentSecondsRange)
        // A chain's clips set their own frame counts (chainClipRequest).
        let requestedFrames = Int(h3AlignedFrameCount(seconds: Double(min(requestedSeconds, secondsRange.upperBound))))

        let effectiveFirstFrame = effectiveFirstFramePath
        let effectiveLastFrame = effectiveLastFramePath
        let effectiveReferences = effectiveReferenceImages

        var params = H3GenerationParams()
        params.width = dimensions.width
        params.height = dimensions.height
        params.renderWidth = dimensions.renderWidth
        params.renderHeight = dimensions.renderHeight
        params.frames = Int32(requestedFrames)
        params.steps = Int32(effectiveSteps)
        params.denoiseReuse = Int32(effectiveDenoiseReuse)
        params.firstFrame = effectiveFirstFrame
        params.lastFrame = effectiveLastFrame
        if frameLatentsOverride ?? preferences.useImageLatents {
            let canvas = sizeProfile.canvas
            params.firstFrameLatent = effectiveFirstFrame.flatMap {
                ProjectFiles.frameLatent(forImage: $0, canvasWidth: canvas.width, canvasHeight: canvas.height)
            }
            params.lastFrameLatent = effectiveLastFrame.flatMap {
                ProjectFiles.frameLatent(forImage: $0, canvasWidth: canvas.width, canvasHeight: canvas.height)
            }
        }
        params.references = effectiveReferences
        let computeMode = effectiveComputeMode
        let loras = effectiveLoRAs
        applyComputeMode(computeMode, usesReferences: currentUsesReferences,
                         adapterCount: loras.count,
                         allLayers: speedSettings.ditLayers >= Int32(defaultDitLayers),
                         codecopsdCorrection: useCodecOPSDCorrection, to: &params)
        params.keptModels = ModelResidency.kept(enabled: preferences.keepsModelsLoaded, computeMode: computeMode)
        // HyperFlow's AdaLN is its own two-time projection (no curve file).
        params.adalnCurveDirectory = preferences.useAdaLNCurve && modelFamily.can(.adalnCurve)
            ? library.activeModel.map { attentionCacheDirectory(for: $0) } : nil
        params.loras = loras.map { H3LoRAInput(path: $0.path, strength: $0.strength) }
        let speed = speedSettings
        params.ditLayers = speed.ditLayers
        params.ditLayerOrder = speed.ditLayerOrder
        params.coreReuse = speed.coreReuse
        params.tokenReduction = speed.tokenReduction
        // Decided here, once, for this generation: the value is copied into
        // params, so later toggles in the form can't affect a running job.
        params.fastAttention = useFastAttention
        params.solTau = useSolAttention ? solStrength.tau : nil
        params.videoHEVC = true
        params.videoQuality = Float(VideoQuality.saved.value)
        let sampling = samplingSettings
        params.renoise = sampling.renoise
        params.pikaFlex = sampling.pikaFlex
        params.audioSigmaShift = sampling.audioShift
        params.forcedAudioPath = forcedAudioPath
        params.forcedAudioOffset = max(0, forcedAudioOffset)
        params.continueLatentPath = continuation?.latentURL.path
        params.continueFrames = Int32(clamping: continuation?.frames ?? continuationFrames)
        textEncoder.apply(to: &params)
        params.codecopsd = useCodecOPSD
        params.codecopsdAdapterPath = codecopsdCorrectionPath
        params.latentPreviewEvery = denoisePreviewActive
            ? DenoisePreviewRenderer.interval(steps: Int(params.steps), reuse: effectiveDenoiseReuse) : 0

        var lateness = 0.0
        if let continuation {
            let recordURL = continuation.videoURL.deletingPathExtension().appendingPathExtension("json")
            let source = (try? Data(contentsOf: recordURL))
                .flatMap { try? ProjectFiles.decoder.decode(ProjectVideoRecord.self, from: $0) }
            lateness = continuationSoundLateness(source: source, latentURL: continuation.latentURL,
                                                 forced: forcedAudioPath != nil, overlap: continuation.frames)
        }

        var draft = currentDraft()
        // What actually ran: the form keeps the images of the 作り方 not in
        // use, for switching back, but the record of a video names only the
        // ones that shaped it.
        draft.firstFrame = effectiveFirstFrame
        draft.lastFrame = effectiveLastFrame
        draft.references = effectiveReferences.map { ProjectDraft.Reference($0) }
        if let projectURL = project?.url {
            draft.firstFrame = draft.firstFrame.map { ProjectFiles.stored($0, in: projectURL) }
            draft.lastFrame = draft.lastFrame.map { ProjectFiles.stored($0, in: projectURL) }
            draft.forcedAudio = draft.forcedAudio.map { ProjectFiles.stored($0, in: projectURL) }
            draft.continueFrom = draft.continueFrom.map { ProjectFiles.stored($0, in: projectURL) }
            draft.references = draft.references.map { $0.mappingPath { ProjectFiles.stored($0, in: projectURL) } }
            draft = draft.mappingClipPaths { ProjectFiles.stored($0, in: projectURL) }
        }
        draft.fastAttention = params.fastAttention
        draft.solTau = params.solTau
        draft.textEncoder = textEncoder == .standard ? nil : textEncoder.rawValue
        // What ran: Pika-H3-Flex's switch is its own (codecopsdChoice).
        draft.codecopsd = params.codecopsd && !params.pikaFlex ? true : nil
        draft.codecopsdPika = params.codecopsd && params.pikaFlex ? true : nil
        draft.codecopsdCorrection = params.codecopsdAdapterPath != nil ? true : nil
        if isHyperFlow {
            // What actually ran: the form keeps its own values for when a
            // plain H3 model is used again.
            draft.modelFamily = H3ModelFamily.hyperflow.rawValue
            draft.steps = effectiveSteps
            draft.denoiseReuse = 1
            draft.speedMode = SpeedMode.quality.rawValue
            draft.ditLayers = defaultDitLayers
            draft.ditLayerOrder = nil
            draft.computeMode = computeMode.rawValue
            draft.loras = []
        }
        if runsStepsWhole {
            // What actually ran: every step whole. The form keeps its own
            // speed and reuse for when the adapter is off again.
            draft.denoiseReuse = 1
            draft.speedMode = SpeedMode.quality.rawValue
        }
        // Kept in the project for when the length is chained again, but not
        // in the record of a video they didn't shape.
        if !isChained {
            draft.clipPrompts = nil
            draft.clipReferences = nil
            draft.chainCustom = nil
            draft.customClips = nil
        } else if usesCustomClips {
            draft.clipPrompts = nil
            draft.clipReferences = nil
        } else {
            draft.chainCustom = nil
            draft.customClips = nil
        }

        return GenerationRequest(
            params: params,
            pixelHead: usesPixelHead,
            prompt: prompt,
            creationMethod: creationMethod,
            imageInputMode: creationMethod == .image ? imageInputMode : nil,
            sizeProfile: sizeProfile,
            requestedSeconds: requestedSeconds,
            requestedFrames: requestedFrames,
            steps: effectiveSteps,
            denoiseReuse: stepReuseApplies ? denoiseReuse.clamped(to: reuseRange) : 1,
            effectiveDenoiseReuse: effectiveDenoiseReuse,
            ditLayers: modelFamily.can(.layerSkip) ? ditLayers.clamped(to: ditLayersRange) : defaultDitLayers,
            ditLayerOrder: modelFamily.can(.layerSkip) ? ditLayerOrder : .hyperflow,
            computeMode: computeMode,
            speedMode: stepReuseApplies ? speedMode : .quality,
            loras: loras,
            sampling: sampling,
            pikaFlex: sampling.pikaFlex ? pikaFlexAdapter?.file.release.map(PikaFlexRecord.init) : nil,
            referenceNames: referenceNames(draft),
            deviceLine: deviceLine,
            shape: progressShape(sizeProfile: sizeProfile, frames: requestedFrames,
                                 steps: effectiveSteps, reuse: effectiveDenoiseReuse,
                                 plan: currentGenerationPlan),
            projectURL: project?.url,
            draft: draft,
            soundLateness: lateness,
            enlargeAfter: continuation?.enlargement,
            model: loadedModelRecord)
    }

    private func runBatchItem(index: Int) {
        guard let engine, let batch = batchState else { return }
        var request = batch.request
        let fixedSeed = index == 1 ? batch.firstSeed : nil
        var seed = fixedSeed ?? UInt64.random(in: UInt64.min ... UInt64.max)
        var seedWasRandom = fixedSeed == nil
        var missingFile: String?
        if let chain = chainRun {
            // A chain's clips: the base seed and the next ones after it, so
            // pinning the base seed makes the same chain again.
            request = chainClipRequest(chain, index: index - 1)
            seed = chain.baseSeed &+ UInt64(index - 1)
            seedWasRandom = chain.seedWasRandom
            missingFile = chainClipMissingFile(request, index: index - 1)
        }
        batchProgress = batch.total > 1
            ? BatchProgress(index: index, total: batch.total, chained: chainRun != nil) : nil

        deleteTemporaryPreview()
        isGenerating = true
        isCancelling = false
        errorMessage = nil
        resultURL = nil
        phase = ""
        denoisePreviewImage = nil

        let outputPath = NSTemporaryDirectory() + "H3cApp_\(Int(Date().timeIntervalSince1970))_\(index).mp4"
        estimator = ProgressEstimator(
            shape: request.shape,
            calibration: TimingCalibration.load(for: request.computeMode, speed: request.speedMode,
                                                fastAttention: request.params.fastAttention,
                                                solTau: request.params.solTau,
                                                ditLayers: request.ditLayers, family: request.family,
                  pixelHead: request.pixelHead),
            start: Date())
        publishTiming()
        startElapsedTimer()

        var params = request.params
        params.seed = seed
        // Every video keeps its latents next to it, so it can be continued.
        let latentURL = ProjectFiles.latentURL(for: URL(fileURLWithPath: outputPath))
        params.saveLatentPath = latentURL.path
        let startedAt = Date()

        generationTask = Task {
            var succeeded = false
            var cancelled = false
            do {
                // A clip whose file went away: the chain stops here, with
                // the reason, and joins what it made (below).
                if let missingFile { throw ChainClipFileMissing(message: missingFile) }
                for try await event in engine.generate(prompt: request.prompt, outputPath: outputPath, params: params) {
                    switch event {
                    case .progress(let phase, let completed, let total):
                        self.phase = phase
                        self.estimator?.handle(phase: phase, completed: completed, total: total, now: Date())
                        self.publishTiming()
                    case .frame:
                        break
                    case .preview:
                        break
                    case .latentPreview(let preview):
                        self.denoisePreviewRenderer.render(preview) { [weak self] image in
                            guard let self, self.isGenerating, let image else { return }
                            self.denoisePreviewImage = image
                            self.denoisePreviewStep = preview.step
                            self.denoisePreviewSteps = preview.steps
                        }
                    case .finished(let result):
                        if request.latentOutput, let jobID = request.jobID {
                            Self.lastUsedSeed = result.seed
                            self.phase = String(localized: "潜在をつくりました")
                            self.externalLatentsProduced(jobID, latentFile: latentURL)
                        } else {
                            self.finish(result, request: request, seedWasRandom: seedWasRandom, startedAt: startedAt)
                        }
                        succeeded = true
                    }
                }
            } catch is CancellationError {
                self.phase = String(localized: "生成を中止しました")
                cancelled = true
            } catch {
                if case H3EngineError.cancelled = error {
                    self.phase = String(localized: "生成を中止しました")
                    cancelled = true
                } else {
                    self.errorMessage = Self.userFacingMessage(for: error)
                }
            }
            if !succeeded || request.latentOutput { try? FileManager.default.removeItem(at: latentURL) }
            if let initial = request.initialLatentFile { try? FileManager.default.removeItem(at: initial) }
            if succeeded { self.batchState?.actual.append(Date().timeIntervalSince(startedAt)) }
            self.isGenerating = false
            self.isCancelling = false
            self.denoisePreviewImage = nil
            self.stopElapsedTimer()
            if let jobID = request.jobID {
                self.externalJobEnded(jobID, succeeded: succeeded, cancelled: cancelled)
            }
            // Next video of the batch, unless this one failed or the batch
            // was cancelled.
            if succeeded, index < batch.total, self.batchState != nil, self.engineState == .ready {
                self.runBatchItem(index: index + 1)
            } else {
                if batch.total > 1 { engine.setBatchReuse(false) }
                self.batchState = nil
                self.batchProgress = nil
                self.batchTiming = nil
                // A つなげて生成 joins what it made, also when stopped early.
                if let chain = self.chainRun {
                    self.chainRun = nil
                    Task { await self.finishChain(chain) }
                }
                if !self.pendingEnlargements.isEmpty {
                    let enlargements = self.pendingEnlargements
                    self.pendingEnlargements = []
                    Task { await self.enlargeContinuations(enlargements) }
                }
            }
        }
    }

    private func finish(_ result: H3GenerationResult, request: GenerationRequest,
                        seedWasRandom: Bool, startedAt: Date) {
        Self.lastUsedSeed = result.seed
        phase = String(localized: "できあがりました")
        estimator?.finishedCalibration(now: Date())
            // Keyed by the path that actually ran, not the checkbox: a
            // diagnostic H3_ATTENTION_BACKEND can route through ccv even
            // with it off.
            .save(for: request.computeMode, speed: request.speedMode,
                  fastAttention: result.ccvAttentionCalls > 0 && request.params.solTau == nil,
                  solTau: result.ccvAttentionCalls > 0 ? request.params.solTau : nil,
                  ditLayers: request.ditLayers, family: request.family,
                  pixelHead: request.pixelHead)
        let completedAt = Date()
        let generationSeconds = completedAt.timeIntervalSince(startedAt)
        var url = URL(fileURLWithPath: result.outputPath)
        var draft = request.draft
        draft.seed = String(result.seed)
        // Continuing an enlarged copy: the clip continues the original (its
        // latents are the original's); its enlarged copy, made next,
        // continues the enlarged one.
        let enlargedPrevious = request.enlargeAfter == nil ? nil : draft.continueFrom
        if let enlargement = request.enlargeAfter, let projectURL = request.projectURL {
            draft.continueFrom = ProjectFiles.stored(enlargement.originalURL.path, in: projectURL)
        }
        let record = ProjectVideoRecord(
            video: url.lastPathComponent, completedAt: completedAt, seed: String(result.seed),
            seedWasRandom: seedWasRandom, generationSeconds: generationSeconds,
            actualFrameCount: result.frames, fps: result.fps,
            effectiveDenoiseReuse: request.effectiveDenoiseReuse,
            ccvAttentionCalls: result.ccvAttentionCalls,
            ccvAttentionDirectCalls: result.ccvAttentionDirectCalls,
            deviceLine: request.deviceLine, appVersion: Self.appVersion, draft: draft,
            sampler: request.sampling.recordName, pikaFlex: request.pikaFlex,
            audioSigmaShift: request.sampling.audioShift > 0 ? Double(request.sampling.audioShift) : nil,
            soundLateness: request.soundLateness,
            latentSoundLateness: request.soundLateness,
            sourceImage: request.params.firstFrame.flatMap(ProjectFiles.sourceImageID(forFrame:)),
            codecopsdRun: result.codecopsd?.recordingCorrection,
            externalConditioning: request.externalConditioning,
            model: request.model,
            // What this job ran (WeightSourceRule's decision in its params),
            // not the form or the setting as they are now.
            weightSource: request.params.decidedWeightSource?.rawValue)
        GenerationMetadata.tag(url, record: record)
        if let projectURL = request.projectURL {
            if let stored = storeInProject(videoAt: url, projectURL: projectURL, record: record,
                                           completedAt: completedAt, seed: result.seed,
                                           folder: request.storeFolder) {
                url = stored
                if let enlargement = request.enlargeAfter {
                    pendingEnlargements.append(.init(video: stored, previous: enlargedPrevious,
                                                     enlargement: enlargement))
                }
                if request.storeFolder != nil, let chain = chainRun {
                    var storedRecord = record
                    storedRecord.video = stored.lastPathComponent
                    chain.clips.append((stored, storedRecord))
                }
            }
            temporaryResultRecord = nil
        } else {
            // Kept for プロジェクトとして保存, which can take this video along.
            temporaryResultRecord = record
        }
        let dimensions = request.sizeProfile.dimensions
        resultURL = url
        resultAspectRatio = CGFloat(dimensions.width) / CGFloat(dimensions.height)
        lastResult = ResolvedResult(
            prompt: request.prompt,
            creationMethod: request.creationMethod,
            imageInputMode: request.imageInputMode,
            sizeProfile: request.sizeProfile,
            requestedSeconds: request.requestedSeconds,
            requestedFrames: request.requestedFrames,
            actualFrameCount: result.frames,
            fps: result.fps,
            actualDurationSeconds: nil,
            steps: request.steps,
            denoiseReuse: request.denoiseReuse,
            effectiveDenoiseReuse: request.effectiveDenoiseReuse,
            ditLayers: request.ditLayers,
            ditLayerOrder: request.ditLayerOrder,
            computeMode: request.computeMode,
            speedMode: request.speedMode,
            fastAttention: request.params.fastAttention,
            ccvAttentionCalls: result.ccvAttentionCalls,
            ccvAttentionDirectCalls: result.ccvAttentionDirectCalls,
            solTau: request.params.solTau,
            weightSource: record.weightSource,
            seed: result.seed,
            seedWasRandom: seedWasRandom,
            loras: request.loras,
            sampling: request.sampling,
            references: request.referenceNames,
            deviceLine: request.deviceLine,
            completedAt: completedAt,
            generationSeconds: generationSeconds,
            forcedAudio: request.params.forcedAudioPath.map { URL(fileURLWithPath: $0).lastPathComponent },
            forcedAudioOffset: request.params.forcedAudioOffset,
            continuedFrom: request.draft.continueFrom.map { URL(fileURLWithPath: $0).lastPathComponent },
            continueFrames: request.draft.continueFrames ?? continuationFrames,
            modelFamily: request.draft.modelFamily,
            textEncoder: request.draft.textEncoder,
            codecopsd: result.codecopsd?.recordingCorrection,
            requestedCodecOPSD: request.params.codecopsd && !request.params.pikaFlex,
            requestedPikaCodecOPSD: request.params.codecopsd && request.params.pikaFlex,
            requestedCorrection: request.params.codecopsdAdapterPath != nil,
            externalConditioning: request.externalConditioning)
        loadActualDuration(for: url)
        if let jobID = request.jobID { externalJobProduced(jobID, video: url) }
    }

    // 指定秒数と実際のメディア長は一致するとは限らない（design spec 7章:
    // 「長さの不一致」）ため、生成結果のフレーム数/fpsからの概算ではなく、
    // 実際に書き出されたファイルをAVFoundationで読んで確認する。
    func loadActualDuration(for url: URL) {
        Task {
            let asset = AVURLAsset(url: url)
            if let duration = try? await asset.load(.duration) {
                self.lastResult?.actualDurationSeconds = duration.seconds
            }
        }
    }

    static func userFacingMessage(for error: Error) -> String {
        // Best-effort mapping of known engine failure text to the design
        // spec's Japanese error copy (section 8) - anything unrecognized
        // falls through to the generic message with the real detail kept
        // alongside it rather than guessing at a specific cause.
        if let missing = error as? ChainClipFileMissing { return missing.message }
        let raw = error.localizedDescription
        if raw.contains("out of memory") || raw.contains("insufficient memory") {
            return String(localized: "この設定ではメモリが足りませんでした。もっと小さいサイズや短い長さをお試しください。（詳細: \(raw)）")
        }
        return String(localized: "動画をつくれませんでした。（詳細: \(raw)）")
    }

    func cancel() {
        guard isGenerating else { return }
        // The API job it stops, whoever stops it (this window or the API),
        // is recorded as cancelled.
        if let active = apiJobs.activeID, apiJobs.job(active)?.isFinished == false {
            apiJobs.update(active) { $0.cancelRequested = true }
        }
        // Stops the rest of a batch too.
        batchState = nil
        isCancelling = true
        if isGeneratingImage {
            imageBatchStopped = true
            imageEngine?.cancel()
        } else {
            engine?.cancelCurrentGeneration()
        }
    }

    // MARK: Image generation state (GenerationViewModel+Images.swift runs it)

    /// An image generation starts: the same "is generating" state a video
    /// uses, so everything that waits for one waits for this too.
    /// An edit waits for its pictures to be copied into the project: shown
    /// as a generation that can be stopped, as a video's wait is.
    func imageReferenceCopyBegan() {
        isGenerating = true
        isCancelling = false
        phase = String(localized: "参照ファイルをプロジェクトにコピーしています")
    }

    /// Ends that wait; true when it was stopped meanwhile.
    func imageReferenceCopyEnded() -> Bool {
        let cancelled = isCancelling
        isGenerating = false
        isCancelling = false
        phase = ""
        return cancelled
    }

    /// The models generating an image now: also one whose window has
    /// closed, until its generation has stopped (AppModels.isGeneratingImageAnywhere).
    /// With each, the image model's name and the video model's text
    /// encoder folder its engine reads (nil: the image model's own) - the
    /// folder the job was started with, whatever is chosen or listed
    /// since: what must not be deleted meanwhile (SharedTextEncoder.removalProblem).
    static var imageGenerators: [ObjectIdentifier: (model: String, textEncoder: String?)] = [:]

    /// `engine`: the one the job generates with (not needed again for the
    /// later images of a batch).
    func imageGenerationBegan(index: Int, total: Int, reading engine: H3ImageEngine? = nil) {
        if engine != nil || Self.imageGenerators[ObjectIdentifier(self)] == nil {
            Self.imageGenerators[ObjectIdentifier(self)] = (library.activeImageModel?.name ?? "", engine?.textEncoderDirectory)
        }
        isGenerating = true
        isGeneratingImage = true
        isCancelling = false
        errorMessage = nil
        denoisePreviewImage = nil
        estimator = nil
        batchProgress = total > 1 ? BatchProgress(index: index, total: total) : nil
        batchTiming = nil
        let started = Date()
        imageStartedAt = started
        elapsedSeconds = 0
        estimatedRemainingSeconds = nil
        estimatedFinishDate = nil
        progressBarFraction = 0
        stageTitle = String(localized: "準備しています")
        stageDetail = ""
        phase = ""
        elapsedTimerTask?.cancel()
        elapsedTimerTask = Task { [weak self] in
            while let self, !Task.isCancelled {
                self.elapsedSeconds = Date().timeIntervalSince(started)
                try? await Task.sleep(nanoseconds: 200_000_000)
            }
        }
    }

    /// The engine's phases as the stage shows them. The share of the whole
    /// each phase takes is from the 1024x1024 measurements on a 24 GB M5
    /// (docs/plans/IMAGE_PLAN.ja.md, appendix H): from text 9 s, the steps 22 s,
    /// decoding 3 s; an edit of one picture reads it for about 10 s more and
    /// its steps take 57 s.
    func imageGenerationProgress(phase: String, completed: Int, total: Int) {
        self.phase = phase
        let part = total > 0 ? Double(completed) / Double(total) : 0
        // An edit reads its pictures before and after the prompt; a plain
        // image has neither phase.
        let editing = !imageEditReferences.isEmpty
        // Where each phase begins, and where the last one ends.
        let vision = 0.0
        let text = editing ? 0.03 : 0.0
        let reference = editing ? 0.17 : 0.26
        let model = editing ? 0.27 : 0.26
        let denoise = editing ? 0.28 : 0.29
        let decode = editing ? 0.96 : 0.92
        func within(_ begin: Double, _ end: Double) -> Double { begin + (end - begin) * part }
        switch phase {
        case "vision":
            stageTitle = String(localized: "参照画像を読み込んでいます")
            stageDetail = ""
            progressBarFraction = within(vision, text)
        case "text encoder":
            stageTitle = String(localized: "プロンプトを読み込んでいます")
            stageDetail = ""
            progressBarFraction = within(text, reference)
        case "reference":
            stageTitle = String(localized: "参照画像を変換しています")
            stageDetail = ""
            progressBarFraction = within(reference, model)
        case "image model":
            stageTitle = String(localized: "画像モデルを準備しています")
            stageDetail = ""
            progressBarFraction = within(model, denoise)
        case "denoise":
            stageTitle = String(localized: "ノイズ除去")
            stageDetail = String(localized: "\(min(completed + 1, total)) / \(total) ステップ")
            progressBarFraction = within(denoise, decode)
        default:
            stageTitle = String(localized: "画像に変換しています")
            stageDetail = ""
            progressBarFraction = within(decode, 1)
        }
        if let imageStartedAt { elapsedSeconds = Date().timeIntervalSince(imageStartedAt) }
        // Once the steps are under way, the pace so far says what is left.
        if let fraction = progressBarFraction, fraction > 0.4, fraction < 1 {
            let remaining = elapsedSeconds * (1 - fraction) / fraction
            estimatedRemainingSeconds = remaining
            estimatedFinishDate = Date().addingTimeInterval(remaining)
        }
    }

    func imageGenerationEnded() {
        Self.imageGenerators[ObjectIdentifier(self)] = nil
        isGenerating = false
        isGeneratingImage = false
        isCancelling = false
        denoisePreviewImage = nil
        batchProgress = nil
        imageStartedAt = nil
        stopElapsedTimer()
    }

    // MARK: Timing

    private func startElapsedTimer() {
        elapsedTimerTask?.cancel()
        elapsedTimerTask = Task { [weak self] in
            while let self, !Task.isCancelled {
                self.publishTiming()
                try? await Task.sleep(nanoseconds: 200_000_000)
            }
        }
    }

    private func stopElapsedTimer() {
        elapsedTimerTask?.cancel()
        elapsedTimerTask = nil
    }

    private func publishTiming() {
        guard let estimator else { return }
        let now = Date()
        let snapshot = estimator.snapshot(now: now)
        elapsedSeconds = snapshot.elapsed
        estimatedRemainingSeconds = snapshot.remaining
        estimatedFinishDate = snapshot.remaining.map { now.addingTimeInterval($0) }
        progressBarFraction = snapshot.fraction
        stageTitle = snapshot.stageTitle
        stageDetail = snapshot.detail
        batchTiming = batchTiming(current: snapshot, now: now)
    }

    /// The current video's remaining time plus the estimates of the ones
    /// after it. Those estimates come from this Mac's earlier timings and
    /// can be far off for a size it rarely makes, so they are scaled by the
    /// pace actually seen: the finished videos, and the current one's own
    /// projection once its steps have started.
    private func batchTiming(current: ProgressEstimator.Snapshot, now: Date) -> BatchTiming? {
        guard let batch = batchState, batch.total > 1, let progress = batchProgress else { return nil }
        let elapsed = now.timeIntervalSince(batch.startedAt)
        guard let planned = batch.planned, planned.count == batch.total,
              let currentRemaining = current.remaining else {
            return BatchTiming(elapsed: elapsed, remaining: nil, finishDate: nil, fraction: nil)
        }
        let index = min(progress.index - 1, planned.count - 1)
        let done = min(batch.actual.count, index)
        var seen = batch.actual[..<done].reduce(0, +)
        var expected = planned[..<done].reduce(0, +)
        if let stage = estimator?.stage, stage > .setup {
            seen += current.elapsed + currentRemaining
            expected += planned[index]
        }
        let ratio = seen > 0 && expected > 0 ? (seen / expected).clamped(to: 0.1 ... 10) : 1
        let later = planned[(index + 1)...].reduce(0, +) * ratio
        let remaining = currentRemaining + later
        return BatchTiming(elapsed: elapsed, remaining: remaining,
                           finishDate: now.addingTimeInterval(remaining),
                           fraction: elapsed / max(elapsed + remaining, 1))
    }

    // MARK: Reuse

    /// "この設定を使う": copies a past result's request back into the draft
    /// without starting generation, restoring the original seed *policy*
    /// (random stays random) rather than pinning the exact value.
    func applyDraft(from result: ResolvedResult) {
        if result.decodedLatents != nil {
            projectMessage = Self.decodedLatentsNotice
            return
        }
        // Text conditioning made elsewhere is not kept: the prompt in the
        // form stays, and the rest of the settings come back.
        if result.externalConditioning == nil {
            prompt = result.prompt
        } else {
            projectMessage = ExternalConditioningRecord.restoreNotice
        }
        creationMethod = result.creationMethod
        if let imageInputMode = result.imageInputMode { self.imageInputMode = imageInputMode }
        sizeProfile = result.sizeProfile
        seconds = result.requestedSeconds
        speedMode = result.speedMode
        denoiseReuse = result.denoiseReuse
        ditLayers = result.ditLayers
        ditLayerOrder = result.ditLayerOrder
        computeMode = result.computeMode
        fastAttention = result.fastAttention && fastAttentionAvailable
        solAttention = result.solTau != nil && fastAttentionAvailable
        if let tau = result.solTau { solStrength = SolStrength(tau: tau) }
        textEncoder = result.textEncoder.flatMap(TextEncoderChoice.init(rawValue:)) ?? .standard
        compressReferences = result.requestedCodecOPSD
        compressPikaReferences = result.requestedPikaCodecOPSD
        correctReferences = result.requestedCorrection
        // The used seed stays in the field either way, so switching to
        // 固定する later reproduces that run.
        seedText = result.seedDecimalString
        seedFixed = !result.seedWasRandom
        applyLoRAs(result.loras.map { ($0.path, $0.strength) })
        // After the LoRAs: enabling a Turbo LoRA moves steps to its
        // recommended count, and the past result's own value should win.
        steps = result.steps
    }

    /// The result / preset only kept the paths and strengths used, not
    /// library entry ids (which may since have been renamed or removed) -
    /// best-effort match them back to still-registered LoRAs by path.
    func applyLoRAs(_ used: [(path: String, strength: Float)]) {
        var ids = Set<UUID>()
        for item in used {
            guard let match = library.loraEntry(forPath: item.path) else { continue }
            ids.insert(match.id)
            library.setLoRAScale(id: match.id, scaleText: item.strength == 1 ? "" : "\(item.strength)")
        }
        library.setEnabledLoRAs(ids)
    }

    /// "同じシードを使う": pins the exact seed regardless of the original
    /// policy, for reproducing one specific past output.
    func useSameSeed(from result: ResolvedResult) {
        seedFixed = true
        seedText = result.seedDecimalString
    }
}


/// A RefMod bundle whose members are being chosen for the references.
struct RefModBundleChoice: Identifiable {
    let id = UUID()
    let path: String
    let info: H3RefModInfo
}
