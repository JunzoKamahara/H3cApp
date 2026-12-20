import Foundation
import Metal
import SwiftUI

// 制作設定ガイド, screen ① (docs/plans/CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md
// 2.3): four typical setups, each adjusted to the chip (M5's tensor units or
// not) and the memory, and what this Mac already has (CreationGuideInventory).
// Screens ① and ② are in CreationGuideView.swift. A prototype: nothing is
// downloaded or applied yet.

let creationGuideWindowID = "creation-guide"

// MARK: - The Mac

struct MacProfile: Equatable {
    /// "Apple M5", from sysctl.
    var chipName: String
    /// The GPU's tensor units (Apple GPU family 10, first in M5): the int8
    /// cache, resident int8, the int8 attention and Sol-Attn need them.
    var hasTensorHardware: Bool
    /// Physical memory in GB as sold (16, 24, 32...).
    var memoryGB: Int

    static let current: MacProfile = {
        // For trying the guide as another Mac would see it:
        // H3C_GUIDE_MAC="Apple M2,0,16" (name, tensor units 0/1, GB).
        if let fake = ProcessInfo.processInfo.environment["H3C_GUIDE_MAC"]?.split(separator: ","),
           fake.count == 3, let gb = Int(fake[2]) {
            return MacProfile(chipName: String(fake[0]), hasTensorHardware: fake[1] == "1", memoryGB: gb)
        }
        var size = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        var bytes = [CChar](repeating: 0, count: max(size, 1))
        sysctlbyname("machdep.cpu.brand_string", &bytes, &size, nil, 0)
        let name = String(cString: bytes)
        // MTLGPUFamily.apple10 is 1010; by value, so older SDKs build too.
        let tensor = MTLCreateSystemDefaultDevice().map { device in
            MTLGPUFamily(rawValue: 1010).map(device.supportsFamily) ?? false
        } ?? false
        let gib = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        return MacProfile(chipName: name.isEmpty ? "Apple Silicon" : name,
                          hasTensorHardware: tensor, memoryGB: Int(gib.rounded()))
    }()

    /// The memory classes the setups are tuned to (spec 2.3).
    enum MemoryClass: Equatable { case small, gb16, gb24, gb32, gb64 }

    var memoryClass: MemoryClass {
        switch memoryGB {
        case ..<15: return .small
        case ..<23: return .gb16
        case ..<31: return .gb24
        case ..<63: return .gb32
        default: return .gb64
        }
    }

    /// "Apple M5・24 GB".
    var summary: String { "\(chipName)・\(memoryGB) GB" }
}

// MARK: - The four setups

enum CreationPreset: String, CaseIterable, Identifiable {
    case easyStart, speed, quality, image
    var id: String { rawValue }

    var title: LocalizedStringKey {
        switch self {
        case .easyStart: return "まず試す"
        case .speed: return "速度優先"
        case .quality: return "画質優先"
        case .image: return "静止画"
        }
    }

    /// The title as a string (a folder name, a message).
    var name: String {
        switch self {
        case .easyStart: return String(localized: "まず試す")
        case .speed: return String(localized: "速度優先")
        case .quality: return String(localized: "画質優先")
        case .image: return String(localized: "静止画")
        }
    }

    var tagline: LocalizedStringKey {
        switch self {
        case .easyStart: return "ダウンロードを小さく抑えて、すぐに動画を作ってみる"
        case .speed: return "速さを優先して、何本も作って選ぶ"
        case .quality: return "時間がかかっても、いちばんきれいな動画を作る"
        case .image: return "静止画を作る・写真を直す"
        }
    }

    var makes: LocalizedStringKey {
        switch self {
        case .easyStart, .speed: return "文章から、または写真を最初の場面にして動画"
        case .quality: return "文章から、写真を最初の場面にして、写真・動画・音声を見本にして動画"
        case .image: return "文章から静止画、参照画像（8枚まで）で編集"
        }
    }

    var symbol: String {
        switch self {
        case .easyStart: return "hare"
        case .speed: return "bolt"
        case .quality: return "sparkles"
        case .image: return "photo"
        }
    }
}

/// One thing a setup puts on disk.
struct PresetPart: Equatable, Identifiable {
    enum Location { case modelDisk, internalDisk }
    /// What it is, for who gets it: the guide fetches light encoder
    /// components and pi-H3 itself (2B); video model parts come through an
    /// import, caches are made afterwards (2C).
    enum Source: Equatable {
        case videoModel
        case lightEncoder(component: String)
        case piH3
        case cache
        case stillImage
    }
    var name: String
    var source: Source = .videoModel
    /// What this part takes if it has to be fetched or made.
    var fullBytes: Int64
    var location: Location = .modelDisk
    /// Bytes still to fetch or make: 0 when this Mac has it.
    var missingBytes: Int64
    /// Where this Mac already has it ("MiniMax-H3 GGUF"), when it does.
    var have: String?
    var id: String { name }

    init(name: String, bytes: Int64, location: Location = .modelDisk, have: String? = nil, missing: Int64? = nil,
         source: Source = .videoModel) {
        self.name = name
        self.source = source
        fullBytes = bytes
        self.location = location
        self.have = have
        missingBytes = have != nil ? 0 : (missing ?? bytes)
    }
}

/// What a video setup sets in the creation window (screen ② compares it
/// with the window's current values).
struct VideoProposal: Equatable {
    var encoder: TextEncoderChoice
    var piH3: Bool
    var steps: Int
    /// nil: pi-H3 evaluates every step whole, the speed setting is not used.
    var speed: SpeedMode?
    var computeMode: ComputeMode
    var attention: AttentionMethod
    var solStrength: SolStrength?
}

struct PresetPlan: Equatable {
    enum Status: Equatable {
        /// Run on a Mac of this class.
        case checked
        /// Expected to work; not run on such a Mac (or not in this combination).
        case unverified
        /// Not offered on this Mac.
        case notOffered
    }

    var status: Status
    var parts: [PresetPart] = []
    /// Lines for 「なぜこの設定？」: model, encoder, compute mode, attention...
    var settings: [String] = []
    /// What is not checked, said plainly.
    var notes: [String] = []
    /// Why it is not offered, and what to choose instead.
    var notOfferedReason: String?
    /// The registered video model whose DiT it would use, if one fits.
    var videoModel: String?
    /// Parts come from more than one registered model, or a new DiT is
    /// needed: the guide imports a new model (clones on the same disk).
    var importsNewModel = false
    var video: VideoProposal?
    /// Where a download goes and whether it fits there, when that is not
    /// the internal disk (the still image: its own location).
    var storage: GuideDownloadEstimate?
    /// Bytes already on disk part-way that the download goes on from.
    var reusedBytes: Int64 = 0
    /// The registered models each video part comes from (2C: the import
    /// takes them from there, the rest is downloaded).
    var local = LocalVideoSources()
    /// The video model is one the guide prepared and has not registered.
    var usesPreparedModel = false

    /// For a new install, everything: the screen ① table in spec 2.3.
    var fullBytes: Int64 { parts.reduce(0) { $0 + $1.fullBytes } }
    var fullInternalBytes: Int64 { parts.filter { $0.location == .internalDisk }.reduce(0) { $0 + $1.fullBytes } }
    /// What this Mac still needs.
    var totalBytes: Int64 { parts.reduce(0) { $0 + $1.missingBytes } }
    var internalBytes: Int64 { parts.filter { $0.location == .internalDisk }.reduce(0) { $0 + $1.missingBytes } }
    var downloadBytes: Int64 { totalBytes - internalBytes }
    var hasEverything: Bool { totalBytes == 0 }

    /// Not enough room to start: at the download's own place when known,
    /// else on the internal disk (the same rule as the downloader's).
    func short(internalFree: Int64?) -> Bool {
        if hasEverything { return false }
        if let storage { return !storage.fits }
        return internalFree.map { !ModelDownloader.fits(free: $0, remaining: totalBytes) } ?? false
    }

    /// Missing parts the guide fetches itself (light encoder, pi-H3).
    var guideFetches: [PresetPart] {
        parts.filter { part in
            guard part.missingBytes > 0 else { return false }
            switch part.source {
            case .lightEncoder, .piH3: return true
            default: return false
            }
        }
    }

    /// Missing video model parts: they come with a model import, which the
    /// guide does not do yet.
    var videoModelMissing: Bool {
        importsNewModel || parts.contains { $0.source == .videoModel && $0.missingBytes > 0 }
    }

    /// Caches still to make after everything is here.
    var cachesToMake: [PresetPart] { parts.filter { $0.source == .cache && $0.missingBytes > 0 } }

    /// The internal disk cannot take the cache it makes.
    func internalShort(internalFree: Int64?) -> Bool {
        guard internalBytes > 0, let internalFree else { return false }
        return !ModelDownloader.fits(free: internalFree, remaining: internalBytes)
    }
}

/// Registered video models (by id) a setup's parts come from.
struct LocalVideoSources: Equatable {
    var dit: UUID?
    var ref2va: UUID?
    /// The standard text encoder, and the model whose encoder has its
    /// vision part.
    var encoder: UUID?
    var vision: UUID?
    /// The VAEs, tokenizer and configuration.
    var shared: UUID?
}

/// Sizes in bytes (decimal GB), from the files the setups download.
enum PresetSizes {
    static let ditQ4K: Int64 = 11_400_000_000          // FL2VA pruned Q4_K
    static let ditQ8: Int64 = 21_400_000_000           // FL2VA pruned Q8_0
    static let ref2vaQ8: Int64 = 21_400_000_000        // Ref2VA pruned Q8_0
    static let encoder32BQ4: Int64 = 18_200_000_000    // unsloth's H3 Q4_K_M
    static let encoder32BQ8: Int64 = 34_800_000_000    // Qwen's Q8_0
    static let encoder32BQ8Cut: Int64 = 27_000_000_000 // written cut to 50 layers
    static let mmproj: Int64 = 1_200_000_000
    static let vae: Int64 = 5_900_000_000              // unsloth's VAEs
    static let qwen3vl4b: Int64 = 8_882_772_000        // TextEncoderCatalog
    static let qwen3vl2b: Int64 = 4_262_183_000
    static let encoderKeys: Int64 = 304_272_332        // the keys repository, whole
    static let ph3Image: Int64 = 29_480_935_784        // DiT + encoder + VAE
    static let int8Cache: Int64 = 19_279_769_664       // one int8 cache file
}

enum CreationPresetPlanner {
    static func plan(_ preset: CreationPreset, on mac: MacProfile, have inventory: InstalledInventory = .empty) -> PresetPlan {
        let m = mac.memoryClass
        if m == .small {
            return PresetPlan(status: .notOffered,
                              notOfferedReason: String(localized: "このMacのメモリでは、動画・静止画とも動かせる見込みがありません。"))
        }
        switch preset {
        case .easyStart: return easyStart(mac, inventory)
        case .speed: return speed(mac, inventory)
        case .quality: return quality(mac, inventory)
        case .image: return image(mac, inventory)
        }
    }

    /// M5: resident int8 from 32 GB, else the int8 cache. Others: resident
    /// BF16 from 64 GB, else SSD streaming.
    private static func computeMode(_ mac: MacProfile) -> ComputeMode {
        if mac.hasTensorHardware {
            return mac.memoryClass == .gb32 || mac.memoryClass == .gb64 ? .resident : .attentionCache
        }
        return mac.memoryClass == .gb64 ? .resident : .ssdStreaming
    }

    private static func computeLabel(_ mode: ComputeMode, _ mac: MacProfile) -> String {
        switch mode {
        case .resident:
            return mac.hasTensorHardware ? String(localized: "計算方式：常駐（int8、キャッシュ不要）")
                                         : String(localized: "計算方式：常駐（BF16に展開）")
        case .attentionCache: return String(localized: "計算方式：高速（int8キャッシュ）")
        case .ssdStreaming: return String(localized: "計算方式：省メモリ（SSDストリーミング）")
        }
    }

    private static let olderMacNote = String(localized: "M1〜M4の実機では確かめていません（M5でまねた計測だけです）。")

    // MARK: Which registered parts a video setup can use

    private struct VideoNeeds {
        var ditRank: Double
        var curve: Bool
        var ref2va: Bool
        /// The standard encoder's rank, nil for a light encoder.
        var encoderRank: Double?
    }

    private struct VideoParts {
        var ditModel: InstalledInventory.VideoModel?
        var ref2vaFrom: String?
        var encoderFrom: String?
        var visionFrom: String?
        var vaeFrom: String?
        var importsNewModel: Bool
        var local = LocalVideoSources()
    }

    private static func videoParts(_ needs: VideoNeeds, _ inventory: InstalledInventory) -> VideoParts {
        func ditFits(_ dit: InstalledInventory.DiT?) -> Bool {
            guard let dit, !dit.hyperflow, dit.rank >= needs.ditRank else { return false }
            return !needs.curve || dit.curve
        }
        // A folder registered by hand may hold a merged or distilled DiT
        // (a DMAD-PDMD hybrid, say) that its files do not tell apart: such
        // a folder counts only while in use, or with the official BF16 DiT.
        let trusted = inventory.models.filter { $0.imported || $0.active || ($0.fl2va?.rank ?? 0) >= 3 }
        let candidates = trusted.filter { ditFits($0.fl2va) }
        // The one needing least besides (a cache, then Ref2VA, encoder,
        // VAE); among equals the one in use, then one the app imported.
        func score(_ m: InstalledInventory.VideoModel) -> Int {
            var s = 0
            if m.fl2vaCache { s += 8 }
            if needs.ref2va && ditFits(m.ref2va) { s += 4 }
            if let rank = needs.encoderRank, let have = m.encoderRank, have >= rank, m.vision { s += 2 }
            if m.vae { s += 1 }
            return s * 4 + (m.active ? 2 : 0) + (m.imported ? 1 : 0)
        }
        // max(by:) keeps the last of equals: reversed, the first listed wins.
        let ditModel = candidates.reversed().max { score($0) < score($1) }
        func model(_ fits: (InstalledInventory.VideoModel) -> Bool) -> InstalledInventory.VideoModel? {
            if let ditModel, fits(ditModel) { return ditModel }
            return trusted.first(where: fits)
        }
        func first(_ fits: (InstalledInventory.VideoModel) -> Bool) -> String? { model(fits)?.name }
        var parts = VideoParts(ditModel: ditModel, importsNewModel: ditModel == nil)
        parts.local.dit = ditModel?.id
        if needs.ref2va {
            parts.ref2vaFrom = first { ditFits($0.ref2va) }
            parts.local.ref2va = model { ditFits($0.ref2va) }?.id
        }
        if let rank = needs.encoderRank {
            parts.encoderFrom = first { ($0.encoderRank ?? 0) >= rank }
            parts.visionFrom = first { ($0.encoderRank ?? 0) >= rank && $0.vision }
            parts.local.vision = model { ($0.encoderRank ?? 0) >= rank && $0.vision }?.id
            // The speed setup lists one part for both (an encoder holding its
            // vision part); the quality setup lists the vision part apart.
            parts.local.encoder = needs.ref2va ? model { ($0.encoderRank ?? 0) >= rank }?.id : parts.local.vision
        }
        parts.vaeFrom = first { $0.vae }
        parts.local.shared = model { $0.vae }?.id
        // The DiT's own folder must hold the encoder and VAEs too; else a new
        // model is imported from the parts (cloned on the same disk). A
        // missing Ref2VA can be added to the folder (「Ref2VAを追加…」).
        if let ditModel {
            let name = ditModel.name
            parts.importsNewModel = parts.vaeFrom != name
                || (needs.encoderRank != nil && parts.visionFrom != name)
                || (needs.ref2va && parts.ref2vaFrom != nil && parts.ref2vaFrom != name)
        }
        return parts
    }

    /// A cache belongs to one model folder: a new import builds its own.
    private static func cachePart(_ name: String, have: Bool, _ found: VideoParts) -> PresetPart {
        let usable = have && !found.importsNewModel
        return PresetPart(name: name, bytes: PresetSizes.int8Cache, location: .internalDisk,
                          have: usable ? found.ditModel?.name : nil, source: .cache)
    }

    private static func lightPart(_ name: String, bytes: Int64, component: String, _ inventory: InstalledInventory) -> PresetPart {
        let missing = inventory.lightMissing[component] ?? bytes
        return PresetPart(name: name, bytes: bytes, have: missing == 0 ? String(localized: "ダウンロード済み") : nil,
                          missing: missing, source: .lightEncoder(component: component))
    }

    /// The 1.5 2-step adapter: registered, fetched by the guide and not
    /// registered yet, or what is left of fetching it.
    private static func piH3Part(_ inventory: InstalledInventory) -> PresetPart {
        let have = inventory.piH3Adapter ?? (inventory.piH3Downloaded ? String(localized: "ダウンロード済み（未登録）") : nil)
        return PresetPart(name: String(localized: "追加モデル（pi-H3 1.5、2ステップ）"), bytes: PiH3Release.v15TwoStep.bytes,
                          have: have, missing: inventory.piH3Estimate?.remainingBytes, source: .piH3)
    }

    /// Registered pi-H3 files that cannot count as what their name says.
    private static func piH3Notes(_ inventory: InstalledInventory) -> [String] {
        inventory.piH3Entries.compactMap { found in
            found.identity.problem.map { String(localized: "「\(found.name)」：\($0)") }
        }
    }

    private static func usedModelNote(_ plan: inout PresetPlan, _ parts: VideoParts) {
        plan.videoModel = parts.ditModel?.name
        plan.importsNewModel = parts.importsNewModel
        plan.local = parts.local
        if let model = parts.ditModel, model.prepared, !parts.importsNewModel {
            plan.usesPreparedModel = true
            plan.notes.append(String(localized: "「\(model.name)」は、このガイドが準備したモデルです。まだ登録していません（適用するときに登録します）。"))
        }
    }

    // MARK: The four setups

    private static func easyStart(_ mac: MacProfile, _ inventory: InstalledInventory) -> PresetPlan {
        let small = mac.memoryClass == .gb16
        let found = videoParts(VideoNeeds(ditRank: 1, curve: true, ref2va: false, encoderRank: nil), inventory)
        let encoder: TextEncoderChoice = small ? .qwen3vl2b : .qwen3vl4bFourLayer
        let mode = computeMode(mac)
        var parts = [
            PresetPart(name: found.ditModel != nil ? String(localized: "動画モデル（FL2VA）") : String(localized: "動画モデル（FL2VA、Q4_K）"),
                       bytes: PresetSizes.ditQ4K, have: found.ditModel?.name),
            small ? lightPart(String(localized: "軽量エンコーダ（Qwen3-VL-2B）"), bytes: PresetSizes.qwen3vl2b, component: "qwen3vl2b", inventory)
                  : lightPart(String(localized: "軽量エンコーダ（Qwen3-VL-4B）"), bytes: PresetSizes.qwen3vl4b, component: "qwen3vl4b", inventory),
            lightPart(String(localized: "エンコーダの行列"), bytes: PresetSizes.encoderKeys, component: "h3_qwen3vl_keys", inventory),
            PresetPart(name: String(localized: "VAE"), bytes: PresetSizes.vae, have: found.vaeFrom),
            piH3Part(inventory),
        ]
        if mode == .attentionCache {
            parts.append(cachePart(String(localized: "int8キャッシュ（FL2VA）"), have: found.ditModel?.fl2vaCache == true, found))
        }
        var settings = [
            small ? String(localized: "テキストエンコーダ：Qwen3-VL-2B＋行列") : String(localized: "テキストエンコーダ：Qwen3-VL-4B＋行列（4層）"),
            String(localized: "生成：pi-H3で2ステップ"),
            computeLabel(mode, mac),
        ]
        settings.append(mac.hasTensorHardware ? String(localized: "注意の計算：Sol-Attn（速い）") : String(localized: "注意の計算：標準"))
        var notes = [String(localized: "pi-H3と軽量エンコーダの組み合わせは、まだ確かめていません。")] + piH3Notes(inventory)
        if let older = inventory.piH3Older {
            notes.append(String(localized: "登録済みの「\(older)」はpi-H3 1.0です。この設定では1.5を使います。"))
        }
        if small { notes.append(String(localized: "16 GBのMacでの動画は、まだ確かめていません。")) }
        if !mac.hasTensorHardware { notes.append(olderMacNote) }
        var plan = PresetPlan(status: .unverified, parts: parts, settings: settings, notes: notes)
        usedModelNote(&plan, found)
        plan.video = VideoProposal(encoder: encoder, piH3: true, steps: 2, speed: nil, computeMode: mode,
                                   attention: mac.hasTensorHardware ? .sol : .standard,
                                   solStrength: mac.hasTensorHardware ? .strong : nil)
        return plan
    }

    /// pi-H3 1.5 in 2 steps with Sol-Attn on the standard encoder: the
    /// combination measured (about 95 s for 864×480, 5 s, on an M5 with
    /// 24 GB). A Q8_0 DiT, since an M5 runs it as int8 either way.
    private static func speed(_ mac: MacProfile, _ inventory: InstalledInventory) -> PresetPlan {
        if mac.memoryClass == .gb16 {
            return PresetPlan(status: .notOffered,
                              notOfferedReason: String(localized: "このMacのメモリでは標準のエンコーダが重すぎます。「まず試す」を選んでください。"))
        }
        let found = videoParts(VideoNeeds(ditRank: 2, curve: true, ref2va: false, encoderRank: 1), inventory)
        let mode = computeMode(mac)
        var parts = [
            PresetPart(name: found.ditModel != nil ? String(localized: "動画モデル（FL2VA）") : String(localized: "動画モデル（FL2VA、Q8_0）"),
                       bytes: PresetSizes.ditQ8, have: found.ditModel?.name),
            PresetPart(name: String(localized: "標準エンコーダ（Qwen3-VL-32B、Q4_K_M）"), bytes: PresetSizes.encoder32BQ4, have: found.visionFrom),
            PresetPart(name: String(localized: "VAE"), bytes: PresetSizes.vae, have: found.vaeFrom),
            piH3Part(inventory),
        ]
        if mode == .attentionCache {
            parts.append(cachePart(String(localized: "int8キャッシュ（FL2VA）"), have: found.ditModel?.fl2vaCache == true, found))
        }
        let settings = [
            String(localized: "テキストエンコーダ：標準（Qwen3-VL-32B）"),
            String(localized: "生成：pi-H3で2ステップ"),
            computeLabel(mode, mac),
            mac.hasTensorHardware ? String(localized: "注意の計算：Sol-Attn（速い）") : String(localized: "注意の計算：標準"),
        ]
        var notes = piH3Notes(inventory)
        if let older = inventory.piH3Older {
            notes.append(String(localized: "登録済みの「\(older)」はpi-H3 1.0です。この設定では1.5を使います。"))
        }
        if !mac.hasTensorHardware { notes.append(olderMacNote) }
        var plan = PresetPlan(status: mac.hasTensorHardware ? .checked : .unverified, parts: parts, settings: settings, notes: notes)
        usedModelNote(&plan, found)
        plan.video = VideoProposal(encoder: .standard, piH3: true, steps: 2, speed: nil, computeMode: mode,
                                   attention: mac.hasTensorHardware ? .sol : .standard,
                                   solStrength: mac.hasTensorHardware ? .strong : nil)
        return plan
    }

    private static func quality(_ mac: MacProfile, _ inventory: InstalledInventory) -> PresetPlan {
        if mac.memoryClass == .gb16 {
            return PresetPlan(status: .notOffered,
                              notOfferedReason: String(localized: "このMacのメモリでは重すぎます。「まず試す」を選んでください。"))
        }
        let found = videoParts(VideoNeeds(ditRank: 2, curve: false, ref2va: true, encoderRank: 2), inventory)
        let mode = computeMode(mac)
        var parts = [
            PresetPart(name: found.ditModel != nil ? String(localized: "動画モデル（FL2VA）") : String(localized: "動画モデル（FL2VA、Q8_0）"),
                       bytes: PresetSizes.ditQ8, have: found.ditModel?.name),
            PresetPart(name: String(localized: "見本用の動画モデル（Ref2VA、Q8_0）"), bytes: PresetSizes.ref2vaQ8, have: found.ref2vaFrom),
            PresetPart(name: String(localized: "標準エンコーダ（Qwen3-VL-32B、Q8_0）"), bytes: PresetSizes.encoder32BQ8, have: found.encoderFrom),
            PresetPart(name: String(localized: "エンコーダの取り込み（50層）"), bytes: PresetSizes.encoder32BQ8Cut, have: found.encoderFrom),
            PresetPart(name: String(localized: "画像の読み取り（mmproj）"), bytes: PresetSizes.mmproj, have: found.visionFrom),
            PresetPart(name: String(localized: "VAE"), bytes: PresetSizes.vae, have: found.vaeFrom),
        ]
        if mode == .attentionCache {
            let model = found.ditModel
            parts.append(cachePart(String(localized: "int8キャッシュ（FL2VA）"), have: model?.fl2vaCache == true, found))
            parts.append(cachePart(String(localized: "int8キャッシュ（Ref2VA）"),
                                   have: model?.ref2vaCache == true && found.ref2vaFrom == model?.name, found))
        }
        let settings = [
            String(localized: "生成：20ステップ、速度「標準（高品質）」"),
            computeLabel(mode, mac),
            String(localized: "注意の計算：標準"),
        ]
        var notes = [String(localized: "時間を短くしたいときは、追加モデルのPika-H3-Flex（6ステップ、元画像の色や細部の保持を重視）も選べます。この設定には含まれません。モデル管理の「LoRA」から入手できます。"),
                     String(localized: "Pika-H3-Flexは480p以上での生成をおすすめします。低解像度では、特に最初と最後の画像を指定した場合に、一時的な明るさの変化や映像の乱れが生じることがあります。"),
                     String(localized: "参照画像の背景が動画に入り込む場合は、背景を無地にした画像をお試しください。"),
                     String(localized: "音声を人物の声の参照にするときは、誰の声かと、その人物がセリフを話すことをプロンプトに書いてください（例：<Picture 1>の人物が<Audio 1>の声で話し、唇はセリフに合わせて動く）。それでも口が動かないときは、シードを変えてお試しください。")]
        if !mac.hasTensorHardware {
            notes.append(olderMacNote)
            if mac.memoryClass != .gb64 { notes.append(String(localized: "毎ステップ、モデルをディスクから読むので時間がかかります。")) }
        }
        var plan = PresetPlan(status: mac.hasTensorHardware ? .checked : .unverified, parts: parts, settings: settings, notes: notes)
        usedModelNote(&plan, found)
        plan.video = VideoProposal(encoder: .standard, piH3: false, steps: 20, speed: .quality, computeMode: mode,
                                   attention: .standard, solStrength: nil)
        return plan
    }

    private static func image(_ mac: MacProfile, _ inventory: InstalledInventory) -> PresetPlan {
        // Not installed: what is left to fetch where it goes, the same
        // figures as screen ③ (unknown when the place cannot be checked).
        let estimate = inventory.stillImageModel == nil ? inventory.stillImageEstimate : nil
        let parts = [PresetPart(name: String(localized: "静止画モデル（P-H3-Image）"), bytes: PresetSizes.ph3Image,
                                have: inventory.stillImageModel, missing: estimate?.remainingBytes, source: .stillImage)]
        let settings = [String(localized: "モデル：P-H3-Image（動画モデルは不要）")]
        var notes: [String] = []
        if let problem = estimate?.problem { notes.append(problem) }
        let checked = mac.hasTensorHardware && mac.memoryClass != .gb16
        if mac.memoryClass == .gb16 { notes.append(String(localized: "16 GBのMacでは、見積もりでは収まりますが、まだ確かめていません。")) }
        if !mac.hasTensorHardware { notes.append(String(localized: "M1〜M4のMacでは、まだ確かめていません。")) }
        var plan = PresetPlan(status: checked ? .checked : .unverified, parts: parts, settings: settings, notes: notes)
        plan.storage = estimate
        plan.reusedBytes = estimate?.reusableBytes ?? 0
        return plan
    }

    // MARK: Time

    /// A measured time for this setup on a Mac like this one, with what it
    /// was measured at; nil: no such measurement.
    static func measuredTime(_ preset: CreationPreset, on mac: MacProfile) -> String? {
        guard mac.hasTensorHardware, mac.memoryClass != .gb16 else { return nil }
        switch preset {
        case .speed:
            return String(localized: "M5・24 GB、864×480・5秒で約95秒")
        case .easyStart:
            return String(localized: "軽量エンコーダでは未計測（標準エンコーダの「速度優先」は、M5・24 GB、864×480・5秒で約95秒）")
        case .image:
            return String(localized: "M5・24 GB、1024×1024の文章からの生成で約35秒")
        case .quality:
            return nil
        }
    }
}

struct CreationGuideCommands: Commands {
    @FocusedObject private var viewModel: GenerationViewModel?
    @Environment(\.openWindow) private var openWindow

    var body: some Commands {
        CommandGroup(after: .appInfo) {
            Button("制作設定ガイド…") {
                // The window in front is where the setup goes.
                CreationGuideTarget.shared.open(from: viewModel)
                openWindow(id: creationGuideWindowID)
            }
        }
    }
}
