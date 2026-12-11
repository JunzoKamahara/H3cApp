import Foundation
import Metal
import SwiftUI

// 制作設定ガイド, screen ① (docs/plans/CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md
// 2.3): four typical setups, each adjusted to the chip (M5's tensor units or
// not) and the memory. This is the prototype of screen ① only: it reads the
// Mac, shows what each setup would use and the disk it needs, and changes
// nothing. Parts already on the Mac are not subtracted yet.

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
    case easyStart, balance, quality, image
    var id: String { rawValue }

    var title: LocalizedStringKey {
        switch self {
        case .easyStart: return "まず試す"
        case .balance: return "バランス"
        case .quality: return "画質優先"
        case .image: return "静止画"
        }
    }

    var tagline: LocalizedStringKey {
        switch self {
        case .easyStart: return "小さめのモデルと速い設定で、すぐに動画を作ってみる"
        case .balance: return "画質と時間のつり合いをとって動画を作る"
        case .quality: return "時間がかかっても、いちばんきれいな動画を作る"
        case .image: return "静止画を作る・写真を直す"
        }
    }

    var makes: LocalizedStringKey {
        switch self {
        case .easyStart, .balance: return "文章から、または写真を最初の場面にして動画"
        case .quality: return "文章から、写真を最初の場面にして、写真・動画・音声を見本にして動画"
        case .image: return "文章から静止画、参照画像（8枚まで）で編集"
        }
    }

    var symbol: String {
        switch self {
        case .easyStart: return "hare"
        case .balance: return "scalemass"
        case .quality: return "sparkles"
        case .image: return "photo"
        }
    }
}

/// One thing a setup puts on disk.
struct PresetPart: Equatable, Identifiable {
    enum Location { case modelDisk, internalDisk }
    var name: String
    var bytes: Int64
    var location: Location = .modelDisk
    var id: String { name }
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

    var totalBytes: Int64 { parts.reduce(0) { $0 + $1.bytes } }
    var internalBytes: Int64 { parts.filter { $0.location == .internalDisk }.reduce(0) { $0 + $1.bytes } }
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
    static let piH3: Int64 = 2_150_000_000             // 1.5 2-step dwd int8
    static let ph3Image: Int64 = 29_480_935_784        // DiT + encoder + VAE
    static let int8Cache: Int64 = 19_279_769_664       // one int8 cache file
}

enum CreationPresetPlanner {
    static func plan(_ preset: CreationPreset, on mac: MacProfile) -> PresetPlan {
        let m = mac.memoryClass
        if m == .small {
            return PresetPlan(status: .notOffered,
                              notOfferedReason: String(localized: "このMacのメモリでは、動画・静止画とも動かせる見込みがありません。"))
        }
        switch preset {
        case .easyStart: return easyStart(mac)
        case .balance: return balance(mac)
        case .quality: return quality(mac)
        case .image: return image(mac)
        }
    }

    private static func cache(_ name: String) -> PresetPart {
        PresetPart(name: name, bytes: PresetSizes.int8Cache, location: .internalDisk)
    }

    /// M5: resident int8 from 32 GB, else the int8 cache. Others: resident
    /// BF16 from 64 GB, else SSD streaming.
    private static func computeMode(_ mac: MacProfile) -> (label: String, usesCache: Bool) {
        if mac.hasTensorHardware {
            return mac.memoryClass == .gb32 || mac.memoryClass == .gb64
                ? (String(localized: "計算方式：常駐（int8、キャッシュ不要）"), false)
                : (String(localized: "計算方式：高速（int8キャッシュ）"), true)
        }
        return mac.memoryClass == .gb64
            ? (String(localized: "計算方式：常駐（BF16に展開）"), false)
            : (String(localized: "計算方式：省メモリ（SSDストリーミング）"), false)
    }

    private static let olderMacNote = String(localized: "M1〜M4の実機では確かめていません（M5でまねた計測だけです）。")

    private static func easyStart(_ mac: MacProfile) -> PresetPlan {
        let small = mac.memoryClass == .gb16
        var parts = [
            PresetPart(name: String(localized: "動画モデル（FL2VA、Q4_K）"), bytes: PresetSizes.ditQ4K),
            small ? PresetPart(name: String(localized: "軽量エンコーダ（Qwen3-VL-2B）"), bytes: PresetSizes.qwen3vl2b)
                  : PresetPart(name: String(localized: "軽量エンコーダ（Qwen3-VL-4B）"), bytes: PresetSizes.qwen3vl4b),
            PresetPart(name: String(localized: "エンコーダの行列"), bytes: PresetSizes.encoderKeys),
            PresetPart(name: String(localized: "VAE"), bytes: PresetSizes.vae),
            PresetPart(name: String(localized: "追加モデル（pi-H3 1.5、2ステップ）"), bytes: PresetSizes.piH3),
        ]
        let mode = computeMode(mac)
        if mode.usesCache { parts.append(cache(String(localized: "int8キャッシュ（FL2VA）"))) }
        var settings = [
            small ? String(localized: "テキストエンコーダ：Qwen3-VL-2B＋行列") : String(localized: "テキストエンコーダ：Qwen3-VL-4B＋行列（4層）"),
            String(localized: "生成：pi-H3で2ステップ"),
            mode.label,
        ]
        settings.append(mac.hasTensorHardware ? String(localized: "注意の計算：Sol-Attn（速い）") : String(localized: "注意の計算：標準"))
        var notes = [String(localized: "pi-H3と軽量エンコーダの組み合わせは、まだ確かめていません。")]
        if small { notes.append(String(localized: "16 GBのMacでの動画は、まだ確かめていません。")) }
        if !mac.hasTensorHardware { notes.append(olderMacNote) }
        return PresetPlan(status: .unverified, parts: parts, settings: settings, notes: notes)
    }

    private static func balance(_ mac: MacProfile) -> PresetPlan {
        var parts = [
            PresetPart(name: String(localized: "動画モデル（FL2VA、Q8_0）"), bytes: PresetSizes.ditQ8),
            PresetPart(name: String(localized: "標準エンコーダ（Qwen3-VL-32B、Q4_K_M）"), bytes: PresetSizes.encoder32BQ4),
            PresetPart(name: String(localized: "VAE"), bytes: PresetSizes.vae),
        ]
        let mode = computeMode(mac)
        if mode.usesCache { parts.append(cache(String(localized: "int8キャッシュ（FL2VA）"))) }
        let settings = [
            String(localized: "生成：20ステップ、速度「高速」"),
            mode.label,
            mac.hasTensorHardware ? String(localized: "注意の計算：高速（int8）") : String(localized: "注意の計算：標準"),
        ]
        var notes: [String] = []
        var status = PresetPlan.Status.checked
        if mac.memoryClass == .gb16 { notes.append(String(localized: "16 GBのMacでの動画は、まだ確かめていません。")); status = .unverified }
        if !mac.hasTensorHardware { notes.append(olderMacNote); status = .unverified }
        return PresetPlan(status: status, parts: parts, settings: settings, notes: notes)
    }

    private static func quality(_ mac: MacProfile) -> PresetPlan {
        if mac.memoryClass == .gb16 {
            return PresetPlan(status: .notOffered,
                              notOfferedReason: String(localized: "このMacのメモリでは重すぎます。「バランス」を選んでください。"))
        }
        var parts = [
            PresetPart(name: String(localized: "動画モデル（FL2VA、Q8_0）"), bytes: PresetSizes.ditQ8),
            PresetPart(name: String(localized: "見本用の動画モデル（Ref2VA、Q8_0）"), bytes: PresetSizes.ref2vaQ8),
            PresetPart(name: String(localized: "標準エンコーダ（Qwen3-VL-32B、Q8_0）"), bytes: PresetSizes.encoder32BQ8),
            PresetPart(name: String(localized: "エンコーダの取り込み（50層）"), bytes: PresetSizes.encoder32BQ8Cut),
            PresetPart(name: String(localized: "画像の読み取り（mmproj）"), bytes: PresetSizes.mmproj),
            PresetPart(name: String(localized: "VAE"), bytes: PresetSizes.vae),
        ]
        let mode = computeMode(mac)
        if mode.usesCache {
            parts.append(cache(String(localized: "int8キャッシュ（FL2VA）")))
            parts.append(cache(String(localized: "int8キャッシュ（Ref2VA）")))
        }
        let settings = [
            String(localized: "生成：20ステップ、速度「標準（高品質）」"),
            mode.label,
            String(localized: "注意の計算：標準"),
        ]
        var notes: [String] = []
        if !mac.hasTensorHardware {
            notes.append(olderMacNote)
            if mac.memoryClass != .gb64 { notes.append(String(localized: "毎ステップ、モデルをディスクから読むので時間がかかります。")) }
        }
        return PresetPlan(status: mac.hasTensorHardware ? .checked : .unverified, parts: parts, settings: settings, notes: notes)
    }

    private static func image(_ mac: MacProfile) -> PresetPlan {
        let parts = [PresetPart(name: String(localized: "静止画モデル（P-H3-Image）"), bytes: PresetSizes.ph3Image)]
        let settings = [String(localized: "モデル：P-H3-Image（動画モデルは不要）")]
        var notes: [String] = []
        let checked = mac.hasTensorHardware && mac.memoryClass != .gb16
        if mac.memoryClass == .gb16 { notes.append(String(localized: "16 GBのMacでは、見積もりでは収まりますが、まだ確かめていません。")) }
        if !mac.hasTensorHardware { notes.append(String(localized: "M1〜M4のMacでは、まだ確かめていません。")) }
        return PresetPlan(status: checked ? .checked : .unverified, parts: parts, settings: settings, notes: notes)
    }
}

// MARK: - Screen ①

struct CreationGuideView: View {
    let mac: MacProfile
    @State private var selection: CreationPreset?
    @State private var internalFree: Int64?

    init(mac: MacProfile = .current) { self.mac = mac }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("このMacで何を作りますか？").font(.title2.bold())
                HStack(spacing: 6) {
                    Image(systemName: "laptopcomputer")
                    Text(mac.summary)
                    if let internalFree {
                        Text("・")
                        Text("内蔵ディスクの空き \(gigabytes(internalFree))")
                    }
                }
                .font(.callout).foregroundStyle(.secondary)
            }

            LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
                ForEach(CreationPreset.allCases) { preset in
                    PresetCard(preset: preset, plan: CreationPresetPlanner.plan(preset, on: mac),
                               internalFree: internalFree, selected: selection == preset) {
                        selection = preset
                    }
                }
            }

            if let selection {
                PresetDetail(preset: selection, plan: CreationPresetPlanner.plan(selection, on: mac))
            } else {
                Text("選ぶと、使うモデルと設定、必要なディスク容量の内訳が出ます。")
                    .font(.callout).foregroundStyle(.secondary)
            }

            HStack {
                Text("試作：選んでも、まだ何もダウンロード・変更しません。")
                    .font(.footnote).foregroundStyle(.secondary)
                Spacer()
                Button("次へ") {}
                    .keyboardShortcut(.defaultAction)
                    .disabled(true)
            }
        }
        .padding(20)
        .frame(width: 680)
        .task { internalFree = Self.freeSpace(at: h3AppSupportDirectory) }
    }

    static func freeSpace(at path: String) -> Int64? {
        let values = try? URL(fileURLWithPath: path).resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage
    }
}

private func gigabytes(_ bytes: Int64) -> String {
    String(format: "%.1f GB", Double(bytes) / 1_000_000_000)
}

private struct PresetCard: View {
    let preset: CreationPreset
    let plan: PresetPlan
    let internalFree: Int64?
    let selected: Bool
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
                    Text("必要なディスク 約\(gigabytes(plan.totalBytes))")
                        .font(.callout.monospacedDigit())
                    if plan.internalBytes > 0 {
                        Text("うち内蔵ディスクに \(gigabytes(plan.internalBytes))（高速化用）")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    if let internalFree, plan.internalBytes > 0, internalFree < plan.internalBytes + 2_000_000_000 {
                        Label("内蔵ディスクの空きが足りません", systemImage: "exclamationmark.triangle")
                            .font(.caption).foregroundStyle(.red)
                    }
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
                    ForEach(plan.parts) { part in
                        HStack {
                            Text(part.name)
                            if part.location == .internalDisk {
                                Text("（内蔵）").foregroundStyle(.secondary)
                            }
                            Spacer()
                            Text(gigabytes(part.bytes)).monospacedDigit()
                        }
                    }
                }
                .font(.callout)
                .padding(.top, 4)
            }
            ForEach(plan.notes, id: \.self) { note in
                Label(note, systemImage: "info.circle").font(.callout).foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color(nsColor: .controlBackgroundColor)))
    }
}

struct CreationGuideCommands: Commands {
    @Environment(\.openWindow) private var openWindow

    var body: some Commands {
        CommandGroup(after: .appInfo) {
            Button("制作設定ガイド…") { openWindow(id: creationGuideWindowID) }
        }
    }
}
