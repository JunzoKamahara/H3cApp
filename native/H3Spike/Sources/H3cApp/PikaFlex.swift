import Combine
import Foundation
import H3Engine
import SwiftUI

// Pika-H3-Flex (Pika-Labs/Pika-H3-Flex): a LoRA that samples in six steps on
// its own time grid (H3_SAMPLER_PIKA_FLEX). Its files say neither that they
// are Pika's nor which transformer they are for (the Comfy metadata of the
// FL2VA and the Ref2VA file is the same), so the published files are told by
// SHA-256, and only a file told that way runs on the grid: no setting, and
// nothing in the API, asks for the grid without it.

/// One published Pika-H3-Flex adapter.
struct PikaFlexRelease: Equatable {
    /// The H3 transformer it was trained for.
    enum Model: String { case fl2va, ref2va }
    enum Precision: String { case bf16, fp32 }

    let model: Model
    let precision: Precision
    /// Where it is in the repository.
    let repoPath: String
    let bytes: Int64
    let sha256: String

    static let repo = "Pika-Labs/Pika-H3-Flex"
    /// The revision these sizes and digests were read from (2026-12-19).
    static let revision = "ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56"
    static let licenseURL = URL(string: "https://huggingface.co/\(repo)/blob/\(revision)/LICENSE")!
    static let sourceURL = URL(string: "https://huggingface.co/\(repo)/tree/\(revision)")!

    static let fl2vaBF16 = PikaFlexRelease(
        model: .fl2va, precision: .bf16, repoPath: "comfy/loras/pika_h3_flex_fl2va_comfy_bf16.safetensors",
        bytes: 1_956_172_176, sha256: "68783e6447696ec365d13c0554941e070bee4cfea13c37da52498ec4f9a53f89")
    static let fl2vaFP32 = PikaFlexRelease(
        model: .fl2va, precision: .fp32, repoPath: "fl2va/adapter.safetensors",
        bytes: 2_767_274_120, sha256: "8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327")
    static let ref2vaBF16 = PikaFlexRelease(
        model: .ref2va, precision: .bf16, repoPath: "comfy/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors",
        bytes: 1_956_172_176, sha256: "e4d058fbd027377b925a0ee607b514ddd9037873fee3afa05d73b302e6f7f8e1")
    static let ref2vaFP32 = PikaFlexRelease(
        model: .ref2va, precision: .fp32, repoPath: "ref2va/adapter.safetensors",
        bytes: 2_767_274_120, sha256: "eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5")
    static let all = [fl2vaBF16, fl2vaFP32, ref2vaBF16, ref2vaFP32]

    /// What the app downloads: the smaller FL2VA file.
    static let download = fl2vaBF16

    static func matching(sha256: String?) -> PikaFlexRelease? {
        guard let sha256 else { return nil }
        return all.first { $0.sha256 == sha256.lowercased() }
    }

    static func mayBe(bytes: Int64) -> Bool { all.contains { $0.bytes == bytes } }

    /// The app's own folder for it, the published file name kept.
    static var directory: String { defaultLoRADirectory + "/Pika-Labs-Pika-H3-Flex" }
    var fileName: String { (repoPath as NSString).lastPathComponent }
    var localPath: String { Self.directory + "/" + fileName }

    var entry: HFFileEntry {
        var entry = HFFileEntry(path: repoPath, size: bytes, repo: Self.repo)
        entry.revision = Self.revision
        entry.localPath = fileName
        entry.sha256 = sha256
        return entry
    }
}

/// What a registered LoRA file is, as far as Pika-H3-Flex goes.
enum PikaFlexFile: Equatable {
    /// Another LoRA: nothing here applies to it.
    case no
    /// The size of a published file, its SHA-256 not read yet (or the file
    /// changed since it was): held back until that is in.
    case checking
    case release(PikaFlexRelease)

    var release: PikaFlexRelease? {
        if case .release(let release) = self { return release }
        return nil
    }
}

/// A file's identity on disk: hashed again when any of it changes.
enum LoRAFileStamp {
    static func of(path: String) -> (bytes: Int64, stamp: String)? {
        var info = stat()
        guard stat(path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else { return nil }
        return (Int64(info.st_size),
                "\(info.st_size)-\(info.st_ino)-\(info.st_mtimespec.tv_sec).\(info.st_mtimespec.tv_nsec)")
    }
}

/// What a generation with a Pika-H3-Flex adapter has to be, said before the
/// engine is asked (h3_model_family_problem refuses the same).
enum PikaFlexRules {
    static let steps = 6

    /// The parts of the form that matter.
    struct Form: Equatable {
        var steps = PikaFlexRules.steps
        var ditLayers = defaultDitLayers
        var strength: Float = 1
        /// The other LoRAs that are on, by name.
        var otherLoRAs: [String] = []
        var usesReferences = false
        var isChained = false
        var continues = false
        var forcedAudio = false
    }

    /// Why the form cannot run with this adapter, for the line above the
    /// generate button and POST /api/generate's 409; nil when it can.
    static func problem(name: String, file: PikaFlexFile, form: Form) -> String? {
        switch file {
        case .no:
            return nil
        case .checking:
            return String(localized: "追加モデル「\(name)」の種類を確認しています（SHA-256）。終わるまでお待ちください")
        case .release(let release) where release.model == .ref2va:
            return String(localized: "追加モデル「\(name)」はRef2VA用のPika-H3-Flexです。Ref2VA用は現在未対応です。文章や最初・最後の画像からの生成には、FL2VA用を使ってください")
        case .release:
            break
        }
        if form.usesReferences {
            return String(localized: "Pika-H3-Flexは、参照画像・動画・音声からの生成には未対応です。文章か、最初・最後の画像を使うか、追加モデル「\(name)」をオフにしてください")
        }
        if form.isChained {
            return String(localized: "Pika-H3-Flexは、つなげて生成には未対応です。秒数を短くするか、追加モデル「\(name)」をオフにしてください")
        }
        if form.continues {
            return String(localized: "Pika-H3-Flexは、動画の続きの生成には未対応です。続きの指定を取り除くか、追加モデル「\(name)」をオフにしてください")
        }
        if form.forcedAudio {
            return String(localized: "Pika-H3-Flexは、音声に合わせる生成（リップシンク）には未対応です。音声の指定を取り除くか、追加モデル「\(name)」をオフにしてください")
        }
        if !form.otherLoRAs.isEmpty {
            let others = form.otherLoRAs.joined(separator: ", ")
            return String(localized: "Pika-H3-Flexは、ほかの追加モデルと一緒には使えません。オフにしてください: \(others)")
        }
        if form.strength != 1 {
            return String(localized: "追加モデル「\(name)」（Pika-H3-Flex）の強さは1で使います。強さを1にしてください")
        }
        if form.steps != steps {
            return String(localized: "追加モデル「\(name)」（Pika-H3-Flex）は\(steps)ステップで生成します。詳細設定の「生成ステップ数」を\(steps)にしてください")
        }
        if form.ditLayers != defaultDitLayers {
            return String(localized: "Pika-H3-Flexは、\(defaultDitLayers)層すべてを使います。詳細設定の「使用する層数」を\(defaultDitLayers)にしてください")
        }
        return nil
    }
}

extension GenerationViewModel {
    /// The first LoRA that is on and is (or may be) a Pika-H3-Flex file.
    var pikaFlexAdapter: (entry: LoRAEntry, file: PikaFlexFile)? {
        guard modelFamily.can(.lora) else { return nil }
        for entry in library.enabledLoRAs {
            let file = library.pikaFlexFile(for: entry)
            if file != .no { return (entry, file) }
        }
        return nil
    }

    /// The next generation runs on Pika-H3-Flex's grid.
    var usesPikaFlex: Bool { pikaFlexAdapter?.file.release?.model == .fl2va }

    var pikaFlexProblem: String? {
        guard let adapter = pikaFlexAdapter else { return nil }
        return PikaFlexRules.problem(name: adapter.entry.name, file: adapter.file, form: .init(
            steps: effectiveSteps, ditLayers: ditLayers.clamped(to: ditLayersRange),
            strength: adapter.entry.strength,
            otherLoRAs: library.enabledLoRAs.filter { $0.id != adapter.entry.id }.map(\.name),
            usesReferences: creationMethod == .image && imageInputMode == .referenceImage,
            isChained: isChained, continues: continuation != nil, forcedAudio: forcedAudioPath != nil))
    }

    /// What a /api/generate body asks for that Pika-H3-Flex cannot do, or
    /// nil. `stack` is the LoRAs it turns on with the strength and sampling
    /// it gives them. (References, lengths and the rest the form holds are
    /// pikaFlexProblem's, as in the window.)
    func pikaFlexRequestProblem(_ json: [String: Any], stack: [PikaFlexRequestLoRA]) -> String? {
        guard modelFamily.can(.lora),
              let adapter = stack.first(where: { library.pikaFlexFile(for: $0.entry).release != nil }),
              let release = library.pikaFlexFile(for: adapter.entry).release else { return nil }
        let name = adapter.entry.name
        if release.model == .ref2va {
            return "LoRA \(name) is Pika-H3-Flex for Ref2VA, which is not supported yet (the FL2VA one is)"
        }
        func number(_ key: String) -> Double? { (json[key] as? NSNumber)?.doubleValue }
        func refuse(_ reason: String) -> String { "LoRA \(name) is Pika-H3-Flex: \(reason)" }
        if stack.count > 1 { return refuse("it can't be combined with another LoRA") }
        if let strength = adapter.strength, strength != 1 { return refuse("\"strength\" must be omitted or 1") }
        if (adapter.sampler ?? .auto) != .auto || (json["sampler"] as? String).map({ $0 != "auto" }) == true {
            return refuse("\"sampler\" must be omitted or auto (it has its own)")
        }
        for shift in [adapter.audioShift, number("audio_shift")].compactMap({ $0 }) where shift != 0 && shift != 3 {
            return refuse("its audio shift is fixed at 3")
        }
        if let value = number("steps"), Int(value) != PikaFlexRules.steps {
            return refuse("\"steps\" must be omitted or \(PikaFlexRules.steps)")
        }
        if let speed = json["speed_mode"] as? String, speed != SpeedMode.quality.rawValue {
            return refuse("\"speed_mode\" must be quality (it runs every block at every step)")
        }
        if let reuse = number("reuse"), reuse != 1 { return refuse("\"reuse\" must be 1") }
        if let layers = number("dit_layers"), Int(layers) != defaultDitLayers {
            return refuse("\"dit_layers\" must be omitted or \(defaultDitLayers)")
        }
        return nil
    }
}

extension GenerationViewModel.SamplingSettings {
    /// ProjectVideoRecord.sampler: nil for the engine's default (Euler).
    var recordName: String? { pikaFlex ? "pika-flex" : renoise ? "renoise" : nil }

    init(recordName: String?, audioShift: Float) {
        self.init(renoise: recordName == "renoise", audioShift: audioShift, pikaFlex: recordName == "pika-flex")
    }
}

struct PikaFlexRequestLoRA {
    var entry: LoRAEntry
    var strength: Double?
    var sampler: LoRASampler?
    var audioShift: Double?
}

// MARK: - Getting it

/// Downloads and checks the published FL2VA adapter: one for the whole app,
/// so it goes on when the sheet closes, and two starts never write one file.
@MainActor
final class PikaFlexSetup: ObservableObject {
    static let shared = PikaFlexSetup()

    enum Phase: Equatable {
        case idle
        case downloading
        case verifying(done: Int64, total: Int64)
        case failed(String)
        /// Its SHA-256 is as published, and it is in every window's list
        /// (off; turning it on is the user's).
        case done
    }

    @Published private(set) var phase: Phase = .idle
    let downloader = ModelDownloader()
    private var task: Task<Void, Never>?
    /// Each start's number: a stopped run's late news is dropped.
    private var run = 0

    var isBusy: Bool {
        switch phase {
        case .downloading, .verifying: return true
        default: return false
        }
    }

    private static let licenseAcceptedKey = "h3c-app.pikaFlexLicenseAcceptedAt"
    static var licenseAcceptedAt: Date? {
        get { UserDefaults.standard.object(forKey: licenseAcceptedKey) as? Date }
        set { UserDefaults.standard.set(newValue, forKey: licenseAcceptedKey) }
    }

    /// Called from the sheet once its license is agreed to; notes when.
    func start() {
        guard !isBusy, !AppWork.shared.isClosingForUpdate else { return }
        Self.licenseAcceptedAt = Self.licenseAcceptedAt ?? Date()
        run += 1
        let mine = run
        let previous = task
        phase = .downloading
        task = Task {
            // A stopped run finishes writing before this one starts.
            await previous?.value
            await self.fetch(.download, run: mine)
        }
    }

    func cancel() {
        task?.cancel()
        downloader.cancel()
        if isBusy { phase = .idle }
    }

    struct Mismatch: LocalizedError {
        let expected: String
        let actual: String
        var errorDescription: String? {
            String(localized: "Pika-H3-FlexのSHA-256（\(String(actual.prefix(16)))…）が配布元の記録（\(String(expected.prefix(16)))…）と一致しません。このファイルは削除しました。もう一度ダウンロードしてください。")
        }
    }

    private func fetch(_ release: PikaFlexRelease, run mine: Int) async {
        do {
            if LoRAFileStamp.of(path: release.localPath)?.bytes != release.bytes {
                try FileManager.default.createDirectory(atPath: PikaFlexRelease.directory, withIntermediateDirectories: true)
                downloader.use([release.entry])
                downloader.startDownload(destination: PikaFlexRelease.directory)
                try await downloaded()
            }
            try Task.checkCancellation()
            guard mine == run else { return }
            phase = .verifying(done: 0, total: release.bytes)
            try await Self.verify(release, file: release.localPath) { [weak self] done in
                Task { @MainActor in
                    guard let self, mine == self.run, case .verifying = self.phase else { return }
                    self.phase = .verifying(done: done, total: release.bytes)
                }
            }
            guard mine == run, !Task.isCancelled else { return }
            ModelLibrary.registerPikaFlex(release)
            phase = .done
        } catch is CancellationError {
            if mine == run, isBusy { phase = .idle }
        } catch {
            guard mine == run else { return }
            phase = Task.isCancelled ? .idle : .failed(error.localizedDescription)
        }
    }

    private func downloaded() async throws {
        for await state in downloader.$state.values {
            try Task.checkCancellation()
            switch state {
            case .completed: return
            case .failed(let message):
                throw NSError(domain: "PikaFlexSetup", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
            default: continue
            }
        }
    }

    /// The file's SHA-256 against the release; one that does not match is
    /// deleted, so the next start fetches it whole.
    nonisolated static func verify(_ release: PikaFlexRelease, file: String,
                                   onBytes: (@Sendable (Int64) -> Void)? = nil) async throws {
        let check = Task.detached(priority: .utility) {
            let actual = try FileHash.sha256(ofFile: file, onBytes: onBytes)
            guard actual == release.sha256 else {
                try? FileManager.default.removeItem(atPath: file)
                throw Mismatch(expected: release.sha256, actual: actual)
            }
        }
        try await withTaskCancellationHandler { try await check.value } onCancel: { check.cancel() }
    }
}

/// モデル管理's 「Pika-H3-Flexを入手…」.
struct PikaFlexSetupView: View {
    @ObservedObject var library: ModelLibrary
    let close: () -> Void
    @ObservedObject private var setup = PikaFlexSetup.shared
    @ObservedObject private var downloader = PikaFlexSetup.shared.downloader
    @State private var agreed = PikaFlexSetup.licenseAcceptedAt != nil

    private var release: PikaFlexRelease { .download }
    /// The published FL2VA adapter in the list, of either precision.
    private var registered: LoRAEntry? {
        library.loras.first { library.pikaFlexFile(for: $0).release?.model == .fl2va }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Pika-H3-Flexを入手").font(.headline)
            Text("元画像の色や細部の保持を重視する、6ステップの追加モデルです。pi-H3より時間がかかり、通常の20ステップより短い時間で生成します。確かめた場面はまだ少なく、どの動画でもきれいになるとは限りません。")
                .fixedSize(horizontal: false, vertical: true)
            Text("文章から、最初の画像から、最初と最後の画像からの生成に使えます。参照画像・動画・音声、つなげて生成、続きの生成、リップシンクには未対応です。")
                .font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            H3DerivativeLicenseNotice(
                intro: String(localized: "Pika-H3-Flex（Pika-Labs/Pika-H3-Flex、© 2026 Mellis, Inc.）には、動画モデル（MiniMax H3）と同じ「MiniMax H3 Community License Agreement」が適用されます。おもな条件は次のとおりです。"),
                licenseURL: PikaFlexRelease.licenseURL, sourceURL: PikaFlexRelease.sourceURL)
            if registered == nil {
                Toggle("ライセンスの条件に同意します", isOn: $agreed).disabled(setup.isBusy)
            }
            status
            HStack {
                Spacer()
                if setup.isBusy {
                    Button("中止") { setup.cancel() }
                }
                Button("閉じる") { close() }
                if registered == nil {
                    Button("ダウンロード（\(guideGigabytes(release.bytes))）") { setup.start() }
                        .keyboardShortcut(.defaultAction)
                        .disabled(!agreed || setup.isBusy)
                }
            }
        }
        .padding(20)
        .frame(width: 520)
    }

    @ViewBuilder
    private var status: some View {
        if let registered {
            Label(String(localized: "登録済みです: \(registered.name)"), systemImage: "checkmark.circle")
        } else {
            switch setup.phase {
            case .idle, .done: // done: registered, unless removed since
                EmptyView()
            case .downloading:
                progress(String(localized: "ダウンロード中　\(guideGigabytes(downloader.downloadedBytes)) / \(guideGigabytes(release.bytes))"),
                         downloader.downloadedBytes)
            case .verifying(let done, _):
                progress(String(localized: "取得したファイルを照合しています（SHA-256）…"), done)
            case .failed(let reason):
                Label(reason, systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func progress(_ text: String, _ done: Int64) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(text).font(.caption)
            ProgressView(value: min(Double(done) / Double(release.bytes), 1))
        }
    }
}
