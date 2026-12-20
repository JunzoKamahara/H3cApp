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

    /// What the app downloads for each use: the smaller file.
    static func download(_ model: Model) -> PikaFlexRelease { model == .fl2va ? fl2vaBF16 : ref2vaBF16 }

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
    /// Pictures a Ref2VA generation takes: Pika's published limit, which is
    /// the engine's too (h3_model_family_problem).
    static let maxReferences = 9
    /// And videos beside them, each and together this long (the engine's
    /// pika_flex_lengths).
    static let maxReferenceVideos = 3
    static let referenceVideoSeconds = 2.0...15.0
    /// And sounds, with at least one of either: audio files as long as the
    /// videos, and videos whose own sound is used (Pika counts that as part
    /// of the video; the engine gives every Ref2VA run 3 sounds and 15
    /// seconds of them).
    static let maxReferenceSounds = 3
    static let maxReferenceFiles = 12
    /// Containers round a length up by a frame or two.
    private static let secondsSlack = 2.0 / 24

    /// Pika's smallest published sizes: a 480 short side, or as many pixels
    /// as 832x480 where the aspect needs a shorter one (960x416 for 21:9).
    static let recommendedShortSide = 480
    static let recommendedPixels = 832 * 480

    /// The generated canvas is under those sizes, either way up. It runs: at
    /// 448x256 with a first and a last frame one seed of seven showed bright
    /// bands, none of three did at 832x480.
    static func isLowResolution(width: Int, height: Int) -> Bool {
        min(width, height) < recommendedShortSide && width * height < recommendedPixels
    }

    /// The parts of the form that matter.
    struct Form: Equatable {
        var steps = PikaFlexRules.steps
        var ditLayers = defaultDitLayers
        var strength: Float = 1
        /// The other LoRAs that are on, by name.
        var otherLoRAs: [String] = []
        /// What 参照画像 holds; nil when the form makes the video another way
        /// (from text, or first and last frames).
        var references: [H3ReferenceKind]? = nil
        /// The reference videos' own lengths, as far as they can be read.
        var videoSeconds: [Double] = []
        /// The audio files' own.
        var soundSeconds: [Double] = []
        /// How many of the videos bring their sound.
        var videoSounds = 0
        /// Seconds of sound used in all: each no further than the output.
        var usedSoundSeconds = 0.0
        /// A registered adapter for the form's other use, to name in the reason.
        var counterpart: String? = nil
        /// The active model has the Ref2VA transformer.
        var modelHasReferences = true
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
        case .release(let release):
            if let problem = inputProblem(name: name, model: release.model, form: form) { return problem }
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

    /// The adapter against what the video is made from. Nothing is switched
    /// for the user: the reason names the adapter to choose instead.
    private static func inputProblem(name: String, model: PikaFlexRelease.Model, form: Form) -> String? {
        switch (model, form.references) {
        case (.fl2va, nil):
            return nil
        case (.fl2va, .some):
            if let other = form.counterpart {
                return String(localized: "追加モデル「\(name)」は、文章・最初と最後の画像用のPika-H3-Flexです。参照画像から作るときは、代わりに「\(other)」をオンにしてください")
            }
            return String(localized: "追加モデル「\(name)」は、文章・最初と最後の画像用のPika-H3-Flexです。参照画像から作るときは、参照画像用（Ref2VA）のPika-H3-Flexを選んでください。モデル管理の「LoRA」から入手できます")
        case (.ref2va, nil):
            if let other = form.counterpart {
                return String(localized: "追加モデル「\(name)」は、参照画像用（Ref2VA）のPika-H3-Flexです。参照画像を使わずに作るときは、代わりに「\(other)」をオンにしてください")
            }
            return String(localized: "追加モデル「\(name)」は、参照画像用（Ref2VA）のPika-H3-Flexです。参照画像を指定するか、オフにしてください")
        case (.ref2va, let kinds?):
            if kinds.isEmpty {
                return String(localized: "Pika-H3-Flexで使う参照画像か参照動画を選んでください（画像は\(maxReferences)枚、動画は\(maxReferenceVideos)本まで）")
            }
            if kinds.contains(where: { $0 != .image && $0 != .video && $0 != .audio }) {
                return String(localized: "Pika-H3-Flexで参照に使えるのは画像・動画・音声だけです。RefModの参照を取り除くか、追加モデル「\(name)」をオフにしてください")
            }
            if !kinds.contains(where: { $0 != .audio }) {
                return String(localized: "音声だけの参照はできません。画像か動画の参照も追加してください")
            }
            if kinds.filter({ $0 == .video }).count > maxReferenceVideos {
                return String(localized: "Pika-H3-Flexで使える参照動画は\(maxReferenceVideos)本までです。参照を減らすか、追加モデル「\(name)」をオフにしてください")
            }
            let longest = referenceVideoSeconds.upperBound + secondsSlack
            if form.videoSeconds.contains(where: { $0 < referenceVideoSeconds.lowerBound || $0 > longest })
                || form.videoSeconds.reduce(0, +) > longest {
                return String(localized: "Pika-H3-Flexの参照動画は、1本2〜15秒、合計15秒までです。長さを変えるか、追加モデル「\(name)」をオフにしてください")
            }
            if kinds.filter({ $0 == .image }).count > maxReferences {
                return String(localized: "Pika-H3-Flexで使える参照画像は\(maxReferences)枚までです。参照を減らすか、追加モデル「\(name)」をオフにしてください")
            }
            if kinds.filter({ $0 == .audio }).count + form.videoSounds > maxReferenceSounds {
                return String(localized: "参照に使える音は、音声ファイルと「音も使う」をオンにした動画を合わせて\(maxReferenceSounds)つまでです")
            }
            if form.soundSeconds.contains(where: { $0 < referenceVideoSeconds.lowerBound || $0 > longest })
                || form.soundSeconds.reduce(0, +) > longest {
                return String(localized: "Pika-H3-Flexの参照音声は、1つ2〜15秒、合計15秒までです。長さを変えるか、追加モデル「\(name)」をオフにしてください")
            }
            if form.usedSoundSeconds > referenceVideoSeconds.upperBound {
                return String(localized: "参照に使う音が合計15秒を超えています。音声を短くするか減らす、または動画の「音も使う」をオフにしてください")
            }
            if kinds.count > maxReferenceFiles {
                return String(localized: "Pika-H3-Flexの参照は、画像・動画・音声を合わせて\(maxReferenceFiles)個までです。参照を減らすか、追加モデル「\(name)」をオフにしてください")
            }
            if !form.modelHasReferences {
                return String(localized: "使用中の動画モデルにRef2VA（参照画像用のモデル）がありません。モデル管理の「Ref2VAを追加…」で追加してください")
            }
            return nil
        }
    }
}

/// A reference video's or sound's length and that of its audio track (nil
/// without one), read once per version of the file: the form asks at every
/// change.
@MainActor
enum ReferenceMedia {
    private static var known: [String: (stamp: String, seconds: (file: Double?, sound: Double?))] = [:]

    /// nil when there is no such file.
    static func seconds(of path: String) -> (file: Double?, sound: Double?)? {
        guard let stamp = LoRAFileStamp.of(path: path)?.stamp else { return nil }
        if let entry = known[path], entry.stamp == stamp { return entry.seconds }
        let seconds = mediaSeconds(path)
        known[path] = (stamp, seconds)
        return seconds
    }
}

extension GenerationViewModel {
    /// 「音も使う」 of a reference video.
    func setReferenceSound(id: UUID, _ on: Bool) {
        guard let index = referenceImages.firstIndex(where: { $0.id == id && $0.kind == .video }) else { return }
        referenceImages[index].includeEmbeddedAudio = on
    }

    /// Why a reference video's sound cannot be used, whatever the model: the
    /// engine would say so only once the generation has started.
    var referenceSoundProblem: String? {
        let output = Int(h3AlignedFrameCount(seconds: Double(seconds.clamped(to: secondsRange))))
        for reference in referenceImages where reference.kind == .video && reference.includeEmbeddedAudio {
            guard let length = ReferenceMedia.seconds(of: reference.path) else { continue }
            let name = URL(fileURLWithPath: reference.path).lastPathComponent
            guard let sound = length.sound else {
                return String(localized: "参照動画「\(name)」には音がありません。「音も使う」をオフにしてください")
            }
            // Without Pika-H3-Flex the sound goes as far as the frames that
            // are read, 17n + 5 of them.
            var frames = min(output, Int(((length.file ?? 0) * 24).rounded(.up)))
            while frames > 5 && frames % 17 != 5 { frames -= 1 }
            if sound < 2 || (!usesPikaFlex && frames < 56) {
                return String(localized: "参照動画「\(name)」の音が短すぎます。音を使うには、参照動画もつくる動画も3秒以上にするか、「音も使う」をオフにしてください")
            }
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
    var usesPikaFlex: Bool { pikaFlexAdapter?.file.release != nil }

    /// It does, on a canvas smaller than Pika's own sizes (before a 2x
    /// upscale): said beside the setting and in POST /api/validate's
    /// "warnings", never a reason not to generate.
    var pikaFlexLowResolution: Bool {
        let canvas = sizeProfile.canvas
        return usesPikaFlex && PikaFlexRules.isLowResolution(width: Int(canvas.width), height: Int(canvas.height))
    }

    var pikaFlexProblem: String? {
        guard let adapter = pikaFlexAdapter else { return nil }
        let references = creationMethod == .image && imageInputMode == .referenceImage
        let wanted: PikaFlexRelease.Model = references ? .ref2va : .fl2va
        let inputs = references ? referenceImages : []
        let videos = inputs.filter { $0.kind == .video }, sounds = inputs.filter { $0.kind == .audio }
        let output = Double(h3AlignedFrameCount(seconds: Double(seconds.clamped(to: secondsRange)))) / 24
        let used = (sounds + videos.filter(\.includeEmbeddedAudio)).compactMap {
            ReferenceMedia.seconds(of: $0.path)?.sound.map { min($0, output) }
        }
        return PikaFlexRules.problem(name: adapter.entry.name, file: adapter.file, form: .init(
            steps: effectiveSteps, ditLayers: ditLayers.clamped(to: ditLayersRange),
            strength: adapter.entry.strength,
            otherLoRAs: library.enabledLoRAs.filter { $0.id != adapter.entry.id }.map(\.name),
            // A video with another file for its sound is another kind.
            references: references ? inputs.map { $0.kind == .video && $0.audioPath != nil ? .videoAudio : $0.kind } : nil,
            videoSeconds: videos.compactMap { ReferenceMedia.seconds(of: $0.path)?.file },
            soundSeconds: sounds.compactMap { ReferenceMedia.seconds(of: $0.path)?.sound },
            videoSounds: videos.filter(\.includeEmbeddedAudio).count,
            usedSoundSeconds: used.reduce(0, +),
            counterpart: library.loras.first { library.pikaFlexFile(for: $0).release?.model == wanted }?.name,
            modelHasReferences: library.activeModel.map(modelHasRef2VA) ?? true,
            isChained: isChained, continues: continuation != nil, forcedAudio: forcedAudioPath != nil))
    }

    /// What a /api/generate body asks for that Pika-H3-Flex cannot do, or
    /// nil. `stack` is the LoRAs it turns on with the strength and sampling
    /// it gives them. (References, lengths and the rest the form holds are
    /// pikaFlexProblem's, as in the window.)
    func pikaFlexRequestProblem(_ json: [String: Any], stack: [PikaFlexRequestLoRA]) -> String? {
        guard modelFamily.can(.lora),
              let adapter = stack.first(where: { library.pikaFlexFile(for: $0.entry).release != nil }) else { return nil }
        let name = adapter.entry.name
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

/// ProjectVideoRecord.pikaFlex: which adapter made a video, and how its
/// references were prepared (the LoRA list names only a file).
struct PikaFlexRecord: Codable, Equatable {
    /// PikaFlexRelease.Model ("fl2va", "ref2va") and .Precision.
    var model: String
    var precision: String
    var sha256: String
    /// Ref2VA: 1 = one noise stream over the reference pictures
    /// (h3_augment_conditions).
    var conditioning: Int? = nil

    init(_ release: PikaFlexRelease) {
        model = release.model.rawValue
        precision = release.precision.rawValue
        sha256 = release.sha256
        conditioning = release.model == .ref2va ? 1 : nil
    }
}

struct PikaFlexRequestLoRA {
    var entry: LoRAEntry
    var strength: Double?
    var sampler: LoRASampler?
    var audioShift: Double?
}

// MARK: - Getting it

/// Downloads and checks a published adapter, one at a time and only the one
/// asked for: one for the whole app, so it goes on when the sheet closes, and
/// two starts never write one file.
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
    /// What `phase` is about.
    @Published private(set) var release = PikaFlexRelease.download(.fl2va)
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
    func start(_ release: PikaFlexRelease) {
        guard !isBusy, !AppWork.shared.isClosingForUpdate else { return }
        Self.licenseAcceptedAt = Self.licenseAcceptedAt ?? Date()
        run += 1
        let mine = run
        let previous = task
        self.release = release
        phase = .downloading
        task = Task {
            // A stopped run finishes writing before this one starts.
            await previous?.value
            await self.fetch(release, run: mine)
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
    /// Opens on the one being fetched.
    @State private var model = PikaFlexSetup.shared.release.model

    private var release: PikaFlexRelease { .download(model) }
    /// The published adapter for this use in the list, of either precision.
    private var registered: LoRAEntry? {
        library.loras.first { library.pikaFlexFile(for: $0).release?.model == model }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Pika-H3-Flexを入手").font(.headline)
            Text("元画像の色や細部の保持を重視する、6ステップの追加モデルです。pi-H3より時間がかかり、通常の20ステップより短い時間で生成します。確かめた場面はまだ少なく、どの動画でもきれいになるとは限りません。")
                .fixedSize(horizontal: false, vertical: true)
            Picker("使いみち", selection: $model) {
                Text("文章・最初と最後の画像用").tag(PikaFlexRelease.Model.fl2va)
                Text("参照画像用（Ref2VA）").tag(PikaFlexRelease.Model.ref2va)
            }
            .pickerStyle(.segmented)
            .disabled(setup.isBusy)
            Text(model == .fl2va
                 ? String(localized: "文章から、最初の画像から、最初と最後の画像からの生成に使えます。つなげて生成、続きの生成、リップシンクには未対応です。")
                 : String(localized: "参照画像（\(PikaFlexRules.maxReferences)枚まで）、参照動画（\(PikaFlexRules.maxReferenceVideos)本まで）、参照音声（\(PikaFlexRules.maxReferenceSounds)つまで。画像か動画と一緒に）からの生成に使えます。RefMod、つなげて生成、続きの生成、リップシンクには未対応です。動画モデルのRef2VAも必要です。"))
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
                    Button("ダウンロード（\(guideGigabytes(release.bytes))）") { setup.start(release) }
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
            switch setup.release == release ? setup.phase : .idle {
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
