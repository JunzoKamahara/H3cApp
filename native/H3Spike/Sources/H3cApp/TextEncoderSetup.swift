import Combine
import H3Engine
import SwiftUI

/// One file of a light text encoder's download, pinned (TextEncoderCatalog.swift).
struct TextEncoderFile: Equatable {
    let path: String
    let bytes: Int64
    let sha256: String
}

/// One repository at one revision that a light text encoder needs: a model
/// as its publisher ships it (Qwen3-VL-4B/2B, Qwen3.5-9B, its MLX 4-bit
/// conversion) or the small files that map it to H3's text rows (the keys of
/// kamahara/Qwen3-VL-PK-MiniMax-H3, the projection and LoRA of
/// Alissonerdx/Qwen3.5-9B-Minimax-H3). Each lives in its own folder under
/// TextEncoders/, named after the repository, with the files at their
/// repository paths and a record of their SHA-256.
struct TextEncoderComponent: Identifiable, Equatable {
    let id: String
    let repo: String
    let revision: String
    let files: [TextEncoderFile]

    static func named(_ id: String) -> TextEncoderComponent {
        guard let component = catalog.first(where: { $0.id == id }) else {
            fatalError("no text encoder component \(id)")
        }
        return component
    }

    /// TextEncoders/ in the app's folder (H3_TEXT_ENCODER_DIR overrides it).
    static var root: String {
        if let path = ProcessInfo.processInfo.environment["H3_TEXT_ENCODER_DIR"], !path.isEmpty { return path }
        return h3AppSupportDirectory + "/TextEncoders"
    }
    var folderName: String { repo.split(separator: "/").last.map(String.init) ?? id }
    var directory: String { Self.root + "/" + folderName }
    var revisionShort: String { String(revision.prefix(8)) }
    var repoURL: URL { URL(string: "https://huggingface.co/\(repo)/tree/\(revision)")! }
    var bytes: Int64 { files.reduce(0) { $0 + $1.bytes } }
    func path(_ file: String) -> String { directory + "/" + file }

    static func fileSize(ofPath path: String) -> Int64? {
        (try? FileManager.default.attributesOfItem(atPath: path)[.size]) as? Int64
    }
    /// Every file here at its pinned size.
    var present: Bool { files.allSatisfy { Self.fileSize(ofPath: path($0.path)) == $0.bytes } }
    /// What is still to download (a partial file counts as its rest, a
    /// longer one as all of it: the downloader fetches that again).
    var missingBytes: Int64 {
        files.reduce(0) { total, file in
            total + file.bytes - ModelDownloader.reusableBytes(present: Self.fileSize(ofPath: path(file.path)), expected: file.bytes)
        }
    }

    static let provenanceFile = "H3_TEXT_ENCODER_PROVENANCE.json"
    var provenancePath: String { directory + "/" + Self.provenanceFile }
    var provenance: SwiftVRModel.Provenance? {
        guard let data = FileManager.default.contents(atPath: provenancePath) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(SwiftVRModel.Provenance.self, from: data)
    }
    /// A record for this revision with the pinned hashes, every file still
    /// at its recorded size.
    var verified: Bool {
        guard let record = provenance, record.revision == revision else { return false }
        return files.allSatisfy { file in
            guard let entry = record.files[file.path] else { return false }
            return entry.sha256 == file.sha256 && entry.bytes == file.bytes &&
                Self.fileSize(ofPath: path(file.path)) == file.bytes
        }
    }
    var bytesOnDisk: Int64 {
        files.reduce(0) { $0 + (Self.fileSize(ofPath: path($1.path)) ?? 0) }
    }
}

/// The text encoders a video can be made with. `standard` is H3's own
/// (Qwen3-VL-32B, in the model folder); the others replace it for text to
/// video, each a small model and the file that maps it to H3's text rows
/// (docs/plans/QWEN35_ENCODER_PLAN.ja.md, Q3).
enum TextEncoderChoice: String, CaseIterable, Identifiable, Codable {
    case standard = "standard"
    case qwen3vl4b = "qwen3vl-4b"
    case qwen3vl4bFourLayer = "qwen3vl-4b-4layer"
    case qwen3vl2b = "qwen3vl-2b"
    case qwen35_9b = "qwen3.5-9b"
    case qwen35_9bMLX4 = "qwen3.5-9b-mlx4"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .standard: return String(localized: "標準（Qwen3-VL-32B）")
        case .qwen3vl4b: return String(localized: "Qwen3-VL-4B＋行列")
        case .qwen3vl4bFourLayer: return String(localized: "Qwen3-VL-4B＋行列（4層）")
        case .qwen3vl2b: return String(localized: "Qwen3-VL-2B＋行列")
        case .qwen35_9b: return String(localized: "Qwen3.5-9B＋投影＋LoRA")
        case .qwen35_9bMLX4: return String(localized: "Qwen3.5-9B（4ビット）＋投影＋LoRA")
        }
    }

    /// What it is good and weak at, in a line (the plan's measurements).
    var summary: String {
        switch self {
        case .standard:
            return String(localized: "H3に付属のテキストエンコーダです。参照画像、最初・最後の画像、続きの生成にも使えます。")
        case .qwen3vl4b:
            return String(localized: "H3と同じトークナイザーです。漢字の台詞を正しく話しやすく、英語も保ちます。日本語の地の文は32Bと同じく弱いので、場面は英語で書くのがおすすめです。最初・最後の画像と参照画像も読めます（画像の読み取りは9Bより32Bから離れます）。")
        case .qwen3vl4bFourLayer:
            return String(localized: "4Bの4つの層を使う行列です。数字では1層より32Bに近く、試した台詞の場面では32Bと同じ構図を保ちました。最初・最後の画像と参照画像も読めます。")
        case .qwen3vl2b:
            return String(localized: "いちばん小さい選択肢です。4Bより32Bから少し離れます。最初・最後の画像と参照画像も読めます（画像の読み取りは9Bより32Bから離れます）。")
        case .qwen35_9b:
            return String(localized: "日本語の地の文に強く、32Bより文に近い絵になることがあります。漢字の台詞は崩れやすいので、台詞はかなで書くのがおすすめです。最初・最後の画像と参照画像も読めます。")
        case .qwen35_9bMLX4:
            return String(localized: "Qwen3.5-9BのMLX 4ビット版です。ダウンロードは小さく、条件はBF16版から少し離れます（絵は保ちますが構図が変わります）。最初・最後の画像と参照画像も読めます。")
        }
    }

    /// The model folder the engine reads.
    var encoderComponentID: String? {
        switch self {
        case .standard: return nil
        case .qwen3vl4b, .qwen3vl4bFourLayer: return "qwen3vl4b"
        case .qwen3vl2b: return "qwen3vl2b"
        case .qwen35_9b: return "qwen35_9b"
        case .qwen35_9bMLX4: return "qwen35_9b_mlx4"
        }
    }

    /// The key or projection: (component, file).
    var projection: (component: String, file: String)? {
        switch self {
        case .standard: return nil
        case .qwen3vl4b: return ("h3_qwen3vl_keys", "qwen3-vl/minimax_h3_32b_pk_ridge_qwen3vl_4b.safetensors")
        case .qwen3vl4bFourLayer: return ("h3_qwen3vl_keys", "qwen3-vl/minimax_h3_32b_pk_ridge_4layer_qwen3vl_4b.safetensors")
        case .qwen3vl2b: return ("h3_qwen3vl_keys", "qwen3-vl/minimax_h3_32b_pk_ridge_qwen3vl_2b.safetensors")
        case .qwen35_9b, .qwen35_9bMLX4: return ("h3_qwen35_adapter", "minimax_h3_qwen3.5_9b_projection_v2.safetensors")
        }
    }

    var lora: (component: String, file: String)? {
        switch self {
        case .qwen35_9b, .qwen35_9bMLX4: return ("h3_qwen35_adapter", "minimax_h3_qwen3.5_9b_lora_v2.safetensors")
        default: return nil
        }
    }

    /// Everything to download for it. The keys' and the adapter's
    /// repositories are downloaded whole (all three keys, 0.3 GB; the
    /// projection and LoRA, 0.5 GB) so that choices sharing them share the
    /// download.
    var components: [TextEncoderComponent] {
        var ids: [String] = []
        if let encoderComponentID { ids.append(encoderComponentID) }
        if let projection, !ids.contains(projection.component) { ids.append(projection.component) }
        if let lora, !ids.contains(lora.component) { ids.append(lora.component) }
        return ids.map(TextEncoderComponent.named)
    }

    /// Ready to generate with: H3's own always (the model folder decides),
    /// the others once every file is here and checked.
    var isReady: Bool {
        self == .standard || components.allSatisfy { $0.present && $0.verified }
    }
    var missingBytes: Int64 { components.reduce(0) { $0 + $1.missingBytes } }
    var totalBytes: Int64 { components.reduce(0) { $0 + $1.bytes } }

    /// Fills the engine's fields (nil fields for H3's own).
    func apply(to params: inout H3GenerationParams) {
        guard let encoderComponentID, let projection else {
            params.textProjection = nil
            params.textEncoderDirectory = nil
            params.textEncoderLoRA = nil
            params.textEncoderLoRAStrength = 1
            return
        }
        params.textProjection = TextEncoderComponent.named(projection.component).path(projection.file)
        params.textEncoderDirectory = TextEncoderComponent.named(encoderComponentID).directory
        params.textEncoderLoRA = lora.map { TextEncoderComponent.named($0.component).path($0.file) }
        params.textEncoderLoRAStrength = 1
    }

    /// The same for an image (MiniMax H3 Image).
    func apply(to params: inout H3ImageParams) {
        guard let encoderComponentID, let projection else {
            params.textProjection = nil
            params.textEncoderDirectory = nil
            params.textEncoderLoRA = nil
            params.textEncoderLoRAStrength = 1
            return
        }
        params.textProjection = TextEncoderComponent.named(projection.component).path(projection.file)
        params.textEncoderDirectory = TextEncoderComponent.named(encoderComponentID).directory
        params.textEncoderLoRA = lora.map { TextEncoderComponent.named($0.component).path($0.file) }
        params.textEncoderLoRAStrength = 1
    }

    /// The other choices that read this component's files.
    func sharing(_ component: TextEncoderComponent) -> [TextEncoderChoice] {
        Self.allCases.filter { $0 != self && $0.components.contains(component) }
    }

    /// Whether it reads pictures (first and last frames, image references):
    /// every choice. Qwen3.5-9B with its own vision tower (plan Q2; the MLX
    /// conversion keeps the tower in BF16), the Qwen3-VL keys with the small
    /// model's (plan Q4; the keys were fitted on text, so their picture rows
    /// are further from the 32B's).
    var takesPictures: Bool { true }

    /// Why a request cannot use it, or nil. references lists the kinds of
    /// the request's references (empty for none).
    func requestProblem(firstFrame: Bool, lastFrame: Bool, references: [H3ReferenceKind],
                        referenceMode: Bool, continuation: Bool, forcedAudio: Bool) -> String? {
        if self == .standard { return nil }
        let otherReference = references.contains { $0 != .image && $0 != .refmod }
        guard otherReference || continuation || forcedAudio else { return nil }
        return String(localized: "選んだテキストエンコーダは、文章と画像（最初・最後の画像、参照画像）だけを読みます（参照の動画・音声、続きの生成、音声の指定は使えません。RefModは使えます）。テキストエンコーダを「標準」に戻すか、それらを外してください。")
    }
}

/// Downloads and checks the files of one light text encoder: one for the
/// whole app, so a download goes on when its sheet closes.
@MainActor
final class TextEncoderSetup: ObservableObject {
    static let shared = TextEncoderSetup()

    enum Phase: Equatable {
        case idle
        case listing(String)
        case downloading(String)
        case verifying(done: Int64, total: Int64)
        case failed(String)
        case done

        var apiText: String {
            switch self {
            case .idle: return "idle"
            case .listing: return "listing"
            case .downloading: return "downloading"
            case .verifying: return "verifying"
            case .failed(let message): return "failed: \(message)"
            case .done: return "done"
            }
        }
    }

    @Published private(set) var phase: Phase = .idle
    /// What the current or last run set up.
    @Published private(set) var choice: TextEncoderChoice?
    let downloader = ModelDownloader()
    private var task: Task<Void, Never>?
    /// Each start's number: a stopped run's late news is dropped (2B-4).
    private var runNumber = 0

    var isBusy: Bool {
        switch phase {
        case .listing, .downloading, .verifying: return true
        default: return false
        }
    }

    private static let licenseAcceptedKey = "h3c-app.textEncoderLicenseAcceptedAt"
    static var licenseAcceptedAt: Date? {
        get { UserDefaults.standard.object(forKey: licenseAcceptedKey) as? Date }
        set { UserDefaults.standard.set(newValue, forKey: licenseAcceptedKey) }
    }

    func start(_ choice: TextEncoderChoice) {
        guard !isBusy, choice != .standard else { return }
        Self.licenseAcceptedAt = Self.licenseAcceptedAt ?? Date()
        self.choice = choice
        phase = .listing(choice.components.first?.repo ?? "")
        runNumber += 1
        let mine = runNumber
        let previous = task
        task = Task {
            // A stopped run finishes writing before this one starts.
            await previous?.value
            await run(choice, number: mine)
        }
    }

    func cancel() {
        task?.cancel()
        downloader.cancel()
        if isBusy { phase = .idle }
    }

    enum SetupError: LocalizedError {
        case mismatch(file: String, expected: String, actual: String)
        case listing(file: String, listed: String, expected: String)
        case missing(repo: String, files: [String])

        var errorDescription: String? {
            switch self {
            case .mismatch(let file, let expected, let actual):
                return String(localized: "「\(file)」のSHA-256（\(String(actual.prefix(16)))…）が、その版の記録（\(String(expected.prefix(16)))…）と一致しません。このファイルは削除しました。もう一度ダウンロードしてください。")
            case .listing(let file, let listed, let expected):
                return String(localized: "配布元の一覧にある「\(file)」のSHA-256（\(String(listed.prefix(16)))…）が、アプリが記録している版（\(String(expected.prefix(16)))…）と一致しません。ダウンロードは始めていません。")
            case .missing(let repo, let files):
                return String(localized: "\(repo)の固定した版に、必要なファイル（\(files.joined(separator: ", "))）が見つかりませんでした")
            }
        }
    }

    private func run(_ choice: TextEncoderChoice, number mine: Int) async {
        do {
            for component in choice.components where !(component.present && component.verified) {
                try Task.checkCancellation()
                guard mine == runNumber else { return }
                phase = .listing(component.repo)
                let fetched = try await download(component)
                try Task.checkCancellation()
                if fetched || !component.verified {
                    try await verify(component)
                }
            }
            guard mine == runNumber, !Task.isCancelled else { return }
            phase = .done
        } catch is CancellationError {
            if mine == runNumber, isBusy { phase = .idle }
        } catch {
            guard mine == runNumber else { return }
            phase = Task.isCancelled ? .idle : .failed(error.localizedDescription)
        }
    }

    /// Fetches the component's files that are not here at their pinned
    /// size; returns whether any was fetched.
    private func download(_ component: TextEncoderComponent) async throws -> Bool {
        let wanted = Dictionary(uniqueKeysWithValues: component.files.map { ($0.path, $0) })
        let listed = try await ModelDownloader.fetchEntries(repo: component.repo, subpath: "", revision: component.revision)
        let entries = listed.filter { wanted[$0.path] != nil }
        let missing = component.files.map(\.path).filter { name in !entries.contains { $0.path == name } }
        guard missing.isEmpty else { throw SetupError.missing(repo: component.repo, files: missing) }
        for entry in entries {
            guard let file = wanted[entry.path] else { continue }
            if let listedSHA = entry.sha256, listedSHA != file.sha256 {
                throw SetupError.listing(file: entry.path, listed: listedSHA, expected: file.sha256)
            }
            if entry.size != file.bytes {
                throw SetupError.listing(file: entry.path, listed: "\(entry.size) bytes", expected: "\(file.bytes) bytes")
            }
        }
        let fetching = entries.filter { TextEncoderComponent.fileSize(ofPath: component.path($0.path)) != $0.size }
        guard !fetching.isEmpty else { return false }
        try FileManager.default.createDirectory(atPath: component.directory, withIntermediateDirectories: true)
        // The record vouches only for the bytes it hashed.
        try SwiftVRModel.forgetProvenance(of: fetching.map(\.path), recordPath: component.provenancePath)
        downloader.use(entries)
        downloader.startDownload(destination: component.directory)
        phase = .downloading(component.repo)
        for await state in downloader.$state.values {
            switch state {
            case .completed: return true
            case .failed(let message): throw ModelDownloadError.listingFailed(message)
            case .ready, .idle:
                if case .downloading = phase { throw CancellationError() }
                return true
            default: continue
            }
        }
        return true
    }

    /// Hashes every file against the pinned values and writes the record;
    /// a mismatch deletes the file and throws.
    private func verify(_ component: TextEncoderComponent) async throws {
        let total = component.bytes
        var done: Int64 = 0
        var record: [String: SwiftVRModel.ProvenanceEntry] = [:]
        phase = .verifying(done: 0, total: total)
        for file in component.files {
            try Task.checkCancellation()
            let path = component.path(file.path)
            let base = done
            let actual = try await Task.detached(priority: .userInitiated) {
                var read: Int64 = 0
                return try FileHash.sha256(ofFile: path) { bytes in
                    read += bytes
                    let now = base + read
                    Task { @MainActor in
                        if case .verifying = TextEncoderSetup.shared.phase {
                            TextEncoderSetup.shared.phase = .verifying(done: now, total: total)
                        }
                    }
                }
            }.value
            guard actual == file.sha256 else {
                try? FileManager.default.removeItem(atPath: path)
                throw SetupError.mismatch(file: file.path, expected: file.sha256, actual: actual)
            }
            record[file.path] = SwiftVRModel.ProvenanceEntry(sha256: actual, bytes: file.bytes)
            done += file.bytes
        }
        let provenance = SwiftVRModel.Provenance(
            repo: component.repo, revision: component.revision, revisionDate: "",
            declaredLicense: "Apache-2.0",
            declaration: "Model card of this revision: `license: apache-2.0`",
            licenseText: component.files.contains { $0.path == "LICENSE" } ? "LICENSE" : "",
            files: record, verifiedAt: Date(),
            note: "Downloaded by H3cApp as a light text encoder for MiniMax H3 (text to video); the files are as the repository ships them.")
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(provenance).write(to: URL(fileURLWithPath: component.provenancePath), options: .atomic)
    }

    /// The API's view of every choice.
    static func apiList(current: TextEncoderChoice) -> [[String: Any]] {
        TextEncoderChoice.allCases.map { choice in
            var item: [String: Any] = ["id": choice.rawValue, "label": choice.label,
                                       "ready": choice.isReady, "selected": choice == current,
                                       "text_to_video_only": !choice.takesPictures,
                                       "takes_images": choice.takesPictures]
            if choice != .standard {
                item["download_bytes"] = choice.totalBytes
                item["missing_bytes"] = choice.missingBytes
                item["components"] = choice.components.map { component -> [String: Any] in
                    ["repo": component.repo, "revision": component.revision,
                     "directory": component.directory, "present": component.present,
                     "verified": component.verified, "bytes": component.bytes]
                }
            }
            return item
        }
    }
}

/// テキストエンコーダを準備: what a light text encoder is, its licenses,
/// the download and the check, and what is here.
/// The licence of a light text encoder's files, with a link to each
/// repository: in its setup sheet and in the model download wizard.
struct TextEncoderLicenseNotice: View {
    let choice: TextEncoderChoice
    @Environment(\.colorScheme) private var colorScheme

    private var palette: H3Palette { H3Palette(colorScheme) }

    var body: some View {
        HStack(alignment: .top, spacing: H3Spacing.sm) {
            Image(systemName: "doc.text.magnifyingglass").foregroundStyle(palette.accent)
            VStack(alignment: .leading, spacing: 4) {
                Text("どのファイルも、配布元のモデルカードがApache License 2.0と宣言しています。Qwenのモデル（Qwen3-VL、Qwen3.5）は配布元の形のまま置き、手を加えません。H3の条件へ写すファイルは、Qwen3-VL用がkamahara/Qwen3-VL-PK-MiniMax-H3、Qwen3.5用がAlissonerdx/Qwen3.5-9B-Minimax-H3のものです。生成した動画には、これまでどおりMiniMax H3のライセンスが当てはまります。あなたの利用にどの条件が当てはまるかは、利用者自身（必要なら専門家）が判断してください。")
                    .font(.caption)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: H3Spacing.md) {
                    ForEach(choice.components) { component in
                        Link(component.repo, destination: component.repoURL)
                    }
                }
                .font(.caption)
            }
        }
        .padding(H3Spacing.sm)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(palette.accent.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
    }
}

struct TextEncoderSetupView: View {
    let choice: TextEncoderChoice
    var close: () -> Void

    @ObservedObject private var setup = TextEncoderSetup.shared
    @ObservedObject private var downloader = TextEncoderSetup.shared.downloader
    @Environment(\.colorScheme) private var colorScheme
    @State private var agreed = TextEncoderSetup.licenseAcceptedAt != nil
    @State private var confirmingRemoval = false
    @State private var removalError: String?
    @State private var version = 0

    private var palette: H3Palette { H3Palette(colorScheme) }
    private var ready: Bool { _ = version; _ = setup.phase; return choice.isReady }
    private var mine: Bool { setup.choice == choice }
    private var encoder: TextEncoderComponent? { choice.encoderComponentID.map(TextEncoderComponent.named) }

    private func size(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: H3Spacing.md) {
            Text("テキストエンコーダを準備: \(choice.label)").font(.headline)
            Text(choice.summary)
                .font(.caption).foregroundStyle(palette.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("H3に付属のテキストエンコーダ（Qwen3-VL-32B）の代わりに、小さいモデルと、その出力をH3の条件へ写すファイルを使います。下のファイルを配布元の固定した版からダウンロードし、SHA-256を照合します。保存先は「\(TextEncoderComponent.root)」です。")
                .font(.caption).foregroundStyle(palette.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
            TextEncoderLicenseNotice(choice: choice)
            Toggle(isOn: $agreed) {
                Text("上の説明を読み、各ライセンスの条件に従って使います").font(.caption)
            }
            .disabled(setup.isBusy)
            Divider()
            componentRows
            progressView
            if let removalError {
                Text(removalError).font(.caption).foregroundStyle(palette.errorColor)
            }
            Spacer(minLength: 0)
            footer
        }
        .padding(H3Spacing.lg)
        .frame(width: 640, height: 620)
        .background(palette.canvas)
        .alert("モデル本体を削除", isPresented: $confirmingRemoval) {
            Button("削除", role: .destructive) { removeEncoder() }
            Button("キャンセル", role: .cancel) {}
        } message: {
            Text(removalMessage)
        }
    }

    private func status(_ component: TextEncoderComponent) -> String {
        _ = version; _ = setup.phase
        if component.present && component.verified { return String(localized: "あり（SHA-256を照合済み）") }
        if component.present { return String(localized: "あり（まだ照合していません）") }
        if component.missingBytes < component.bytes { return String(localized: "途中まで（続きから再開します）") }
        return String(localized: "なし")
    }

    private var componentRows: some View {
        Grid(alignment: .leading, horizontalSpacing: H3Spacing.md, verticalSpacing: 6) {
            ForEach(choice.components) { component in
                GridRow {
                    Text(verbatim: "\(component.repo) @\(component.revisionShort)").font(.caption)
                    Text(verbatim: size(component.bytes)).font(.caption).monospacedDigit()
                    Text(status(component)).font(.caption).foregroundStyle(palette.textSecondary)
                }
            }
        }
    }

    @ViewBuilder private var progressView: some View {
        if mine {
            switch setup.phase {
            case .listing(let repo):
                HStack {
                    ProgressView().controlSize(.small)
                    Text("\(repo)のファイル一覧を確認しています…").font(.caption).foregroundStyle(palette.textSecondary)
                }
            case .downloading(let repo):
                VStack(alignment: .leading, spacing: 4) {
                    ProgressView(value: Double(downloader.downloadedBytes), total: Double(max(downloader.totalBytes, 1)))
                    Text(verbatim: "\(repo): \(size(downloader.downloadedBytes)) / \(size(downloader.totalBytes))"
                         + (downloader.bytesPerSecond > 0 ? "  \(size(Int64(downloader.bytesPerSecond)))/s" : ""))
                        .font(.caption).foregroundStyle(palette.textSecondary).monospacedDigit()
                    Text("ダウンロードはこの画面を閉じても続きます。中断しても、次回は続きから再開します。")
                        .font(.caption).foregroundStyle(palette.textSecondary)
                }
            case .verifying(let done, let total):
                VStack(alignment: .leading, spacing: 4) {
                    ProgressView(value: Double(done), total: Double(max(total, 1)))
                    Text("ファイルのSHA-256を照合しています（\(size(done)) / \(size(total))）…")
                        .font(.caption).foregroundStyle(palette.textSecondary).monospacedDigit()
                }
            case .failed(let message):
                Text(message).font(.caption).foregroundStyle(palette.errorColor)
                    .fixedSize(horizontal: false, vertical: true)
            case .done:
                Text("使えるようになりました。詳細設定の「基本」で選べます。").font(.caption).foregroundStyle(palette.textSecondary)
            case .idle:
                idleText
            }
        } else if setup.isBusy {
            Text("別のテキストエンコーダを準備中です。終わってから始めてください。")
                .font(.caption).foregroundStyle(palette.textSecondary)
        } else {
            idleText
        }
    }

    @ViewBuilder private var idleText: some View {
        if !ready {
            let space = downloadSpaceCheck(needed: choice.missingBytes, destination: TextEncoderComponent.root)
            Text(space.text).font(.caption)
                .foregroundStyle(space.fits ? palette.textSecondary : palette.errorColor)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var removalMessage: String {
        guard let encoder else { return "" }
        let others = choice.sharing(encoder).map(\.label)
        var text = String(localized: "\(encoder.repo)のファイル（\(size(encoder.bytesOnDisk))）を削除します。また使うには、もう一度ダウンロードが必要です。")
        if !others.isEmpty {
            text += " " + String(localized: "このモデルは「\(others.joined(separator: "」「"))」でも使っています。")
        }
        return text
    }

    private var footer: some View {
        HStack {
            Button("Finderで表示") {
                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: TextEncoderComponent.root)])
            }
            .disabled(!FileManager.default.fileExists(atPath: TextEncoderComponent.root))
            Button("モデル本体を削除…") { confirmingRemoval = true }
                .disabled(setup.isBusy || encoder.map { !FileManager.default.fileExists(atPath: $0.directory) } ?? true)
            Spacer()
            Button("閉じる") { close() }
                .keyboardShortcut(.cancelAction)
            if setup.isBusy && mine {
                Button("中止") { setup.cancel() }
            } else if !ready {
                Button("ダウンロードする") { setup.start(choice) }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.defaultAction)
                    .disabled(!agreed || setup.isBusy)
            }
        }
    }

    private func removeEncoder() {
        guard let encoder else { return }
        do {
            try FileManager.default.removeItem(atPath: encoder.directory)
            removalError = nil
        } catch {
            removalError = String(localized: "削除できませんでした（詳細: \(error.localizedDescription)）")
        }
        version += 1
    }
}

extension GenerationViewModel {
    /// Whether the active model folder has H3's own text encoder
    /// (FL2VA/text_encoder): a folder set up for the light encoders only
    /// does not.
    var modelHasOwnTextEncoder: Bool {
        guard let model = library.activeModel else { return true }
        var directory: ObjCBool = false
        return FileManager.default.fileExists(atPath: model.path + "/FL2VA/text_encoder", isDirectory: &directory)
            && directory.boolValue
    }

    /// Why the form cannot be generated with the chosen text encoder, or nil.
    var textEncoderValidationMessage: String? {
        if textEncoder == .standard {
            return modelHasOwnTextEncoder ? nil
                : String(localized: "このモデルのフォルダにはH3のテキストエンコーダ（Qwen3-VL-32B）がありません。詳細設定の「基本」で、軽量のテキストエンコーダを選んでください")
        }
        if !textEncoder.isReady {
            return String(localized: "テキストエンコーダ「\(textEncoder.label)」はまだ準備されていません。詳細設定の「基本」の「準備…」から準備してください")
        }
        let referenceMode = creationMethod == .image && imageInputMode == .referenceImage
        return textEncoder.requestProblem(
            firstFrame: creationMethod == .image && imageInputMode == .firstLastFrame,
            lastFrame: false,
            references: referenceMode ? referenceImages.map(\.kind) : [],
            referenceMode: referenceMode,
            continuation: continuation != nil || isChained || usesCustomClips,
            forcedAudio: forcedAudioPath != nil)
    }
}
