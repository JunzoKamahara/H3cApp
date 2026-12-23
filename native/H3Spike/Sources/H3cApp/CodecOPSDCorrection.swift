import Combine
import Foundation
import SwiftUI

// 参照補正（実験的）: CodecOPSD's reference-row LoRA (HikariDawn/CodecOPSD-H3-Ref2VA),
// offered with Pika-H3-Flex's Ref2VA adapter only, on top of 参照を圧縮
// (docs/plans/CODECOPSD_VERIFY.ja.md §15, §18). It runs on the kept reference
// rows at strength 1, never merged into the transformer, and is not a LoRA of
// the list: the app keeps one file of its own for it, told by its published
// SHA-256, hashed again whenever the file changes on disk.

/// The published file the app accepts.
enum CodecOPSDCorrectionRelease {
    static let repo = "HikariDawn/CodecOPSD-H3-Ref2VA"
    /// The revision this size and digest were read from.
    static let revision = "bbed8513c65d06008f07d4e6be7140eab86c6d41"
    static let repoPath = "codecopsd_minimax_h3_ref2va.safetensors"
    static let bytes: Int64 = 2_620_463_888
    static let sha256 = "6836d3496613f806e2c3bd69b81e267c9f8741a0bb9ef24ad1ea3692ed1b79c8"
    static let licenseURL = URL(string: "https://huggingface.co/\(repo)/blob/\(revision)/LICENSE")!
    static let sourceURL = URL(string: "https://huggingface.co/\(repo)/tree/\(revision)")!

    /// The app's own folder for it (not the LoRA folder: it is no LoRA of
    /// the list).
    static var directory: String { h3AppSupportDirectory + "/CodecOPSD" }
    static var localPath: String { directory + "/" + repoPath }

    static var entry: HFFileEntry {
        var entry = HFFileEntry(path: repoPath, size: bytes, repo: repo)
        entry.revision = revision
        entry.localPath = repoPath
        entry.sha256 = sha256
        return entry
    }

    /// Whether a file of this size may be it: such a file is refused as a
    /// LoRA of the list (ModelLibrary.addLoRA's callers).
    static func mayBe(path: String) -> Bool { LoRAFileStamp.of(path: path)?.bytes == bytes }
}

/// Where the 参照補正 file stands.
enum CodecOPSDCorrectionState: Equatable {
    /// None registered.
    case none
    /// Registered, its SHA-256 being read (the file is new or changed).
    case checking
    /// Registered and as published: this path runs.
    case ready(String)
    /// Registered, but not there (a drive not connected, a file moved).
    case missing(String)
    /// Registered, but no longer the published file.
    case mismatch(String)

    var path: String? {
        if case .ready(let path) = self { return path }
        return nil
    }

    /// Why a generation asking for it cannot start, or nil when it can.
    var problem: String? {
        switch self {
        case .ready: return nil
        case .none: return String(localized: "参照補正モデルが登録されていません。モデル管理の「参照補正モデルを入手…」から登録するか、参照補正を外してください。")
        case .checking: return String(localized: "参照補正モデルを照合しています。終わるまでお待ちください。")
        case .missing(let path): return String(localized: "参照補正モデルが見つかりません（\(path)）。ドライブをつなぐか登録し直すか、参照補正を外してください。")
        case .mismatch: return String(localized: "参照補正モデルのファイルが配布元のものと一致しません。登録し直すか、参照補正を外してください。")
        }
    }

    /// For the API's 409.
    var apiProblem: String? {
        switch self {
        case .ready: return nil
        case .none: return "the CodecOPSD correction model is not registered (モデル管理 > 参照補正モデルを入手…)"
        case .checking: return "the CodecOPSD correction model is being checked; try again shortly"
        case .missing: return "the CodecOPSD correction model's file is missing"
        case .mismatch: return "the CodecOPSD correction model's file does not match the published SHA-256"
        }
    }

    /// For the API's capabilities.
    var apiName: String {
        switch self {
        case .none: return "not_registered"
        case .checking: return "checking"
        case .ready: return "ready"
        case .missing: return "missing"
        case .mismatch: return "mismatch"
        }
    }
}

/// The registered file, its check, and getting it: one for the whole app.
@MainActor
final class CodecOPSDCorrection: ObservableObject {
    static let shared = CodecOPSDCorrection()

    enum Phase: Equatable {
        case idle
        case downloading
        case verifying(done: Int64, total: Int64)
        case failed(String)
        case done
    }

    private struct Stored: Codable, Equatable {
        var path: String
        /// LoRAFileStamp.stamp of the file when its SHA-256 last matched.
        var verifiedStamp: String?
    }

    private static let storedKey = "h3c-app.codecopsdCorrection"
    private static let licenseAcceptedKey = "h3c-app.codecopsdCorrectionLicenseAcceptedAt"
    static var licenseAcceptedAt: Date? {
        get { UserDefaults.standard.object(forKey: licenseAcceptedKey) as? Date }
        set { UserDefaults.standard.set(newValue, forKey: licenseAcceptedKey) }
    }

    @Published private var stored: Stored?
    @Published private(set) var phase: Phase = .idle
    /// A file whose SHA-256 did not match at its last check (stamp).
    @Published private var mismatchedStamp: String?
    let downloader = ModelDownloader()
    private var task: Task<Void, Never>?
    private var checking: String?
    private var run = 0

    init(defaults: UserDefaults = .standard) {
        if let data = defaults.data(forKey: Self.storedKey) {
            stored = try? JSONDecoder().decode(Stored.self, from: data)
        }
    }

    var isBusy: Bool {
        switch phase {
        case .downloading, .verifying: return true
        default: return false
        }
    }

    var registeredPath: String? { stored?.path }

    /// Looks at the file each time: one replaced, rewritten or reconnected
    /// is .checking until it has been hashed again (started here).
    var state: CodecOPSDCorrectionState {
        guard let stored else { return .none }
        guard let file = LoRAFileStamp.of(path: stored.path) else { return .missing(stored.path) }
        if stored.verifiedStamp == file.stamp { return .ready(stored.path) }
        if file.bytes != CodecOPSDCorrectionRelease.bytes || mismatchedStamp == file.stamp {
            return .mismatch(stored.path)
        }
        recheck(path: stored.path, stamp: file.stamp)
        return .checking
    }

    private func persist() {
        if let stored, let data = try? JSONEncoder().encode(stored) {
            UserDefaults.standard.set(data, forKey: Self.storedKey)
        } else {
            UserDefaults.standard.removeObject(forKey: Self.storedKey)
        }
    }

    private func recheck(path: String, stamp: String) {
        guard checking != stamp, !isBusy else { return }
        checking = stamp
        Task { [weak self] in
            let sha = await Task.detached(priority: .utility) { try? FileHash.sha256(ofFile: path) }.value
            guard let self else { return }
            self.checking = nil
            // Written to while it was read: the digest is of neither file.
            guard self.stored?.path == path, LoRAFileStamp.of(path: path)?.stamp == stamp else { return }
            if sha == CodecOPSDCorrectionRelease.sha256 {
                self.stored?.verifiedStamp = stamp
                self.mismatchedStamp = nil
                self.persist()
            } else if sha != nil {
                self.mismatchedStamp = stamp
            }
        }
    }

    /// Sets the registration as if `verifiedStamp` had been checked (nil:
    /// none); for tests, which stand sparse files in for the file.
    func useRegistration(path: String?, verifiedStamp: String?) {
        stored = path.map { Stored(path: $0, verifiedStamp: verifiedStamp) }
        mismatchedStamp = nil
        persist()
    }

    /// Download it into the app's folder, check it, register it.
    func start() {
        guard !isBusy, !AppWork.shared.isClosingForUpdate else { return }
        Self.licenseAcceptedAt = Self.licenseAcceptedAt ?? Date()
        run += 1
        let mine = run
        let previous = task
        phase = .downloading
        task = Task {
            await previous?.value
            await self.fetch(run: mine)
        }
    }

    /// Check a file already on this Mac and register it where it is.
    func register(existing path: String) {
        guard !isBusy, !AppWork.shared.isClosingForUpdate else { return }
        Self.licenseAcceptedAt = Self.licenseAcceptedAt ?? Date()
        run += 1
        let mine = run
        let previous = task
        phase = .verifying(done: 0, total: CodecOPSDCorrectionRelease.bytes)
        task = Task {
            await previous?.value
            await self.verifyAndRegister(path: path, run: mine, deleteOnMismatch: false)
        }
    }

    func cancel() {
        task?.cancel()
        downloader.cancel()
        if isBusy { phase = .idle }
    }

    /// Forget the registration. The app's own downloaded copy is deleted
    /// too; a file registered where it was is left there.
    func unregister() {
        guard !isBusy, let path = stored?.path else { return }
        stored = nil
        mismatchedStamp = nil
        persist()
        if path == CodecOPSDCorrectionRelease.localPath {
            try? FileManager.default.removeItem(atPath: path)
        }
        phase = .idle
    }

    struct Mismatch: LocalizedError {
        let actual: String
        var errorDescription: String? {
            String(localized: "参照補正モデルのSHA-256（\(String(actual.prefix(16)))…）が配布元の記録（\(String(CodecOPSDCorrectionRelease.sha256.prefix(16)))…）と一致しません。")
        }
    }

    struct WrongSize: LocalizedError {
        var errorDescription: String? {
            String(localized: "このファイルは参照補正モデル（CodecOPSD-H3-Ref2VA）ではありません。大きさが配布元のファイルと違います。")
        }
    }

    private func fetch(run mine: Int) async {
        let release = CodecOPSDCorrectionRelease.self
        do {
            if LoRAFileStamp.of(path: release.localPath)?.bytes != release.bytes {
                try FileManager.default.createDirectory(atPath: release.directory, withIntermediateDirectories: true)
                downloader.use([release.entry])
                downloader.startDownload(destination: release.directory)
                try await downloaded()
            }
            try Task.checkCancellation()
            guard mine == run else { return }
            await verifyAndRegister(path: release.localPath, run: mine, deleteOnMismatch: true)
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
                throw NSError(domain: "CodecOPSDCorrection", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
            default: continue
            }
        }
    }

    private func verifyAndRegister(path: String, run mine: Int, deleteOnMismatch: Bool) async {
        let total = CodecOPSDCorrectionRelease.bytes
        do {
            guard let before = LoRAFileStamp.of(path: path), before.bytes == total else { throw WrongSize() }
            phase = .verifying(done: 0, total: total)
            let hash = Task.detached(priority: .utility) {
                try FileHash.sha256(ofFile: path) { done in
                    Task { @MainActor [weak self] in
                        guard let self, mine == self.run, case .verifying = self.phase else { return }
                        self.phase = .verifying(done: done, total: total)
                    }
                }
            }
            let actual = try await withTaskCancellationHandler { try await hash.value } onCancel: { hash.cancel() }
            guard mine == run, !Task.isCancelled else { return }
            guard actual == CodecOPSDCorrectionRelease.sha256 else {
                if deleteOnMismatch { try? FileManager.default.removeItem(atPath: path) }
                throw Mismatch(actual: actual)
            }
            // Written to while it was read: check it again.
            guard let after = LoRAFileStamp.of(path: path), after.stamp == before.stamp else {
                throw NSError(domain: "CodecOPSDCorrection", code: 2, userInfo: [
                    NSLocalizedDescriptionKey: String(localized: "照合中にファイルが変わりました。もう一度お試しください。")])
            }
            // The app's own copy replaced by a file elsewhere: drop the copy.
            if let old = stored?.path, old != path, old == CodecOPSDCorrectionRelease.localPath {
                try? FileManager.default.removeItem(atPath: old)
            }
            stored = Stored(path: path, verifiedStamp: after.stamp)
            mismatchedStamp = nil
            persist()
            phase = .done
        } catch is CancellationError {
            if mine == run, isBusy { phase = .idle }
        } catch {
            guard mine == run else { return }
            phase = Task.isCancelled ? .idle : .failed(error.localizedDescription)
        }
    }
}

/// モデル管理's (and the form's) 「参照補正モデルを入手…」.
struct CodecOPSDCorrectionSetupView: View {
    let close: () -> Void
    @ObservedObject private var correction = CodecOPSDCorrection.shared
    @ObservedObject private var downloader = CodecOPSDCorrection.shared.downloader
    @State private var agreed = CodecOPSDCorrection.licenseAcceptedAt != nil
    @State private var confirmingRemoval = false

    private var release: CodecOPSDCorrectionRelease.Type { CodecOPSDCorrectionRelease.self }
    private var anyGenerating: Bool { AppModels.shared.allModels.contains { $0.isGenerating } }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("参照補正モデルを入手").font(.headline)
            Text("Pika-H3-Flexの参照画像・動画からの生成で「参照を圧縮」を使うとき、残した参照の行だけを補う追加モデル（CodecOPSD-H3-Ref2VA）です。圧縮で人物や構図が崩れたときに試せます。生成時間は長くなり、人物の見た目が変わることもあります。確かめた場面はまだ少なく、効果がない素材もあります。")
                .fixedSize(horizontal: false, vertical: true)
            H3DerivativeLicenseNotice(
                intro: String(localized: "CodecOPSD-H3-Ref2VA（HikariDawn/CodecOPSD-H3-Ref2VA、© 2026 the CodecOPSD authors）には、動画モデル（MiniMax H3）と同じ「MiniMax H3 Community License Agreement」が適用されます。おもな条件は次のとおりです。"),
                licenseURL: release.licenseURL, sourceURL: release.sourceURL)
            if correction.registeredPath == nil {
                Toggle("ライセンスの条件に同意します", isOn: $agreed).disabled(correction.isBusy)
            }
            status
            HStack {
                if correction.registeredPath != nil {
                    Button("登録を外す…") { confirmingRemoval = true }
                        .disabled(correction.isBusy || anyGenerating)
                        .help(anyGenerating ? String(localized: "生成が終わってから外せます。") : "")
                }
                Spacer()
                if correction.isBusy {
                    Button("中止") { correction.cancel() }
                }
                Button("閉じる") { close() }
                if correction.state.path == nil {
                    Button("手元のファイルを登録…") { chooseExisting() }
                        .disabled(!agreed || correction.isBusy)
                        .help("すでにダウンロードしてあるファイル（\(release.repoPath)）を、照合してからその場所のまま登録します。")
                    Button("ダウンロード（\(guideGigabytes(release.bytes))）") { correction.start() }
                        .keyboardShortcut(.defaultAction)
                        .disabled(!agreed || correction.isBusy)
                }
            }
        }
        .padding(20)
        .frame(width: 540)
        .confirmationDialog("参照補正モデルの登録を外しますか？", isPresented: $confirmingRemoval) {
            Button("外す", role: .destructive) { correction.unregister() }
        } message: {
            Text(correction.registeredPath == release.localPath
                 ? String(localized: "アプリがダウンロードしたファイル（\(guideGigabytes(release.bytes))）も削除します。")
                 : String(localized: "ファイルそのものは削除しません。"))
        }
    }

    @ViewBuilder
    private var status: some View {
        switch correction.phase {
        case .downloading:
            progress(String(localized: "ダウンロード中　\(guideGigabytes(downloader.downloadedBytes)) / \(guideGigabytes(release.bytes))"),
                     downloader.downloadedBytes)
        case .verifying(let done, _):
            progress(String(localized: "ファイルを照合しています（SHA-256）…"), done)
        case .failed(let reason):
            Label(reason, systemImage: "exclamationmark.triangle")
                .foregroundStyle(.red)
                .fixedSize(horizontal: false, vertical: true)
        case .idle, .done:
            switch correction.state {
            case .none: EmptyView()
            case .ready(let path):
                Label(String(localized: "登録済みです: \(path)"), systemImage: "checkmark.circle")
                    .fixedSize(horizontal: false, vertical: true)
            case .checking:
                Label(String(localized: "登録したファイルを照合しています…"), systemImage: "hourglass")
            case .missing, .mismatch:
                Label(correction.state.problem ?? "", systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange)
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

    private func chooseExisting() {
        guard let path = chooseFile(allowedContentTypes: safetensorsTypes, startingIn: nil) else { return }
        correction.register(existing: path)
    }
}
