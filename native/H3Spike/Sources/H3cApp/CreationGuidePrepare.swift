import AppKit
import SwiftUI

// 制作設定ガイド, screen ③ for the still-image setup: where P-H3-Image goes,
// whether it fits, its license, the download (H3ImageModelSetup's, which
// goes on with the guide closed and resumes what is on disk), and back to
// screen ② to apply once it is ready. Preparing changes no creation
// window's settings.

enum StillImagePreparation {
    /// P-H3-Image with its own DiT: no video model needed (spec 2.3).
    static let model = H3ImageModel.ph3

    @MainActor static var setup: H3ImageModelSetup { .of(model) }

    /// What screen ① says of it.
    enum Status: Equatable {
        case none
        /// Downloading or checking now (also when started elsewhere).
        case running
        /// Part of it is on disk, or the last try failed: it can go on.
        case resumable
        /// Everything is there.
        case ready
    }

    @MainActor static var status: Status {
        if setup.isBusy { return .running }
        if model.complete { return .ready }
        if case .failed = setup.phase { return .resumable }
        return model.hasFiles ? .resumable : .none
    }

    /// The model's folder at `location` (the place it would be made in).
    static func directory(at location: String) -> String {
        location + "/" + model.folderName
    }

    /// What fetching it at `location` takes: a file part-way down counts
    /// only its rest (the downloader goes on in the file itself), a disk
    /// that is not connected says so (no parent disk's space instead).
    /// The same figures for screens ① ② ③ and the check at 準備を開始.
    static func estimate(at location: String, probe: GuideDownloadEstimate.Probe = .live) -> GuideDownloadEstimate {
        GuideDownloadEstimate.make(files: model.weights.map { ($0.localPath, $0.bytes) },
                                   in: directory(at: location), location: location, probe: probe)
    }
}

struct StillImagePreparationView: View {
    /// Screen ②, to see what changes and apply (with the model ready).
    let back: () -> Void
    @ObservedObject var library: ModelLibrary
    @ObservedObject private var setup = StillImagePreparation.setup
    @ObservedObject private var downloader = StillImagePreparation.setup.downloader
    @ObservedObject private var target = CreationGuideTarget.shared
    /// Where the guide would put the model: kept here until 準備を開始, so
    /// looking at another disk changes nothing registered.
    @State private var candidate: String?
    @State private var agreed = false
    @State private var message: String?
    /// Counts disks connected or removed while this screen is open.
    @State private var volumes = 0

    private var model: H3ImageModel { StillImagePreparation.model }
    private var location: String { candidate ?? model.location }
    private var estimate: GuideDownloadEstimate {
        _ = volumes
        return StillImagePreparation.estimate(at: location)
    }
    private var status: StillImagePreparation.Status { StillImagePreparation.status }
    /// The license was agreed to before (the date is kept), or just now.
    private var licenseAgreed: Bool { model.licenseAcceptedAt != nil || agreed }
    /// The downloader has stopped writing (after 中止, before going on).
    private var writing: Bool { downloader.state == .downloading || downloader.state == .listing }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                Text("静止画を使う準備").font(.title2.bold())
                if let name = target.name {
                    Label(String(localized: "適用先　「\(name)」"), systemImage: "macwindow")
                        .font(.callout).foregroundStyle(.secondary)
                } else if target.live != nil {
                    Label("適用先　この制作画面", systemImage: "macwindow")
                        .font(.callout).foregroundStyle(.secondary)
                }
            }

            figures
            license
            progress

            if let message {
                Label(message, systemImage: "exclamationmark.triangle")
                    .font(.callout).foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack {
                Button("戻る", action: back)
                    .keyboardShortcut(.cancelAction)
                Spacer()
                if setup.isBusy {
                    Text("このウィンドウを閉じても、ダウンロードは続きます。")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                mainButton
            }
        }
        // A disk connected or removed: the place and space are read again.
        .onVolumesChange { volumes += 1 }
    }

    // MARK: Figures

    private var figures: some View {
        VStack(alignment: .leading, spacing: 8) {
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 6) {
                GridRow {
                    Text("取得するもの").foregroundStyle(.secondary)
                    Text("P-H3-Image（DiT・テキストエンコーダ・VAE、int8版）")
                        .fixedSize(horizontal: false, vertical: true)
                }
                GridRow {
                    Text("残りのダウンロード").foregroundStyle(.secondary)
                    remainingLine
                }
                GridRow {
                    Text("保存先").foregroundStyle(.secondary)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(verbatim: StillImagePreparation.directory(at: location))
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                        HStack(spacing: 8) {
                            Button("変更…", action: chooseLocation)
                            if location != H3ImageModel.defaultLocation {
                                Button("アプリのフォルダに戻す") { candidate = H3ImageModel.defaultLocation }
                            }
                        }
                        .controlSize(.small)
                        .disabled(!canChangeLocation)
                        if model.hasFiles && !setup.isBusy && status != .ready {
                            Text("途中までのファイルがこの場所にあるので、ここで続きから再開します。")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                GridRow {
                    Text("空き").foregroundStyle(.secondary)
                    freeLine
                }
                if let required = estimate.requiredFree, estimate.problem == nil {
                    GridRow {
                        Text("必要な空き容量").foregroundStyle(.secondary)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("\(guideGigabytes(required))（余裕2 GiBを含む）").monospacedDigit()
                            if !estimate.fits && status != .ready && estimate.free != nil {
                                Text("このディスクには入りません。ほかのディスクを選んでください。")
                                    .foregroundStyle(.red)
                            }
                        }
                    }
                }
            }
        }
        .font(.callout)
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color(nsColor: .controlBackgroundColor)))
    }

    @ViewBuilder private var remainingLine: some View {
        let estimate = self.estimate
        if let remaining = estimate.remainingBytes {
            if let reused = estimate.reusableBytes, reused > 0, remaining > 0 {
                Text("\(guideGigabytes(remaining))（全体\(guideGigabytes(estimate.fullBytes))のうち、取得済みの\(guideGigabytes(reused))を使います）")
                    .monospacedDigit()
            } else {
                Text(guideGigabytes(remaining)).monospacedDigit()
            }
        } else {
            Text("確認できません（全体\(guideGigabytes(estimate.fullBytes))）").monospacedDigit()
        }
    }

    @ViewBuilder private var freeLine: some View {
        let estimate = self.estimate
        if let problem = estimate.problem {
            Text(problem).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
        } else if let free = estimate.free {
            Text(guideGigabytes(free)).monospacedDigit()
        } else {
            Text("空き容量を調べられません。").foregroundStyle(.secondary)
        }
    }

    /// Not while it downloads, nor with part of it on disk: that is
    /// resumed where it is, never moved or deleted on the side.
    private var canChangeLocation: Bool { !setup.isBusy && !model.hasFiles }

    private func chooseLocation() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.prompt = String(localized: "ここに保存")
        panel.message = String(localized: "P-H3-Imageを置くフォルダを選んでください。その中に「\(model.folderName)」が作られます。")
        guard panel.runModal() == .OK, var path = panel.url?.path else { return }
        if (path as NSString).lastPathComponent == model.folderName {
            path = (path as NSString).deletingLastPathComponent
        }
        candidate = path
        message = nil
    }

    // MARK: License

    @ViewBuilder private var license: some View {
        if let accepted = model.licenseAcceptedAt {
            DisclosureGroup {
                ImageModelLicenseNotice(model: model)
            } label: {
                Label(String(localized: "ライセンス：\(accepted.formatted(date: .numeric, time: .omitted))に同意済み"),
                      systemImage: "checkmark.seal")
                    .font(.callout)
            }
        } else {
            VStack(alignment: .leading, spacing: 6) {
                ImageModelLicenseNotice(model: model)
                Toggle(isOn: $agreed) {
                    Text("上の説明とライセンスの本文を読みました。対象外の地域では使わず、その条件に従って使います")
                        .font(.caption)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .disabled(setup.isBusy)
            }
        }
    }

    // MARK: Progress

    @ViewBuilder private var progress: some View {
        switch setup.phase {
        case .listing:
            ProgressRow(text: String(localized: "配布元のファイル一覧を確かめています…"), done: nil, total: nil)
        case .downloading:
            ProgressRow(text: String(localized: "ダウンロード中　\(guideGigabytes(downloader.downloadedBytes)) / \(guideGigabytes(downloader.totalBytes))"),
                        done: downloader.downloadedBytes, total: downloader.totalBytes)
        case .verifying(let done, let total):
            ProgressRow(text: String(localized: "取得したファイルを照合しています（SHA-256）…"),
                        done: total > 0 ? done : nil, total: total > 0 ? total : nil)
        case .sharing, .comparing, .reading:
            ProgressRow(text: String(localized: "準備しています…"), done: nil, total: nil)
        case .failed(let reason):
            VStack(alignment: .leading, spacing: 4) {
                Label(String(localized: "準備が止まりました（取得済み \(guideGigabytes(estimate.reusableBytes ?? 0))）"),
                      systemImage: "xmark.octagon")
                    .foregroundStyle(.red)
                Text(reason).font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .font(.callout)
        case .idle, .done:
            if status == .ready {
                Label("準備ができました。制作画面で変わる設定を確かめてから適用します。", systemImage: "checkmark.circle.fill")
                    .font(.callout).foregroundStyle(.green)
            }
        }
    }

    private struct ProgressRow: View {
        let text: String
        let done: Int64?
        let total: Int64?

        var body: some View {
            VStack(alignment: .leading, spacing: 4) {
                if let done, let total, total > 0 {
                    ProgressView(value: Double(done), total: Double(total))
                } else {
                    ProgressView().progressViewStyle(.linear)
                }
                Text(text).font(.callout.monospacedDigit()).foregroundStyle(.secondary)
            }
        }
    }

    // MARK: Main button

    @ViewBuilder private var mainButton: some View {
        if setup.isBusy {
            Button("中止") { setup.cancel() }
        } else if status == .ready {
            Button("変更内容を確認", action: back)
                .keyboardShortcut(.defaultAction)
        } else {
            Button(status == .resumable ? String(localized: "取得済みのファイルを確認して再開") : String(localized: "準備を開始"),
                   action: start)
                .keyboardShortcut(.defaultAction)
                .disabled(!licenseAgreed || !estimate.fits || writing)
        }
    }

    private func start() {
        guard !setup.isBusy, !writing else { return }
        message = nil
        // The place chosen here is set only now, by the user's start.
        if let candidate, candidate != model.location {
            if let problem = setup.setLocation(candidate, library: library) {
                message = problem
                return
            }
            self.candidate = nil
        }
        let estimate = StillImagePreparation.estimate(at: model.location)
        guard estimate.fits else {
            message = estimate.problem ?? String(localized: "このディスクには入りません。ほかのディスクを選んでください。")
            return
        }
        // Records the license date (if new) as it starts: agreed and started.
        setup.start(videoModelPaths: ModelLibrary.storedVideoModelPaths())
    }
}
