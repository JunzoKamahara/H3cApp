import SwiftUI

// 制作設定ガイド, screen ③ for a video setup (spec 2B): fetches the parts
// the guide gets itself — a light text encoder (TextEncoderSetup) and
// pi-H3 1.5 (PiH3Setup), both one for the app, so they go on with the
// guide closed and resume what is on disk. Video model parts come with a
// model import and caches are made afterwards (2C): they are listed, not
// fetched. Preparing changes no creation window's settings and no shared
// list (pi-H3 is not registered or turned on here).

/// The space a preparation takes, per disk: the headroom once per disk.
struct GuideVolumeNeed: Equatable, Identifiable {
    var id: String
    var locations: [String]
    /// Still to download onto this disk now.
    var remaining: Int64
    /// Made on this disk later (caches), shown apart.
    var later: Int64
    var free: Int64?
    var problem: String?
    var margin: Int64 = ModelDownloader.spaceMargin

    var requiredFree: Int64 { remaining + margin }
    var fits: Bool { problem == nil && (free.map { ModelDownloader.fits(free: $0, remaining: remaining) } ?? false) }
    /// The caches made afterwards fit too.
    var fitsWithLater: Bool { problem == nil && (free.map { ModelDownloader.fits(free: $0, remaining: remaining + later) } ?? false) }

    struct Probe {
        /// One id per disk (nil: cannot be read).
        var volume: (String) -> String?
        var free: (String) -> Int64?
        var problem: (String) -> String?
    }

    static func group(_ items: [(location: String, remaining: Int64, later: Int64)], probe: Probe) -> [GuideVolumeNeed] {
        var needs: [GuideVolumeNeed] = []
        for item in items where item.remaining > 0 || item.later > 0 {
            if let problem = probe.problem(item.location) {
                needs.append(GuideVolumeNeed(id: item.location, locations: [item.location], remaining: item.remaining,
                                             later: item.later, free: nil, problem: problem))
                continue
            }
            let id = probe.volume(item.location) ?? item.location
            if let index = needs.firstIndex(where: { $0.id == id && $0.problem == nil }) {
                needs[index].remaining += item.remaining
                needs[index].later += item.later
                if !needs[index].locations.contains(item.location) { needs[index].locations.append(item.location) }
            } else {
                needs.append(GuideVolumeNeed(id: id, locations: [item.location], remaining: item.remaining,
                                             later: item.later, free: probe.free(item.location), problem: nil))
            }
        }
        return needs
    }
}

extension GuideVolumeNeed.Probe {
    /// A folder not made yet is asked through the app's own folder (it is
    /// made when needed); another place that is not there is a problem.
    static let live = GuideVolumeNeed.Probe(
        volume: { location in
            let probe = FileManager.default.fileExists(atPath: location) ? location : h3AppSupportDirectory
            return (try? URL(fileURLWithPath: probe).resolvingSymlinksInPath()
                .resourceValues(forKeys: [.volumeUUIDStringKey]))?.volumeUUIDString
        },
        free: { location in
            volumeFreeBytes(at: FileManager.default.fileExists(atPath: location) ? location : h3AppSupportDirectory)
        },
        problem: GuideDownloadEstimate.Probe.live.problem)
}

enum VideoPreparation {
    /// The setup screen ①'s banner goes back to (this run of the app).
    @MainActor static var preset: CreationPreset = .easyStart

    enum Status: Equatable { case none, running, resumable }

    /// Going on now, or left part-way (files on disk, or a failed try).
    @MainActor static var status: Status {
        let video = GuideVideoSetup.shared
        if let job = video.current, let preset = CreationPreset(rawValue: job.preset) { self.preset = preset }
        if TextEncoderSetup.shared.isBusy || PiH3Setup.shared.isBusy || video.isBusy { return .running }
        if video.current != nil { return .resumable }
        if case .failed = PiH3Setup.shared.phase { return .resumable }
        if case .failed = TextEncoderSetup.shared.phase, TextEncoderSetup.shared.choice != nil { return .resumable }
        let release = PiH3Release.v15TwoStep
        if let size = PiH3Release.fileSize(release.localPath), size > 0, !release.verified() { return .resumable }
        let partial = [TextEncoderChoice.qwen3vl4bFourLayer, .qwen3vl2b].flatMap(\.components).contains { component in
            !(component.present && component.verified) && component.bytesOnDisk > 0
        }
        return partial ? .resumable : .none
    }
}

struct VideoPreparationView: View {
    let preset: CreationPreset
    let plan: PresetPlan
    /// The registered video models (parts a new model can take).
    let models: [H3ModelEntry]
    /// Screen ②.
    let back: () -> Void
    @ObservedObject private var encoders = TextEncoderSetup.shared
    @ObservedObject private var encoderDownloader = TextEncoderSetup.shared.downloader
    @ObservedObject private var piH3 = PiH3Setup.shared
    @ObservedObject private var piH3Downloader = PiH3Setup.shared.downloader
    @ObservedObject private var video = GuideVideoSetup.shared
    @ObservedObject private var target = CreationGuideTarget.shared
    @State private var agreed = false
    @State private var message: String?
    /// Where a new model's folder goes (the folder is named after the setup).
    @State private var parent = importedModelsDirectory
    /// Re-read the disk after a stop (files part-way).
    @State private var reads = 0

    private var release: PiH3Release { .v15TwoStep }

    /// The light encoder this setup uses, while any of it is missing.
    private var encoder: TextEncoderChoice? {
        guard let choice = plan.video?.encoder, choice != .standard else { return nil }
        let wanted = plan.guideFetches.contains { if case .lightEncoder = $0.source { return true } else { return false } }
        return wanted || (encoders.isBusy && encoders.choice == choice) ? choice : nil
    }
    private var wantsPiH3: Bool { plan.guideFetches.contains { $0.source == .piH3 } || piH3.isBusy }

    // MARK: The video model (2C)

    /// A new model's folder: named after the setup, not one in use.
    private var newRoot: String {
        let base = parent + "/" + String(localized: "MiniMax-H3（\(preset.name)）")
        var candidate = base
        var number = 2
        let taken = Set(video.record.prepared.map(\.root))
        // A folder holding only downloads (a preparation given up, or the
        // GGUF wizard's) is used again: its files resume.
        func free(_ path: String) -> Bool {
            guard let names = try? FileManager.default.contentsOfDirectory(atPath: path) else { return true }
            return names.allSatisfy { $0 == importDownloadFolderName || $0 == ".DS_Store" }
        }
        while !free(candidate) || taken.contains(candidate) {
            candidate = base + " \(number)"
            number += 1
        }
        return candidate
    }

    /// The recorded preparation of another setup, when there is one.
    private var otherJob: GuideVideoJob? {
        guard let current = video.current, current.preset != preset.rawValue else { return nil }
        return current
    }

    /// This setup's video model preparation: the recorded one (resumed),
    /// or the one its plan needs; nil when nothing is left to make.
    private var videoJob: GuideVideoJob? {
        _ = reads
        if let current = video.current, current.preset == preset.rawValue { return current }
        if video.phase == .done, video.record.prepared.last?.preset == preset.rawValue { return nil }
        // The guide's candidates count as models here (their cache is made
        // under their id).
        let candidates = video.record.prepared.map { H3ModelEntry(id: $0.modelID, name: $0.name, path: $0.root) }
        return GuideVideoJob.make(preset: preset, plan: plan, models: models + candidates, root: newRoot)
    }
    private var videoDone: Bool { videoJob == nil }

    private var busy: Bool { encoders.isBusy || piH3.isBusy || video.isBusy }
    /// A stopped download has not finished writing yet.
    private var writing: Bool {
        [encoderDownloader.state, piH3Downloader.state].contains { $0 == .downloading || $0 == .listing }
    }
    private var encoderDone: Bool { encoder.map { $0.isReady } ?? true }
    private var piH3Done: Bool { !wantsPiH3 || release.verified() }
    private var allDone: Bool { encoderDone && piH3Done && videoDone && !busy }

    private var videoLicenseNeeded: Bool {
        guard let job = videoJob, job.kind == .newModel, !job.downloads.isEmpty || job.downloadsShared else { return false }
        return GuideVideoSetup.licenseAcceptedAt == nil
    }
    private var encoderLicenseAgreed: Bool { encoder == nil || TextEncoderSetup.licenseAcceptedAt != nil }
    private var piH3LicenseAgreed: Bool { !wantsPiH3 || PiH3Setup.licenseAcceptedAt != nil }
    private var licensesAgreed: Bool { (encoderLicenseAgreed && piH3LicenseAgreed && !videoLicenseNeeded) || agreed }

    private var spaces: [GuideVolumeSpace] {
        _ = reads
        var writes: [GuideWrite] = []
        if let encoder, !encoderDone {
            writes.append(GuideWrite(location: TextEncoderComponent.root, bytes: encoder.missingBytes, kind: .download))
        }
        if wantsPiH3, !piH3Done {
            writes.append(GuideWrite(location: PiH3Release.directory,
                                     bytes: release.estimate().remainingBytes ?? release.bytes, kind: .download))
        }
        var recorded: [String: GuidePlace] = [:]
        if let job = videoJob {
            writes += job.writes(probe: .live)
            if let place = job.place {
                recorded[job.root] = place
                recorded[job.root + "/" + importDownloadFolderName] = place
            }
        }
        return GuideVolumeSpace.sum(writes, recorded: recorded, probe: .live)
    }
    private var placeProblem: GuidePlaceProblem? { spaces.compactMap(\.problem).first }
    private var fits: Bool { spaces.allSatisfy(\.fits) }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                Text("動画を作る準備").font(.title2.bold())
                HStack(spacing: 6) {
                    Image(systemName: preset.symbol)
                    Text(preset.title)
                    if target.live != nil, let name = target.name {
                        Text("・")
                        Text("適用先　「\(name)」")
                    }
                }
                .font(.callout).foregroundStyle(.secondary)
            }
            partsBox
            licenses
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
                if busy {
                    Text("このウィンドウを閉じても、準備は続きます。")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                mainButton
            }
        }
        .onChange(of: busy) { _, now in if !now { reads += 1 } }
        // A disk connected or removed while this screen is open: its place
        // and space are read again.
        .onVolumesChange { reads += 1 }
    }

    // MARK: Parts

    private var partsBox: some View {
        VStack(alignment: .leading, spacing: 8) {
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 5) {
                ForEach(plan.parts) { part in
                    GridRow {
                        Text(part.name).foregroundStyle(.secondary)
                        Text(state(of: part)).monospacedDigit()
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
            if let job = videoJob, job.kind == .newModel {
                Divider()
                HStack(alignment: .firstTextBaseline) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("新しいモデルの保存先").foregroundStyle(.secondary)
                        Text(verbatim: job.root).font(.caption).textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer()
                    Button("保存先を選び直す", action: chooseParent)
                        .disabled(busy)
                }
            }
            Divider()
            ForEach(spaces) { space in
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(space.locations, id: \.self) { location in
                        Text(verbatim: location)
                            .font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    if let problem = space.problem {
                        Text(problem.message).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
                    } else {
                        Text("空き \(space.free.map(guideGigabytes) ?? "—")・必要な空き容量 \(guideGigabytes(space.requiredFree))（余裕2 GiBを含む）")
                            .monospacedDigit()
                        Text(breakdown(space)).font(.caption).foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                        if !space.fits {
                            Text(space.holdsCacheOnly
                                 ? String(localized: "高速化用キャッシュ（約\(guideGigabytes(space.cache))）を作る空きが、このディスクに足りません（あと\(guideGigabytes(space.shortBy ?? 0))）。")
                                 : String(localized: "このディスクには入りません（あと\(guideGigabytes(space.shortBy ?? 0))必要です）。"))
                                .foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
            }
            if let other = otherJob {
                Label(String(localized: "「\(CreationPreset(rawValue: other.preset)?.name ?? other.preset)」の準備が途中です。その準備を終えるか、そちらの画面で続けてください。"),
                      systemImage: "info.circle")
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .font(.callout)
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color(nsColor: .controlBackgroundColor)))
    }

    /// What makes up a disk's peak: the download, copies, conversion, cache.
    private func breakdown(_ space: GuideVolumeSpace) -> String {
        var items: [String] = []
        if space.download > 0 { items.append(String(localized: "ダウンロード \(guideGigabytes(space.download))")) }
        if space.copy > 0 { items.append(String(localized: "別のディスクからの複製 \(guideGigabytes(space.copy))")) }
        if space.convert > 0 { items.append(String(localized: "取り込みでの書き出し \(guideGigabytes(space.convert))")) }
        if space.cache > 0 { items.append(String(localized: "高速化用キャッシュ \(guideGigabytes(space.cache))")) }
        return items.joined(separator: "・")
    }

    private func state(of part: PresetPart) -> String {
        if let have = part.have, part.missingBytes == 0 { return String(localized: "手元のものを使用（\(have)）") }
        switch part.source {
        case .lightEncoder(let id):
            let component = TextEncoderComponent.named(id)
            if component.present && component.verified { return String(localized: "取得済み") }
            if component.missingBytes == 0 { return String(localized: "確認中（SHA-256）") }
            let have = component.bytes - component.missingBytes
            return have > 0
                ? String(localized: "取得 残り\(guideGigabytes(component.missingBytes))（取得済みの\(guideGigabytes(have))を使います）")
                : String(localized: "取得 \(guideGigabytes(component.missingBytes))")
        case .piH3:
            if release.verified() { return String(localized: "取得済み（登録は適用のときに行います）") }
            let estimate = release.estimate()
            guard let remaining = estimate.remainingBytes else { return String(localized: "保存先を確認できません") }
            if remaining == 0 { return String(localized: "確認中（SHA-256）") }
            if let reused = estimate.reusableBytes, reused > 0 {
                return String(localized: "取得 残り\(guideGigabytes(remaining))（取得済みの\(guideGigabytes(reused))を使います）")
            }
            return String(localized: "取得 \(guideGigabytes(remaining))")
        case .cache:
            if videoDone { return String(localized: "作成済み") }
            return String(localized: "作ります（約\(guideGigabytes(part.missingBytes))、取り込みのあと）")
        case .videoModel:
            if videoDone { return String(localized: "取得・取り込み済み（登録は適用のときに行います）") }
            return String(localized: "取得して取り込みます（約\(guideGigabytes(part.missingBytes))）")
        case .stillImage:
            return String(localized: "取得 \(guideGigabytes(part.missingBytes))")
        }
    }

    private func chooseParent() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = URL(fileURLWithPath: parent, isDirectory: true)
        panel.prompt = String(localized: "ここに保存")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        parent = url.path
        message = nil
        // A recorded preparation elsewhere is left as it is (its files stay);
        // the next start makes a new one here.
        if let current = video.current, current.preset == preset.rawValue, !current.root.hasPrefix(parent + "/") {
            video.abandon()
        }
        reads += 1
    }

    // MARK: Licenses

    @ViewBuilder private var licenses: some View {
        if !encoderLicenseAgreed || !piH3LicenseAgreed || videoLicenseNeeded {
            VStack(alignment: .leading, spacing: 8) {
                if let encoder, !encoderLicenseAgreed {
                    TextEncoderLicenseNotice(choice: encoder)
                }
                if videoLicenseNeeded || !piH3LicenseAgreed {
                    MiniMaxLicenseNotice(videoModel: videoLicenseNeeded, piH3: !piH3LicenseAgreed)
                }
                Toggle(isOn: $agreed) {
                    Text("上の説明とライセンスの本文を読みました。対象外の地域では使わず、その条件に従って使います")
                        .font(.caption)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .disabled(busy)
            }
        } else if encoder != nil || wantsPiH3 || videoJob?.kind == .newModel {
            Label("ライセンス：同意済み", systemImage: "checkmark.seal").font(.callout).foregroundStyle(.secondary)
        }
    }

    // MARK: Progress

    @ViewBuilder private var progress: some View {
        VStack(alignment: .leading, spacing: 8) {
            switch encoders.phase {
            case .listing, .downloading:
                row(String(localized: "軽量エンコーダ：ダウンロード中　\(guideGigabytes(encoderDownloader.downloadedBytes)) / \(guideGigabytes(encoderDownloader.totalBytes))"),
                    encoderDownloader.downloadedBytes, encoderDownloader.totalBytes)
            case .verifying(let done, let total):
                row(String(localized: "軽量エンコーダ：取得したファイルを照合しています（SHA-256）…"), done, total)
            case .failed(let reason) where encoder != nil:
                failure(String(localized: "軽量エンコーダの準備が止まりました"), reason)
            default: EmptyView()
            }
            switch piH3.phase {
            case .downloading:
                row(String(localized: "pi-H3：ダウンロード中　\(guideGigabytes(piH3Downloader.downloadedBytes)) / \(guideGigabytes(piH3Downloader.totalBytes))"),
                    piH3Downloader.downloadedBytes, piH3Downloader.totalBytes)
            case .verifying(let done, let total):
                row(String(localized: "pi-H3：取得したファイルを照合しています（SHA-256）…"), done, total)
            case .failed(let reason):
                failure(String(localized: "pi-H3の準備が止まりました"), reason)
            default: EmptyView()
            }
            if otherJob == nil { videoProgress }
            if allDone {
                Label(String(localized: "準備が完了しました。「変更内容を確認」で、制作画面に適用する設定を確かめてください。"),
                      systemImage: "checkmark.circle.fill")
                    .font(.callout).foregroundStyle(.green)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    @ViewBuilder private var videoProgress: some View {
        switch video.phase {
        case .listing:
            row(String(localized: "動画モデル：共通部品の一覧を読んでいます…"), 0, 0)
        case .downloading(let done, let total):
            row(String(localized: "動画モデル：取得中　\(guideGigabytes(done)) / \(guideGigabytes(total))"), done, total)
        case .verifying(let done, let total):
            row(String(localized: "動画モデル：照合中（SHA-256）　\(guideGigabytes(done)) / \(guideGigabytes(total))"), done, total)
        case .importing(let step, let fraction):
            VStack(alignment: .leading, spacing: 4) {
                if let fraction { ProgressView(value: fraction) } else { ProgressView().progressViewStyle(.linear) }
                Text(step.isEmpty ? String(localized: "動画モデル：取り込み中…") : String(localized: "動画モデル：取り込み中　\(step)"))
                    .font(.callout).foregroundStyle(.secondary)
            }
        case .caching(let done, let total):
            row(String(localized: "高速化用キャッシュ：作成中　\(done) / \(total) ブロック"), Int64(done), Int64(total))
        case .stopped:
            if video.current != nil {
                Label(String(localized: "動画モデルの準備を中断しています（\(stageName(video.current?.stage))から再開します）。"),
                      systemImage: "pause.circle")
                    .font(.callout).foregroundStyle(.secondary)
            }
        case .failed(let stage, let reason):
            failure(String(localized: "動画モデルの準備が止まりました（\(stageName(stage))）"), reason)
        case .idle, .done:
            EmptyView()
        }
    }

    private func stageName(_ stage: GuideVideoJob.Stage?) -> String {
        switch stage {
        case .download?: return String(localized: "取得")
        case .verify?: return String(localized: "照合")
        case .importModel?: return String(localized: "取り込み")
        case .cache?: return String(localized: "キャッシュ作成")
        case .done?, nil: return String(localized: "完了")
        }
    }

    private func row(_ text: String, _ done: Int64, _ total: Int64) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            if total > 0 { ProgressView(value: Double(min(done, total)), total: Double(total)) } else { ProgressView().progressViewStyle(.linear) }
            Text(text).font(.callout.monospacedDigit()).foregroundStyle(.secondary)
        }
    }

    private func failure(_ title: String, _ reason: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Label(title, systemImage: "xmark.octagon").foregroundStyle(.red)
            Text(reason).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .font(.callout)
    }

    // MARK: Main button

    private var resumable: Bool { VideoPreparation.status == .resumable }
    /// pi-H3 failed its check and the file was deleted: fetched whole again.
    private var redownload: Bool {
        guard case .failed = piH3.phase else { return false }
        return PiH3Release.fileSize(release.localPath) == nil
    }
    private var startTitle: String {
        if redownload { return String(localized: "この部品をもう一度ダウンロード") }
        return resumable ? String(localized: "準備を再開") : String(localized: "準備を開始")
    }

    @ViewBuilder private var mainButton: some View {
        if busy {
            Button("中止") {
                encoders.cancel()
                piH3.cancel()
                Task { await video.stop() }
            }
        } else if allDone {
            Button("変更内容を確認", action: back)
                .keyboardShortcut(.defaultAction)
        } else if placeProblem != nil, videoJob?.kind == .newModel {
            Button("保存先を選び直す", action: chooseParent)
                .keyboardShortcut(.defaultAction)
        } else {
            Button(startTitle, action: start)
                .keyboardShortcut(.defaultAction)
                .disabled(!licensesAgreed || !fits || writing || otherJob != nil)
        }
    }

    private func start() {
        guard !busy, !writing, otherJob == nil else { return }
        message = nil
        // Checked again right before starting (spec 2C-2).
        reads += 1
        guard fits else {
            message = placeProblem?.message ?? String(localized: "このディスクには入りません。")
            return
        }
        if encoders.isBusy, let choice = encoders.choice, choice != encoder {
            message = String(localized: "ほかの軽量エンコーダを準備中です。終わってからもう一度押してください。")
            return
        }
        VideoPreparation.preset = preset
        // Each records its license date (if new) as it starts.
        if let encoder, !encoder.isReady { encoders.start(encoder) }
        if wantsPiH3, !release.verified() { piH3.start(release) }
        if let job = videoJob {
            if job.kind == .newModel { GuideVideoSetup.licenseAcceptedAt = GuideVideoSetup.licenseAcceptedAt ?? Date() }
            video.start(job)
        }
    }
}

/// The MiniMax H3 Community License, said plainly: the video model
/// (unsloth's GGUF of MiniMax H3) and pi-H3 (Lakonik/pi-H3) come under it.
struct MiniMaxLicenseNotice: View {
    var videoModel: Bool
    var piH3: Bool

    private var subject: String {
        switch (videoModel, piH3) {
        case (true, true): return String(localized: "動画モデル（MiniMax H3）とpi-H3（Lakonik/pi-H3）")
        case (true, false): return String(localized: "動画モデル（MiniMax H3、unslothのGGUF）")
        default: return String(localized: "pi-H3（Lakonik/pi-H3）")
        }
    }

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "doc.text.magnifyingglass").foregroundStyle(Color.accentColor)
            VStack(alignment: .leading, spacing: 4) {
                Text("\(subject)には、「MiniMax H3 Community License Agreement」が適用されます。おもな条件は次のとおりです。")
                    .fixedSize(horizontal: false, vertical: true)
                VStack(alignment: .leading, spacing: 2) {
                    Text("・EU、英国、韓国、米国では使えません（日本は対象地域に含まれます）。")
                    Text("・商用の製品やサービスの年間売上が2,000万米ドルを超える場合は、MiniMaxの事前の書面許諾が必要です。")
                    Text("・このモデルを使った製品やサービスには「Powered by MiniMax H3」と表示します。")
                    Text("・つくった動画を公開するときは、機械が生成したものであることを明示します。")
                    Text("・ほかのAIモデルの改良には使えません。禁止されている用途（付属書A）があります。")
                }
                .fixedSize(horizontal: false, vertical: true)
                Text("これは要約で、契約の全文ではありません。あなたの利用にどの条件が当てはまるかは、本文を読んで、利用者自身（必要なら専門家）が判断してください。")
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 12) {
                    if videoModel {
                        Link("動画モデルのライセンス本文", destination: GuideVideoSources.licenseURL)
                        Link("配布元（Hugging Face）", destination: GuideVideoSources.sourceURL)
                    }
                    if piH3 {
                        Link("pi-H3のライセンス本文", destination: PiH3Release.licenseURL)
                        if !videoModel { Link("配布元（Hugging Face）", destination: PiH3Release.sourceURL) }
                    }
                }
            }
            .font(.caption)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
    }
}

/// The license of an adapter made from MiniMax H3 (Lakonik/pi-H3, Pika-Labs/
/// Pika-H3-Flex), said plainly: the MiniMax H3 Community License, as the
/// video model.
struct H3DerivativeLicenseNotice: View {
    let intro: String
    let licenseURL: URL
    let sourceURL: URL

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "doc.text.magnifyingglass").foregroundStyle(Color.accentColor)
            VStack(alignment: .leading, spacing: 4) {
                Text(intro)
                    .fixedSize(horizontal: false, vertical: true)
                VStack(alignment: .leading, spacing: 2) {
                    Text("・EU、英国、韓国、米国では使えません（日本は対象地域に含まれます）。")
                    Text("・商用の製品やサービスの年間売上が2,000万米ドルを超える場合は、MiniMaxの事前の書面許諾が必要です。")
                    Text("・このモデルを使った製品やサービスには「Powered by MiniMax H3」と表示します。")
                    Text("・つくった動画を公開するときは、機械が生成したものであることを明示します。")
                    Text("・ほかのAIモデルの改良には使えません。禁止されている用途（付属書A）があります。")
                }
                .fixedSize(horizontal: false, vertical: true)
                Text("これは要約で、契約の全文ではありません。あなたの利用にどの条件が当てはまるかは、本文を読んで、利用者自身（必要なら専門家）が判断してください。")
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 12) {
                    Link("ライセンスの本文（その版）", destination: licenseURL)
                    Link("配布元（Hugging Face）", destination: sourceURL)
                }
            }
            .font(.caption)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
    }
}

/// pi-H3's.
struct PiH3LicenseNotice: View {
    var body: some View {
        H3DerivativeLicenseNotice(
            intro: String(localized: "pi-H3（Lakonik/pi-H3）には、動画モデル（MiniMax H3）と同じ「MiniMax H3 Community License Agreement」が適用されます。おもな条件は次のとおりです。"),
            licenseURL: PiH3Release.licenseURL, sourceURL: PiH3Release.sourceURL)
    }
}
