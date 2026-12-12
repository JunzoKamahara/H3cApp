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
        if TextEncoderSetup.shared.isBusy || PiH3Setup.shared.isBusy { return .running }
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
    /// Screen ②.
    let back: () -> Void
    @ObservedObject private var encoders = TextEncoderSetup.shared
    @ObservedObject private var encoderDownloader = TextEncoderSetup.shared.downloader
    @ObservedObject private var piH3 = PiH3Setup.shared
    @ObservedObject private var piH3Downloader = PiH3Setup.shared.downloader
    @ObservedObject private var target = CreationGuideTarget.shared
    @State private var agreed = false
    @State private var message: String?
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

    private var busy: Bool { encoders.isBusy || piH3.isBusy }
    /// A stopped download has not finished writing yet.
    private var writing: Bool {
        [encoderDownloader.state, piH3Downloader.state].contains { $0 == .downloading || $0 == .listing }
    }
    private var encoderDone: Bool { encoder.map { $0.isReady } ?? true }
    private var piH3Done: Bool { !wantsPiH3 || release.verified() }
    private var allDone: Bool { encoderDone && piH3Done && !busy }

    private var encoderLicenseAgreed: Bool { encoder == nil || TextEncoderSetup.licenseAcceptedAt != nil }
    private var piH3LicenseAgreed: Bool { !wantsPiH3 || PiH3Setup.licenseAcceptedAt != nil }
    private var licensesAgreed: Bool { (encoderLicenseAgreed && piH3LicenseAgreed) || agreed }

    private var needs: [GuideVolumeNeed] {
        _ = reads
        var items: [(location: String, remaining: Int64, later: Int64)] = []
        if let encoder, !encoderDone {
            items.append((TextEncoderComponent.root, encoder.missingBytes, 0))
        }
        if wantsPiH3, !piH3Done {
            items.append((PiH3Release.directory, release.estimate().remainingBytes ?? release.bytes, 0))
        }
        let caches = plan.cachesToMake.reduce(Int64(0)) { $0 + $1.missingBytes }
        if caches > 0 { items.append((h3AppSupportDirectory + "/cache", 0, caches)) }
        return GuideVolumeNeed.group(items, probe: .live)
    }
    private var fits: Bool { needs.allSatisfy { $0.remaining == 0 || $0.fits } }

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
                    Text("このウィンドウを閉じても、ダウンロードは続きます。")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                mainButton
            }
        }
        .onChange(of: busy) { _, now in if !now { reads += 1 } }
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
            Divider()
            ForEach(needs) { need in
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(need.locations, id: \.self) { location in
                        Text(verbatim: location)
                            .font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    if let problem = need.problem {
                        Text(problem).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
                    } else {
                        Text("空き \(need.free.map(guideGigabytes) ?? "—")・必要な空き容量 \(guideGigabytes(need.requiredFree))（余裕2 GiBを含む）")
                            .monospacedDigit()
                        if need.later > 0 {
                            // 2B-13: made after the import, not part of this download.
                            Text("高速化用キャッシュ：約\(guideGigabytes(need.later))（取り込みのあとで作ります。上の必要な空き容量には含めていません）")
                                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        }
                        if need.remaining > 0 && !need.fits {
                            Text("このディスクには入りません。").foregroundStyle(.red)
                        } else if need.later > 0 && !need.fitsWithLater {
                            Text("後で作る高速化用キャッシュ（約\(guideGigabytes(need.later))）まで含めると、このディスクの空きが足りません。")
                                .foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
            }
            if plan.videoModelMissing {
                Label("動画モデルの取得と取り込みは、まだこのガイドからできません。モデル管理の「ダウンロード」を使ってください（その画面は閉じると止まります）。",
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
            return String(localized: "後で作ります（内蔵ディスクに約\(guideGigabytes(part.missingBytes))、取り込みのあと）")
        case .videoModel, .stillImage:
            return String(localized: "このガイドではまだ取得できません（約\(guideGigabytes(part.missingBytes))）")
        }
    }

    // MARK: Licenses

    @ViewBuilder private var licenses: some View {
        if !encoderLicenseAgreed || !piH3LicenseAgreed {
            VStack(alignment: .leading, spacing: 8) {
                if let encoder, !encoderLicenseAgreed {
                    TextEncoderLicenseNotice(choice: encoder)
                }
                if !piH3LicenseAgreed {
                    PiH3LicenseNotice()
                }
                Toggle(isOn: $agreed) {
                    Text("上の説明とライセンスの本文を読みました。対象外の地域では使わず、その条件に従って使います")
                        .font(.caption)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .disabled(busy)
            }
        } else if encoder != nil || wantsPiH3 {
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
            if allDone && (encoder != nil || wantsPiH3 || plan.guideFetches.isEmpty) {
                Label(plan.videoModelMissing || !plan.cachesToMake.isEmpty
                      ? String(localized: "取得完了。次に取り込みとキャッシュ作成が必要です。")
                      : String(localized: "部品の取得が完了しました。"),
                      systemImage: "checkmark.circle.fill")
                    .font(.callout).foregroundStyle(.green)
            }
        }
    }

    private func row(_ text: String, _ done: Int64, _ total: Int64) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            if total > 0 { ProgressView(value: Double(done), total: Double(total)) } else { ProgressView().progressViewStyle(.linear) }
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
        return resumable ? String(localized: "取得済みのファイルを確認して再開") : String(localized: "準備を開始")
    }

    @ViewBuilder private var mainButton: some View {
        if busy {
            Button("中止") {
                encoders.cancel()
                piH3.cancel()
            }
        } else if allDone {
            Button("変更内容を確認", action: back)
                .keyboardShortcut(.defaultAction)
        } else {
            Button(startTitle, action: start)
                .keyboardShortcut(.defaultAction)
                .disabled(!licensesAgreed || !fits || writing)
        }
    }

    private func start() {
        guard !busy, !writing else { return }
        message = nil
        guard fits else {
            message = needs.first { $0.problem != nil }?.problem ?? String(localized: "このディスクには入りません。")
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
    }
}

/// pi-H3's license, said plainly (Lakonik/pi-H3: the MiniMax H3 Community
/// License, as the video model).
struct PiH3LicenseNotice: View {
    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "doc.text.magnifyingglass").foregroundStyle(Color.accentColor)
            VStack(alignment: .leading, spacing: 4) {
                Text("pi-H3（Lakonik/pi-H3）には、動画モデル（MiniMax H3）と同じ「MiniMax H3 Community License Agreement」が適用されます。おもな条件は次のとおりです。")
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
                    Link("ライセンスの本文（その版）", destination: PiH3Release.licenseURL)
                    Link("配布元（Hugging Face）", destination: PiH3Release.sourceURL)
                }
            }
            .font(.caption)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
    }
}
