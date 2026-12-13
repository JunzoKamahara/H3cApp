import AppKit
import Combine
import Sparkle
import SwiftUI

// App updates with Sparkle (docs/plans/CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md
// section 6): one updater for the whole app, its own update window, and
// the 全体設定 アップデート tab. Sparkle searches the signed feed, compares
// versions, downloads, verifies, installs, relaunches and remembers
// skipped builds; this file only shows what it reports and passes the
// user's choice back, once.
//
// Automatic checks are off until the user turns them on in 全体設定
// (Info.plist: SUEnableAutomaticChecks and SUAllowsAutomaticUpdates are
// NO), and installing always waits for the user.

let updateWindowID = "app-update"

@MainActor
final class AppUpdater: ObservableObject {
    static let shared = AppUpdater()

    /// The bundle names an https feed (or a test feed on this Mac) and
    /// carries the public key that
    /// package_app.sh writes in. A development build without them never
    /// starts the updater.
    let isConfigured: Bool
    @Published private(set) var canCheckForUpdates = false
    @Published private(set) var automaticallyChecks = false
    @Published private(set) var startError: String?
    let session = UpdateSession(work: .shared, saveAll: AppWork.saveAllDrafts)

    private var updater: SPUUpdater?
    private var driver: UpdateUserDriver?
    private var delegate: UpdaterDelegate?
    private var cancellables: Set<AnyCancellable> = []

    private init() {
        let info = Bundle.main.infoDictionary ?? [:]
        let key = (info["SUPublicEDKey"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let feed = (info["SUFeedURL"] as? String).flatMap(URL.init(string:))
        // http only for a test feed on this Mac (package_app.sh's
        // H3C_SPARKLE_FEED_URL); the feed is signed either way.
        let loopback = feed?.scheme == "http" && ["127.0.0.1", "localhost"].contains(feed?.host ?? "")
        isConfigured = !key.isEmpty && (feed?.scheme == "https" || loopback)
    }

    /// Once, at launch (H3cApp.init).
    func start() {
        guard isConfigured, updater == nil else { return }
        let driver = UpdateUserDriver(session: session)
        let delegate = UpdaterDelegate(session: session)
        let updater = SPUUpdater(hostBundle: .main, applicationBundle: .main, userDriver: driver, delegate: delegate)
        do {
            try updater.start()
        } catch {
            startError = error.localizedDescription
            return
        }
        self.driver = driver
        self.delegate = delegate
        self.updater = updater
        automaticallyChecks = updater.automaticallyChecksForUpdates
        updater.publisher(for: \.canCheckForUpdates)
            .receive(on: RunLoop.main)
            .sink { [weak self] in self?.canCheckForUpdates = $0 }
            .store(in: &cancellables)
    }

    /// アップデートを確認…: one check, whatever the automatic setting, and
    /// it shows a build skipped earlier again.
    func checkForUpdates() {
        if Self.installTest {
            session.showInstallTest()
            return
        }
        guard let updater else {
            session.showUnavailable(reason: startError)
            return
        }
        updater.checkForUpdates()
    }

    /// Only the user's own change in 全体設定 writes the setting; Sparkle
    /// keeps it across relaunches and updates.
    func setAutomaticallyChecks(_ on: Bool) {
        guard let updater else { return }
        updater.automaticallyChecksForUpdates = on
        automaticallyChecks = updater.automaticallyChecksForUpdates
    }

    /// H3C_UPDATE_INSTALL_TEST=1 (a test build's screen check of 作業中の保護):
    /// アップデートを確認… offers an update ready to install whose install
    /// changes nothing; Sparkle is not involved.
    static let installTest = ProcessInfo.processInfo.environment["H3C_UPDATE_INSTALL_TEST"] == "1"

    static var installedVersion: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "?"
    }

    static var installedBuild: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? ""
    }
}

/// What the update window shows. Sparkle drives it through
/// UpdateUserDriver; the window's buttons answer through the stored
/// decision or callback.
@MainActor
final class UpdateSession: ObservableObject {
    struct Offer {
        let version: String
        let build: String
        let notice: UpdateNotice
        let notes: String?
        let informationOnly: Bool
        let infoURL: URL?
        /// Already downloaded (or being installed): 更新する installs now.
        let downloaded: Bool
        let decision: UpdateDecision
    }

    struct Message {
        /// error: checking failed (the feed); downloadFailed, installFailed:
        /// a later step (UpdateFailure).
        enum Kind { case upToDate, error, downloadFailed, installFailed, installed, unavailable }
        let kind: Kind
        let detail: String?
        let acknowledge: () -> Void
    }

    enum Stage {
        case idle
        case checking(cancel: () -> Void)
        case offer(Offer)
        case downloading(received: UInt64, expected: UInt64, cancel: () -> Void)
        case extracting(progress: Double?)
        case readyToInstall(UpdateDecision)
        case installing(retry: (() -> Void)?)
        case message(Message)
    }

    @Published private(set) var stage: Stage = .idle

    /// The update itself is being downloaded (UpdateFailure).
    var isDownloading: Bool {
        if case .downloading = stage { return true }
        return false
    }
    /// Bumped when a decision's phase changes (the decision is a class).
    @Published private(set) var revision = 0
    /// Why 保存して更新・再起動 did not install (作業中の保護): work still
    /// running, or a project that could not be saved.
    @Published private(set) var installProblem: String?
    /// Installing was asked for, but the app is still running a while later
    /// (its quit was refused or delayed).
    @Published private(set) var stillRunning = false

    private var openWindow: (() -> Void)?
    private var waitingForActivation: AnyCancellable?
    private var stillRunningCheck: Task<Void, Never>?
    let work: AppWork
    private let saveAll: () -> [String]

    init(work: AppWork, saveAll: @escaping () -> [String]) {
        self.work = work
        self.saveAll = saveAll
    }

    /// UpdateCommands hands over SwiftUI's openWindow: the menu bar exists
    /// even with no window open, so the update window can always appear.
    func register(openWindow: @escaping () -> Void) {
        self.openWindow = openWindow
    }

    // MARK: Sparkle's side

    func showChecking(cancel: @escaping () -> Void) {
        stage = .checking(cancel: cancel)
        present(activate: true)
    }

    func showOffer(_ offer: Offer, userInitiated: Bool) {
        settle()
        stage = .offer(offer)
        present(activate: userInitiated)
    }

    func showReleaseNotes(_ notes: String) {
        guard case .offer(let offer) = stage, offer.notes == nil else { return }
        stage = .offer(Offer(version: offer.version, build: offer.build, notice: offer.notice, notes: notes,
                             informationOnly: offer.informationOnly, infoURL: offer.infoURL,
                             downloaded: offer.downloaded, decision: offer.decision))
    }

    func showMessage(_ kind: Message.Kind, detail: String?, acknowledge: @escaping () -> Void) {
        settle()
        stage = .message(Message(kind: kind, detail: detail, acknowledge: acknowledge))
        present(activate: kind != .installed)
    }

    func showUnavailable(reason: String?) {
        showMessage(.unavailable, detail: reason) {}
    }

    func showDownloadStarted(cancel: @escaping () -> Void) {
        stage = .downloading(received: 0, expected: 0, cancel: cancel)
    }

    func showExpectedLength(_ length: UInt64) {
        guard case .downloading(_, _, let cancel) = stage else { return }
        stage = .downloading(received: 0, expected: length, cancel: cancel)
    }

    func showReceived(_ length: UInt64) {
        guard case .downloading(let received, let expected, let cancel) = stage else { return }
        stage = .downloading(received: received + length, expected: max(expected, received + length), cancel: cancel)
    }

    func showExtracting(progress: Double?) {
        stage = .extracting(progress: progress)
    }

    func showReadyToInstall(_ decision: UpdateDecision) {
        settle()
        stage = .readyToInstall(decision)
        present(activate: false)
    }

    /// Sparkle is installing; while the app has not quit yet it can retry
    /// the quit. Still running after a few seconds: work may go on here, and
    /// trying again goes through 保存して更新・再起動's checks again.
    func showInstalling(retry: (() -> Void)?, recheckAfter seconds: Double = 8) {
        stage = .installing(retry: retry)
        stillRunningCheck?.cancel()
        guard retry != nil else { return }
        stillRunningCheck = Task { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
            guard !Task.isCancelled, let self, case .installing = self.stage else { return }
            self.stillRunning = true
            self.work.reopen()
        }
    }

    func bringToFront() {
        present(activate: true)
    }

    /// Sparkle ended the session: any open question is moot.
    func end() {
        if case .offer(let offer) = stage { offer.decision.abandon() }
        if case .readyToInstall(let decision) = stage { decision.abandon() }
        stage = .idle
        waitingForActivation = nil
        settle()
    }

    /// No install is under way: whatever 保存して更新・再起動 closed
    /// reopens, and its notes go.
    private func settle() {
        stillRunningCheck?.cancel()
        stillRunningCheck = nil
        stillRunning = false
        installProblem = nil
        work.reopen()
    }

    // MARK: The window's side

    func act(_ action: (UpdateDecision) -> Void) {
        switch stage {
        case .offer(let offer): action(offer.decision)
        case .readyToInstall(let decision): action(decision)
        default: return
        }
        revision += 1
    }

    /// AppUpdater.installTest: an update ready to install. Installing it
    /// closes the app to new work and saves as a real one would, then, as
    /// if the installer had failed, says so after `seconds` and reopens.
    func showInstallTest(failAfter seconds: Double = 40) {
        showReadyToInstall(UpdateDecision(confirmsSkip: false) { [weak self] choice in
            guard choice == .install else { return }
            NSLog("H3C_UPDATE_INSTALL_TEST: install requested, app closed to new work")
            self?.showInstalling(retry: nil)
            Task { [weak self] in
                try? await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
                self?.showMessage(.installFailed, detail: String(localized: "試験用の更新のため、インストールしていません。")) {}
            }
        })
        present(activate: true)
    }

    /// 保存して更新・再起動 (and インストールして再起動 of an update already
    /// downloaded): installs only when nothing would be interrupted, after
    /// every open project is saved; otherwise says why and installs nothing.
    func installSafely() {
        let decision: UpdateDecision
        switch stage {
        case .offer(let offer) where offer.downloaded && !offer.informationOnly: decision = offer.decision
        case .readyToInstall(let ready): decision = ready
        default: return
        }
        guard decision.phase == .offering else { return }
        if close() { decision.install() }
        revision += 1
    }

    /// もう一度試す after the app did not quit: the same checks first.
    func retryInstall() {
        guard case .installing(let retry?) = stage else { return }
        guard close() else { return }
        stillRunning = false
        showInstalling(retry: retry)
        retry()
    }

    private func close() -> Bool {
        switch work.closeForUpdate(save: saveAll) {
        case .ready:
            installProblem = nil
            return true
        case .busy(let running):
            installProblem = Self.waitingText(running)
        case .saveFailed(let names):
            installProblem = String(localized: "「\(ListFormatter.localizedString(byJoining: names))」を保存できなかったため、更新を始めていません。いまのH3cAppで制作を続けられます。")
        }
        return false
    }

    static func waitingText(_ running: [AppActivity]) -> String {
        String(localized: "作業中のため、まだ再起動しません：\(ListFormatter.localizedString(byJoining: running.map(\.label)))。終わると「保存して更新・再起動」を押せます。")
    }

    func acknowledge() {
        guard case .message(let message) = stage else { return }
        stage = .idle
        message.acknowledge()
    }

    /// The window was closed: a pause, never a skip.
    func windowClosed() {
        switch stage {
        case .idle, .installing, .extracting:
            return
        case .checking(let cancel), .downloading(_, _, let cancel):
            stage = .idle
            cancel()
        case .offer(let offer):
            offer.decision.later()
        case .readyToInstall(let decision):
            decision.later()
        case .message:
            acknowledge()
        }
    }

    /// A check the user did not start (automatic) waits until the app is
    /// in front instead of raising a window over another app.
    private func present(activate: Bool) {
        if activate || NSApp.isActive {
            waitingForActivation = nil
            openWindow?()
            if activate { NSApp.activate() }
            return
        }
        guard waitingForActivation == nil else { return }
        waitingForActivation = NotificationCenter.default
            .publisher(for: NSApplication.didBecomeActiveNotification)
            .first()
            .sink { [weak self] _ in
                guard let self else { return }
                self.waitingForActivation = nil
                if case .idle = self.stage { return }
                self.openWindow?()
            }
    }
}

/// Sparkle's user interface protocol, answered by UpdateSession. Sparkle
/// calls it on the main thread.
final class UpdateUserDriver: NSObject, SPUUserDriver {
    private let session: UpdateSession

    init(session: UpdateSession) {
        self.session = session
    }

    func show(_ request: SPUUpdatePermissionRequest, reply: @escaping (SUUpdatePermissionResponse) -> Void) {
        // Not asked while Info.plist sets SUEnableAutomaticChecks. If it
        // ever is, the answer is "off": consent is the 全体設定 switch.
        reply(SUUpdatePermissionResponse(automaticUpdateChecks: false, sendSystemProfile: false))
    }

    func showUserInitiatedUpdateCheck(cancellation: @escaping () -> Void) {
        MainActor.assumeIsolated { session.showChecking(cancel: cancellation) }
    }

    func showUpdateFound(with appcastItem: SUAppcastItem, state: SPUUserUpdateState,
                         reply: @escaping (SPUUserUpdateChoice) -> Void) {
        MainActor.assumeIsolated {
            let properties = appcastItem.propertiesDictionary
            let notice = UpdatePolicy.notice(installedBuild: AppUpdater.installedBuild,
                                             candidateBuild: appcastItem.versionString,
                                             properties: properties) ?? .unreadable
            let informationOnly = appcastItem.isInformationOnlyUpdate
            let decision = UpdateDecision(confirmsSkip: notice.confirmsSkip) { choice in
                switch choice {
                // An informational item gets no install reply.
                case .install: reply(informationOnly ? .dismiss : .install)
                case .later: reply(.dismiss)
                case .skip: reply(.skip)
                }
            }
            let offer = UpdateSession.Offer(
                version: appcastItem.displayVersionString, build: appcastItem.versionString,
                notice: notice, notes: Self.plainText(appcastItem.itemDescription, format: appcastItem.itemDescriptionFormat),
                informationOnly: informationOnly, infoURL: appcastItem.infoURL,
                downloaded: state.stage != .notDownloaded, decision: decision)
            session.showOffer(offer, userInitiated: state.userInitiated)
        }
    }

    func showUpdateReleaseNotes(with downloadData: SPUDownloadData) {
        let isHTML = downloadData.mimeType?.contains("html") ?? true
        let text = isHTML ? Self.plainText(fromHTML: downloadData.data)
                          : String(data: downloadData.data, encoding: .utf8)
        guard let text, !text.isEmpty else { return }
        MainActor.assumeIsolated { session.showReleaseNotes(text) }
    }

    func showUpdateReleaseNotesFailedToDownloadWithError(_ error: Error) {}

    func showUpdateNotFoundWithError(_ error: Error, acknowledgement: @escaping () -> Void) {
        MainActor.assumeIsolated {
            session.showMessage(.upToDate, detail: error.localizedDescription, acknowledge: acknowledgement)
        }
    }

    /// Sparkle's description of a feed that fails its signature check, as
    /// Sparkle words it for this user (UpdateFailure tells it apart).
    nonisolated static let feedSignatureText = Bundle(for: SPUUpdater.self).localizedString(
        forKey: "The update feed is improperly signed and could not be validated. Please try again later or contact the app developer.",
        value: nil, table: "Sparkle")

    func showUpdaterError(_ error: Error, acknowledgement: @escaping () -> Void) {
        MainActor.assumeIsolated {
            let failure = UpdateFailure.of(error, feedSignatureText: Self.feedSignatureText,
                                           downloading: session.isDownloading)
            let kind: UpdateSession.Message.Kind = switch failure.phase {
            case .check: .error
            case .download: .downloadFailed
            case .install: .installFailed
            }
            session.showMessage(kind, detail: failure.text ?? UpdateFailure.sparkleText(error), acknowledge: acknowledgement)
        }
    }

    func showDownloadInitiated(cancellation: @escaping () -> Void) {
        MainActor.assumeIsolated { session.showDownloadStarted(cancel: cancellation) }
    }

    func showDownloadDidReceiveExpectedContentLength(_ expectedContentLength: UInt64) {
        MainActor.assumeIsolated { session.showExpectedLength(expectedContentLength) }
    }

    func showDownloadDidReceiveData(ofLength length: UInt64) {
        MainActor.assumeIsolated { session.showReceived(length) }
    }

    func showDownloadDidStartExtractingUpdate() {
        MainActor.assumeIsolated { session.showExtracting(progress: nil) }
    }

    func showExtractionReceivedProgress(_ progress: Double) {
        MainActor.assumeIsolated { session.showExtracting(progress: progress) }
    }

    func showReady(toInstallAndRelaunch reply: @escaping (SPUUserUpdateChoice) -> Void) {
        MainActor.assumeIsolated {
            // あとで here is Sparkle's dismiss: installed when the app quits.
            let decision = UpdateDecision(confirmsSkip: false) { choice in
                reply(choice == .install ? .install : .dismiss)
            }
            session.showReadyToInstall(decision)
        }
    }

    func showInstallingUpdate(withApplicationTerminated applicationTerminated: Bool,
                              retryTerminatingApplication: @escaping () -> Void) {
        MainActor.assumeIsolated {
            session.showInstalling(retry: applicationTerminated ? nil : retryTerminatingApplication)
        }
    }

    func showUpdateInstalledAndRelaunched(_ relaunched: Bool, acknowledgement: @escaping () -> Void) {
        if relaunched {
            acknowledgement()
            return
        }
        MainActor.assumeIsolated {
            session.showMessage(.installed, detail: nil, acknowledge: acknowledgement)
        }
    }

    func showUpdateInFocus() {
        MainActor.assumeIsolated { session.bringToFront() }
    }

    func dismissUpdateInstallation() {
        MainActor.assumeIsolated { session.end() }
    }

    /// The release notes embedded in the feed, as plain text.
    private static func plainText(_ description: String?, format: String?) -> String? {
        guard let description, !description.isEmpty else { return nil }
        if format == "plain-text" { return description }
        return plainText(fromHTML: Data(description.utf8))
    }

    private static func plainText(fromHTML data: Data) -> String? {
        let options: [NSAttributedString.DocumentReadingOptionKey: Any] = [
            .documentType: NSAttributedString.DocumentType.html,
            .characterEncoding: String.Encoding.utf8.rawValue,
        ]
        guard let attributed = try? NSAttributedString(data: data, options: options, documentAttributes: nil) else {
            return nil
        }
        // A list comes out as "\t•\tItem" lines: keep the bullet, drop the
        // tab stops that indented every item as if nested.
        let text = attributed.string
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "\t", with: " ") }
            .joined(separator: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? nil : text
    }
}

/// 作業中の保護's last line: should Sparkle come to relaunch while
/// something is running that 保存して更新・再起動 did not check (it closes the
/// app to new work first), the relaunch waits for the user's own press.
final class UpdaterDelegate: NSObject, SPUUpdaterDelegate {
    private let session: UpdateSession

    init(session: UpdateSession) {
        self.session = session
    }

    func updater(_ updater: SPUUpdater, shouldPostponeRelaunchForUpdate item: SUAppcastItem,
                 untilInvokingBlock installHandler: @escaping () -> Void) -> Bool {
        MainActor.assumeIsolated {
            guard !session.work.isClosingForUpdate, session.work.isBusy else { return false }
            session.showReadyToInstall(UpdateDecision(confirmsSkip: false) { choice in
                if choice == .install { installHandler() }
            })
            return true
        }
    }
}

/// アップデートを確認… under H3cAppについて, usable with no window open.
struct UpdateCommands: Commands {
    @Environment(\.openWindow) private var openWindow
    @ObservedObject private var updater = AppUpdater.shared

    var body: some Commands {
        let open = openWindow
        let _ = updater.session.register { open(id: updateWindowID) }
        CommandGroup(after: .appInfo) {
            Button("アップデートを確認…") { updater.checkForUpdates() }
                .disabled(updater.isConfigured && updater.startError == nil && !updater.canCheckForUpdates)
        }
    }
}

// MARK: - The update window

struct UpdateView: View {
    @ObservedObject var session: UpdateSession
    @ObservedObject var updater = AppUpdater.shared
    @Environment(\.dismissWindow) private var dismissWindow
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        content
            .padding(20)
            .frame(width: 480, alignment: .leading)
            .fixedSize(horizontal: false, vertical: true)
            .onChange(of: isIdle) { _, idle in
                if idle { dismissWindow(id: updateWindowID) }
            }
            .onAppear {
                if isIdle { dismissWindow(id: updateWindowID) }
            }
            .onDisappear { session.windowClosed() }
    }

    private var isIdle: Bool {
        if case .idle = session.stage { return true }
        return false
    }

    @ViewBuilder private var content: some View {
        switch session.stage {
        case .idle:
            EmptyView()
        case .checking(let cancel):
            progress(title: "アップデートを確認しています…", value: nil) {
                Button("キャンセル") { cancel() }.keyboardShortcut(.cancelAction)
            }
        case .offer(let offer):
            if offer.decision.phase == .confirmingSkip {
                SkipConfirmation(offer: offer, session: session)
            } else {
                OfferView(offer: offer, session: session)
            }
        case .downloading(let received, let expected, let cancel):
            progress(title: "ダウンロードしています…",
                     value: expected > 0 ? Double(received) / Double(expected) : nil,
                     detail: expected > 0 ? "\(Self.bytes(received)) / \(Self.bytes(expected))" : nil) {
                Button("キャンセル") { cancel() }.keyboardShortcut(.cancelAction)
            }
        case .extracting(let value):
            progress(title: "更新を準備しています…", value: value) { EmptyView() }
        case .readyToInstall:
            WorkAware(session: session) { running in
                VStack(alignment: .leading, spacing: 12) {
                    Text("インストールの準備ができました").font(.headline)
                    Text("開いているプロジェクトを保存してからH3cAppを終了し、新しいバージョンをインストールして、もう一度開きます。「あとで」を選ぶと、次にH3cAppを終了したときにインストールします。")
                        .fixedSize(horizontal: false, vertical: true)
                    WorkNotes(session: session, running: running)
                    HStack {
                        Spacer()
                        Button("あとで") { session.act { $0.later() } }.keyboardShortcut(.cancelAction)
                        Button("保存して更新・再起動") { session.installSafely() }
                            .keyboardShortcut(.defaultAction)
                            .disabled(!running.isEmpty)
                    }
                }
            }
        case .installing(let retry):
            if retry != nil && session.stillRunning {
                WorkAware(session: session) { running in
                    VStack(alignment: .leading, spacing: 12) {
                        Text("H3cAppを終了できませんでした").font(.headline)
                        Text("いまのH3cAppで制作を続けられます。終了して更新するときは、もう一度お試しください。")
                            .fixedSize(horizontal: false, vertical: true)
                        WorkNotes(session: session, running: running)
                        HStack {
                            Spacer()
                            Button("もう一度試す") { session.retryInstall() }
                                .keyboardShortcut(.defaultAction)
                                .disabled(!running.isEmpty)
                        }
                    }
                }
            } else {
                progress(title: "インストールしています…", value: nil) { EmptyView() }
            }
        case .message(let message):
            MessageView(message: message, session: session, automaticallyChecks: updater.automaticallyChecks) {
                UserDefaults.standard.set(GeneralSettingsView.Tab.updates.rawValue, forKey: GeneralSettingsView.tabKey)
                openWindow(id: generalSettingsWindowID)
            }
        }
    }

    private func progress<Buttons: View>(title: LocalizedStringKey, value: Double?, detail: String? = nil,
                                         @ViewBuilder buttons: () -> Buttons) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(title).font(.headline)
            if let value {
                ProgressView(value: value)
            } else {
                ProgressView().progressViewStyle(.linear)
            }
            HStack {
                if let detail { Text(detail).font(.caption).foregroundStyle(.secondary).monospacedDigit() }
                Spacer()
                buttons()
            }
        }
    }

    static func bytes(_ count: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(clamping: count), countStyle: .file)
    }
}

private struct OfferView: View {
    let offer: UpdateSession.Offer
    @ObservedObject var session: UpdateSession

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(title).font(.headline)
            Text("H3cApp \(offer.version)（ビルド \(offer.build)）を利用できます。お使いの版は \(AppUpdater.installedVersion)（ビルド \(AppUpdater.installedBuild)）です。")
                .fixedSize(horizontal: false, vertical: true)
            switch offer.notice.level {
            case .security:
                Label { Text(offer.notice.securitySummary ?? String(localized: "この更新には、セキュリティ上の問題の修正が含まれます。")) }
                    icon: { Image(systemName: "lock.shield") }
                    .fixedSize(horizontal: false, vertical: true)
            case .unknown:
                Label("更新の重要度を確認できません。スキップする前にもう一度確認します。", systemImage: "questionmark.circle")
                    .fixedSize(horizontal: false, vertical: true)
            case .important, .normal:
                EmptyView()
            }
            if let notes = offer.notes {
                ScrollView {
                    Text(notes).frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled)
                }
                .frame(maxHeight: 220)
                .padding(8)
                .background(RoundedRectangle(cornerRadius: 6).fill(.quaternary.opacity(0.5)))
            }
            HStack {
                Button("このバージョンをスキップ") { session.act { $0.requestSkip() } }
                Spacer()
                Button("あとで") { session.act { $0.later() } }.keyboardShortcut(.cancelAction)
                if offer.informationOnly {
                    if let url = offer.infoURL {
                        Button("詳しく見る") {
                            NSWorkspace.shared.open(url)
                            session.act { $0.later() }
                        }
                        .keyboardShortcut(.defaultAction)
                    }
                } else if offer.downloaded {
                    WorkAware(session: session) { running in
                        Button("保存して更新・再起動") { session.installSafely() }
                            .keyboardShortcut(.defaultAction)
                            .disabled(!running.isEmpty)
                    }
                } else {
                    // Downloading interrupts nothing: installing waits for
                    // its own 保存して更新・再起動.
                    Button("更新する") { session.act { $0.install() } }
                        .keyboardShortcut(.defaultAction)
                }
            }
            if offer.downloaded && !offer.informationOnly {
                WorkAware(session: session) { running in
                    WorkNotes(session: session, running: running)
                }
            }
        }
    }

    private var title: LocalizedStringKey {
        switch offer.notice.level {
        case .security: "重要なセキュリティ更新があります"
        case .important: "重要な修正があります"
        case .normal, .unknown: "新しいバージョンがあります"
        }
    }
}

/// The second question before skipping a security update, or one whose
/// level could not be read. Going back is the default and Esc.
private struct SkipConfirmation: View {
    let offer: UpdateSession.Offer
    @ObservedObject var session: UpdateSession

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(offer.notice.level == .security ? LocalizedStringKey("重要なセキュリティ更新をスキップしますか？")
                                                 : LocalizedStringKey("重要度を確認できない更新をスキップしますか？"))
                .font(.headline)
            if offer.notice.level == .security {
                Text(offer.notice.securitySummary ?? String(localized: "この更新には、セキュリティ上の問題の修正が含まれます。"))
                    .fixedSize(horizontal: false, vertical: true)
            }
            Text("スキップすると、バージョン\(offer.version)（ビルド\(offer.build)）を自動では再通知しません。あとから「アップデートを確認…」で再表示できます。")
                .fixedSize(horizontal: false, vertical: true)
            HStack {
                Spacer()
                Button("このバージョンをスキップ") { session.act { $0.confirmSkip() } }
                Button("更新の案内に戻る") { session.act { $0.cancelSkip() } }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .onExitCommand { session.act { $0.cancelSkip() } }
    }
}

/// Shows its content with what quitting would interrupt now, read again
/// every second (作業中の保護).
private struct WorkAware<Content: View>: View {
    @ObservedObject var session: UpdateSession
    @ViewBuilder let content: ([AppActivity]) -> Content

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { _ in
            content(session.work.activities())
        }
    }
}

/// Why installing waits: the work running now, or the save that failed.
private struct WorkNotes: View {
    @ObservedObject var session: UpdateSession
    let running: [AppActivity]

    var body: some View {
        if !running.isEmpty {
            Label(UpdateSession.waitingText(running), systemImage: "hourglass")
                .fixedSize(horizontal: false, vertical: true)
        } else if let problem = session.installProblem {
            Label(problem, systemImage: "exclamationmark.triangle")
                .foregroundStyle(.orange)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

private struct MessageView: View {
    let message: UpdateSession.Message
    @ObservedObject var session: UpdateSession
    let automaticallyChecks: Bool
    let openSettings: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(title).font(.headline)
            if message.kind == .upToDate {
                Text("お使いの版は \(AppUpdater.installedVersion)（ビルド \(AppUpdater.installedBuild)）です。")
            }
            if let detail = message.detail, !detail.isEmpty {
                Text(detail).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            HStack {
                if !automaticallyChecks && (message.kind == .upToDate || message.kind == .error) {
                    Button("自動確認の設定…") {
                        session.acknowledge()
                        openSettings()
                    }
                    .buttonStyle(.link)
                }
                Spacer()
                Button("OK") { session.acknowledge() }.keyboardShortcut(.defaultAction)
            }
        }
    }

    private var title: LocalizedStringKey {
        switch message.kind {
        case .upToDate: "お使いのH3cAppは最新です"
        case .error: "アップデートを確認できませんでした"
        case .downloadFailed: "アップデートをダウンロードできませんでした"
        case .installFailed: "アップデートをインストールできませんでした"
        case .installed: "H3cAppを更新しました"
        case .unavailable: "このビルドではアップデートを確認できません"
        }
    }
}

/// 全体設定 > アップデート.
struct UpdateSettingsTab: View {
    @ObservedObject private var updater = AppUpdater.shared

    var body: some View {
        Form {
            Section("アップデート") {
                Toggle("アップデートを自動で確認", isOn: Binding(
                    get: { updater.automaticallyChecks },
                    set: { updater.setAutomaticallyChecks($0) }))
                    .disabled(!updater.isConfigured || updater.startError != nil)
                Text("オンにすると、H3cAppが定期的に新しいバージョンを確認します。インストールは毎回あなたが選びます。オフの間は、セキュリティ更新を含め、手動で確認できます。")
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                LabeledContent("このバージョン") {
                    Text("\(AppUpdater.installedVersion)（ビルド \(AppUpdater.installedBuild)）")
                        .textSelection(.enabled)
                }
                HStack {
                    Spacer()
                    Button("今すぐ確認…") { updater.checkForUpdates() }
                        .disabled(updater.isConfigured && updater.startError == nil && !updater.canCheckForUpdates)
                }
                if !updater.isConfigured {
                    Text("このビルドは開発用のため、アップデートを確認できません。")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
    }
}
