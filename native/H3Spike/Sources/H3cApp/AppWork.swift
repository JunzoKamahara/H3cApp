import AppKit
import Combine
import Foundation
import os

// 作業中の保護 (docs/plans/CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md §6.4):
// what quitting the app would interrupt now, across every creation window,
// the primary model the local API uses, and the app-wide preparations. An
// update is installed (and the app restarted) only when nothing is listed,
// after the user's own 保存して更新・再起動; from that press until the app
// quits, nothing new starts, from the windows or the API.

/// One piece of work quitting would interrupt.
struct AppActivity: Hashable {
    enum Kind: Hashable {
        case videoGeneration, imageGeneration, joining, upscaling, cacheBuild, importingVideo,
             importingImages, exportingJoined, projectFiles, refMod, download, modelImport,
             textEncoder, imageModel, piH3, pikaFlex, codecopsdCorrection, guidePreparation
    }

    let kind: Kind
    /// The work it belongs to (a project or window name), when there is one.
    let place: String?

    var label: String {
        let what: String
        switch kind {
        case .videoGeneration: what = String(localized: "動画の生成")
        case .imageGeneration: what = String(localized: "画像の生成")
        case .joining: what = String(localized: "動画をつなぐ処理")
        case .upscaling: what = String(localized: "拡大")
        case .cacheBuild: what = String(localized: "int8キャッシュの作成")
        case .importingVideo: what = String(localized: "動画の取り込み")
        case .importingImages: what = String(localized: "画像の取り込み")
        case .exportingJoined: what = String(localized: "つないだ動画の書き出し")
        case .projectFiles: what = String(localized: "プロジェクトのファイルの保存・移動")
        case .refMod: what = String(localized: "RefModの作成")
        case .download: what = String(localized: "モデルのダウンロード")
        case .modelImport: what = String(localized: "モデルの取り込み")
        case .textEncoder: what = String(localized: "テキストエンコーダの準備")
        case .imageModel: what = String(localized: "画像モデルの準備")
        case .piH3: what = String(localized: "pi-H3の準備")
        case .pikaFlex: what = String(localized: "Pika-H3-Flexの準備")
        case .codecopsdCorrection: what = String(localized: "参照補正モデルの準備")
        case .guidePreparation: what = String(localized: "制作設定ガイドの準備")
        }
        guard let place, !place.isEmpty else { return what }
        return String(localized: "\(what)（\(place)）")
    }
}

@MainActor
final class AppWork: ObservableObject {
    static let shared = AppWork(sources: AppWork.liveSources,
                                onReopen: { ProjectStore.shared.dropKeptForUpdate() })

    /// From 保存して更新・再起動 until the app quits (or the update fails):
    /// nothing new starts.
    @Published private(set) var isClosingForUpdate = false

    /// SIGTERM came (`kill`, `pkill`, launchd): the app quits as the menu's
    /// quit does, without asking - a signal has nobody to answer.
    private(set) var isQuittingOnSignal = false

    func quitOnSignal() { isQuittingOnSignal = true }

    private let sources: [() -> [AppActivity]]
    /// Undoes what closing for the update set up (untitled projects kept
    /// for the relaunch: UpdateKeep).
    private let onReopen: () -> Void

    init(sources: [() -> [AppActivity]], onReopen: @escaping () -> Void = {}) {
        self.sources = sources
        self.onReopen = onReopen
    }

    /// What quitting would interrupt now, each piece once.
    func activities() -> [AppActivity] {
        var seen = Set<AppActivity>()
        return sources.flatMap { $0() }.filter { seen.insert($0).inserted }
    }

    var isBusy: Bool { !activities().isEmpty }

    /// Why nothing new can start now (the windows' forms, the API), or nil.
    static var closingMessage: String? {
        shared.isClosingForUpdate ? closingText : nil
    }

    nonisolated static var closingText: String {
        String(localized: "H3cAppを更新して再起動する準備をしています。再起動後に続けてください。")
    }

    enum CloseOutcome: Equatable {
        /// Saved and closed to new work: install now.
        case ready
        /// Something is running (it started meanwhile): wait for it.
        case busy([AppActivity])
        /// A project could not be saved: nothing was closed.
        case saveFailed([String])
    }

    /// 保存して更新・再起動: closes the app to new work, then saves every
    /// open project's draft. Anything running, or a save that fails,
    /// reopens it and says why.
    func closeForUpdate(save: () -> [String]) -> CloseOutcome {
        let running = activities()
        guard running.isEmpty else { return .busy(running) }
        isClosingForUpdate = true
        let failures = save()
        if !failures.isEmpty {
            reopen()
            return .saveFailed(failures)
        }
        // Saving may have started copying a reference into a project.
        let after = activities()
        guard after.isEmpty else {
            reopen()
            return .busy(after)
        }
        return .ready
    }

    /// The update did not quit the app (an error, a cancel, a quit that was
    /// refused): work goes on in this version.
    func reopen() {
        isClosingForUpdate = false
        onReopen()
    }

    // MARK: The app's own work

    static let liveSources: [() -> [AppActivity]] = [
        { AppModels.shared.allModels.flatMap { $0.activities() } },
        {
            // Images still being made by a model whose window closed.
            let known = Set(AppModels.shared.allModels.map(ObjectIdentifier.init))
            return GenerationViewModel.imageGenerators
                .filter { !known.contains($0.key) }
                .map { AppActivity(kind: .imageGeneration, place: $0.value.model) }
        },
        {
            var list: [AppActivity] = []
            if TextEncoderSetup.shared.isBusy { list.append(AppActivity(kind: .textEncoder, place: nil)) }
            for model in [H3ImageModel.h3, .ph3, .ph3LoRA] where H3ImageModelSetup.of(model).isBusy {
                list.append(AppActivity(kind: .imageModel, place: nil))
            }
            if PiH3Setup.shared.isBusy { list.append(AppActivity(kind: .piH3, place: nil)) }
            if PikaFlexSetup.shared.isBusy { list.append(AppActivity(kind: .pikaFlex, place: nil)) }
            if CodecOPSDCorrection.shared.isBusy { list.append(AppActivity(kind: .codecopsdCorrection, place: nil)) }
            if GuideVideoSetup.shared.isBusy { list.append(AppActivity(kind: .guidePreparation, place: nil)) }
            if ModelDownloader.anyDownloading { list.append(AppActivity(kind: .download, place: nil)) }
            if ModelImporter.anyRunning { list.append(AppActivity(kind: .modelImport, place: nil)) }
            return list
        },
    ]

    /// Every model's projects saved; the names of those that could not be.
    static func saveAllDrafts() -> [String] {
        let models = AppModels.shared.allModels
        let failed = models.compactMap { model in
            model.saveProjectForUpdate() ? nil : (model.project?.name ?? String(localized: "無題のプロジェクト"))
        }
        guard failed.isEmpty else { return failed }
        // Front window first; a model with no window (the API's) last.
        let order = NSApp.orderedWindows
        let ranked = models.sorted { a, b in
            let ia = AppModels.shared.window(of: a).flatMap { order.firstIndex(of: $0) } ?? Int.max
            let ib = AppModels.shared.window(of: b).flatMap { order.firstIndex(of: $0) } ?? Int.max
            return ia < ib
        }
        let plan = UpdateKeep.plan(ranked.compactMap(\.updateKeepEntry))
        ProjectStore.shared.keepForUpdate(plan.keep, reopen: plan.reopen)
        return []
    }
}

extension GenerationViewModel {
    /// What quitting would interrupt in this window (or the API's primary).
    func activities() -> [AppActivity] {
        let place = project?.name
        var list: [AppActivity] = []
        if isGenerating || isCancelling {
            list.append(AppActivity(kind: isGeneratingImage ? .imageGeneration : .videoGeneration, place: place))
        }
        if isJoiningChain { list.append(AppActivity(kind: .joining, place: place)) }
        if isUpscalingVideo { list.append(AppActivity(kind: .upscaling, place: place)) }
        if isBuildingCache { list.append(AppActivity(kind: .cacheBuild, place: place)) }
        if isImportingVideo { list.append(AppActivity(kind: .importingVideo, place: place)) }
        if isImportingImages { list.append(AppActivity(kind: .importingImages, place: place)) }
        if isExportingJoined { list.append(AppActivity(kind: .exportingJoined, place: place)) }
        if isMovingProjectFiles || referenceImportTask != nil || copyingUploads > 0 {
            list.append(AppActivity(kind: .projectFiles, place: place))
        }
        if refModExtraction != nil { list.append(AppActivity(kind: .refMod, place: place)) }
        return list
    }

    /// The open project's draft written now (whether or not it changed);
    /// false when it could not be. No project: nothing to write.
    func saveProjectForUpdate() -> Bool {
        guard project != nil else { return true }
        return saveProjectIfChanged(force: true, importingReferences: false)
    }
}

// MARK: Quitting while work runs

/// 作業中の保護 for a quit the user asks for (⌘Q, the menu, logging out):
/// while something is running, ask first; the safe answer is to keep the
/// app open. A quit an update asked for after 保存して更新・再起動 (the app
/// already closed to new work) goes ahead.
@MainActor
enum QuitGuard {
    enum Answer: Equatable { case quit, stay }

    private static let log = Logger(subsystem: Bundle.main.bundleIdentifier ?? "H3cApp", category: "work")

    static func reply(work: AppWork, ask: ([AppActivity]) -> Answer) -> NSApplication.TerminateReply {
        if work.isClosingForUpdate { return .terminateNow }
        let running = work.activities()
        guard !running.isEmpty else { return .terminateNow }
        if work.isQuittingOnSignal {
            log.notice("SIGTERM while running \(running.map(\.label).joined(separator: ", "), privacy: .public): quit")
            return .terminateNow
        }
        let answer = ask(running)
        log.notice("quit asked while running \(running.map(\.label).joined(separator: ", "), privacy: .public): \(answer == .quit ? "quit" : "stay", privacy: .public)")
        return answer == .quit ? .terminateNow : .terminateCancel
    }

    static func askWithAlert(_ running: [AppActivity]) -> Answer {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = String(localized: "作業中の処理があります")
        alert.informativeText = String(localized: "終了すると、次の処理が中断されます：\(ListFormatter.localizedString(byJoining: running.map(\.label)))。開いているプロジェクトは保存されます。")
        alert.addButton(withTitle: String(localized: "終了しない"))
        let quit = alert.addButton(withTitle: String(localized: "中断して終了"))
        quit.hasDestructiveAction = true
        NSApp.activate()
        return alert.runModal() == .alertSecondButtonReturn ? .quit : .stay
    }
}

final class H3cAppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        MainActor.assumeIsolated { QuitSignal.install() }
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated {
            QuitGuard.reply(work: AppWork.shared, ask: QuitGuard.askWithAlert)
        }
    }
}

/// SIGTERM ends the app the way the menu's quit does: open projects saved,
/// temporary previews deleted and the local API's token file removed (it
/// stayed behind when the signal simply killed the process). Running work
/// is interrupted without asking.
@MainActor
enum QuitSignal {
    private static var source: DispatchSourceSignal?

    static func install() {
        guard source == nil else { return }
        signal(SIGTERM, SIG_IGN)
        let watch = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        watch.setEventHandler {
            MainActor.assumeIsolated {
                AppWork.shared.quitOnSignal()
                NSApp.terminate(nil)
            }
        }
        watch.resume()
        source = watch
    }
}

/// 保存して更新・再起動 must not lose what was typed. An untitled project
/// with no video or image goes when its window closes or the app quits
/// (GenerationViewModel.closeProject); the update's quit is not one the user
/// chose, so an untitled project whose form changed since it was made or
/// opened is kept, and the front window's project reopens after the
/// relaunch.
enum UpdateKeep {
    struct Entry: Equatable {
        let url: URL
        let untitled: Bool
        let hasOutput: Bool
        /// The form differs from when the untitled project was made or
        /// opened.
        let changed: Bool

        /// Still there after the quit without being kept.
        var survives: Bool { !untitled || hasOutput }
        var needsKeeping: Bool { untitled && !hasOutput && changed }
    }

    /// - entries: the open projects, front window first.
    /// - Returns: the untitled projects to keep, and the project to reopen
    ///   at launch (the front one that will still be there).
    static func plan(_ entries: [Entry]) -> (keep: [URL], reopen: URL?) {
        let keep = entries.filter(\.needsKeeping).map(\.url)
        let reopen = entries.first { $0.survives || $0.needsKeeping }?.url
        return (keep, reopen)
    }
}

extension GenerationViewModel {
    /// This window's project as UpdateKeep sees it (nil: none open).
    var updateKeepEntry: UpdateKeep.Entry? {
        guard let project, let saved = lastSavedProjectFile else { return nil }
        let changed = untitledHeldInput
            || (untitledBaseline.map { $0.draft != saved.draft || $0.image != saved.imageDraft } ?? false)
        return UpdateKeep.Entry(url: project.url, untitled: project.untitled,
                                hasOutput: ProjectFiles.containsOutput(project.url), changed: changed)
    }
}
