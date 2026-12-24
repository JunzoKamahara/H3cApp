import AppKit
import XCTest
@testable import H3cApp

/// 作業中の保護 (spec §6.4; AppWork.swift and the update window's
/// 保存して更新・再起動): an update installs only when nothing would be
/// interrupted and every project saved; until the app quits nothing new
/// starts, and anything that keeps it from quitting reopens it. The work
/// and the saves are stand-ins; Sparkle is not involved.
@MainActor
final class AppWorkTests: XCTestCase {
    private var running: [AppActivity] = []
    private var saveFailures: [String] = []
    private var saves = 0
    private var startsWorkWhenSaving = false
    private var replies: [UpdateChoice] = []

    override func setUp() {
        super.setUp()
        _ = NSApplication.shared
        running = []
        saveFailures = []
        saves = 0
        startsWorkWhenSaving = false
        replies = []
    }

    private func makeWork() -> AppWork {
        AppWork(sources: [{ [unowned self] in self.running }])
    }

    private func makeSession(_ work: AppWork) -> UpdateSession {
        UpdateSession(work: work) { [unowned self] in
            self.saves += 1
            if self.startsWorkWhenSaving { self.running = [AppActivity(kind: .projectFiles, place: "A")] }
            return self.saveFailures
        }
    }

    private func readyDecision() -> UpdateDecision {
        UpdateDecision(confirmsSkip: false) { [unowned self] in self.replies.append($0) }
    }

    private let generating = AppActivity(kind: .videoGeneration, place: "作品A")

    func testActivitiesAreListedOnceEach() {
        let work = AppWork(sources: [{ [self] in [generating] }, { [self] in [generating, AppActivity(kind: .download, place: nil)] }])
        XCTAssertEqual(work.activities(), [generating, AppActivity(kind: .download, place: nil)])
        XCTAssertTrue(work.isBusy)
        XCTAssertTrue(generating.label.contains("作品A"))
    }

    func testBusyDoesNotCloseOrSave() {
        let work = makeWork()
        running = [generating]
        XCTAssertEqual(work.closeForUpdate(save: { saves += 1; return [] }), .busy([generating]))
        XCTAssertFalse(work.isClosingForUpdate)
        XCTAssertEqual(saves, 0)
    }

    func testSaveFailureReopens() {
        let work = makeWork()
        XCTAssertEqual(work.closeForUpdate(save: { ["作品B"] }), .saveFailed(["作品B"]))
        XCTAssertFalse(work.isClosingForUpdate)
    }

    func testIdleClosesUntilReopened() {
        let work = makeWork()
        var closedWhileSaving = false
        XCTAssertEqual(work.closeForUpdate(save: { closedWhileSaving = work.isClosingForUpdate; return [] }), .ready)
        // Saving happens with the app already closed to new work.
        XCTAssertTrue(closedWhileSaving)
        XCTAssertTrue(work.isClosingForUpdate)
        work.reopen()
        XCTAssertFalse(work.isClosingForUpdate)
    }

    func testWorkStartedBySavingIsWaitedFor() {
        let work = makeWork()
        let outcome = work.closeForUpdate(save: { running = [generating]; return [] })
        XCTAssertEqual(outcome, .busy([generating]))
        XCTAssertFalse(work.isClosingForUpdate)
    }

    func testInstallWaitsForWorkThenInstallsOnce() {
        let work = makeWork()
        let session = makeSession(work)
        session.showReadyToInstall(readyDecision())
        running = [generating]
        session.installSafely()
        XCTAssertEqual(replies, [])
        XCTAssertEqual(saves, 0)
        XCTAssertNotNil(session.installProblem)
        XCTAssertFalse(work.isClosingForUpdate)

        running = []
        session.installSafely()
        XCTAssertEqual(replies, [.install])
        XCTAssertEqual(saves, 1)
        XCTAssertNil(session.installProblem)
        XCTAssertTrue(work.isClosingForUpdate)
        // A second press has nothing left to answer.
        session.installSafely()
        XCTAssertEqual(replies, [.install])
    }

    func testSaveFailureInstallsNothingAndSaysWhich() {
        let work = makeWork()
        let session = makeSession(work)
        session.showReadyToInstall(readyDecision())
        saveFailures = ["作品C"]
        session.installSafely()
        XCTAssertEqual(replies, [])
        XCTAssertTrue(session.installProblem?.contains("作品C") == true)
        XCTAssertFalse(work.isClosingForUpdate)
        // Later stays a later.
        session.act { $0.later() }
        XCTAssertEqual(replies, [.later])
    }

    func testDownloadingIsNotGuardedButInstallingADownloadedOfferIs() {
        let work = makeWork()
        let session = makeSession(work)
        running = [generating]
        func offer(downloaded: Bool) -> UpdateSession.Offer {
            UpdateSession.Offer(version: "0.99.1", build: "9002", notice: UpdateNotice(level: .normal, securitySummary: nil),
                                notes: nil, informationOnly: false, infoURL: nil, downloaded: downloaded,
                                decision: readyDecision())
        }
        session.showOffer(offer(downloaded: false), userInitiated: false)
        // 保存して更新・再起動 belongs to installing, not to 更新する.
        session.installSafely()
        XCTAssertEqual(replies, [])
        session.act { $0.install() }
        XCTAssertEqual(replies, [.install])

        replies = []
        session.showOffer(offer(downloaded: true), userInitiated: false)
        session.installSafely()
        XCTAssertEqual(replies, [])
        running = []
        session.installSafely()
        XCTAssertEqual(replies, [.install])
    }

    func testAnErrorAfterInstallingReopens() {
        let work = makeWork()
        let session = makeSession(work)
        session.showReadyToInstall(readyDecision())
        session.installSafely()
        XCTAssertTrue(work.isClosingForUpdate)
        session.showMessage(.error, detail: "x") {}
        XCTAssertFalse(work.isClosingForUpdate)

        session.showReadyToInstall(readyDecision())
        session.installSafely()
        XCTAssertTrue(work.isClosingForUpdate)
        session.end()
        XCTAssertFalse(work.isClosingForUpdate)
    }

    func testAppStillRunningReopensAndRetryChecksAgain() async throws {
        let work = makeWork()
        let session = makeSession(work)
        session.showReadyToInstall(readyDecision())
        session.installSafely()
        var retries = 0
        session.showInstalling(retry: { retries += 1 }, recheckAfter: 0.05)
        XCTAssertTrue(work.isClosingForUpdate)
        try await Task.sleep(nanoseconds: 300_000_000)
        XCTAssertTrue(session.stillRunning)
        XCTAssertFalse(work.isClosingForUpdate)

        running = [generating]
        session.retryInstall()
        XCTAssertEqual(retries, 0)
        XCTAssertFalse(work.isClosingForUpdate)

        running = []
        session.retryInstall()
        XCTAssertEqual(retries, 1)
        XCTAssertTrue(work.isClosingForUpdate)
        XCTAssertFalse(session.stillRunning)
    }

    func testQuittingWhileIdleDoesNotAsk() {
        var asked = 0
        let reply = QuitGuard.reply(work: makeWork()) { _ in asked += 1; return .stay }
        XCTAssertEqual(reply, .terminateNow)
        XCTAssertEqual(asked, 0)
    }

    func testQuittingWhileBusyAsksAndStayingIsTheSafeAnswer() {
        let work = makeWork()
        running = [generating]
        var shown: [AppActivity] = []
        XCTAssertEqual(QuitGuard.reply(work: work) { shown = $0; return .stay }, .terminateCancel)
        XCTAssertEqual(shown, [generating])
        XCTAssertEqual(QuitGuard.reply(work: work) { _ in .quit }, .terminateNow)
    }

    func testSIGTERMQuitsWithoutAsking() {
        let work = makeWork()
        running = [generating]
        var asked = 0
        XCTAssertEqual(QuitGuard.reply(work: work) { _ in asked += 1; return .stay }, .terminateCancel)
        work.quitOnSignal()
        XCTAssertEqual(QuitGuard.reply(work: work) { _ in asked += 1; return .stay }, .terminateNow)
        XCTAssertEqual(asked, 1)
    }

    func testTheUpdatesOwnQuitIsNotAsked() {
        let work = makeWork()
        XCTAssertEqual(work.closeForUpdate(save: { [] }), .ready)
        // Something the closed app could not refuse (it cannot start new
        // work, but say a download sheet's resumed one) does not hold the
        // update's quit.
        running = [AppActivity(kind: .download, place: nil)]
        var asked = 0
        XCTAssertEqual(QuitGuard.reply(work: work) { _ in asked += 1; return .stay }, .terminateNow)
        XCTAssertEqual(asked, 0)
    }

    func testAWindowWithNothingRunningListsNothingAndSavesWithoutAProject() {
        let model = GenerationViewModel()
        XCTAssertEqual(model.activities(), [])
        XCTAssertTrue(model.saveProjectForUpdate())
    }

    // MARK: Untitled projects through the update's quit (UpdateKeep)

    func testEveryWayBackToWorkUndoesTheKeeping() {
        var undone = 0
        let work = AppWork(sources: [{ [unowned self] in self.running }], onReopen: { undone += 1 })
        _ = work.closeForUpdate(save: { ["作品B"] })
        XCTAssertEqual(undone, 1)
        _ = work.closeForUpdate(save: { [unowned self] in self.running = [generating]; return [] })
        XCTAssertEqual(undone, 2)
        running = []
        XCTAssertEqual(work.closeForUpdate(save: { [] }), .ready)
        XCTAssertEqual(undone, 2)
        work.reopen()
        XCTAssertEqual(undone, 3)
    }

    private func entry(_ name: String, untitled: Bool = true, output: Bool = false, changed: Bool = false) -> UpdateKeep.Entry {
        UpdateKeep.Entry(url: URL(fileURLWithPath: "/p/" + name), untitled: untitled, hasOutput: output, changed: changed)
    }

    func testOnlyChangedUntitledProjectsWithoutOutputAreKept() {
        let plan = UpdateKeep.plan([entry("typed", changed: true), entry("blank"), entry("made", output: true, changed: true),
                                    entry("named", untitled: false, changed: true)])
        XCTAssertEqual(plan.keep.map(\.lastPathComponent), ["typed"])
        XCTAssertEqual(plan.reopen?.lastPathComponent, "typed")
    }

    func testTheFrontProjectThatStaysReopens() {
        // A blank untitled project in front goes; the next one reopens.
        XCTAssertEqual(UpdateKeep.plan([entry("blank"), entry("named", untitled: false)]).reopen?.lastPathComponent, "named")
        XCTAssertEqual(UpdateKeep.plan([entry("blank"), entry("made", output: true)]).reopen?.lastPathComponent, "made")
        XCTAssertNil(UpdateKeep.plan([entry("blank")]).reopen)
        XCTAssertTrue(UpdateKeep.plan([entry("blank")]).keep.isEmpty)
    }
}
