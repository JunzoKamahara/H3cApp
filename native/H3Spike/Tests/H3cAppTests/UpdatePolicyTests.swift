import XCTest
@testable import H3cApp

/// App updates (UpdatePolicy.swift): the level an offered build is shown
/// at, and the one reply per decision. The rows follow
/// docs/plans/SPARKLE_PHASE3_IMPLEMENTATION_TESTS.ja.md 2; the build
/// numbers are test values, not real releases.
final class UpdatePolicyTests: XCTestCase {
    private let summaries = "修正の影響"

    private func item(_ severity: String?, fixed: String? = nil, summary: String? = nil) -> [AnyHashable: Any] {
        var properties: [AnyHashable: Any] = ["sparkle:version": "x"]
        properties[UpdatePolicy.severityKey] = severity
        properties[UpdatePolicy.fixedInBuildKey] = fixed
        properties[UpdatePolicy.securitySummaryKey] = summary
        return properties
    }

    private func notice(_ installed: String, _ candidate: String, _ properties: [AnyHashable: Any]) -> UpdateNotice? {
        UpdatePolicy.notice(installedBuild: installed, candidateBuild: candidate, properties: properties)
    }

    func testSecurityRelease() {
        let result = notice("48", "49", item("security", fixed: "49", summary: summaries))
        XCTAssertEqual(result, UpdateNotice(level: .security, securitySummary: summaries))
        XCTAssertEqual(result?.confirmsSkip, true)
    }

    func testCumulativeBoundaryRaisesTheLevel() {
        let normal = item("normal", fixed: "49", summary: summaries)
        XCTAssertEqual(notice("48", "50", normal), UpdateNotice(level: .security, securitySummary: summaries))
        XCTAssertEqual(notice("49", "50", normal), UpdateNotice(level: .normal, securitySummary: nil))
        XCTAssertEqual(notice("49", "50", normal)?.confirmsSkip, false)

        let important = item("important", fixed: "49", summary: summaries)
        XCTAssertEqual(notice("48", "50", important)?.level, .security)
        XCTAssertEqual(notice("49", "50", important), UpdateNotice(level: .important, securitySummary: nil))
        XCTAssertEqual(notice("49", "50", important)?.confirmsSkip, false)
    }

    func testPlainNewBuild() {
        XCTAssertEqual(notice("50", "51", item("normal")), UpdateNotice(level: .normal, securitySummary: nil))
    }

    func testUnreadableMetadata() {
        for properties in [item(nil), item("unknown"), item("Security"), item(""),
                           item("normal", fixed: "abc"), item("normal", fixed: "051"),
                           item("normal", fixed: "-1"), item("normal", fixed: "51"),
                           item("normal", fixed: "18446744073709551616")] {
            let result = notice("48", "50", properties)
            XCTAssertEqual(result, .unreadable, "\(properties)")
            XCTAssertEqual(result?.confirmsSkip, true)
        }
        XCTAssertEqual(notice("48", "5.0", item("normal")), .unreadable)
        XCTAssertEqual(notice("dev", "50", item("normal")), .unreadable)
    }

    func testMissingSummaryUsesTheGenericText() {
        XCTAssertEqual(notice("48", "49", item("security", fixed: "49")),
                       UpdateNotice(level: .security, securitySummary: nil))
        XCTAssertEqual(notice("48", "49", item("security", fixed: "49", summary: "  ")),
                       UpdateNotice(level: .security, securitySummary: nil))
    }

    func testSameOrOlderBuildIsNotOffered() {
        XCTAssertNil(notice("50", "50", item("normal")))
        XCTAssertNil(notice("51", "50", item("security", fixed: "50", summary: summaries)))
    }

    func testBuildNumbers() {
        XCTAssertEqual(UpdatePolicy.buildNumber("0"), 0)
        XCTAssertEqual(UpdatePolicy.buildNumber("18446744073709551615"), UInt64.max)
        for raw in ["", "01", "+1", "-1", "2.0", "１２", " 1", "18446744073709551616"] {
            XCTAssertNil(UpdatePolicy.buildNumber(raw), raw)
        }
    }

    // MARK: - One reply per decision

    private func decision(confirmsSkip: Bool) -> (UpdateDecision, () -> [UpdateChoice]) {
        var replies: [UpdateChoice] = []
        let decision = UpdateDecision(confirmsSkip: confirmsSkip) { replies.append($0) }
        return (decision, { replies })
    }

    func testSkipAfterBackAndRetry() {
        let (decision, replies) = decision(confirmsSkip: true)
        XCTAssertTrue(decision.requestSkip())
        decision.cancelSkip()
        XCTAssertEqual(decision.phase, .offering)
        XCTAssertTrue(decision.requestSkip())
        decision.confirmSkip()
        decision.confirmSkip()  // a double click
        decision.later()
        decision.install()
        XCTAssertEqual(replies(), [.skip])
    }

    func testClosingTheQuestionIsLater() {
        let (decision, replies) = decision(confirmsSkip: true)
        decision.requestSkip()
        decision.cancelSkip()
        decision.later()
        XCTAssertEqual(replies(), [.later])

        let (closed, closedReplies) = self.decision(confirmsSkip: true)
        closed.requestSkip()
        closed.later()  // the window closed while asking
        closed.confirmSkip()
        XCTAssertEqual(closedReplies(), [.later])
    }

    func testNormalSkipIsImmediate() {
        let (decision, replies) = decision(confirmsSkip: false)
        XCTAssertFalse(decision.requestSkip())
        decision.confirmSkip()
        XCTAssertEqual(replies(), [.skip])
    }

    func testInstallWaitsWhileAsking() {
        let (decision, replies) = decision(confirmsSkip: true)
        decision.requestSkip()
        decision.install()
        XCTAssertEqual(replies(), [])
        decision.cancelSkip()
        decision.install()
        XCTAssertEqual(replies(), [.install])
    }

    func testAbandonedDecisionNeverReplies() {
        let (decision, replies) = decision(confirmsSkip: true)
        decision.abandon()
        decision.install()
        decision.later()
        XCTAssertEqual(replies(), [])
    }

    // UpdateFailure: Sparkle's codes as in SUErrors.h of 2.10.1.
    private func sparkle(_ code: Int, _ text: String = "x", under: NSError? = nil) -> NSError {
        var info: [String: Any] = [NSLocalizedDescriptionKey: text]
        if let under { info[NSUnderlyingErrorKey] = under }
        return NSError(domain: "SUSparkleErrorDomain", code: code, userInfo: info)
    }

    func testAFeedThatFailsItsSignatureGetsOurText() {
        let failure = UpdateFailure.of(sparkle(1000, "feed improperly signed"), feedSignatureText: "feed improperly signed")
        XCTAssertEqual(failure.phase, .check)
        XCTAssertNotNil(failure.text)
    }

    func testAnUnreadableFeedKeepsSparklesText() {
        XCTAssertEqual(UpdateFailure.of(sparkle(1000, "parse error"), feedSignatureText: "feed improperly signed"),
                       UpdateFailure(phase: .check, text: nil))
        XCTAssertEqual(UpdateFailure.of(sparkle(1000, "x"), feedSignatureText: nil).text, nil)
    }

    func testADownloadedUpdateThatFailsItsCheckIsAnInstallFailure() {
        // SPUInstallerDriver: SUInstallationError over the installer's error
        // over SUValidationError.
        let error = sparkle(4005, under: sparkle(4005, under: sparkle(3002)))
        let failure = UpdateFailure.of(error, feedSignatureText: "feed")
        XCTAssertEqual(failure.phase, .install)
        XCTAssertNotNil(failure.text)
        XCTAssertNotNil(UpdateFailure.of(sparkle(3001), feedSignatureText: nil).text)
    }

    func testOtherFailuresAreToldByTheirPhase() {
        XCTAssertEqual(UpdateFailure.of(sparkle(2001), feedSignatureText: nil, downloading: true),
                       UpdateFailure(phase: .download, text: nil))
        // SUAppcastDriver reports a feed it could not fetch as 2001 too.
        XCTAssertEqual(UpdateFailure.of(sparkle(2001), feedSignatureText: nil), UpdateFailure(phase: .check, text: nil))
        XCTAssertEqual(UpdateFailure.of(sparkle(4012), feedSignatureText: nil), UpdateFailure(phase: .install, text: nil))
        XCTAssertEqual(UpdateFailure.of(sparkle(3000), feedSignatureText: nil), UpdateFailure(phase: .install, text: nil))
        XCTAssertEqual(UpdateFailure.of(sparkle(4), feedSignatureText: nil), UpdateFailure(phase: .check, text: nil))
        let other = NSError(domain: NSURLErrorDomain, code: 3002)
        XCTAssertEqual(UpdateFailure.of(other, feedSignatureText: nil), UpdateFailure(phase: .check, text: nil))
    }

    func testSparklesTextKeepsWhatToDo() {
        // SPUBasicUpdateDriver: running from a disk image (1003).
        let error = NSError(domain: "SUSparkleErrorDomain", code: 1003, userInfo: [
            NSLocalizedDescriptionKey: "H3cApp can’t be updated because it was opened from a read-only or a temporary location.",
            NSLocalizedRecoverySuggestionErrorKey: "Use Finder to copy H3cApp to the Applications folder, relaunch it from there, and try again."])
        XCTAssertEqual(UpdateFailure.of(error, feedSignatureText: nil), UpdateFailure(phase: .check, text: nil))
        XCTAssertEqual(UpdateFailure.sparkleText(error),
                       "H3cApp can’t be updated because it was opened from a read-only or a temporary location.\nUse Finder to copy H3cApp to the Applications folder, relaunch it from there, and try again.")
        XCTAssertEqual(UpdateFailure.sparkleText(sparkle(2001, "x")), "x")
    }
}
