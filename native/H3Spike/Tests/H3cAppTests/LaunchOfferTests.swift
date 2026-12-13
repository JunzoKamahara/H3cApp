import XCTest
@testable import H3cApp

/// 制作設定ガイド at launch (spec §1, G1): opens by itself when nothing is
/// installed or the setting asks; a still-image model alone is left alone;
/// at most one thing opens by itself per launch.
@MainActor
final class LaunchOfferTests: XCTestCase {
    func testNothingInstalledOpensTheGuideToStartHere() {
        XCTAssertEqual(LaunchOffer.atFirstWindow(videoModels: 0, imageModels: 0, opensGuideAtLaunch: false), .guide(firstTime: true))
    }

    func testAStillImageModelAloneIsNotPressedForAVideoModel() {
        XCTAssertEqual(LaunchOffer.atFirstWindow(videoModels: 0, imageModels: 1, opensGuideAtLaunch: false), .none)
        XCTAssertFalse(LaunchOffer.offersDownloadWizard(videoModels: 0, engineFailed: true))
    }

    func testTheSettingOpensItEveryLaunch() {
        XCTAssertEqual(LaunchOffer.atFirstWindow(videoModels: 1, imageModels: 0, opensGuideAtLaunch: false), .none)
        XCTAssertEqual(LaunchOffer.atFirstWindow(videoModels: 1, imageModels: 0, opensGuideAtLaunch: true), .guide(firstTime: false))
    }

    func testOnlyTheFirstWindowAndOnlyOneOffer() {
        let offers = LaunchOffers()
        XCTAssertEqual(offers.firstWindow(videoModels: 0, imageModels: 0, opensGuideAtLaunch: false), .guide(firstTime: true))
        XCTAssertEqual(offers.firstWindow(videoModels: 0, imageModels: 0, opensGuideAtLaunch: false), .none)
        XCTAssertFalse(offers.downloadWizard(videoModels: 1, engineFailed: true))
    }

    func testABrokenRegisteredModelBringsTheWizardOnce() {
        let offers = LaunchOffers()
        XCTAssertEqual(offers.firstWindow(videoModels: 1, imageModels: 0, opensGuideAtLaunch: false), .none)
        XCTAssertTrue(offers.downloadWizard(videoModels: 1, engineFailed: true))
        XCTAssertFalse(offers.downloadWizard(videoModels: 1, engineFailed: true))
    }
}
