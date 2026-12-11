import XCTest
@testable import H3cApp

/// The table in docs/plans/CREATION_GUIDE_AND_SPARKLE_SPEC.ja.md 2.3.
final class CreationGuideTests: XCTestCase {
    private func mac(_ m5: Bool, _ gb: Int) -> MacProfile {
        MacProfile(chipName: m5 ? "Apple M5" : "Apple M2", hasTensorHardware: m5, memoryGB: gb)
    }
    private func gb(_ preset: CreationPreset, _ mac: MacProfile) -> Double {
        (Double(CreationPresetPlanner.plan(preset, on: mac).totalBytes) / 1e8).rounded() / 10
    }
    private func internalGB(_ preset: CreationPreset, _ mac: MacProfile) -> Double {
        (Double(CreationPresetPlanner.plan(preset, on: mac).internalBytes) / 1e8).rounded() / 10
    }

    func testDiskSpaceMatchesTheSpec() {
        XCTAssertEqual(gb(.easyStart, mac(true, 32)), 28.6)
        XCTAssertEqual(gb(.balance, mac(true, 48)), 45.5)
        XCTAssertEqual(gb(.quality, mac(true, 64)), 111.7)
        XCTAssertEqual(gb(.image, mac(true, 24)), 29.5)
        XCTAssertEqual(gb(.easyStart, mac(true, 24)), 47.9)
        XCTAssertEqual(internalGB(.easyStart, mac(true, 24)), 19.3)
        XCTAssertEqual(gb(.balance, mac(true, 24)), 64.8)
        XCTAssertEqual(gb(.quality, mac(true, 24)), 150.3)
        XCTAssertEqual(internalGB(.quality, mac(true, 24)), 38.6)
        XCTAssertEqual(gb(.easyStart, mac(true, 16)), 43.3)
        XCTAssertEqual(gb(.easyStart, mac(false, 32)), 28.6)
        XCTAssertEqual(gb(.easyStart, mac(false, 16)), 24.0)
        XCTAssertEqual(gb(.quality, mac(false, 128)), 111.7)
        XCTAssertEqual(internalGB(.quality, mac(false, 24)), 0)
    }

    func testWhatIsOffered() {
        for preset in CreationPreset.allCases {
            XCTAssertEqual(CreationPresetPlanner.plan(preset, on: mac(true, 8)).status, .notOffered)
            XCTAssertEqual(CreationPresetPlanner.plan(preset, on: mac(false, 8)).status, .notOffered)
        }
        XCTAssertEqual(CreationPresetPlanner.plan(.quality, on: mac(true, 16)).status, .notOffered)
        XCTAssertEqual(CreationPresetPlanner.plan(.quality, on: mac(false, 16)).status, .notOffered)
        XCTAssertEqual(CreationPresetPlanner.plan(.balance, on: mac(true, 24)).status, .checked)
        XCTAssertEqual(CreationPresetPlanner.plan(.quality, on: mac(true, 24)).status, .checked)
        XCTAssertEqual(CreationPresetPlanner.plan(.image, on: mac(true, 24)).status, .checked)
        // pi-H3 with a light encoder has not been run anywhere yet.
        XCTAssertEqual(CreationPresetPlanner.plan(.easyStart, on: mac(true, 32)).status, .unverified)
        XCTAssertEqual(CreationPresetPlanner.plan(.balance, on: mac(true, 16)).status, .unverified)
        XCTAssertEqual(CreationPresetPlanner.plan(.balance, on: mac(false, 64)).status, .unverified)
        XCTAssertEqual(CreationPresetPlanner.plan(.image, on: mac(false, 64)).status, .unverified)
    }

    func testDeviceAdjustments() {
        XCTAssertTrue(CreationPresetPlanner.plan(.easyStart, on: mac(true, 16)).settings.contains { $0.contains("2B") })
        XCTAssertTrue(CreationPresetPlanner.plan(.easyStart, on: mac(true, 24)).settings.contains { $0.contains("Sol-Attn") })
        XCTAssertFalse(CreationPresetPlanner.plan(.easyStart, on: mac(false, 24)).settings.contains { $0.contains("Sol-Attn") })
        XCTAssertTrue(CreationPresetPlanner.plan(.balance, on: mac(true, 32)).settings.contains { $0.contains("常駐（int8") })
        XCTAssertTrue(CreationPresetPlanner.plan(.balance, on: mac(false, 64)).settings.contains { $0.contains("BF16") })
        XCTAssertTrue(CreationPresetPlanner.plan(.balance, on: mac(false, 48)).settings.contains { $0.contains("SSD") })
    }
}
