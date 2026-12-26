import XCTest
import H3Engine
@testable import H3cApp

/// 常駐 (ModelResidency): selectable from 64 GB, and the prepared DiT of
/// the resident compute mode (47 GiB held) kept only from 96 GB.
final class ModelResidencyTests: XCTestCase {
    func testItCannotBeChosenBelow64GB() {
        for gb in [8.0, 16, 24, 32, 36, 48] {
            XCTAssertFalse(ModelResidency.isAvailable(physicalGiB: gb), "\(gb) GB")
            for mode in ComputeMode.allCases {
                XCTAssertEqual(ModelResidency.kept(enabled: true, computeMode: mode, physicalGiB: gb), .none,
                               "\(gb) GB \(mode): turned on elsewhere, it keeps nothing here")
            }
        }
        for gb in [64.0, 96, 128, 192] { XCTAssertTrue(ModelResidency.isAvailable(physicalGiB: gb), "\(gb) GB") }
    }

    func testOffKeepsNothing() {
        for mode in ComputeMode.allCases {
            XCTAssertEqual(ModelResidency.kept(enabled: false, computeMode: mode, physicalGiB: 128), .none)
        }
    }

    func testTheResidentComputeModeKeepsTheDiTFrom96GB() {
        XCTAssertEqual(ModelResidency.kept(enabled: true, computeMode: .resident, physicalGiB: 64), .decoder)
        XCTAssertEqual(ModelResidency.kept(enabled: true, computeMode: .resident, physicalGiB: 96), .ditAndDecoder)
        for mode in [ComputeMode.ssdStreaming, .attentionCache] {
            XCTAssertEqual(ModelResidency.kept(enabled: true, computeMode: mode, physicalGiB: 64), .ditAndDecoder, "\(mode)")
        }
    }

    @MainActor func testTheAPIShowsWhatIsKept() {
        let small = GenerationViewModel.residencyJSON(enabled: true, computeMode: .ssdStreaming, physicalGiB: 24)
        XCTAssertEqual(small["available"] as? Bool, false)
        XCTAssertEqual(small["enabled"] as? Bool, false)
        XCTAssertEqual(small["keeps"] as? String, "nothing")
        let large = GenerationViewModel.residencyJSON(enabled: true, computeMode: .ssdStreaming, physicalGiB: 128)
        XCTAssertEqual(large["enabled"] as? Bool, true)
        XCTAssertEqual(large["keeps"] as? String, "prepared_dit and video_decoder")
        let middle = GenerationViewModel.residencyJSON(enabled: true, computeMode: .resident, physicalGiB: 64)
        XCTAssertEqual(middle["keeps"] as? String, "video_decoder")
    }
}
