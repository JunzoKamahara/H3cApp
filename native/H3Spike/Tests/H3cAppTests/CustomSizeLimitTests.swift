import XCTest
@testable import H3cApp

final class CustomSizeLimitTests: XCTestCase {
    private let gib: UInt64 = 1 << 30

    private func limit(_ gb: UInt64, tensorOps: Bool, _ mode: ComputeMode) -> Int {
        SizeProfile.customLimit(physicalMemory: gb * gib, tensorOps: tensorOps, computeMode: mode)
    }

    func testTheLimitRisesToTheReleasedOneFrom64GBInEveryMode() {
        for tensorOps in [false, true] {
            for mode in ComputeMode.allCases {
                for gb: UInt64 in [64, 96, 128, 192, 512] {
                    XCTAssertEqual(limit(gb, tensorOps: tensorOps, mode), 768 * 1344, "\(gb) GB \(mode)")
                }
            }
        }
    }

    func testTheInt8CacheOnTensorOpsGetsTheReleasedLimitFrom24GB() {
        for gb: UInt64 in [24, 32, 36, 48] {
            XCTAssertEqual(limit(gb, tensorOps: true, .attentionCache), 768 * 1344, "\(gb) GB")
            // Resident and SSD streaming were not measured at 1344x768
            // below 64 GB (SSD streaming swapped there).
            XCTAssertEqual(limit(gb, tensorOps: true, .resident), 600_000, "\(gb) GB resident")
            XCTAssertEqual(limit(gb, tensorOps: true, .ssdStreaming), 600_000, "\(gb) GB SSD")
        }
        for gb: UInt64 in [8, 16] {
            XCTAssertEqual(limit(gb, tensorOps: true, .attentionCache), 600_000, "\(gb) GB")
        }
    }

    func testGPUsWithoutTensorOpsKeepTheStandardLimitBelow64GB() {
        for gb: UInt64 in [8, 16, 24, 32, 36, 48] {
            for mode in ComputeMode.allCases {
                XCTAssertEqual(limit(gb, tensorOps: false, mode), 600_000, "\(gb) GB \(mode)")
            }
        }
    }

    @MainActor
    func testTheFormsLimitFollowsTheEffectiveComputeMode() {
        let model = GenerationViewModel()
        let memory = ProcessInfo.processInfo.physicalMemory
        for mode in ComputeMode.allCases {
            model.computeMode = mode
            XCTAssertEqual(model.customMaxPixels,
                           SizeProfile.customLimit(physicalMemory: memory, tensorOps: model.supportsInt8Cache,
                                                   computeMode: model.effectiveComputeMode), "\(mode)")
        }
        // Below 64 GB, SSD streaming puts a native custom size over the limit.
        if Double(memory) / Double(gib) < SizeProfile.largeMemoryGiB {
            model.computeMode = .ssdStreaming
            XCTAssertEqual(model.customMaxPixels, 600_000)
            XCTAssertFalse(SizeProfile.custom(width: 1344, height: 768, upscaled: false)
                .isWithinCustomLimit(maxPixels: model.customMaxPixels))
        }
    }

    func testNativeCanvasesNeedTheLargeLimit() {
        let large = SizeProfile.releasedMaxPixels, standard = SizeProfile.standardCustomMaxPixels
        for (w, h) in [(1344, 768), (768, 1344), (1152, 896), (1280, 800)] as [(Int32, Int32)] {
            let profile = SizeProfile.custom(width: w, height: h, upscaled: false)
            XCTAssertTrue(SizeProfile.isWellFormedCustom(width: w, height: h, upscaled: false))
            XCTAssertTrue(profile.isWithinCustomLimit(maxPixels: large), "\(w)x\(h)")
            XCTAssertFalse(profile.isWithinCustomLimit(maxPixels: standard), "\(w)x\(h)")
        }
        // Past the released canvas even with 64 GB.
        for (w, h) in [(1344, 800), (1024, 1024)] as [(Int32, Int32)] {
            XCTAssertFalse(SizeProfile.custom(width: w, height: h, upscaled: false)
                .isWithinCustomLimit(maxPixels: large), "\(w)x\(h)")
        }
        // A 2x upscale from 1344x768 is generated at the native canvas.
        let upscaled = SizeProfile.custom(width: 2688, height: 1536, upscaled: true)
        XCTAssertEqual(upscaled.canvasLabel, "1344×768")
        XCTAssertTrue(upscaled.isWithinCustomLimit(maxPixels: large))
        XCTAssertFalse(upscaled.isWithinCustomLimit(maxPixels: standard))
        // Presets are never limited.
        XCTAssertTrue(SizeProfile.preset(.landscape, .large).isWithinCustomLimit(maxPixels: 1))
    }

    func testContinuingANativeVideoKeepsItsSizeWithTheLargeLimit() {
        let large = SizeProfile.matching(videoWidth: 1344, height: 768, maxPixels: SizeProfile.releasedMaxPixels)
        XCTAssertEqual(large.rawValue, "custom-1344x768")
        let standard = SizeProfile.matching(videoWidth: 1344, height: 768,
                                            maxPixels: SizeProfile.standardCustomMaxPixels)
        XCTAssertTrue(standard.upscaled)
        XCTAssertLessThanOrEqual(standard.ditPixels, SizeProfile.standardCustomMaxPixels)
        // 1080p: generated at half, the same either way.
        for limit in [SizeProfile.standardCustomMaxPixels, SizeProfile.releasedMaxPixels] {
            let hd = SizeProfile.matching(videoWidth: 1920, height: 1080, maxPixels: limit)
            XCTAssertTrue(hd.upscaled)
            XCTAssertLessThanOrEqual(hd.ditPixels, limit)
        }
    }

    func testRawValueRoundTripsANativeCustomSize() {
        let profile = SizeProfile.custom(width: 1344, height: 768, upscaled: false)
        XCTAssertEqual(SizeProfile(rawValue: profile.rawValue), profile)
    }
}
