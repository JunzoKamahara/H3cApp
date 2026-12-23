import XCTest
import CH3
@testable import H3Engine
@testable import H3cApp

/// 参照を圧縮 (CodecOPSD.swift): the engine settings it sends, and how the
/// switch and what it left out are kept in projects (missing = off).
final class CodecOPSDTests: XCTestCase {
    private let draftJSON = """
    {"prompt": "p", "creationMethod": "image", "imageInputMode": "referenceImage",
     "references": [{"kind": "image", "path": "a.png"}], "sizeProfile": "landscape",
     "seconds": 5, "steps": 2, "denoiseReuse": 1, "computeMode": "attentionCache",
     "speedMode": "quality", "fastAttention": false, "ditLayers": 50,
     "seedFixed": true, "seed": "7", "loras": []}
    """

    func testEngineSettings() throws {
        var params = H3GenerationParams()
        XCTAssertNil(params.codecopsdConfig)
        params.codecopsd = true
        let config = try XCTUnwrap(params.codecopsdConfig)
        XCTAssertEqual(config.struct_size, UInt32(MemoryLayout<h3_codecopsd_config>.size))
        XCTAssertEqual(config.profile_version, H3CodecOPSDProfile.version)
        XCTAssertEqual(config.strength, 0)
        XCTAssertNil(config.adapter_path)
        XCTAssertEqual(config.mask_method, 1)
        XCTAssertEqual(config.prune_text_encoder, 1)
        // A light text encoder reads every vision token.
        params.textProjection = "qwen3vl-4b"
        XCTAssertEqual(params.codecopsdConfig?.prune_text_encoder, 0)
    }

    func testOlderDraftIsOff() throws {
        let draft = try JSONDecoder().decode(ProjectDraft.self, from: Data(draftJSON.utf8))
        XCTAssertNil(draft.codecopsd)
        var on = draft
        on.codecopsd = true
        let again = try JSONDecoder().decode(ProjectDraft.self, from: JSONEncoder().encode(on))
        XCTAssertEqual(again.codecopsd, true)
        // Off is left out, so a draft without it hashes as before.
        let encoded = String(decoding: try JSONEncoder().encode(draft), as: UTF8.self)
        XCTAssertFalse(encoded.contains("codecopsd"))
    }

    func testRunRoundTrips() throws {
        let run = H3CodecOPSDRun(profileVersion: 1, maskAlgorithm: "native-v1", textEncoderPruned: true,
                                 references: [.init(index: 0, ditTotal: 252, ditKept: 190),
                                              .init(index: 2, ditTotal: 9324, ditKept: 2797)],
                                 ditSequenceBefore: 21691, ditSequenceAfter: 14340,
                                 textRowsBefore: 1963, textRowsAfter: 1201)
        let decoded = try JSONDecoder().decode(H3CodecOPSDRun.self, from: JSONEncoder().encode(run))
        XCTAssertEqual(decoded, run)
        XCTAssertEqual(decoded.schemaVersion, 1)
        XCTAssertTrue(run.summary.contains("9,576"))
        XCTAssertTrue(run.summary.contains("2,987"))
        // Older records have no correction; one with it says so.
        XCTAssertNil(run.correctionStrength)
        XCTAssertNil(run.apiItem["correction"])
        var corrected = run
        corrected.correctionStrength = 1
        corrected = corrected.recordingCorrection
        XCTAssertEqual(corrected.correctionSHA256, CodecOPSDCorrectionRelease.sha256)
        XCTAssertTrue(corrected.summary.contains("参照補正"))
        XCTAssertNotNil(corrected.apiItem["correction"])
        let back = try JSONDecoder().decode(H3CodecOPSDRun.self, from: JSONEncoder().encode(corrected))
        XCTAssertEqual(back, corrected)
    }

    func testRefusalsHaveMessages() {
        let all: [CodecOPSDBlock] = [.notReferences, .refmod, .noVisualReference, .hyperflow, .continuation,
                                     .chained, .solAttention, .tokenReduction, .layerSkip, .pikaFlex]
        XCTAssertEqual(Set(all.map(\.apiMessage)).count, all.count)
        XCTAssertEqual(Set(all.map(\.label)).count, all.count)
    }
}
