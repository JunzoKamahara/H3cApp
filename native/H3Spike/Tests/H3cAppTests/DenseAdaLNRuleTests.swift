import XCTest
@testable import H3cApp

/// A dense AdaLN LoRA on a pruned transformer is refused before anything
/// runs unless H3_TIME_EMBEDDER names the time embedder, clip by clip.
final class DenseAdaLNRuleTests: XCTestCase {
    private var saved: [String: Any] = [:]
    private var root: URL!
    private static let keys = ["H3ModelLibrary.models", "H3ModelLibrary.activeModelID", "H3ModelLibrary.loras",
                               "H3ModelLibrary.lorasStepsMigrated", "H3ModelLibrary.lorasStackMigrated"]

    override func setUp() async throws {
        for key in Self.keys {
            saved[key] = UserDefaults.standard.object(forKey: key)
            UserDefaults.standard.removeObject(forKey: key)
        }
        for key in ["H3ModelLibrary.lorasStepsMigrated", "H3ModelLibrary.lorasStackMigrated"] {
            UserDefaults.standard.set(true, forKey: key)
        }
        root = FileManager.default.temporaryDirectory.appendingPathComponent("dense-adaln-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        for key in Self.keys {
            if let value = saved[key] { UserDefaults.standard.set(value, forKey: key) } else { UserDefaults.standard.removeObject(forKey: key) }
        }
        try? FileManager.default.removeItem(at: root)
    }

    func testOnlyAPrunedTransformerWithoutTheTimeEmbedderIsRefused() {
        let prunedRef2VA: (Bool) -> Bool = { $0 }   // FL2VA full, Ref2VA pruned
        XCTAssertNil(DenseAdaLNRule.refusedTransformer(denseAdapter: true, timeEmbedder: nil,
                                                       transformers: [false], curveForm: prunedRef2VA))
        XCTAssertEqual(DenseAdaLNRule.refusedTransformer(denseAdapter: true, timeEmbedder: nil,
                                                         transformers: [false, true, false], curveForm: prunedRef2VA), true)
        XCTAssertNil(DenseAdaLNRule.refusedTransformer(denseAdapter: true, timeEmbedder: "/te.safetensors",
                                                       transformers: [true], curveForm: prunedRef2VA))
        XCTAssertNil(DenseAdaLNRule.refusedTransformer(denseAdapter: false, timeEmbedder: nil,
                                                       transformers: [true], curveForm: prunedRef2VA))
    }

    /// As h3_lora.c: a strength of 0 or H3_LORA_NO_ADALN drops the dense
    /// factors, so nothing needs the time embedder; a negative strength
    /// still adds them.
    func testAStrengthOfZeroOrTheAdaLNSwitchAddsNoDenseFactors() {
        XCTAssertTrue(DenseAdaLNRule.addsDenseAdaLN(denseAdaLN: true, piH3: false, strength: 1, adaLNDisabled: false))
        XCTAssertTrue(DenseAdaLNRule.addsDenseAdaLN(denseAdaLN: true, piH3: false, strength: -0.5, adaLNDisabled: false))
        XCTAssertFalse(DenseAdaLNRule.addsDenseAdaLN(denseAdaLN: true, piH3: false, strength: 0, adaLNDisabled: false))
        XCTAssertFalse(DenseAdaLNRule.addsDenseAdaLN(denseAdaLN: true, piH3: false, strength: 1, adaLNDisabled: true))
        XCTAssertFalse(DenseAdaLNRule.addsDenseAdaLN(denseAdaLN: true, piH3: true, strength: 1, adaLNDisabled: false))
        XCTAssertFalse(DenseAdaLNRule.addsDenseAdaLN(denseAdaLN: false, piH3: false, strength: 1, adaLNDisabled: false))
    }

    @MainActor
    func testWithoutALoRAThereIsNothingToRefuse() {
        XCTAssertNil(GenerationViewModel().denseAdaLNProblem)
    }

    /// The API reads the headers of the LoRAs that are on before it
    /// answers, so what they refuse (the file check, dense AdaLN) is known
    /// to validate and generate, never found only after a 202. Without a
    /// model the engine is not ready, so this checks the read itself.
    @MainActor
    func testTheAPIReadsALoRAsHeaderBeforeItAnswers() async throws {
        let path = root.appendingPathComponent("broken.safetensors").path
        try Data("not a safetensors file".utf8).write(to: URL(fileURLWithPath: path))
        let cases: [(String, [String: Any])] = [
            ("/api/validate", ["prompt": "a", "loras": ["broken"]]),
            ("/api/draft", ["prompt": "a", "lora_name": "broken"]),
            ("/api/generate", ["prompt": "a", "loras": [["name": "broken", "strength": 1]]]),
            ("/api/generate", ["from_form": true])
        ]
        for (endpoint, json) in cases {
            let model = GenerationViewModel()
            let id = model.library.addLoRA(path: path, name: "broken")
            let entry = try XCTUnwrap(model.library.loras.first { $0.id == id })
            XCTAssertTrue(model.library.isLoRAInfoPending(entry), endpoint)
            if json["from_form"] != nil { model.library.setEnabledLoRAs([id]) }
            let body = try JSONSerialization.data(withJSONObject: json)
            let request = HTTPRequest(method: "POST", path: endpoint, query: [:], headers: [:], body: body)
            let response = await model.handleAPIRequest(request)
            XCTAssertEqual(response.status, endpoint == "/api/generate" ? 409 : 200, endpoint)
            XCTAssertFalse(model.library.isLoRAInfoPending(entry), endpoint)
            guard case .failure? = model.library.loraInfo(for: entry) else {
                return XCTFail("\(endpoint): the broken header should read as a failure")
            }
            model.library.removeLoRA(id: id)
        }
    }
}
