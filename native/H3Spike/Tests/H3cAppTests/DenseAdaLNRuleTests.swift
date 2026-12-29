import XCTest
@testable import H3cApp

/// A dense AdaLN LoRA on a pruned transformer is refused before anything
/// runs unless H3_TIME_EMBEDDER names the time embedder, clip by clip.
final class DenseAdaLNRuleTests: XCTestCase {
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

    @MainActor
    func testWithoutALoRAThereIsNothingToRefuse() {
        XCTAssertNil(GenerationViewModel().denseAdaLNProblem)
    }
}
