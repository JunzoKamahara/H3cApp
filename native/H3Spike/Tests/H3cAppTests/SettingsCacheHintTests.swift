import XCTest
@testable import H3cApp

/// 詳細設定's int8 cache hints: with no model chosen there is nothing to
/// build or stream from, so the form says to choose a model.
final class SettingsCacheHintTests: XCTestCase {
    @MainActor
    func testWithNoModelThereIsNoCacheToBuildOrStream() throws {
        let model = GenerationViewModel()
        guard model.library.activeModel == nil else {
            throw XCTSkip("this test home has a model registered")
        }
        XCTAssertFalse(model.hasActiveModel)
        XCTAssertEqual(model.currentAttentionCachePath, "")
        XCTAssertNil(model.int8StreamSource(usesReferences: false))
        XCTAssertNil(model.int8StreamSource(usesReferences: true))
        model.computeMode = .attentionCache
        XCTAssertFalse(model.currentUsesGGUFInt8Stream)
    }
}
