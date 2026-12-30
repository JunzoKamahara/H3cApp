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

    /// Only a weights file counts, not the folder or its config.json.
    func testATransformerFolderNeedsAWeightsFile() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("h3-weights-\(UUID().uuidString)").path
        defer { try? fm.removeItem(atPath: root) }
        let folder = root + "/Ref2VA/transformer"
        XCTAssertFalse(transformerFolderHasWeights(folder), "no folder")
        try fm.createDirectory(atPath: folder, withIntermediateDirectories: true)
        XCTAssertFalse(transformerFolderHasWeights(folder), "empty folder")
        try Data("{}".utf8).write(to: URL(fileURLWithPath: folder + "/config.json"))
        XCTAssertFalse(transformerFolderHasWeights(folder), "config.json only")
        fm.createFile(atPath: folder + "/model.gguf", contents: Data())
        XCTAssertFalse(transformerFolderHasWeights(folder), "empty model.gguf")
        try fm.removeItem(atPath: folder + "/model.gguf")
        try fm.createSymbolicLink(atPath: folder + "/model.gguf", withDestinationPath: root + "/missing.gguf")
        XCTAssertFalse(transformerFolderHasWeights(folder), "dangling link")
        fm.createFile(atPath: root + "/real.gguf", contents: Data([1, 2, 3]))
        try fm.removeItem(atPath: folder + "/model.gguf")
        try fm.createSymbolicLink(atPath: folder + "/model.gguf", withDestinationPath: root + "/real.gguf")
        XCTAssertTrue(transformerFolderHasWeights(folder), "link to a weights file")
        try fm.removeItem(atPath: folder + "/model.gguf")
        fm.createFile(atPath: folder + "/diffusion_pytorch_model-00001-of-00002.safetensors", contents: Data([1]))
        XCTAssertTrue(transformerFolderHasWeights(folder), "diffusers shard")
    }
}
