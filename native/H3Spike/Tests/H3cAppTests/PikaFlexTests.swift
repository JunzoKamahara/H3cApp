import H3Engine
import XCTest
@testable import H3cApp

/// Pika-H3-Flex: telling the published files by SHA-256, the settings they
/// bring, and what is refused before a generation. The adapters are stood
/// in for by sparse files of their size; H3_PIKA_FLEX_ADAPTER names the real
/// FL2VA one (BF16) for the test that reads it.
@MainActor
final class PikaFlexTests: XCTestCase {
    private var root: URL!
    private var saved: [String: Any] = [:]
    private static let lorasKey = "H3ModelLibrary.loras"
    private static let keys = ["H3ModelLibrary.models", "H3ModelLibrary.activeModelID", lorasKey]

    override func setUp() async throws {
        for key in Self.keys {
            saved[key] = UserDefaults.standard.object(forKey: key)
            UserDefaults.standard.removeObject(forKey: key)
        }
        root = FileManager.default.temporaryDirectory.appendingPathComponent("pika-flex-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        for key in Self.keys {
            if let value = saved[key] { UserDefaults.standard.set(value, forKey: key) } else { UserDefaults.standard.removeObject(forKey: key) }
        }
        try? FileManager.default.removeItem(at: root)
    }

    /// A file of the release's size that takes no room on disk.
    private func sparseFile(_ name: String, bytes: Int64) throws -> String {
        let url = root.appendingPathComponent(name)
        FileManager.default.createFile(atPath: url.path, contents: nil)
        let handle = try FileHandle(forWritingTo: url)
        try handle.truncate(atOffset: UInt64(bytes))
        try handle.close()
        return url.path
    }

    /// An entry whose file was hashed as the release (or as `sha256`).
    private func entry(_ release: PikaFlexRelease, name: String, enabled: Bool = true, sha256: String? = nil) throws -> LoRAEntry {
        let path = try sparseFile(name, bytes: release.bytes)
        var entry = LoRAEntry(name: name, path: path, enabled: enabled)
        entry.sha256 = sha256 ?? release.sha256
        entry.sha256Bytes = release.bytes
        entry.sha256Stamp = try XCTUnwrap(LoRAFileStamp.of(path: path)).stamp
        entry.usePikaFlexSettings()
        return entry
    }

    private func store(_ entries: [LoRAEntry]) throws {
        UserDefaults.standard.set(try JSONEncoder().encode(entries), forKey: Self.lorasKey)
    }

    private func waitUntil(_ what: String, _ condition: () -> Bool) async throws {
        for _ in 0 ..< 600 {
            if condition() { return }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        XCTFail("timed out: \(what)")
    }

    // MARK: The published files

    func testTheFourPublishedFilesAreToldApart() {
        XCTAssertEqual(PikaFlexRelease.all.count, 4)
        XCTAssertEqual(Set(PikaFlexRelease.all.map(\.sha256)).count, 4)
        for release in PikaFlexRelease.all {
            XCTAssertEqual(release.sha256.count, 64)
            XCTAssertEqual(PikaFlexRelease.matching(sha256: release.sha256.uppercased()), release)
        }
        // Same size, another model: only the digest tells them apart.
        XCTAssertEqual(PikaFlexRelease.fl2vaBF16.bytes, PikaFlexRelease.ref2vaBF16.bytes)
        XCTAssertEqual(PikaFlexRelease.matching(sha256: PikaFlexRelease.ref2vaBF16.sha256)?.model, .ref2va)
        XCTAssertNil(PikaFlexRelease.matching(sha256: nil))
        XCTAssertNil(PikaFlexRelease.matching(sha256: String(repeating: "0", count: 64)))
    }

    func testTheDownloadIsThePinnedFL2VAFile() {
        let entry = PikaFlexRelease.download.entry
        XCTAssertEqual(PikaFlexRelease.download, .fl2vaBF16)
        XCTAssertEqual(entry.repo, "Pika-Labs/Pika-H3-Flex")
        XCTAssertEqual(entry.revision, PikaFlexRelease.revision)
        XCTAssertEqual(entry.path, "comfy/loras/pika_h3_flex_fl2va_comfy_bf16.safetensors")
        XCTAssertEqual(PikaFlexRelease.directory + "/" + entry.local, PikaFlexRelease.download.localPath)
        XCTAssertEqual(entry.sha256, PikaFlexRelease.download.sha256)
    }

    func testADownloadThatDoesNotMatchIsDeleted() async throws {
        let path = root.appendingPathComponent("wrong.safetensors").path
        try Data("not the adapter".utf8).write(to: URL(fileURLWithPath: path))
        do {
            try await PikaFlexSetup.verify(.download, file: path)
            XCTFail("accepted")
        } catch is PikaFlexSetup.Mismatch {}
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
    }

    // MARK: Identification

    func testAnIdentifiedFileBringsItsSettings() throws {
        try store([entry(.fl2vaBF16, name: "any name.safetensors")])
        let model = GenerationViewModel()
        XCTAssertEqual(model.pikaFlexAdapter?.file, .release(.fl2vaBF16))
        XCTAssertTrue(model.usesPikaFlex)
        XCTAssertEqual(model.effectiveSteps, 6)
        XCTAssertEqual(model.samplingSettings, .init(pikaFlex: true))
        XCTAssertNil(model.pikaFlexProblem)
        // The form keeps its speed and reuse; neither reaches the engine.
        model.speedMode = .fastest
        model.denoiseReuse = 2
        XCTAssertEqual(model.effectiveDenoiseReuse, 1)
        XCTAssertEqual(model.speedSettings.coreReuse, 1)
        XCTAssertFalse(model.speedSettings.tokenReduction)
        // Its strength and steps are not the user's to change.
        let id = try XCTUnwrap(model.library.loras.first?.id)
        model.library.setLoRAScale(id: id, scaleText: "0.5")
        model.library.setLoRARecommendedSteps(id: id, text: "8")
        XCTAssertEqual(model.library.loras.first?.strength, 1)
        XCTAssertEqual(model.library.loras.first?.recommendedSteps, 6)
        // Off again: the ordinary settings and step count.
        model.library.setLoRAEnabled(id: id, false)
        XCTAssertFalse(model.usesPikaFlex)
        XCTAssertEqual(model.samplingSettings, .init())
        XCTAssertEqual(model.steps, 20)
    }

    func testAnotherFileOfTheSameSizeStaysAnOrdinaryLoRA() async throws {
        let path = try sparseFile("ordinary.safetensors", bytes: PikaFlexRelease.fl2vaBF16.bytes)
        let model = GenerationViewModel()
        let id = model.library.addLoRA(path: path)
        model.library.setLoRAScale(id: id, scaleText: "0.5")
        model.library.setLoRAEnabled(id: id, true)
        // Held back only until the digest is in.
        XCTAssertEqual(model.pikaFlexAdapter?.file, .checking)
        XCTAssertNotNil(model.pikaFlexProblem)
        XCTAssertFalse(model.usesPikaFlex)
        try await waitUntil("the digest") { model.library.loras.first?.sha256 != nil }
        XCTAssertNil(model.pikaFlexAdapter)
        XCTAssertNil(model.pikaFlexProblem)
        XCTAssertEqual(model.library.loras.first?.strength, 0.5)
        XCTAssertNil(model.library.loras.first?.recommendedSteps)
    }

    func testAChangedFileIsCheckedAgain() async throws {
        let entry = try entry(.fl2vaBF16, name: "a.safetensors")
        try store([entry])
        let model = GenerationViewModel()
        XCTAssertTrue(model.usesPikaFlex)
        // Rewritten at the same size and path.
        try FileManager.default.removeItem(atPath: entry.path)
        _ = try sparseFile("a.safetensors", bytes: PikaFlexRelease.fl2vaBF16.bytes)
        XCTAssertEqual(model.pikaFlexAdapter?.file, .checking)
        XCTAssertFalse(model.usesPikaFlex)
        try await waitUntil("the new digest") { model.library.loras.first?.sha256 != entry.sha256 }
        XCTAssertNil(model.pikaFlexAdapter)
    }

    func testOtherLoRAsAreNeverHashed() throws {
        let path = root.appendingPathComponent("style.safetensors").path
        try Data("small".utf8).write(to: URL(fileURLWithPath: path))
        let library = ModelLibrary()
        library.addLoRA(path: path)
        XCTAssertEqual(library.pikaFlexFile(for: library.loras[0]), .no)
        XCTAssertNil(library.loras[0].sha256)
    }

    func testEntriesSavedBeforeStillDecode() throws {
        let old = #"[{"id":"\#(UUID().uuidString)","name":"a","path":"/a","scaleText":"0.7","sha256":"ab","sha256Bytes":3}]"#
        let entries = try JSONDecoder().decode([LoRAEntry].self, from: Data(old.utf8))
        XCTAssertNil(entries[0].sha256Stamp)
        XCTAssertEqual(entries[0].strength, 0.7, accuracy: 0.0001)
    }

    // MARK: What is refused

    func testContradictingFormsAreRefusedWithAReason() {
        func problem(_ change: (inout PikaFlexRules.Form) -> Void, file: PikaFlexFile = .release(.fl2vaBF16)) -> String? {
            var form = PikaFlexRules.Form()
            change(&form)
            return PikaFlexRules.problem(name: "pika", file: file, form: form)
        }
        XCTAssertNil(problem { _ in })
        XCTAssertNil(problem({ _ in }, file: .release(.fl2vaFP32)))
        XCTAssertNil(problem({ $0.steps = 20; $0.strength = 0.5 }, file: .no))
        for release in [PikaFlexRelease.ref2vaBF16, .ref2vaFP32] {
            XCTAssertTrue(problem({ _ in }, file: .release(release))?.contains("Ref2VA") ?? false)
        }
        let changes: [(inout PikaFlexRules.Form) -> Void] = [
            { $0.steps = 4 }, { $0.ditLayers = 45 }, { $0.strength = 0.9 }, { $0.otherLoRAs = ["style"] },
            { $0.usesReferences = true }, { $0.isChained = true }, { $0.continues = true }, { $0.forcedAudio = true },
        ]
        let reasons = changes.map { problem($0) }
        XCTAssertFalse(reasons.contains(nil))
        XCTAssertEqual(Set(reasons.compactMap { $0 }).count, changes.count, "each says its own reason")
    }

    func testTheFormsOwnInputsReachTheRules() throws {
        try store([entry(.fl2vaBF16, name: "pika.safetensors")])
        let model = GenerationViewModel()
        model.creationMethod = .image
        model.imageInputMode = .firstLastFrame
        (model.firstFramePath, model.lastFramePath) = ("/a.png", "/b.png")
        XCTAssertNil(model.pikaFlexProblem, "first and last frames are FL2VA's")
        model.imageInputMode = .referenceImage
        XCTAssertNotNil(model.pikaFlexProblem)
        model.creationMethod = .text
        XCTAssertNil(model.pikaFlexProblem)
        model.ditLayers = 45
        XCTAssertNotNil(model.pikaFlexProblem)
        model.ditLayers = 50
        model.steps = 20
        XCTAssertNotNil(model.pikaFlexProblem)
        model.steps = 6
        model.forcedAudioPath = "/a.wav"
        XCTAssertNotNil(model.pikaFlexProblem)
        model.forcedAudioPath = nil
        model.library.addLoRA(path: "/style.safetensors")
        model.library.setEnabledLoRAs(Set(model.library.loras.map(\.id)))
        XCTAssertNotNil(model.pikaFlexProblem)
    }

    // MARK: The API

    func testTheAPIRunsItBySelectionOnly() throws {
        try store([entry(.fl2vaBF16, name: "pika", enabled: false), entry(.ref2vaBF16, name: "pika-ref", enabled: false),
                   LoRAEntry(name: "style", path: "/style.safetensors")])
        let model = GenerationViewModel()
        func apply(_ body: [String: Any]) -> String? {
            var override = GenerationViewModel.SamplingOverride()
            guard let refusal = model.applyVideoGenerateBody(body.merging(["prompt": "a"]) { a, _ in a }, override: &override) else { return nil }
            XCTAssertEqual(refusal.status, 400)
            return String(decoding: refusal.body, as: UTF8.self)
        }
        XCTAssertNil(apply(["loras": ["pika"]]))
        XCTAssertTrue(model.usesPikaFlex)
        XCTAssertEqual(model.effectiveSteps, 6)
        XCTAssertNil(model.pikaFlexProblem)
        XCTAssertNil(apply(["loras": [["name": "pika", "strength": 1, "audio_shift": 3]], "steps": 6, "speed_mode": "quality", "reuse": 1]))
        XCTAssertNil(model.pikaFlexProblem)
        // The schedule alone cannot be asked for.
        XCTAssertNotNil(apply(["sampler": "pika-flex"]))
        XCTAssertNotNil(apply(["loras": [["name": "style", "sampler": "pika-flex"]]]))
        XCTAssertNotNil(apply(["loras": ["pika-ref"]]))
        let pika = ["loras": ["pika"]] as [String: Any]
        for (key, value) in ["steps": 8, "reuse": 2, "dit_layers": 45, "speed_mode": "fast", "sampler": "euler", "audio_shift": 2] as [String: Any] {
            XCTAssertNotNil(apply(pika.merging([key: value]) { $1 }), key)
        }
        XCTAssertNotNil(apply(["loras": [["name": "pika", "strength": 0.8]]]))
        XCTAssertNotNil(apply(["loras": ["pika", "style"]]))
        // A request without it is as before.
        XCTAssertNil(apply(["loras": ["style"], "sampler": "renoise"]))
        XCTAssertFalse(model.usesPikaFlex)
        XCTAssertNil(apply([:]))
        XCTAssertEqual(model.effectiveSteps, 20)
        XCTAssertEqual(model.samplingSettings, .init())
    }

    // MARK: Saving and restoring

    func testTheRecordedStepRuleComesBack() {
        typealias Settings = GenerationViewModel.SamplingSettings
        XCTAssertEqual(Settings(pikaFlex: true).recordName, "pika-flex")
        XCTAssertEqual(Settings(recordName: "pika-flex", audioShift: 0), Settings(pikaFlex: true))
        XCTAssertEqual(Settings(recordName: "renoise", audioShift: 2), Settings(renoise: true, audioShift: 2))
        XCTAssertEqual(Settings(recordName: nil, audioShift: 0), Settings())
        XCTAssertNil(Settings().recordName)
    }

    func testAPresetBringsItBack() throws {
        try store([entry(.fl2vaBF16, name: "pika.safetensors")])
        let model = GenerationViewModel()
        let preset = model.presetFromCurrentSettings()
        model.resetAdvancedSettings()
        XCTAssertFalse(model.usesPikaFlex)
        XCTAssertEqual(model.effectiveSteps, 20)
        model.applyPreset(preset)
        XCTAssertTrue(model.usesPikaFlex)
        XCTAssertEqual(model.effectiveSteps, 6)
        XCTAssertNil(model.pikaFlexProblem)
    }

    // MARK: The real file

    func testTheRealAdapterIsIdentifiedAndReadable() async throws {
        let path = ProcessInfo.processInfo.environment["H3_PIKA_FLEX_ADAPTER"]
        try XCTSkipIf(path == nil, "set H3_PIKA_FLEX_ADAPTER to pika_h3_flex_fl2va_comfy_bf16.safetensors")
        let model = GenerationViewModel()
        let library = model.library
        let id = library.addLoRA(path: path!)
        library.setLoRAScale(id: id, scaleText: "0.5")
        // Switched on before it is known: held back, then set up.
        library.setLoRAEnabled(id: id, true)
        XCTAssertNotNil(model.pikaFlexProblem)
        try await waitUntil("the digest") { library.loras.first?.sha256 != nil }
        XCTAssertEqual(model.effectiveSteps, 6)
        XCTAssertNil(model.pikaFlexProblem)
        XCTAssertEqual(library.pikaFlexFile(for: library.loras[0]), .release(.fl2vaBF16))
        XCTAssertEqual(library.loras[0].recommendedSteps, 6)
        let info = try H3LoRAInfo.inspect(path: path!)
        XCTAssertEqual(info.blocks, 50)
        XCTAssertEqual(info.unsupported, 0)
        XCTAssertEqual(info.piH3, .none)
        // The check after a download takes it, and leaves it in place.
        try await PikaFlexSetup.verify(.download, file: path!)
        XCTAssertTrue(FileManager.default.fileExists(atPath: path!))
    }

    /// The FP32 layout (fl2va/adapter.safetensors), from its header alone.
    func testTheFP32LayoutIsReadable() throws {
        let path = ProcessInfo.processInfo.environment["H3_PIKA_FLEX_FP32_HEADER"]
        try XCTSkipIf(path == nil, "set H3_PIKA_FLEX_FP32_HEADER to the start of fl2va/adapter.safetensors")
        let file = try sparseFile("fp32.safetensors", bytes: PikaFlexRelease.fl2vaFP32.bytes)
        let handle = try FileHandle(forWritingTo: URL(fileURLWithPath: file))
        try handle.write(contentsOf: Data(contentsOf: URL(fileURLWithPath: path!)))
        try handle.close()
        let info = try H3LoRAInfo.inspect(path: file)
        XCTAssertEqual(info.blocks, 50)
        XCTAssertEqual(info.unsupported, 0)
    }
}
