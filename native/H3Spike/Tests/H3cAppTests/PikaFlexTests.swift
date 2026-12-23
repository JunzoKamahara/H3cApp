import H3Engine
import XCTest
@testable import H3cApp

/// Pika-H3-Flex: telling the published files by SHA-256, the settings they
/// bring, and what is refused before a generation. The adapters are stood
/// in for by sparse files of their size; H3_PIKA_FLEX_ADAPTER and
/// H3_PIKA_FLEX_REF2VA_ADAPTER name the real BF16 ones for the tests that
/// read them.
@MainActor
final class PikaFlexTests: XCTestCase {
    private var root: URL!
    private var saved: [String: Any] = [:]
    private static let lorasKey = "H3ModelLibrary.loras"
    private static let keys = ["H3ModelLibrary.models", "H3ModelLibrary.activeModelID", lorasKey,
                               "h3c-app.codecopsdCorrection"]

    override func setUp() async throws {
        for key in Self.keys {
            saved[key] = UserDefaults.standard.object(forKey: key)
            UserDefaults.standard.removeObject(forKey: key)
        }
        // As after a first launch: without these, the first library made
        // takes the entries for ones from before the stack and turns them off.
        for key in ["H3ModelLibrary.lorasStepsMigrated", "H3ModelLibrary.lorasStackMigrated"] {
            UserDefaults.standard.set(true, forKey: key)
        }
        root = FileManager.default.temporaryDirectory.appendingPathComponent("pika-flex-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        CodecOPSDCorrection.shared.useRegistration(path: nil, verifiedStamp: nil)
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

    func testEachUseDownloadsItsOwnPinnedFile() {
        XCTAssertEqual(PikaFlexRelease.download(.fl2va), .fl2vaBF16)
        XCTAssertEqual(PikaFlexRelease.download(.ref2va), .ref2vaBF16)
        for model in [PikaFlexRelease.Model.fl2va, .ref2va] {
            let release = PikaFlexRelease.download(model)
            XCTAssertEqual(release.entry.repo, "Pika-Labs/Pika-H3-Flex")
            XCTAssertEqual(release.entry.revision, PikaFlexRelease.revision)
            XCTAssertEqual(release.entry.path, "comfy/loras/pika_h3_flex_\(model.rawValue)_comfy_bf16.safetensors")
            XCTAssertEqual(PikaFlexRelease.directory + "/" + release.entry.local, release.localPath)
            XCTAssertEqual(release.entry.sha256, release.sha256)
        }
    }

    func testADownloadThatDoesNotMatchIsDeleted() async throws {
        let path = root.appendingPathComponent("wrong.safetensors").path
        try Data("not the adapter".utf8).write(to: URL(fileURLWithPath: path))
        do {
            try await PikaFlexSetup.verify(.ref2vaBF16, file: path)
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
        let changes: [(inout PikaFlexRules.Form) -> Void] = [
            { $0.steps = 4 }, { $0.ditLayers = 45 }, { $0.strength = 0.9 }, { $0.otherLoRAs = ["style"] },
            { $0.references = [.image] }, { $0.references = [.image]; $0.counterpart = "pika-ref" }, { $0.isChained = true }, { $0.continues = true }, { $0.forcedAudio = true },
        ]
        let reasons = changes.map { problem($0) }
        XCTAssertFalse(reasons.contains(nil))
        XCTAssertEqual(Set(reasons.compactMap { $0 }).count, changes.count, "each says its own reason")
    }

    func testTheRef2VAAdapterTakesOneToNinePictures() {
        func problem(_ references: [H3ReferenceKind]?, _ file: PikaFlexRelease = .ref2vaBF16, counterpart: String? = nil,
                     _ change: (inout PikaFlexRules.Form) -> Void = { _ in }) -> String? {
            var form = PikaFlexRules.Form()
            (form.references, form.counterpart) = (references, counterpart)
            change(&form)
            return PikaFlexRules.problem(name: "pika-ref", file: .release(file), form: form)
        }
        for file in [PikaFlexRelease.ref2vaBF16, .ref2vaFP32] {
            for count in 1...9 {
                XCTAssertNil(problem(Array(repeating: .image, count: count), file), "\(count)")
            }
            let tooMany = problem(Array(repeating: .image, count: 10), file)
            XCTAssertTrue(tooMany?.contains("9") ?? false, "says how many it takes")
        }
        XCTAssertNotNil(problem([]))
        XCTAssertNotNil(problem(nil))
        for kind in [H3ReferenceKind.videoAudio, .refmod] {
            XCTAssertNotNil(problem([.image, kind]), "\(kind)")
            XCTAssertNotNil(problem(Array(repeating: .image, count: 8) + [kind]), "\(kind), last of nine")
        }
        // Videos count apart from the pictures.
        let videos = { (count: Int) in Array(repeating: H3ReferenceKind.video, count: count) }
        for count in 1...3 {
            XCTAssertNil(problem(videos(count)))
            XCTAssertNil(problem(Array(repeating: .image, count: 9) + videos(count)))
        }
        XCTAssertTrue(problem(videos(4))?.contains("3") ?? false)
        for (seconds, runs) in [([2.0], true), ([1.9], false), ([15.04], true), ([15.2], false), ([5, 5, 5], true),
                                ([8, 8], false), ([3, 1], false), ([], true)] as [([Double], Bool)] {
            XCTAssertEqual(problem(videos(max(seconds.count, 1))) { $0.videoSeconds = seconds } == nil, runs, "\(seconds)")
        }
        // Sounds go with a picture or a video: three with the videos' own,
        // each and together as long as the videos, twelve files in all.
        let sounds = { (count: Int) in Array(repeating: H3ReferenceKind.audio, count: count) }
        XCTAssertNotNil(problem(sounds(1)))
        for count in 1...4 {
            XCTAssertEqual(problem([.image] + sounds(count)) == nil, count <= 3, "\(count)")
            XCTAssertEqual(problem([.video] + sounds(count)) { $0.videoSounds = 1 } == nil, count <= 2, "\(count)")
        }
        for (seconds, runs) in [([2.0], true), ([1.9], false), ([15.04], true), ([15.2], false), ([8, 8], false)] as [([Double], Bool)] {
            XCTAssertEqual(problem([.image] + sounds(seconds.count)) { $0.soundSeconds = seconds } == nil, runs, "\(seconds)")
        }
        XCTAssertNil(problem([.image] + sounds(1)) { $0.usedSoundSeconds = 15 })
        XCTAssertNotNil(problem([.image] + sounds(1)) { $0.usedSoundSeconds = 15.2 })
        XCTAssertNil(problem(Array(repeating: .image, count: 9) + sounds(3)))
        XCTAssertTrue(problem(Array(repeating: .image, count: 9) + videos(1) + sounds(3))?.contains("12") ?? false)
        // The adapter to choose instead is named when it is registered.
        XCTAssertTrue(problem(nil, counterpart: "the other")?.contains("the other") ?? false)
        XCTAssertTrue(problem([.image], .fl2vaBF16, counterpart: "the other")?.contains("the other") ?? false)
        // The rest is held to as for FL2VA.
        XCTAssertNotNil(problem([.image]) { $0.modelHasReferences = false })
        XCTAssertNotNil(problem([.image]) { $0.steps = 20 })
        XCTAssertNotNil(problem([.image]) { $0.strength = 0.5 })
        XCTAssertNotNil(problem([.image]) { $0.isChained = true })
        XCTAssertNotNil(problem([.image]) { $0.otherLoRAs = ["style"] })
    }

    func testTheAdapterFollowsWhatTheFormUses() throws {
        try store([entry(.fl2vaBF16, name: "pika.safetensors"), entry(.ref2vaBF16, name: "pika-ref.safetensors", enabled: false)])
        let model = GenerationViewModel()
        let ids = model.library.loras.map(\.id)
        model.creationMethod = .image
        model.imageInputMode = .referenceImage
        model.referenceImages = [.init(path: "/person.png"), .init(path: "/room.png")]
        XCTAssertTrue(model.pikaFlexProblem?.contains("pika-ref") ?? false, "names the registered one")
        model.library.setEnabledLoRAs([ids[1]])
        XCTAssertTrue(model.usesPikaFlex)
        XCTAssertEqual(model.effectiveSteps, 6)
        XCTAssertEqual(model.samplingSettings, .init(pikaFlex: true))
        XCTAssertNil(model.pikaFlexProblem)
        // 参照を圧縮 chosen for plain H3 does not turn it on under Pika,
        // which has a switch of its own.
        model.compressReferences = true
        XCTAssertFalse(model.useCodecOPSD)
        XCTAssertNil(model.codecopsdBlock)
        model.codecopsdChoice = true
        XCTAssertTrue(model.compressPikaReferences)
        XCTAssertTrue(model.useCodecOPSD)
        // References left in the form do not count while it makes text to video.
        model.creationMethod = .text
        XCTAssertNotNil(model.pikaFlexProblem)
        model.creationMethod = .image
        model.imageInputMode = .firstLastFrame
        model.firstFramePath = "/a.png"
        XCTAssertNotNil(model.pikaFlexProblem)
        model.library.setEnabledLoRAs([ids[0]])
        XCTAssertNil(model.pikaFlexProblem)
        XCTAssertFalse(model.useCodecOPSD)
    }

    /// 参照補正: offered under Pika's Ref2VA with compression on, off again
    /// with it, never run without its checked file, and kept in drafts and
    /// records apart from the plain H3 switch.
    func testReferenceCorrection() throws {
        try store([entry(.ref2vaBF16, name: "pika-ref.safetensors")])
        let model = GenerationViewModel()
        model.creationMethod = .image
        model.imageInputMode = .referenceImage
        model.referenceImages = [.init(path: "/person.png"), .init(path: "/room.png")]
        XCTAssertTrue(model.usesPikaFlex)
        XCTAssertFalse(model.codecopsdCorrectionOffered)
        model.codecopsdChoice = true
        XCTAssertTrue(model.codecopsdCorrectionOffered)
        XCTAssertFalse(model.useCodecOPSDCorrection, "off by default")
        model.correctReferences = true
        XCTAssertTrue(model.useCodecOPSDCorrection)
        // No file: the generation is held back, never run without it.
        XCTAssertNil(model.codecopsdCorrectionPath)
        XCTAssertEqual(model.codecopsdCorrectionProblem, CodecOPSDCorrectionState.none.problem)
        // A file of its size, checked: it runs that file.
        let file = try sparseFile("codecopsd.safetensors", bytes: CodecOPSDCorrectionRelease.bytes)
        XCTAssertTrue(CodecOPSDCorrectionRelease.mayBe(path: file), "refused as a LoRA of the list")
        let stamp = try XCTUnwrap(LoRAFileStamp.of(path: file)).stamp
        CodecOPSDCorrection.shared.useRegistration(path: file, verifiedStamp: stamp)
        XCTAssertEqual(CodecOPSDCorrection.shared.state, .ready(file))
        XCTAssertEqual(model.codecopsdCorrectionPath, file)
        XCTAssertNil(model.codecopsdCorrectionProblem)
        // Drafts: both switches and the correction, read back.
        let draft = model.currentDraft()
        XCTAssertEqual(draft.codecopsdPika, true)
        XCTAssertEqual(draft.codecopsdCorrection, true)
        XCTAssertNil(draft.codecopsd)
        let decoded = try JSONDecoder().decode(ProjectDraft.self, from: JSONEncoder().encode(draft))
        XCTAssertEqual(decoded.codecopsdPika, true)
        XCTAssertEqual(decoded.codecopsdCorrection, true)
        // Turning compression off turns the correction off.
        model.codecopsdChoice = false
        XCTAssertFalse(model.correctReferences)
        XCTAssertFalse(model.useCodecOPSDCorrection)
        // An older draft (only the plain H3 switch) starts Pika without it.
        var old = draft
        (old.codecopsd, old.codecopsdPika, old.codecopsdCorrection) = (true, nil, nil)
        model.applyDraft(old, projectURL: nil)
        XCTAssertTrue(model.compressReferences)
        XCTAssertFalse(model.useCodecOPSD)
        model.applyDraft(draft, projectURL: nil)
        XCTAssertTrue(model.useCodecOPSDCorrection)
        // A file changed in size, or gone: named, and held back.
        let handle = try FileHandle(forWritingTo: URL(fileURLWithPath: file))
        try handle.truncate(atOffset: 1024)
        try handle.close()
        XCTAssertEqual(CodecOPSDCorrection.shared.state, .mismatch(file))
        XCTAssertNotNil(model.codecopsdCorrectionProblem)
        try FileManager.default.removeItem(atPath: file)
        XCTAssertEqual(CodecOPSDCorrection.shared.state, .missing(file))
        XCTAssertTrue(model.codecopsdCorrectionProblem?.contains(file) ?? false)
        // The API: 409 without the file, accepted with it.
        let picture = root.appendingPathComponent("1.png").path
        FileManager.default.createFile(atPath: picture, contents: Data([0]))
        let body: [String: Any] = ["prompt": "a", "loras": ["pika-ref.safetensors"], "reference_paths": [picture],
                                   "codecopsd": true, "codecopsd_correction": true]
        var override = GenerationViewModel.SamplingOverride()
        let refused = model.applyVideoGenerateBody(body, override: &override)
        XCTAssertEqual(refused?.status, 409, refused.map { String(decoding: $0.body, as: UTF8.self) } ?? "")
        let again = try sparseFile("again.safetensors", bytes: CodecOPSDCorrectionRelease.bytes)
        CodecOPSDCorrection.shared.useRegistration(path: again, verifiedStamp: try XCTUnwrap(LoRAFileStamp.of(path: again)).stamp)
        XCTAssertNil(model.applyVideoGenerateBody(body, override: &override))
        XCTAssertTrue(model.useCodecOPSDCorrection)
        XCTAssertEqual(model.codecopsdCorrectionPath, again)
        // With the fast attention path, where this Mac has it: refused.
        if model.fastAttentionAvailable {
            model.fastAttention = true
            XCTAssertNotNil(model.codecopsdCorrectionUnavailableReason)
            XCTAssertFalse(model.useCodecOPSDCorrection)
            XCTAssertEqual(model.applyVideoGenerateBody(body.merging(["fast_attention": true]) { $1 },
                                                        override: &override)?.status, 400)
        }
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
        // The Ref2VA one with pictures, in their order; without any (a
        // mistyped key) it is held back.
        let (one, two) = (root.appendingPathComponent("1.png").path, root.appendingPathComponent("2.png").path)
        for path in [one, two] { FileManager.default.createFile(atPath: path, contents: Data([0])) }
        XCTAssertNil(apply(["loras": ["pika-ref"], "reference_paths": [two, one]]))
        XCTAssertNil(model.pikaFlexProblem)
        XCTAssertTrue(model.usesPikaFlex)
        XCTAssertEqual(model.effectiveSteps, 6)
        XCTAssertEqual(model.referenceImages.map(\.path), [two, one])
        // Nine, in their order; a tenth holds the request back.
        let ten = (1...10).map { root.appendingPathComponent("p\($0).png").path }
        for path in ten { FileManager.default.createFile(atPath: path, contents: Data([0])) }
        let nine = Array(ten[..<9].reversed())
        XCTAssertNil(apply(["loras": ["pika-ref"], "reference_paths": nine]))
        XCTAssertNil(model.pikaFlexProblem)
        XCTAssertEqual(model.referenceImages.map(\.path), nine)
        if apply(["loras": ["pika-ref"], "reference_paths": ten]) == nil {
            XCTAssertNotNil(model.pikaFlexProblem)
        }
        // A video beside a picture; its sound stays out unless asked for.
        let clip = root.appendingPathComponent("clip.mp4").path
        FileManager.default.createFile(atPath: clip, contents: Data([0]))
        XCTAssertNil(apply(["loras": ["pika-ref"], "reference_paths": [one, clip]]))
        XCTAssertNil(model.pikaFlexProblem)
        XCTAssertEqual(model.referenceImages.map(\.kind), [.image, .video])
        XCTAssertFalse(model.referenceImages.contains { $0.includeEmbeddedAudio || $0.audioPath != nil })
        let wave = root.appendingPathComponent("voice.wav").path
        FileManager.default.createFile(atPath: wave, contents: Data([0]))
        XCTAssertNil(apply(["loras": ["pika-ref"], "reference_paths": [one, ["path": clip, "sound": true], wave]]))
        XCTAssertNil(model.pikaFlexProblem)
        XCTAssertEqual(model.referenceImages.map(\.kind), [.image, .video, .audio])
        XCTAssertEqual(model.referenceImages.map(\.includeEmbeddedAudio), [false, true, false])
        XCTAssertTrue(model.referenceSoundProblem?.contains("clip.mp4") ?? false, "the file has no sound")
        // Kept in a project, and read back; absent where it is off.
        let kept = model.referenceImages.map { ProjectDraft.Reference($0) }
        XCTAssertEqual(kept.map(\.sound), [nil, true, nil])
        XCTAssertEqual(kept.compactMap { $0.input()?.includeEmbeddedAudio }, [false, true, false])
        model.setReferenceSound(id: model.referenceImages[1].id, false)
        XCTAssertNil(model.referenceSoundProblem)
        for bad in [["path": one, "sound": true], ["path": clip, "sound": 1], ["path": clip, "sound": "yes"]] as [[String: Any]] {
            XCTAssertNotNil(apply(["loras": ["pika-ref"], "reference_paths": [one, bad]]))
        }
        // 参照を圧縮 with the Ref2VA adapter, on its own switch.
        XCTAssertNil(apply(["loras": ["pika-ref"], "reference_paths": [one], "codecopsd": true]))
        XCTAssertTrue(model.compressPikaReferences)
        XCTAssertFalse(model.compressReferences)
        XCTAssertTrue(model.useCodecOPSD)
        XCTAssertNotNil(apply(["loras": ["pika-ref"], "reference_paths": [one], "codecopsd_correction": true]))
        XCTAssertNotNil(apply(["loras": ["pika-ref"], "reference_paths": [one], "codecopsd": true, "codecopsd_correction": 1]))
        XCTAssertNotNil(apply(["loras": ["style"], "reference_paths": [one], "codecopsd": true, "codecopsd_correction": true]))
        XCTAssertNil(apply(["loras": ["pika-ref"], "reference_paths": [one], "codecopsd": true, "codecopsd_correction": false]))
        XCTAssertFalse(model.correctReferences)
        XCTAssertNil(apply(["loras": ["pika-ref"], "reference_paths": [one]]))
        XCTAssertFalse(model.useCodecOPSD, "omitted is off")
        XCTAssertNotNil(apply(["loras": ["pika-ref"], "reference_paths": [one], "first_frame_path": two]))
        for body in [["references": [one]], ["reference_paths": [String]()], [:], ["first_frame_path": one]] as [[String: Any]] {
            XCTAssertNil(apply(body.merging(["loras": ["pika-ref"]]) { a, _ in a }))
            XCTAssertNotNil(model.pikaFlexProblem, "\(body)")
        }
        XCTAssertNil(apply(["loras": ["pika"], "reference_paths": [one]]))
        XCTAssertNotNil(model.pikaFlexProblem)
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

    /// Pika's published 480p sizes pass in every aspect, either way up; what
    /// is smaller is advised against.
    func testSizesUnderPikasOwnAreToldFromThem() {
        let published = [(960, 416), (832, 480), (704, 480), (640, 480), (608, 480), (480, 480)]
        for (a, b) in published + [(512, 512), (960, 544), (1344, 768)] {
            for (width, height) in [(a, b), (b, a)] {
                XCTAssertFalse(PikaFlexRules.isLowResolution(width: width, height: height), "\(width)x\(height)")
            }
        }
        for (a, b) in [(448, 256), (672, 384), (256, 256), (832, 448), (928, 416)] {
            for (width, height) in [(a, b), (b, a)] {
                XCTAssertTrue(PikaFlexRules.isLowResolution(width: width, height: height), "\(width)x\(height)")
            }
        }
    }

    /// The advice is in "warnings" only: "problems" (and so "valid") is the
    /// same at either size, and nothing is said without the adapter.
    func testALowResolutionIsAWarningNotAProblem() throws {
        try store([entry(.fl2vaBF16, name: "pika", enabled: false)])
        let model = GenerationViewModel()
        func validate(_ body: [String: Any]) throws -> (codes: [String], problems: [String], json: [String: Any]) {
            let data = try JSONSerialization.data(withJSONObject: body.merging(["prompt": "a"]) { a, _ in a })
            let response = model.handleValidateOrDraft(HTTPRequest(method: "POST", path: "/api/validate", query: [:], headers: [:], body: data), draft: false)
            XCTAssertEqual(response.status, 200)
            let json = try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
            let warnings = try XCTUnwrap(json["warnings"] as? [[String: String]], "\(body)")
            for warning in warnings { XCTAssertEqual(Set(warning.keys), ["code", "message"]) }
            return (warnings.compactMap { $0["code"] }, try XCTUnwrap(json["problems"] as? [String]), json)
        }
        let small = try validate(["loras": ["pika"], "size_profile": "landscape-small"])
        let large = try validate(["loras": ["pika"], "size_profile": "custom-832x480"])
        XCTAssertEqual(small.codes, ["pika_low_resolution"])
        XCTAssertEqual(large.codes, [])
        XCTAssertEqual(small.problems, large.problems)
        XCTAssertEqual(small.json["valid"] as? Bool, small.problems.isEmpty)
        XCTAssertEqual(try validate(["loras": ["pika"], "size_profile": "portrait-medium"]).codes, ["pika_low_resolution"])
        XCTAssertEqual(try validate(["loras": ["pika"], "size_profile": "custom-416x960"]).codes, [])
        // Judged before the 2x upscale.
        XCTAssertEqual(try validate(["loras": ["pika"], "size_profile": "landscape-small-x2"]).codes, ["pika_low_resolution"])
        XCTAssertEqual(try validate(["loras": [String](), "size_profile": "landscape-small"]).codes, [])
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

    func testTheRecordNamesTheAdapter() throws {
        let record = PikaFlexRecord(.ref2vaBF16)
        XCTAssertEqual(try JSONDecoder().decode(PikaFlexRecord.self, from: JSONEncoder().encode(record)), record)
        XCTAssertEqual(record.model, "ref2va")
        XCTAssertEqual(record.sha256, PikaFlexRelease.ref2vaBF16.sha256)
        XCTAssertEqual(record.conditioning, 1)
        XCTAssertNil(PikaFlexRecord(.fl2vaBF16).conditioning)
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
        try await PikaFlexSetup.verify(.fl2vaBF16, file: path!)
        XCTAssertTrue(FileManager.default.fileExists(atPath: path!))
    }

    func testTheRealRef2VAAdapterIsReadable() async throws {
        let path = ProcessInfo.processInfo.environment["H3_PIKA_FLEX_REF2VA_ADAPTER"]
        try XCTSkipIf(path == nil, "set H3_PIKA_FLEX_REF2VA_ADAPTER to pika_h3_flex_ref2va_comfy_bf16.safetensors")
        try await PikaFlexSetup.verify(.ref2vaBF16, file: path!)
        let info = try H3LoRAInfo.inspect(path: path!)
        XCTAssertEqual(info.blocks, 50)
        XCTAssertEqual(info.unsupported, 0)
        XCTAssertEqual(info.piH3, .none)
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
