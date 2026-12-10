import XCTest
@testable import StudioCore

/// A writer for the tests: replies in turn, records what it was asked.
final class ScriptedWriter: LLMProvider, @unchecked Sendable {
    var replies: [String]
    var requests: [LLMRequest] = []
    let takesTurns: Bool
    init(_ replies: [String], takesTurns: Bool = true) {
        self.replies = replies
        self.takesTurns = takesTurns
    }
    var record: (provider: String, model: String, revision: String?) { ("test", "scripted", nil) }
    func complete(_ request: LLMRequest) async throws -> LLMReply {
        requests.append(request)
        return LLMReply(text: replies.isEmpty ? "" : replies.removeFirst(), stop: .end, seconds: 0)
    }
}

let goodVideo = """
{"integrated_multimodal_description": "[Shot 1] Live-action, cinematic, a medium shot frames an old coffee shop whose sign reads \\"珈琲 月光\\". The door opens and the owner steps out. The camera remains static.", "overall_soundscape": "Light rain on the street. A door bell rings once.", "non_diegetic_music": "N/A", "summary_ja": "古い喫茶店の看板と、出てくる店主の場面です。"}
"""

final class ReplyParserTests: XCTestCase {
    func testPlainAndFenced() throws {
        let keys = ["a", "b"]
        XCTAssertEqual(try ReplyParser.parse("{\"a\": \"1\", \"b\": \"2\"}", keys: keys).get(), ["a": "1", "b": "2"])
        XCTAssertEqual(try ReplyParser.parse("```json\n{\"a\": \"1\", \"b\": \"2\"}\n```", keys: keys).get()["b"], "2")
    }

    func testFailures() {
        XCTAssertEqual(failure(ReplyParser.parse("{\"a\": \"1\" \"b\": \"2\"}", keys: ["a", "b"])), .notJSON)
        XCTAssertEqual(failure(ReplyParser.parse("{\"a\": \"1\"}", keys: ["a", "b"])), .wrongKeys)
        XCTAssertEqual(failure(ReplyParser.parse("{\"a\": 1, \"b\": \"2\"}", keys: ["a", "b"])), .wrongKeys)
        XCTAssertEqual(failure(ReplyParser.parse("Sure! {\"a\": \"1\", \"b\": \"2\"}", keys: ["a", "b"])), .notJSON)
    }

    private func failure(_ result: Result<[String: String], ReplyParser.Failure>) -> ReplyParser.Failure? {
        if case .failure(let f) = result { return f }
        return nil
    }
}

final class VideoChecksTests: XCTestCase {
    let fields = VideoFields(
        description: "[Shot 1] Live-action, cinematic, a medium shot frames a grandmother (S1) in a kitchen. She says, <d>[Japanese] 熱いから気をつけてね</d>. [Shot 2] At 00:03.500, the camera cuts to the bowl.",
        soundscape: "A quiet kitchen. Soup simmers.", music: "N/A", summaryJa: "台所の祖母の場面です。")

    func testPassingPrompt() {
        XCTAssertEqual(VideoChecks.check(fields, mode: .t2va, level: .standard, seconds: 6,
                                         dialogue: ["熱いから気をつけてね"]), [])
    }

    func testFailures() {
        XCTAssertEqual(VideoChecks.check(fields, mode: .t2va, level: .minimal, seconds: 6), ["minimal_has_cuts", "dialogue_added"])
        XCTAssertTrue(VideoChecks.check(fields, mode: .t2va, level: .standard, seconds: 3).contains("cut_time_outside_clip"))
        XCTAssertTrue(VideoChecks.check(fields, mode: .t2va, level: .standard, seconds: 6,
                                        dialogue: ["熱いよ"]).contains("dialogue_not_verbatim"))
        var broken = fields
        broken.description = broken.description.replacingOccurrences(of: "[Japanese] ", with: "日本語] ")
        XCTAssertTrue(VideoChecks.check(broken, mode: .t2va, level: .standard, seconds: 6,
                                        dialogue: ["熱いから気をつけてね"]).contains("dialogue_language_tag"))
        var english = fields
        english.summaryJa = "A summary."
        english.soundscape = "柴犬 barks."
        let failed = VideoChecks.check(english, mode: .fl2va, level: .standard, seconds: 6,
                                       dialogue: ["熱いから気をつけてね"])
        XCTAssertTrue(failed.contains("summary_not_japanese"))
        XCTAssertTrue(failed.contains("not_english_outside_quotes"))
        XCTAssertTrue(failed.contains("fl2va_has_cuts"))
    }

    func testQuotedText() {
        XCTAssertEqual(QuotedText.spans(in: "看板に「珈琲 月光」と書かれ、彼が「やあ」と言う"), ["珈琲 月光", "やあ"])
        let shop = VideoFields(description: "[Shot 1] A sign reads \"珈琲 月光\".", soundscape: "Rain.",
                               music: "N/A", summaryJa: "看板です。")
        XCTAssertEqual(VideoChecks.check(shop, mode: .t2va, level: .standard, seconds: 5, quoted: ["珈琲 月光"]), [])
        XCTAssertEqual(VideoChecks.check(shop, mode: .t2va, level: .standard, seconds: 5, quoted: ["コーヒー 月光"]),
                       ["quoted_text_not_verbatim"])
    }

    func testQuoteNormalization() {
        let (fixed, changed) = QuotedText.normalizeQuotes("a sign reads '珈琲 月光' and 'other'", spans: ["珈琲 月光"])
        XCTAssertTrue(changed)
        XCTAssertEqual(fixed, "a sign reads \"珈琲 月光\" and 'other'")
        XCTAssertFalse(QuotedText.normalizeQuotes("no quotes", spans: ["x"]).1)
        XCTAssertEqual(TranslationChecks.check(TranslationFields(english: "She says 「熱い」.", summaryJa: "訳"), quoted: ["熱い"]), [])
        XCTAssertEqual(TranslationChecks.check(TranslationFields(english: "A 柴犬 runs.", summaryJa: "訳"), quoted: []),
                       ["not_english_outside_quotes"])
    }

    func testSentences() {
        XCTAssertEqual(VideoChecks.sentences("One. Two! Three? Four."), 4)
        XCTAssertEqual(VideoChecks.sentences("Dr.Who is here."), 1)
        XCTAssertEqual(VideoChecks.sentences(""), 0)
    }

    func testAlignmentLineIsWrittenByTheAppAndTakenOffTheDescription() {
        let line = VideoChecks.alignmentLine(mode: .i2va, shots: 1, seconds: 5)!
        let written = VideoFields(description: line + "\n[Shot 1] Live-action, a cat wakes.", soundscape: "Quiet.",
                                  music: "N/A", summaryJa: "猫です。")
        let cleaned = VideoChecks.cleaned(written, mode: .i2va, seconds: 5)
        XCTAssertEqual(cleaned.description, "[Shot 1] Live-action, a cat wakes.")
        XCTAssertEqual(VideoChecks.assemble(cleaned, mode: .i2va, seconds: 5),
                       line + "\n\nintegrated_multimodal_description: [Shot 1] Live-action, a cat wakes.\n\noverall_soundscape: Quiet.\n\nnon_diegetic_music: N/A")
        XCTAssertTrue(VideoChecks.alignmentLine(mode: .fl2va, shots: 2, seconds: 6)!.contains("Shot 2) aligns with the 6.00-second mark"))
    }
}

final class TemplateTests: XCTestCase {
    func testVideoTemplateIsPhaseZerosShortInstructionWithTheReplyRule() {
        let text = Templates.video.systemText
        XCTAssertTrue(text.hasPrefix("# Writing a prompt for the H3 video model"))
        XCTAssertTrue(text.contains("# How this app uses the guide above"))
        XCTAssertTrue(text.hasSuffix("It has exactly these four keys, each a string: \"integrated_multimodal_description\", \"overall_soundscape\", \"non_diegetic_music\", \"summary_ja\".\n"))
        // The same text local_write.py and worker_run.py sent in L0 and L2
        // (sha256 of enhance.system_text("short") + local_write.JSON_RULE).
        XCTAssertEqual(Templates.video.hash, "28c43e6297aa87027027e16c8f22410d953f0e1b421e48dc4a34f10e1b98dd59")
    }

    func testUserText() {
        var item = PromptItem(mode: .i2va, seconds: 6, original: "猫が伸びをする", level: .minimal)
        XCTAssertEqual(Templates.userText(for: item),
                       "mode: i2va\nclip length: 6 seconds\nlevel: minimal\n\nThe user's text:\n猫が伸びをする")
        item.level = .translateOnly
        XCTAssertEqual(Templates.template(for: item).id, "translate")
    }
}

final class EnhancerTests: XCTestCase {
    let item = PromptItem(kind: .video, mode: .t2va, seconds: 6,
                          original: "古い喫茶店の看板に「珈琲 月光」と書かれている", level: .standard)

    func testGoodReply() async {
        let writer = ScriptedWriter([goodVideo])
        let candidate = await Enhancer.candidate(for: item, provider: writer, sampling: .qwenDefault)
        XCTAssertNil(candidate.error)
        XCTAssertEqual(candidate.failedChecks, [])
        XCTAssertTrue(candidate.text!.hasPrefix("integrated_multimodal_description: [Shot 1]"))
        XCTAssertEqual(writer.requests.count, 1)
        XCTAssertEqual(candidate.templateHash, Templates.video.hash)
    }

    func testBrokenReplyIsRepairedOnce() async {
        let writer = ScriptedWriter(["not json", goodVideo])
        let candidate = await Enhancer.candidate(for: item, provider: writer, sampling: .qwenDefault)
        XCTAssertNil(candidate.error)
        XCTAssertEqual(writer.requests.count, 2)
        XCTAssertEqual(writer.requests[1].messages.map(\.role), [.system, .user, .assistant, .user])
    }

    func testOneTurnWriterRetriesWithAnotherSeed() async {
        let writer = ScriptedWriter(["not json", goodVideo], takesTurns: false)
        _ = await Enhancer.candidate(for: item, provider: writer, sampling: .qwenDefault)
        XCTAssertEqual(writer.requests.map(\.sampling.seed), [1, 2])
        XCTAssertEqual(writer.requests[1].messages.count, 2)
    }

    func testTwiceBrokenKeepsTheOriginal() async {
        let writer = ScriptedWriter(["not json", "{\"x\": \"y\"}"])
        let candidate = await Enhancer.candidate(for: item, provider: writer, sampling: .qwenDefault)
        XCTAssertNotNil(candidate.error)
        XCTAssertNil(candidate.text)
        XCTAssertEqual(candidate.rawReply, "{\"x\": \"y\"}")
        XCTAssertFalse(candidate.isUsable)
    }

    func testOriginalLevelNeedsNoWriter() async {
        var original = item
        original.level = .original
        let candidate = await Enhancer.candidate(for: original, provider: nil, sampling: .qwenDefault)
        XCTAssertEqual(candidate.text, original.original)
        XCTAssertNil(candidate.error)
    }
}

final class PlanStoreTests: XCTestCase {
    var folder: URL!

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory.appendingPathComponent("plan-store-\(UUID().uuidString)")
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: folder)
    }

    func testRoundTripAndAcceptedKeptApart() throws {
        let store = PlanStore(folder: folder)
        var item = PromptItem(original: "森で立ち上がる")
        item.candidates = [PromptCandidate(level: .standard, templateID: "t", templateHash: "h", writer: nil,
                                           fields: nil, text: "A", failedChecks: [])]
        item.accepted = AcceptedPrompt(text: "A (edited)", fromCandidate: item.candidates[0].id, editedByUser: true)
        try store.save(item)
        let loaded = store.loadAll()
        XCTAssertEqual(loaded.items.count, 1)
        XCTAssertEqual(loaded.items[0].accepted?.text, "A (edited)")
        XCTAssertEqual(loaded.items[0].candidates[0].text, "A")
        XCTAssertEqual(loaded.items[0].original, "森で立ち上がる")
    }

    func testNewerSchemaIsReadButNotWritten() throws {
        let store = PlanStore(folder: folder)
        var item = PromptItem(original: "x")
        item.schemaVersion = PromptItem.currentSchemaVersion + 1
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try PlanStore.encoder.encode(item).write(to: store.url(for: item.id))
        let loaded = store.loadAll()
        XCTAssertTrue(loaded.readOnly.contains(item.id))
        XCTAssertThrowsError(try store.save(item))
    }

    func testBrokenFileIsReportedNotLost() throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let broken = folder.appendingPathComponent("broken.json")
        try Data("{ not json".utf8).write(to: broken)
        let loaded = PlanStore(folder: folder).loadAll()
        XCTAssertEqual(loaded.problems.count, 1)
        XCTAssertTrue(FileManager.default.fileExists(atPath: broken.path))
    }
}

/// The Swift checks against phase 0's Python ones (tools/prompt_phase0/
/// enhance.py) on the records L0 and L2 wrote. Skipped unless
/// H3_PROMPT_RECORDS names a folder of records (…/prompt-l0/text).
final class PythonParityTests: XCTestCase {
    func testChecksMatchThePythonOnes() throws {
        guard let root = ProcessInfo.processInfo.environment["H3_PROMPT_RECORDS"] else {
            throw XCTSkip("H3_PROMPT_RECORDS is not set")
        }
        let manager = FileManager.default
        var compared = 0, differing: [String] = []
        let enumerator = manager.enumerator(atPath: root)
        while let path = enumerator?.nextObject() as? String {
            guard path.hasSuffix(".json"), !path.contains("worker"), !path.hasSuffix("report.md"),
                  let data = manager.contents(atPath: root + "/" + path),
                  let record = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let fields = record["fields"] as? [String: String],
                  let python = record["failed_checks"] as? [String],
                  let testCase = record["case"] as? [String: Any],
                  let levelName = record["level"] as? String,
                  let level = EnhanceLevel(rawValue: levelName),
                  let mode = VideoMode(rawValue: testCase["mode"] as? String ?? "") else { continue }
            let video = VideoFields(description: fields["integrated_multimodal_description"] ?? "",
                                    soundscape: fields["overall_soundscape"] ?? "",
                                    music: fields["non_diegetic_music"] ?? "",
                                    summaryJa: fields["summary_ja"] ?? "")
            let swift = VideoChecks.check(video, mode: mode, level: level,
                                          seconds: testCase["seconds"] as? Int ?? 5,
                                          dialogue: testCase["dialogue"] as? [String] ?? [],
                                          screenText: testCase["screen_text"] as? [String] ?? [])
                .filter { $0 != "dialogue_added" && $0 != "quoted_text_not_verbatim" }
            compared += 1
            if swift != python { differing.append("\(path): swift \(swift) python \(python)") }
        }
        XCTAssertGreaterThan(compared, 100)
        XCTAssertEqual(differing, [], "\(differing.count) of \(compared) differ")
    }
}

final class RykoMethodTests: XCTestCase {
    func testOfficialStaysAndRykoAddsItsStyle() {
        var item = PromptItem(kind: .video, original: "猫が歩く", level: .standard)
        XCTAssertEqual(item.writingMethod, .official)
        XCTAssertEqual(Templates.template(for: item).hash, Templates.video.hash)
        item.method = .ryko
        let ryko = Templates.template(for: item)
        XCTAssertEqual(ryko.id, "video-context-ir-short-ryko")
        XCTAssertEqual(ryko.keys, Templates.videoKeys)
        XCTAssertTrue(ryko.systemText.hasPrefix(Templates.trimTrailing(Templates.resource("video_short_instruction"))))
        XCTAssertTrue(ryko.systemText.contains("# Writing style: concise"))
        XCTAssertTrue(ryko.systemText.hasSuffix(Templates.jsonRule(Templates.videoKeys)))
        // Images and translation have one way.
        item.kind = .image
        XCTAssertEqual(Templates.template(for: item).id, "image-caption")
        item.kind = .video
        item.level = .translateOnly
        XCTAssertEqual(Templates.template(for: item).id, "translate")
    }

    func testOlderItemWithoutMethodReadsAsOfficial() throws {
        let item = PromptItem(original: "x")
        var json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(item)) as! [String: Any]
        XCTAssertNil(json["method"])
        json.removeValue(forKey: "method")
        let decoded = try JSONDecoder().decode(PromptItem.self, from: JSONSerialization.data(withJSONObject: json))
        XCTAssertEqual(decoded.writingMethod, .official)
    }

    func testRykoCandidateGetsItsWarnings() async {
        var item = PromptItem(kind: .video, mode: .t2va, seconds: 6,
                              original: "古い喫茶店の看板に「珈琲 月光」と書かれている", level: .standard)
        item.method = .ryko
        let negative = goodVideo.replacingOccurrences(of: "The camera remains static.", with: "The camera does not move.")
        let candidate = await Enhancer.candidate(for: item, provider: ScriptedWriter([negative]), sampling: .qwenDefault)
        XCTAssertEqual(candidate.failedChecks, ["negative_phrasing"])
        XCTAssertEqual(candidate.templateID, "video-context-ir-short-ryko")
        let good = await Enhancer.candidate(for: item, provider: ScriptedWriter([goodVideo]), sampling: .qwenDefault)
        XCTAssertEqual(good.failedChecks, [])
        // The official way does not warn about it.
        item.method = .official
        let official = await Enhancer.candidate(for: item, provider: ScriptedWriter([negative]), sampling: .qwenDefault)
        XCTAssertEqual(official.failedChecks, [])
    }

    func testRykoChecks() {
        func fields(_ description: String, _ soundscape: String = "Rain.") -> VideoFields {
            VideoFields(description: description, soundscape: soundscape, music: "N/A", summaryJa: "猫")
        }
        XCTAssertEqual(RykoChecks.video(fields("[Shot 1] A cat walks.")), [])
        XCTAssertEqual(RykoChecks.video(fields("[Shot 1] A cat walks without a sound.")), ["negative_phrasing"])
        XCTAssertEqual(RykoChecks.video(fields("[Shot 1] A cat walks.", "There is no wind.")), ["negative_phrasing"])
        // Spoken lines and quoted text are the user's words.
        XCTAssertEqual(RykoChecks.video(fields("[Shot 1] She (S1) says, <d>[English] No, not now.</d> A sign reads \"NO PARKING\".")), [])
        XCTAssertFalse(RykoChecks.negativePhrasing(["A knot", "Nothingness"]))
        let long = "[Shot 1] " + Array(repeating: "word", count: 71).joined(separator: " ")
        XCTAssertEqual(RykoChecks.video(fields(long)), ["too_long_for_concise"])
        let two = "[Shot 1] " + Array(repeating: "word", count: 60).joined(separator: " ")
            + " [Shot 2] At 00:03.000, " + Array(repeating: "word", count: 60).joined(separator: " ")
        XCTAssertEqual(RykoChecks.video(fields(two)), [])
    }
}
