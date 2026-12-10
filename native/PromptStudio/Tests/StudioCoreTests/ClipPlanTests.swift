import XCTest
@testable import StudioCore

final class ClipPlanTests: XCTestCase {
    func plan() -> ClipProject {
        var project = ClipProject(title: "森から廃墟へ", story: "豹頭の戦士が森で目覚め、廃墟へ向かう", targetSeconds: 13)
        project.commonPrompt = "A cinematic fantasy film. A leopard-headed warrior in bronze armor."
        project.clips = [ClipSpec(title: "目覚め", seconds: 5, prompt: "He rises slowly in the forest."),
                         ClipSpec(title: "歩く", seconds: 3, connection: .continuation, prompt: "He walks toward the ruins."),
                         ClipSpec(title: "廃墟", seconds: 5, connection: .cut, firstFramePath: nil,
                                  prompt: "He enters the ruins.")]
        return project
    }

    func environment() -> H3Environment {
        H3Environment(engineReady: true, generating: false,
                      videoModel: .init(id: "M", name: "MiniMax-H3", path: "/m", family: "h3", stepChoices: nil,
                                        stepRange: 2...40, hasStandardEncoder: true),
                      imageModel: nil, readyEncoders: [.standard, .qwen3vl4b], projectPath: "/p", projectUntitled: false)
    }

    func testFrameArithmetic() {
        // 5 + 17 * ceil((24 s - 5) / 17)
        XCTAssertEqual(ClipMath.frames(seconds: 3), 73)
        XCTAssertEqual(ClipMath.frames(seconds: 5), 124)
        XCTAssertEqual(ClipMath.frames(seconds: 7), 175)
        XCTAssertEqual(ClipMath.frames(seconds: 15), 362)
        let clips = plan().clips
        XCTAssertEqual(ClipMath.starts(clips), [0, 102, 175])   // the continuation overlaps 22 frames, the cut none
        XCTAssertEqual(ClipMath.totalFrames(clips), 299)
    }

    func testSentPromptIsCommonThenClip() {
        let project = plan()
        XCTAssertEqual(project.sentPrompt(for: project.clips[0]),
                       "A cinematic fantasy film. A leopard-headed warrior in bronze armor.\n\nHe rises slowly in the forest.")
        var noCommon = project
        noCommon.commonPrompt = " "
        XCTAssertEqual(noCommon.sentPrompt(for: project.clips[1]), "He walks toward the ruins.")
    }

    func testRules() throws {
        var project = plan()
        let problems = ClipRequest.problems(project, .standard, environment())
        XCTAssertEqual(problems.count, 1)
        XCTAssertTrue(problems[0].contains("未解決"))
        let picture = FileManager.default.temporaryDirectory.appendingPathComponent("frame-\(UUID().uuidString).png")
        try Data([0]).write(to: picture)
        defer { try? FileManager.default.removeItem(at: picture) }
        project.clips[2].firstFramePath = picture.path
        XCTAssertEqual(ClipRequest.problems(project, .standard, environment()), [])
        project.targetEncoder = .qwen3vl4b
        XCTAssertTrue(ClipRequest.problems(project, .standard, environment())[0].contains("軽量"))
        project.targetEncoder = .standard
        project.clips[2].firstFramePath = "/nonexistent.png"
        XCTAssertTrue(ClipRequest.problems(project, .standard, environment())[0].contains("見つかりません"))
        var noStandard = environment()
        noStandard.videoModel?.hasStandardEncoder = false
        project.clips[2].firstFramePath = picture.path
        XCTAssertEqual(ClipRequest.problems(project, .standard, noStandard).count, 1)
    }

    func testBody() throws {
        var project = plan()
        project.clips[2].firstFramePath = "/frames/ruins.png"
        let body = try JSONSerialization.jsonObject(with: Data(ClipRequest.body(project, .standard, seed: 7).utf8)) as! [String: Any]
        XCTAssertEqual(body["text_encoder"] as? String, "standard")
        XCTAssertEqual(body["prompt"] as? String, project.commonPrompt)
        XCTAssertNil(body["seconds"])
        let clips = body["clips"] as! [[String: Any]]
        XCTAssertEqual(clips.count, 3)
        XCTAssertEqual(Set(clips[0].keys), ["seconds", "prompt"])
        XCTAssertEqual(clips[1]["images"] as? String, "same")
        XCTAssertEqual(clips[1]["audio"] as? String, "none")
        XCTAssertEqual(clips[2]["images"] as? String, "frames")
        XCTAssertEqual(clips[2]["first_frame_path"] as? String, "/frames/ruins.png")
    }

    func testStoryboardIsWhatH3cAppReads() throws {
        var project = plan()
        project.clips[2].firstFramePath = "/frames/ruins.png"
        let file = try JSONSerialization.jsonObject(with: ClipRequest.storyboard(project)) as! [String: Any]
        XCTAssertEqual(file["version"] as? Int, 2)
        XCTAssertEqual(file["prompt"] as? String, project.commonPrompt)
        let clips = file["clips"] as! [[String: Any]]
        XCTAssertEqual(clips.map { $0["clip"] as? Int }, [1, 2, 3])
        XCTAssertEqual(clips.map { $0["start"] as? Double }, [0, 4.25, 7.29])
        XCTAssertEqual(clips[0]["seconds"] as? Double, 5.17)
        XCTAssertNil(clips[0]["images"])
        XCTAssertEqual(clips[2]["images"] as? String, "frames")
        XCTAssertEqual(clips[2]["firstFrame"] as? String, "/frames/ruins.png")
        XCTAssertEqual(clips[1]["audio"] as? String, "none")
    }

    func testStaleMarking() {
        var project = plan()
        project.markStale(after: 0)
        XCTAssertEqual(project.clips.map(\.stale), [false, true, false])  // the cut does not depend on clip 2
    }

    static let goodPlan = """
    {"style": "Live-action, cinematic fantasy.", "characters": "A leopard-headed warrior in bronze armor.",
     "setting": "A misty forest and old ruins.", "sound": "Forest ambience, no music.",
     "clips": [{"title": "目覚め", "seconds": 5, "connection": "cut", "prompt": "He rises."},
               {"title": "歩く", "seconds": 20, "connection": "continuation", "prompt": "He walks."},
               {"title": "廃墟", "seconds": 4, "connection": "cut", "prompt": "He enters the ruins."}],
     "summary_ja": "戦士が目覚めて廃墟へ向かいます。"}
    """

    func testPlannerParse() throws {
        let plan = try ClipPlanner.parse(Self.goodPlan).get()
        XCTAssertEqual(plan.clips.map(\.connection), [.continuation, .continuation, .cut])  // the first never cuts
        XCTAssertEqual(plan.clips.map(\.seconds), [5, 15, 4])                                // clamped to 3-15
        XCTAssertEqual(plan.commonPrompt, "Live-action, cinematic fantasy. A leopard-headed warrior in bronze armor.")
        XCTAssertEqual(ClipPlanner.check(plan, story: "森で「起きろ」", targetSeconds: 13),
                       ["length_off_target", "quoted_text_not_verbatim", "characters_not_listed"])
        XCTAssertEqual(ClipPlanner.commonWarnings("Live-action. A warrior stands still in a misty forest.",
                                                  setting: "A misty forest and old ruins."),
                       ["action_in_common", "place_in_common"])
        XCTAssertEqual(ClipPlanner.assembleCommon(ClipBible(style: "Animation, pastel.", characters: "none")),
                       "Animation, pastel.")
        XCTAssertEqual(ClipPlanner.assembleCommon(ClipBible(style: "live-action, warm sepia tones",
                                                            characters: "a black cat with sleek fur, wearing none")),
                       "Live-action, warm sepia tones. A black cat with sleek fur.")
        XCTAssertEqual(ClipPlanner.assembleCommon(ClipBible(style: "Live-action.", characters: "A black cat A shopkeeper in an apron")),
                       "Live-action. A black cat. A shopkeeper in an apron.")
        var copied = plan
        copied.bible.characters = "A samurai with a missing eye, in a dark kimono."
        XCTAssertTrue(ClipPlanner.check(copied, story: "侍が竹林で刀を抜く", targetSeconds: 13).contains("trait_not_in_story"))
        XCTAssertFalse(ClipPlanner.check(copied, story: "片目の侍が竹林で刀を抜く", targetSeconds: 13).contains("trait_not_in_story"))
        XCTAssertEqual(ClipPlanner.commonWarnings("Live-action, cool gray tones, steady handheld camera.",
                                                  setting: "The gray surface of the moon."), [])
        let listed = Self.goodPlan.replacingOccurrences(of: "\"characters\": \"A leopard-headed warrior in bronze armor.\"",
                                                        with: "\"characters\": [\"A leopard-headed warrior.\", \"Bronze armor.\"]")
        XCTAssertEqual(try ClipPlanner.parse(listed).get().bible.characters, "A leopard-headed warrior. Bronze armor.")
        if case .failure(let failure) = ClipPlanner.parse("{\"style\": \"x\"}") { XCTAssertEqual(failure, .wrongShape) }
        else { XCTFail() }
        if case .failure(let failure) = ClipPlanner.parse("no") { XCTAssertEqual(failure, .notJSON) } else { XCTFail() }
    }

    /// v8 (A.24): the characters one by one, and in each clip the ones it shows.
    static let castPlan = """
    {"style": "Live-action, soft whites and cool blues, a gentle wide-angle lens.",
     "characters": [{"name": "snowman", "looks": "a snowman wearing a red scarf, with coal eyes"},
                    {"name": "children", "looks": "Three children of about eight in puffy jackets."}],
     "setting": "A snowy park.", "sound": "Winter ambience.",
     "clips": [{"title": "目を覚ます", "seconds": 4, "connection": "continuation", "characters": ["Snowman"],
                "prompt": "In the morning park, the snowman blinks awake."},
               {"title": "遊ぶ", "seconds": 6, "connection": "continuation", "characters": ["the children", "snowman", "dog"],
                "prompt": "The children roll a snowball with the snowman."},
               {"title": "夕日", "seconds": 5, "connection": "cut",
                "prompt": "At sunset, the snowman looks at the orange sun."}],
     "summary_ja": "雪だるまが目を覚まし、子どもたちと遊び、夕日を見ます。"}
    """

    func testCastGoesOnlyToItsClips() throws {
        let parsed = try ClipPlanner.parse(Self.castPlan).get()
        XCTAssertEqual(parsed.commonPrompt, "Live-action, soft whites and cool blues, a gentle wide-angle lens.")
        XCTAssertEqual(parsed.bible.cast.map(\.name), ["snowman", "children"])
        XCTAssertEqual(parsed.bible.characters, "")
        let snowman = parsed.bible.cast[0].id, children = parsed.bible.cast[1].id
        XCTAssertEqual(parsed.clips.map(\.cast), [[snowman], [snowman, children], [snowman]])  // cast order; the last inferred
        XCTAssertEqual(parsed.unknownNames, ["dog"])
        var project = ClipProject(title: "雪だるま", story: "雪だるまが子どもたちと遊ぶ", targetSeconds: 15)
        project.bible = parsed.bible
        project.commonPrompt = parsed.commonPrompt
        project.clips = parsed.clips
        XCTAssertEqual(project.sentPrompt(for: project.clips[0]),
                       "Live-action, soft whites and cool blues, a gentle wide-angle lens.\n\n"
                       + "A snowman wearing a red scarf, with coal eyes. In the morning park, the snowman blinks awake.")
        XCTAssertFalse(project.sentPrompt(for: project.clips[2]).contains("children"))
        XCTAssertTrue(project.sentPrompt(for: project.clips[1]).contains("Three children of about eight"))
        let body = try JSONSerialization.jsonObject(with: Data(ClipRequest.body(project, .standard, seed: 7).utf8)) as! [String: Any]
        XCTAssertEqual(body["prompt"] as? String, project.commonPrompt)
        XCTAssertEqual((body["clips"] as! [[String: Any]])[2]["prompt"] as? String, project.clipText(for: project.clips[2]))
        let storyboard = try JSONSerialization.jsonObject(with: ClipRequest.storyboard(project)) as! [String: Any]
        XCTAssertEqual((storyboard["clips"] as! [[String: Any]])[0]["prompt"] as? String, project.clipText(for: project.clips[0]))
        XCTAssertEqual(ClipPlanner.check(parsed, story: "雪だるまが子どもたちと遊ぶ", targetSeconds: 15),
                       ["unknown_character_in_clip"])

        var lonely = parsed
        lonely.clips[1].cast = [snowman]
        XCTAssertEqual(ClipPlanner.castWarnings(lonely.bible.cast, clips: lonely.clips),
                       ["character_in_no_clip", "character_named_not_listed"])
        XCTAssertEqual(ClipPlanner.unlisted(lonely.bible.cast, in: lonely.clips[1]).map(\.name), ["children"])
        XCTAssertTrue(ClipPlanner.names("Three wolf pups sleep.", "wolf pup"))
        XCTAssertTrue(ClipPlanner.names("The boy and the girl wave.", "boy and girl"))
        XCTAssertFalse(ClipPlanner.names("The students cheer.", "two students"))
        XCTAssertFalse(ClipPlanner.names("The snowman waves.", "children"))
        XCTAssertEqual(ClipPlanner.commonWarnings("Live-action, amber light at dusk.", setting: "A park."), ["time_in_common"])
        XCTAssertEqual(ClipPlanner.commonWarnings("Live-action, warm tones, soft daylight.", setting: "A school."), ["time_in_common"])
    }

    /// A file of schema 1 (no cast) still opens, and sends what it sent.
    func testSchemaOneProjectOpens() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("clips-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = ClipStore(folder: folder)
        var old = plan()
        old.bible = ClipBible(style: "A cinematic fantasy film.", characters: "A leopard-headed warrior in bronze armor.")
        try store.save(old)
        let file = folder.appendingPathComponent(old.id.uuidString + ".json")
        var json = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as! [String: Any]
        json["schemaVersion"] = 1
        var bible = json["bible"] as! [String: Any]
        bible.removeValue(forKey: "cast")
        json["bible"] = bible
        json["clips"] = (json["clips"] as! [[String: Any]]).map { clip in clip.filter { $0.key != "cast" } }
        try JSONSerialization.data(withJSONObject: json).write(to: file)
        let loaded = try XCTUnwrap(store.loadAll().projects.first)
        XCTAssertEqual(loaded.schemaVersion, 1)
        XCTAssertEqual(loaded.bible.cast, [])
        XCTAssertEqual(loaded.sentPrompt(for: loaded.clips[0]), old.sentPrompt(for: old.clips[0]))
        try store.save(loaded)
        XCTAssertEqual(store.loadAll().projects.first?.schemaVersion, 2)
    }

    func testPlannerRepairsOnce() async {
        let writer = ScriptedWriter(["not json", Self.goodPlan])
        let outcome = await ClipPlanner.plan(plan(), provider: writer, sampling: .qwenDefault)
        XCTAssertNotNil(outcome.plan)
        XCTAssertEqual(writer.requests.count, 2)
        let broken = ScriptedWriter(["no", "still no"])
        let failed = await ClipPlanner.plan(plan(), provider: broken, sampling: .qwenDefault)
        XCTAssertNil(failed.plan)
        XCTAssertEqual(failed.rawReply, "still no")
    }

    func testClipStoreRoundTrip() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("clips-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = ClipStore(folder: folder)
        var project = plan()
        project.jobs = [JobRecord(kind: .video, request: "{}", projectPath: "/p", modelName: nil)]
        try store.save(project)
        let loaded = store.loadAll()
        XCTAssertEqual(loaded.projects.first?.clips, project.clips)
        XCTAssertEqual(loaded.projects.first?.jobs?.count, 1)
    }
}

final class ClipPlanMethodTests: XCTestCase {
    func testPlanTemplateFollowsTheMethod() async {
        XCTAssertEqual(ClipPlanner.template(for: .official).hash, ClipPlanner.template.hash)
        XCTAssertFalse(ClipPlanner.template.systemText.contains("Writing style: concise"))
        let ryko = ClipPlanner.template(for: .ryko)
        XCTAssertEqual(ryko.id, "clip-plan-ryko")
        XCTAssertTrue(ryko.systemText.contains("## Writing style: concise"))
        XCTAssertTrue(ryko.systemText.hasSuffix(ClipPlanner.template.systemText.components(separatedBy: "## How to reply").last!))

        var project = ClipProject(story: "雪だるまが夕日を見る", targetSeconds: 10)
        XCTAssertEqual(project.writingMethod, .official)
        project.method = .ryko
        let writer = ScriptedWriter([ClipPlanTests.goodPlan])
        _ = await ClipPlanner.plan(project, provider: writer, sampling: .qwenDefault)
        XCTAssertEqual(writer.requests.first?.messages.first?.content, ryko.systemText)
    }

    func testRykoPlanWarnsAboutNegatives() throws {
        guard case .success(var plan) = ClipPlanner.parse(ClipPlanTests.goodPlan) else { return XCTFail() }
        // "Forest ambience, no music." is the official way's sound.
        XCTAssertTrue(ClipPlanner.check(plan, story: "", targetSeconds: 10, method: .ryko).contains("negative_phrasing"))
        plan.bible.sound = "Forest ambience."
        XCTAssertFalse(ClipPlanner.check(plan, story: "", targetSeconds: 10, method: .ryko).contains("negative_phrasing"))
        var negative = plan
        negative.clips[0].prompt = "The snowman does not move."
        XCTAssertTrue(ClipPlanner.check(negative, story: "", targetSeconds: 10, method: .ryko).contains("negative_phrasing"))
        XCTAssertFalse(ClipPlanner.check(negative, story: "", targetSeconds: 10).contains("negative_phrasing"))
    }

    func testVoiceInLooksWarns() throws {
        var plan = try ClipPlanner.parse(ClipPlanTests.castPlan).get()
        XCTAssertFalse(ClipPlanner.check(plan, story: "", targetSeconds: 10).contains("voice_in_looks"))
        guard !plan.bible.cast.isEmpty else { return XCTFail("goodPlan needs a cast") }
        plan.bible.cast[0].looks += " With a bright, clear voice."
        XCTAssertTrue(ClipPlanner.check(plan, story: "", targetSeconds: 10).contains("voice_in_looks"))
        XCTAssertTrue(ClipPlanner.check(plan, story: "", targetSeconds: 10, method: .ryko).contains("voice_in_looks"))
    }
}
