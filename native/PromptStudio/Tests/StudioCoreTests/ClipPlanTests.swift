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
                       ["length_off_target", "quoted_text_not_verbatim"])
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
