import XCTest
import H3APIClient
import LLMProviders
import StudioCore

/// H2 end to end on this Mac: the shared 4B writes, the worker stops, and
/// H3cApp v0.13.1 (running, API on) generates an image and a video with the
/// standard and the 4B text encoder, in a project of the test's own.
/// H3_LIVE_H3=1 with H3_LLM_WORKER and H3_LLM_MODEL; H3_LIVE_PROJECT_DIR
/// for the project's folder; H3_SAMPLE_STORE to keep the items.
final class EndToEndTests: XCTestCase {
    func testWriteThenGenerate() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["H3_LIVE_H3"] == "1", let binary = environment["H3_LLM_WORKER"],
              let modelPath = environment["H3_LLM_MODEL"] else {
            throw XCTSkip("H3_LIVE_H3, H3_LLM_WORKER and H3_LLM_MODEL are not set")
        }
        let projectDirectory = URL(fileURLWithPath: environment["H3_LIVE_PROJECT_DIR"]
                                   ?? NSHomeDirectory() + "/H3cApp-models/prompt-h2/project")
        // Write.
        let worker = WorkerProvider(workerURL: URL(fileURLWithPath: binary),
                                    modelDirectory: URL(fileURLWithPath: modelPath), revision: nil)
        var sampling = Sampling.qwenDefault
        sampling.seed = 5
        var video = PromptItem(kind: .video, mode: .t2va, seconds: 3,
                               original: "古い喫茶店の看板に「珈琲 月光」と書かれている。ドアが開いて店主が出てくる",
                               level: .standard)
        video.title = "喫茶店（H2）"
        var image = PromptItem(kind: .image, original: "雨の夜の交差点で赤い傘をさした女性。看板に「深夜食堂」", level: .standard)
        image.title = "雨の交差点（H2）"
        for index in [0, 1] {
            var item = index == 0 ? video : image
            let candidate = await Enhancer.candidate(for: item, provider: worker, sampling: sampling)
            XCTAssertNil(candidate.error, candidate.rawReply ?? "")
            print("written \(item.kind): checks \(candidate.failedChecks)")
            item.candidates = [candidate]
            item.accepted = AcceptedPrompt(text: candidate.text ?? "", fromCandidate: candidate.id)
            if index == 0 { video = item } else { image = item }
        }
        worker.stop()
        XCTAssertFalse(worker.isRunning)

        // Generate.
        let coordinator = GenerationCoordinator(api: H3API())
        let path = try await coordinator.openProject(directory: projectDirectory, name: "H3 Prompt Studio test")
        let h3 = try await coordinator.environment()
        print("H3cApp: video model \(h3.videoModel?.name ?? "-") (\(h3.videoModel?.family ?? "-"), 32B \(h3.videoModel?.hasStandardEncoder ?? false)), image model \(h3.imageModel?.name ?? "-"), ready \(h3.readyEncoders.map(\.rawValue).sorted())")
        let profile = GenerationProfile(sizeProfile: "custom-672x384", imageSize: "768x768", steps: 8,
                                        seed: 20261201, reuse: 2)
        for encoder in [TargetEncoder.standard, .qwen3vl4b] {
            for base in [image, video] {
                var item = base
                item.targetEncoder = encoder
                item.profile = profile
                let problems = H3RequestCompiler.problems(item, profile, h3)
                if !problems.isEmpty { print("skipped \(item.kind) \(encoder.rawValue): \(problems)"); continue }
                let body = H3RequestCompiler.body(item, profile, seed: 20261201)
                let model = item.kind == .video ? h3.videoModel?.name : h3.imageModel?.name
                let job = await coordinator.run(kind: item.kind, request: body, projectPath: path, modelName: model) { _ in }
                print("generated \(item.kind) \(encoder.rawValue): \(job.state.rawValue) \(job.result?.file ?? job.message ?? "") \(String(format: "%.0f", job.wallSeconds ?? 0)) s")
                XCTAssertEqual(job.state, .completed, job.message ?? "")
                if item.kind == .video { video.jobs = [job] + (video.jobs ?? []) } else { image.jobs = [job] + (image.jobs ?? []) }
            }
        }
        if let folder = environment["H3_SAMPLE_STORE"] {
            let store = PlanStore(folder: URL(fileURLWithPath: folder))
            try store.save(video)
            try store.save(image)
        }
    }
}

/// H3 end to end: the 4B plans three clips, H3cApp makes the cut's first
/// frame as an image, then the chain with the standard encoder, then the
/// clips one by one with the 4B encoder. H3_LIVE_H3=1 and H3_LIVE_CLIPS=1
/// with H3_LLM_WORKER and H3_LLM_MODEL.
final class ClipEndToEndTests: XCTestCase {
    func testPlanThenChain() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["H3_LIVE_H3"] == "1", environment["H3_LIVE_CLIPS"] == "1",
              let binary = environment["H3_LLM_WORKER"], let modelPath = environment["H3_LLM_MODEL"] else {
            throw XCTSkip("H3_LIVE_H3, H3_LIVE_CLIPS, H3_LLM_WORKER and H3_LLM_MODEL are not set")
        }
        let projectDirectory = URL(fileURLWithPath: environment["H3_LIVE_PROJECT_DIR"]
                                   ?? NSHomeDirectory() + "/H3cApp-models/prompt-h2/project")
        var project = ClipProject(title: "森から廃墟へ（H3）",
                                  story: "豹頭の戦士が霧の森で目を覚まし、ゆっくり立ち上がる。そのまま森の奥へ歩き出す。場面が変わり、古い石の廃墟の入口に戦士が立つ。",
                                  targetSeconds: 13)
        let worker = WorkerProvider(workerURL: URL(fileURLWithPath: binary),
                                    modelDirectory: URL(fileURLWithPath: modelPath), revision: nil)
        var sampling = Sampling.qwenDefault
        sampling.seed = 3
        let outcome = await ClipPlanner.plan(project, provider: worker, sampling: sampling)
        worker.stop()
        let plan = try XCTUnwrap(outcome.plan, outcome.rawReply ?? outcome.error ?? "")
        print("planned in \(String(format: "%.1f", outcome.seconds)) s, checks \(outcome.failedChecks): \(plan.clips.map { "\($0.seconds)s \($0.connection.rawValue)" })")
        print("common: \(plan.commonPrompt)")
        for clip in plan.clips { print("clip \(clip.title): \(clip.prompt)") }
        project.bible = plan.bible
        project.commonPrompt = plan.commonPrompt
        project.clips = plan.clips
        project.summaryJa = plan.summaryJa
        // The test wants one cut: the last clip if the writer proposed none.
        if !project.clips.dropFirst().contains(where: { $0.connection == .cut }), project.clips.count >= 2 {
            project.clips[project.clips.count - 1].connection = .cut
        }

        let coordinator = GenerationCoordinator(api: H3API())
        let path = try await coordinator.openProject(directory: projectDirectory, name: "H3 Prompt Studio test")
        let h3 = try await coordinator.environment()
        let profile = GenerationProfile(sizeProfile: "custom-672x384", imageSize: "672x384", steps: 8,
                                        seed: 20261201, reuse: 2)
        project.profile = profile

        // The cut's first frame, made by H3cApp's image model from that clip's prompt.
        for index in project.clips.indices where index > 0 && project.clips[index].connection == .cut {
            var still = PromptItem(kind: .image, original: "", level: .original, targetEncoder: .standard)
            still.accepted = AcceptedPrompt(text: project.sentPrompt(for: project.clips[index]), fromCandidate: nil)
            let problems = H3RequestCompiler.problems(still, profile, h3)
            XCTAssertEqual(problems, [])
            let job = await coordinator.run(kind: .image, request: H3RequestCompiler.body(still, profile, seed: 20261201),
                                            projectPath: path, modelName: h3.imageModel?.name) { _ in }
            print("first frame for clip \(index + 1): \(job.state.rawValue) \(job.result?.file ?? job.message ?? "")")
            project.clips[index].firstFramePath = job.result?.path
        }

        // The chain, standard encoder.
        XCTAssertEqual(ClipRequest.problems(project, profile, h3), [])
        print("planned length \(ClipMath.totalFrames(project.clips)) frames")
        let chain = await coordinator.run(kind: .video, request: ClipRequest.body(project, profile, seed: 20261201),
                                          projectPath: path, modelName: h3.videoModel?.name) { _ in }
        print("chain: \(chain.state.rawValue) \(chain.result?.file ?? chain.message ?? "") \(String(format: "%.0f", chain.wallSeconds ?? 0)) s")
        XCTAssertEqual(chain.state, .completed, chain.message ?? "")
        project.jobs = [chain]

        // The 4B encoder: refused as a chain, made clip by clip
        // (H3_LIVE_SKIP_LIGHT=1 leaves this out).
        project.targetEncoder = .qwen3vl4b
        if environment["H3_LIVE_SKIP_LIGHT"] == "1" { project.targetEncoder = .standard }
        if project.targetEncoder != .standard { XCTAssertFalse(ClipRequest.problems(project, profile, h3).isEmpty) }
        for (index, item) in (project.targetEncoder == .standard ? [] : ClipRequest.independentItems(project)).enumerated() {
            XCTAssertEqual(H3RequestCompiler.problems(item, profile, h3), [])
            let job = await coordinator.run(kind: .video, request: H3RequestCompiler.body(item, profile, seed: 20261201),
                                            projectPath: path, modelName: h3.videoModel?.name) { _ in }
            print("4B clip \(index + 1): \(job.state.rawValue) \(job.result?.file ?? job.message ?? "") \(String(format: "%.0f", job.wallSeconds ?? 0)) s")
            XCTAssertEqual(job.state, .completed, job.message ?? "")
            project.jobs = [job] + (project.jobs ?? [])
        }
        if let folder = environment["H3_SAMPLE_STORE"] {
            project.targetEncoder = .standard
            try ClipStore(folder: URL(fileURLWithPath: folder).appendingPathComponent("ClipProjects")).save(project)
            try ClipRequest.storyboard(project).write(to: URL(fileURLWithPath: folder).appendingPathComponent("storyboard.json"))
        }
    }
}
