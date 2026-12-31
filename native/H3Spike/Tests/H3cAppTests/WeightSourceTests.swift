import Foundation
import XCTest
import H3Engine
@testable import H3cApp

/// Where a video job's DiT weights come from (WeightSourceRule): the one
/// decision the form, the API, a chain, Open-H3 and the record share; the
/// environment a job leaves behind; a refused API body leaving the form as
/// it was; and the record's weightSource, old and new.
@MainActor
final class WeightSourceTests: XCTestCase {
    private func request(_ mode: ComputeMode = .attentionCache, stream: Bool = true,
                         source: H3Engine.Int8StreamSource? = .gguf, tensorOps: Bool = true,
                         allLayers: Bool = true, adapters: Int = 0, openH3: Bool = false,
                         correction: Bool = false, cache: Bool = true) -> WeightSourceRequest {
        WeightSourceRequest(computeMode: mode, usesReferences: false, streamChoice: stream,
                            streamSource: source, supportsInt8Cache: tensorOps, allLayers: allLayers,
                            adapterCount: adapters, openH3: openH3, codecopsdCorrection: correction,
                            cachePath: "/cache/dit_int8_v2.cache", cacheExists: cache)
    }

    // MARK: The rule

    func testTheComputeModeAndTheStreamChooseTheSource() {
        XCTAssertEqual(WeightSourceRule.decide(request(.resident)).source, .resident)
        XCTAssertEqual(WeightSourceRule.decide(request(.ssdStreaming)).source, .ssdBF16)
        XCTAssertEqual(WeightSourceRule.decide(request()).source, .ggufInt8)
        XCTAssertEqual(WeightSourceRule.decide(request(source: .comfyInt8)).source, .comfyInt8)
        // Asked for, but the transformer cannot: its cache file.
        let fallback = WeightSourceRule.decide(request(source: nil))
        XCTAssertEqual(fallback.source, .attentionCache)
        XCTAssertEqual(fallback.cachePath, "/cache/dit_int8_v2.cache")
        XCTAssertNil(fallback.problem)
        XCTAssertEqual(WeightSourceRule.decide(request(stream: false, source: .comfyInt8)).source, .attentionCache)
        // Neither resident nor SSD needs or checks a cache file.
        XCTAssertNil(WeightSourceRule.decide(request(.ssdStreaming, cache: false)).problem)
        XCTAssertNil(WeightSourceRule.decide(request(.resident, tensorOps: false)).problem)
    }

    /// weightSourceDecision asks the disk for the cache file only for the
    /// cache source on a GPU with int8 tensor ops: every other decision
    /// must come out the same whatever cacheExists says.
    func testOnlyTheCacheSourceReadsWhetherTheCacheFileExists() {
        let others: [WeightSourceRequest] = [
            request(), request(source: .comfyInt8), request(allLayers: false), request(source: .comfyInt8, adapters: 1),
            request(source: .comfyInt8, openH3: true), request(correction: true), request(tensorOps: false),
            request(stream: false, tensorOps: false), request(.resident), request(.ssdStreaming),
        ]
        for other in others {
            var absent = other
            absent.cacheExists = false
            XCTAssertEqual(WeightSourceRule.decide(absent), WeightSourceRule.decide(other), "\(other)")
        }
        XCTAssertEqual(WeightSourceRule.decide(request(source: nil, cache: false)).problem, .cacheMissing)
        XCTAssertEqual(WeightSourceRule.decide(request(stream: false, cache: false)).problem, .cacheMissing)
    }

    func testWhatEachSourceRefuses() {
        let cases: [(WeightSourceRequest, WeightSourceProblem?)] = [
            (request(tensorOps: false), .noInt8TensorOps),
            (request(stream: false, tensorOps: false), .noInt8TensorOps),
            (request(allLayers: false), .streamWithLayerSkip),
            (request(source: .comfyInt8, allLayers: false), .streamWithLayerSkip),
            (request(stream: false, allLayers: false), nil), // the cache takes layer skipping
            (request(source: .comfyInt8, adapters: 1), .comfyWithAdapters),
            (request(adapters: 3), nil), // the GGUF stream takes LoRA and pi-H3
            (request(source: .comfyInt8, adapters: 2, openH3: true), .comfyWithOpenH3),
            (request(adapters: 2, openH3: true), nil),
            (request(stream: false, source: .comfyInt8, adapters: 2, openH3: true), nil),
            (request(correction: true), .ggufWithCodecCorrection),
            (request(stream: false, correction: true), nil),
            (request(source: .comfyInt8, adapters: 1, correction: true), .comfyWithAdapters),
            (request(stream: false, cache: false), .cacheMissing),
            (request(source: nil, cache: false), .cacheMissing),
            (request(cache: false), nil), // the stream needs no cache file
        ]
        for (index, (input, problem)) in cases.enumerated() {
            XCTAssertEqual(WeightSourceRule.decide(input).problem, problem, "case \(index)")
        }
    }

    func testADecisionSetsTheParamsTheEngineRunsAndPlans() {
        for source in WeightSource.allCases {
            var params = H3GenerationParams()
            params.attentionCachePath = "/stale"
            params.ssdStreaming = true
            params.ggufInt8Stream = true
            WeightSourceDecision(source: source, cachePath: "/cache").apply(to: &params)
            XCTAssertEqual(params.decidedWeightSource, source)
            XCTAssertEqual(params.weightSource(modelDirectory: "/nowhere"), source)
            XCTAssertEqual(params.attentionCachePath, source == .attentionCache ? "/cache" : nil)
        }
        XCTAssertEqual(WeightSource.allCases.map(\.planAttentionCache), [-1, -1, 1, 2, 3])
        // A stream no caller named is not a decision.
        var params = H3GenerationParams()
        params.ggufInt8Stream = true
        XCTAssertNil(params.decidedWeightSource)
    }

    func testWithoutAModelOpenH3AndTheFormAskForTheCacheFile() {
        let model = GenerationViewModel()
        model.ggufInt8StreamOverride = true
        let openH3 = model.openH3WeightSource()
        XCTAssertNotEqual(openH3.source, .comfyInt8)
        XCTAssertEqual(model.currentWeightSource.source, model.effectiveComputeMode == .attentionCache
                       ? .attentionCache : model.effectiveComputeMode == .resident ? .resident : .ssdBF16)
    }

    func testOpenH3SeparatesVideoErrorsFromStateConflicts() throws {
        let model = GenerationViewModel()
        let video = ProjectVideo(url: URL(fileURLWithPath: "/missing.mp4"), record: nil)
        let missing = try XCTUnwrap(model.openH3Refusal(for: video, factor: .two))
        XCTAssertEqual(missing.apiResponse.status, 400)
        XCTAssertEqual(model.openH3Reason(for: video, factor: .two), missing.message)
        XCTAssertEqual(OpenH3Refusal.model("not ready").apiResponse.status, 409)

        let cases: [(WeightSourceRequest, String)] = [
            (request(source: .comfyInt8, adapters: 2, openH3: true), "unsupported_combination"),
            (request(stream: false, adapters: 2, openH3: true, cache: false), "attention_cache_missing")
        ]
        for (input, code) in cases {
            let problem = try XCTUnwrap(WeightSourceRule.decide(input).problem)
            let reply = OpenH3Refusal.weights(problem).apiResponse
            XCTAssertEqual(reply.status, 409)
            let body = try XCTUnwrap(JSONSerialization.jsonObject(with: reply.body) as? [String: String])
            XCTAssertEqual(body["code"], code)
            XCTAssertEqual(body["error"], problem.message)
        }
        XCTAssertNil(WeightSourceRule.decide(request(stream: false, source: .comfyInt8,
                                                    adapters: 2, openH3: true, cache: true)).problem)
    }

    /// "gguf_int8_stream": true asks only the transformers a run's jobs
    /// use: a chain whose clips all run FL2VA is not refused for Ref2VA.
    func testTheStreamRequestAsksOnlyTheTransformersTheRunUses() {
        func job(_ references: Bool, _ problem: WeightSourceProblem? = nil) -> WeightSourceRule.Job {
            WeightSourceRule.Job(usesReferences: references,
                                 decision: WeightSourceDecision(source: .ggufInt8, problem: problem))
        }
        let fl2vaOnly: (Bool) -> Bool = { !$0 }
        func problem(_ jobs: [WeightSourceRule.Job], _ available: @escaping (Bool) -> Bool = fl2vaOnly) -> String? {
            WeightSourceRule.streamRequestProblem(jobs: jobs, available: available, defaultLayers: 50)
        }
        XCTAssertNil(problem([job(false), job(false), job(false), job(false)]))
        XCTAssertTrue(problem([job(true), job(false), job(false), job(false)])?.contains("Ref2VA transformer") == true)
        XCTAssertTrue(problem([job(true), job(false)], { $0 })?.contains("FL2VA transformer") == true)
        XCTAssertNil(problem([job(true), job(false)], { _ in true }))
        // A clip on the cache file it does not need is no reason; a layer
        // skip or an adapter is, from whichever clip.
        XCTAssertNil(problem([job(false), job(false, .cacheMissing)]))
        XCTAssertEqual(problem([job(false), job(false, .streamWithLayerSkip)]),
                       "\"gguf_int8_stream\" cannot be combined with dit_layers below 50")
        XCTAssertEqual(problem([job(false, .comfyWithAdapters)]), WeightSourceProblem.comfyWithAdapters.apiMessage)
    }

    func testMixedChainUsesTheSettingAndRejectsAnExplicitStreamRequest() throws {
        var ref = request(source: nil, cache: true)
        ref.usesReferences = true
        let fl = request(source: .gguf, cache: false)
        let inputs = [ref, fl, fl, fl]
        let jobs = inputs.map { WeightSourceRule.Job(usesReferences: $0.usesReferences,
                                                     decision: WeightSourceRule.decide($0)) }
        XCTAssertTrue(jobs.allSatisfy { $0.decision.problem == nil })
        let sources = jobs.map { $0.decision.source.rawValue }
        XCTAssertEqual(sources, ["attentionCache", "ggufInt8", "ggufInt8", "ggufInt8"])
        var joined = record()
        joined.weightSource = WeightSource.joinedRecordName(sources.map { Optional($0) })
        joined.clipWeightSources = sources
        let saved = try roundTrip(joined)
        XCTAssertEqual(saved.weightSource, "mixed")
        XCTAssertEqual(saved.clipWeightSources, sources)
        // The explicit true override requires support on each used transformer.
        let refusal = WeightSourceRule.streamRequestProblem(jobs: jobs, available: { !$0 }, defaultLayers: 50)
        XCTAssertTrue(refusal?.contains("Ref2VA") == true)
        ref.cacheExists = false
        XCTAssertEqual(WeightSourceRule.decide(ref).problem, .cacheMissing)
    }

    func testEachChainClipRunsTheTransformerOfItsOwnImages() {
        let model = GenerationViewModel()
        let picture = H3ReferenceInput(path: "/a.png")
        let plans = [ChainClipPlan(frames: 121, continues: false),
                     ChainClipPlan(frames: 121, images: .none, continues: true),
                     ChainClipPlan(frames: 121, images: .references([picture]), continues: true),
                     ChainClipPlan(frames: 121, images: .frames(first: "/b.png", last: nil), continues: false),
                     ChainClipPlan(frames: 121, continues: true)]
        XCTAssertEqual(model.chainClipsUseReferences(plans, formReferences: [picture]),
                       [true, false, true, false, true])
        XCTAssertEqual(model.chainClipsUseReferences(plans, formReferences: []),
                       [false, false, true, false, false])
        // Decided once per clip, from the clip's own transformer.
        XCTAssertEqual(model.chainWeightSources(plans).count, plans.count)
    }

    // MARK: The environment a job leaves

    func testTheEnvironmentIsPutBackAsItWas() {
        let names = ["H3_TEST_WEIGHT_UNSET", "H3_TEST_WEIGHT_EMPTY", "H3_TEST_WEIGHT_SET"]
        defer { names.forEach { unsetenv($0) } }
        unsetenv(names[0])
        setenv(names[1], "", 1)
        setenv(names[2], "fused", 1)
        let snapshot = H3EnvironmentSnapshot(names: names)
        snapshot.unsetAll()
        XCTAssertTrue(names.allSatisfy { getenv($0) == nil })
        names.forEach { setenv($0, "other", 1) }
        snapshot.restore()
        XCTAssertNil(getenv(names[0]))
        XCTAssertEqual(getenv(names[1]).map { String(cString: $0) }, "")
        XCTAssertEqual(getenv(names[2]).map { String(cString: $0) }, "fused")
    }

    func testTheJobOwnsAllFiveWeightSourceVariables() {
        XCTAssertEqual(Set(H3Engine.weightSourceVariables),
                       ["H3_GGUF_INT8_STREAM", "H3_COMFY_INT8_STREAM", "H3_ATTENTION_CACHE",
                        "H3_ATTENTION_CACHE_DIR", "H3_INT8_STREAM_MLP"])
        XCTAssertFalse(H3Engine.weightSourceVariables.contains("H3_IMAGE_INT8_DIRECT"))
    }

    // MARK: A refused POST /api/generate leaves the form

    private func generate(_ model: GenerationViewModel, _ body: [String: Any]) throws -> HTTPResponse {
        let data = try JSONSerialization.data(withJSONObject: body)
        return model.handleGenerateRequest(
            HTTPRequest(method: "POST", path: "/api/generate", query: [:], headers: [:], body: data))
    }

    func testARefusedGenerateBodyPutsTheFormBack() throws {
        let model = GenerationViewModel()
        let setting = model.preferences.useGGUFInt8Stream
        defer { model.preferences.useGGUFInt8Stream = setting }
        model.prompt = "the window's prompt"
        let computeMode = model.computeMode
        let loras = model.library.loras
        for before in [nil, true, false] as [Bool?] {
            model.ggufInt8StreamOverride = before
            func assertFormAsBefore(_ what: String) {
                XCTAssertEqual(model.ggufInt8StreamOverride, before, what)
                XCTAssertEqual(model.prompt, "the window's prompt", what)
                XCTAssertEqual(model.computeMode, computeMode, what)
                XCTAssertEqual(model.library.loras, loras, what)
                XCTAssertEqual(model.preferences.useGGUFInt8Stream, setting, what)
                XCTAssertEqual(model.ggufInt8StreamChoice, before ?? setting, what)
            }
            // 400 after the stream's answer was set from the body.
            let bad = try generate(model, ["prompt": "a", "gguf_int8_stream": !(before ?? false),
                                           "compute_mode": "ssdStreaming", "speed_mode": "bogus"])
            XCTAssertEqual(bad.status, 400, "\(String(describing: before))")
            assertFormAsBefore("after the 400, \(String(describing: before))")
            // 409 (no model here) after the whole body went into the form.
            let busy = try generate(model, ["prompt": "b", "gguf_int8_stream": false,
                                            "compute_mode": "attentionCache"])
            XCTAssertEqual(busy.status, 409, "\(String(describing: before))")
            assertFormAsBefore("after the 409, \(String(describing: before))")
            // "from_form" then runs what the window shows (refused here
            // without a model, and the form still as it was).
            XCTAssertEqual(try generate(model, ["from_form": true]).status, 409)
            XCTAssertEqual(model.ggufInt8StreamOverride, before)
        }
    }

    // MARK: The record

    private func record() -> ProjectVideoRecord {
        let draft = ProjectDraft(prompt: "", creationMethod: "text", imageInputMode: "firstLastFrame", firstFrame: nil,
                                 lastFrame: nil, references: [], sizeProfile: "square", seconds: 5, steps: 20,
                                 denoiseReuse: 2, computeMode: "attentionCache", speedMode: "quality",
                                 fastAttention: false, ditLayers: 50, seedFixed: false, seed: "", loras: [])
        return ProjectVideoRecord(video: "a.mp4", completedAt: Date(timeIntervalSince1970: 1_000_000), seed: "7",
                                  seedWasRandom: true, generationSeconds: 1, actualFrameCount: 56, fps: 24,
                                  effectiveDenoiseReuse: 2, ccvAttentionCalls: 0, ccvAttentionDirectCalls: 0,
                                  deviceLine: "M5", appVersion: "test", draft: draft)
    }

    private func roundTrip(_ record: ProjectVideoRecord) throws -> ProjectVideoRecord {
        try ProjectFiles.decoder.decode(ProjectVideoRecord.self, from: ProjectFiles.encoder.encode(record))
    }

    func testAnOldRecordReadsAsNotKnown() throws {
        let data = try ProjectFiles.encoder.encode(record())
        XCTAssertFalse(String(decoding: data, as: UTF8.self).contains("weightSource"))
        let back = try ProjectFiles.decoder.decode(ProjectVideoRecord.self, from: data)
        XCTAssertNil(back.weightSource)
        XCTAssertNil(back.clipWeightSources)
        let line = ResolvedResult(record: back).computeModeLine
        XCTAssertEqual(line, String(localized: "計算方式: \(ComputeMode.attentionCache.label)（重みの読み方は記録されていません）"))
    }

    func testARecordKeepsItsOneSource() throws {
        var single = record()
        single.weightSource = WeightSource.comfyInt8.rawValue
        let back = try roundTrip(single)
        XCTAssertEqual(back.weightSource, "comfyInt8")
        XCTAssertEqual(ResolvedResult(record: back).computeModeLine,
                       String(localized: "計算方式: \(ComputeMode.attentionCache.label)・ComfyUIのint8をそのまま（キャッシュファイルなし）"))
        single.weightSource = WeightSource.attentionCache.rawValue
        XCTAssertEqual(ResolvedResult(record: try roundTrip(single)).computeModeLine,
                       String(localized: "計算方式: \(ComputeMode.attentionCache.label)"))
        single.weightSource = WeightSource.ggufInt8.rawValue
        XCTAssertEqual(ResolvedResult(record: try roundTrip(single)).computeModeLine,
                       String(localized: "計算方式: \(ComputeMode.attentionCache.label)・GGUFから直接（キャッシュファイルなし）"))
    }

    func testAJoinedRecordKeepsEachClipsSourceInOrder() throws {
        XCTAssertEqual(WeightSource.joinedRecordName(["ggufInt8", "ggufInt8"]), "ggufInt8")
        XCTAssertEqual(WeightSource.joinedRecordName(["ggufInt8", "attentionCache"]), "mixed")
        XCTAssertEqual(WeightSource.joinedRecordName(["ggufInt8", nil]), "mixed")
        XCTAssertNil(WeightSource.joinedRecordName([nil, nil]))
        var joined = record()
        joined.weightSource = WeightSource.mixedRecordName
        joined.clipWeightSources = ["ggufInt8", "attentionCache", "unknown"]
        let back = try roundTrip(joined)
        XCTAssertEqual(back.clipWeightSources, ["ggufInt8", "attentionCache", "unknown"])
        let names = [WeightSource.ggufInt8.shortLabel, WeightSource.attentionCache.shortLabel, String(localized: "不明")]
        XCTAssertEqual(ResolvedResult(record: back).computeModeLine,
                       String(localized: "計算方式: クリップごとに異なる（\(names.joined(separator: "、"))）"))
    }

    func testAnUnknownSourceNameStillReads() throws {
        var data = try ProjectFiles.encoder.encode(record())
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        json["weightSource"] = "someLaterSource"
        data = try JSONSerialization.data(withJSONObject: json)
        let back = try ProjectFiles.decoder.decode(ProjectVideoRecord.self, from: data)
        XCTAssertEqual(back.weightSource, "someLaterSource")
        XCTAssertTrue(ResolvedResult(record: back).computeModeLine.contains("someLaterSource"))
    }
}
