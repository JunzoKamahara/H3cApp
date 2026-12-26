import Foundation
import H3Engine

// GET /api/cache and POST /api/cache/clear (GitHub issue #19, C4): what the
// engine keeps between generations, read on its queue, and freeing it while
// nothing runs. Not the GPU memory in use, and nothing else is cleared:
// models, LoRAs, uploads and the int8 cache file stay.

/// The first of a result and a timeout, for waiting on the engine's queue
/// from the main actor without blocking it.
private final class FirstOf<Value: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<Value?, Never>?

    init(_ continuation: CheckedContinuation<Value?, Never>) { self.continuation = continuation }

    func finish(_ value: Value?) {
        lock.lock()
        let waiting = continuation
        continuation = nil
        lock.unlock()
        waiting?.resume(returning: value)
    }
}

private func waitFor<Value: Sendable>(seconds: Double, _ start: (@escaping @Sendable (Value) -> Void) -> Void) async -> Value? {
    await withCheckedContinuation { continuation in
        let first = FirstOf<Value>(continuation)
        DispatchQueue.global().asyncAfter(deadline: .now() + seconds) { first.finish(nil) }
        start { first.finish($0) }
    }
}

struct CacheClearOutcome: Sendable {
    var cleared: Bool
    var before: H3CacheInfo
    var after: H3CacheInfo
}

extension GenerationViewModel {
    static let cacheNote = "What the engine keeps between generations to start the next one sooner. "
        + "Not the GPU memory in use: the model weights and a generation's working memory are not in it."

    /// The 常駐 setting (ModelResidency) as GET /api/capabilities and
    /// GET /api/cache show it: it is set in the app only.
    static func residencyJSON(enabled: Bool, computeMode: ComputeMode,
                              physicalGiB: Double = ModelResidency.physicalGiB) -> [String: Any] {
        let available = ModelResidency.isAvailable(physicalGiB: physicalGiB)
        let keeps: String
        switch ModelResidency.kept(enabled: enabled, computeMode: computeMode, physicalGiB: physicalGiB) {
        case .none: keeps = "nothing"
        case .decoder: keeps = "video_decoder"
        case .ditAndDecoder: keeps = "prepared_dit and video_decoder"
        }
        return ["available": available, "enabled": enabled && available, "keeps": keeps,
                "minimum_memory_gb": Int(ModelResidency.minimumMemoryGiB.rounded(.up)), "set_in": "H3cApp settings (General > Generation)"]
    }

    static func cacheJSON(_ info: H3CacheInfo) -> [String: Any] {
        let format = ISO8601DateFormatter()
        format.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return [
            "taken_at": format.string(from: info.takenAt),
            "items": [
                "conditioning": ["entries": info.conditioningEntries, "bytes": info.conditioningBytes],
                "refined_text": ["bytes": info.refinedTextBytes],
                "adaln": ["bytes": info.adalnBytes],
                // Kept or not; their size is not counted.
                "prepared_dit": ["kept": info.preparedDiT, "bytes": NSNull()] as [String: Any],
                "video_decoder": ["kept": info.videoDecoder, "bytes": NSNull()] as [String: Any],
            ] as [String: Any],
            "counted_bytes": info.countedBytes,
        ]
    }

    /// GET /api/cache. Read on the engine's queue when nothing runs; while
    /// a generation runs, the last reading (after the previous generation),
    /// with "fresh": false.
    func handleCacheRequest() async -> HTTPResponse {
        guard let engine else { return .error(503, "the model is not ready yet", code: "engine_not_ready") }
        let generating = isGenerating || isRunningBatch || engine.hasPendingGeneration
        var info: H3CacheInfo?
        if !generating {
            info = await waitFor(seconds: 2) { done in engine.cacheInfo(done) }
        }
        let fresh = info != nil
        if info == nil { info = engine.lastCacheInfo }
        var body: [String: Any] = info.map(Self.cacheJSON) ?? ["taken_at": NSNull(), "items": [:], "counted_bytes": 0]
        body["fresh"] = fresh
        body["generating"] = generating
        let residency = Self.residencyJSON(enabled: AppPreferences.shared.keepsModelsLoaded, computeMode: defaultComputeMode)
        var kept = ["conditioning", "refined_text"]
        switch residency["keeps"] as? String {
        case "prepared_dit and video_decoder": kept += ["adaln", "prepared_dit", "video_decoder"]
        case "video_decoder": kept += ["adaln", "video_decoder"]
        default: kept.append("adaln during a batch")
        }
        body["kept_between_generations"] = kept
        body["keep_models_loaded"] = residency
        body["note"] = Self.cacheNote
        return .json(200, body)
    }

    /// POST /api/cache/clear: frees the engine's cache when nothing runs.
    /// 409 while a generation, a batch or an int8 cache build is under way,
    /// or when one was asked for before the engine's queue reached the
    /// clear (then nothing is freed).
    func handleCacheClearRequest() async -> HTTPResponse {
        if let closing = AppWork.closingMessage { return .error(503, closing, code: "unavailable") }
        guard let engine else { return .error(503, "the model is not ready yet", code: "engine_not_ready") }
        if isGenerating || isRunningBatch || engine.hasPendingGeneration {
            return .error(409, "a generation is running; clear the cache once it has finished", code: "busy")
        }
        if isBuildingCache { return .error(409, "the int8 cache is being built", code: "busy") }
        let outcome: CacheClearOutcome? = await waitFor(seconds: 10) { done in
            engine.clearCache { cleared, before, after in done(CacheClearOutcome(cleared: cleared, before: before, after: after)) }
        }
        guard let outcome else {
            return .json(202, ["cleared": NSNull(), "state": "queued",
                               "message": "the clear waits behind other work on the engine's queue; GET /api/cache shows when it is done"])
        }
        guard outcome.cleared else {
            return .error(409, "a generation was asked for before the cache could be cleared; nothing was freed", code: "busy")
        }
        return .json(200, ["cleared": true, "before": Self.cacheJSON(outcome.before), "after": Self.cacheJSON(outcome.after),
                           "freed_counted_bytes": outcome.before.countedBytes - outcome.after.countedBytes,
                           "note": Self.cacheNote])
    }
}
