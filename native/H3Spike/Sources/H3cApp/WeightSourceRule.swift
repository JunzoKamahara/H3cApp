import Foundation
import H3Engine

/// Why a video job cannot run from the weight source its settings ask for.
enum WeightSourceProblem: Equatable {
    /// The int8 cache choice on a GPU without int8 tensor ops.
    case noInt8TensorOps
    /// A stream with fewer than the model's layers (h3_dit_setup.c).
    case streamWithLayerSkip
    /// ComfyUI int8 as stored with a LoRA, pi-H3 or Pika-H3-Flex adapter.
    case comfyWithAdapters
    /// ComfyUI int8 as stored for Open-H3, which always adds its refiner
    /// and Turbo LoRAs.
    case comfyWithOpenH3
    /// The GGUF stream with CodecOPSD's reference-row LoRA (参照補正,
    /// h3_dit_codec.c).
    case ggufWithCodecCorrection
    /// The int8 cache file asked for is not there.
    case cacheMissing

    /// What the form, the upscale sheet and a chain say.
    var message: String {
        switch self {
        case .noInt8TensorOps:
            return String(localized: "このGPUではint8キャッシュを使えません。詳細設定の「計算方式」でSSDストリーミングを選んでください")
        case .streamWithLayerSkip:
            return String(localized: "キャッシュファイルなしでint8を使う方式は、層の省略と併用できません。詳細設定で層数を50に戻すか、「キャッシュファイルなしでint8を使う」をオフにしてください")
        case .comfyWithAdapters:
            return String(localized: "ComfyUIのint8をそのまま使う方式は、追加モデル（LoRA・pi-H3）と併用できません。追加モデルをオフにするか、詳細設定の「キャッシュファイルなしでint8を使う」をオフにしてください")
        case .comfyWithOpenH3:
            return String(localized: "Open-H3 再生成は追加モデル（RefinerとTurbo）を使うので、ComfyUIのint8をそのまま使う方式では動きません。詳細設定の「キャッシュファイルなしでint8を使う」をオフにしてください")
        case .ggufWithCodecCorrection:
            return String(localized: "参照補正は、GGUFから直接int8を作る方式とまだ一緒に使えません。参照補正をオフにするか、詳細設定の「キャッシュファイルなしでint8を使う」をオフにしてください")
        case .cacheMissing:
            return String(localized: "int8キャッシュが見つかりません。詳細設定の「計算方式」から作成するか、SSDストリーミングに切り替えてください")
        }
    }

    /// The API's words for it ("gguf_int8_stream" requests).
    var apiMessage: String {
        switch self {
        case .noInt8TensorOps: return "this GPU has no int8 tensor ops for the int8 compute mode"
        case .streamWithLayerSkip: return "\"gguf_int8_stream\" cannot be combined with fewer DiT layers than the model's"
        case .comfyWithAdapters:
            return "\"gguf_int8_stream\": the active model's ComfyUI int8 weights are used as stored, which takes no LoRA or pi-H3 adapter"
        case .comfyWithOpenH3:
            return "\"gguf_int8_stream\": Open-H3 adds its refiner and Turbo LoRAs, which the active model's ComfyUI int8 weights used as stored do not take"
        case .ggufWithCodecCorrection:
            return "\"gguf_int8_stream\": the GGUF int8 stream does not take \"codecopsd_correction\" yet"
        case .cacheMissing: return "the int8 cache of the active model is missing; build it in H3cApp first"
        }
    }

    /// The API's code for it.
    var apiCode: String {
        switch self {
        case .cacheMissing: return "attention_cache_missing"
        case .noInt8TensorOps, .streamWithLayerSkip: return "unsupported_param"
        case .comfyWithAdapters, .comfyWithOpenH3, .ggufWithCodecCorrection: return "unsupported_combination"
        }
    }
}

/// Everything a weight source is decided from, for one job (one clip of a
/// chain): the model's facts and the job's own inputs - never the form as
/// it is when the job runs.
struct WeightSourceRequest: Equatable {
    /// The effective compute mode.
    var computeMode: ComputeMode
    /// Whether the job runs the Ref2VA transformer.
    var usesReferences: Bool
    /// Whether the job asks for int8 without a cache file (an API body's
    /// "gguf_int8_stream", else the setting).
    var streamChoice: Bool
    /// Which way that transformer can stream (H3Engine.int8StreamSource on
    /// a GPU and model family that allow it), or nil.
    var streamSource: H3Engine.Int8StreamSource?
    /// Whether the GPU has the int8 tensor ops.
    var supportsInt8Cache: Bool
    /// Whether every DiT layer runs (no layer skipping).
    var allLayers: Bool
    /// The adapters the job adds: LoRAs, pi-H3, Pika-H3-Flex.
    var adapterCount: Int
    /// Open-H3's regeneration (its refiner and Turbo are in adapterCount).
    var openH3 = false
    /// 参照補正: CodecOPSD's reference-row LoRA.
    var codecopsdCorrection = false
    /// The int8 cache file for that transformer, and whether it is there.
    var cachePath: String?
    var cacheExists: Bool
}

/// The weight source for a WeightSourceRequest, the cache file it reads
/// (attentionCache), and why it cannot run, if it cannot.
struct WeightSourceDecision: Equatable {
    var source: WeightSource
    var cachePath: String?
    var problem: WeightSourceProblem?

    /// Sets params' ssdStreaming, attentionCachePath, ggufInt8Stream and
    /// int8StreamSource for this source: what H3Engine runs and plans.
    func apply(to params: inout H3GenerationParams) {
        params.ssdStreaming = source == .ssdBF16
        params.ggufInt8Stream = source.isCachelessInt8
        params.int8StreamSource = source == .comfyInt8 ? .comfyInt8 : source == .ggufInt8 ? .gguf : nil
        params.attentionCachePath = source == .attentionCache ? cachePath : nil
    }
}

enum WeightSourceRule {
    /// The one rule for the form, the API (validate, generate, external
    /// conditioning), the generation plan, each clip of a chain, Open-H3
    /// and the record.
    static func decide(_ request: WeightSourceRequest) -> WeightSourceDecision {
        switch request.computeMode {
        case .resident: return WeightSourceDecision(source: .resident)
        case .ssdStreaming: return WeightSourceDecision(source: .ssdBF16)
        case .attentionCache: break
        }
        let stream = request.streamChoice ? request.streamSource : nil
        var decision: WeightSourceDecision
        switch stream {
        case .comfyInt8?: decision = WeightSourceDecision(source: .comfyInt8)
        case .gguf?: decision = WeightSourceDecision(source: .ggufInt8)
        case nil: decision = WeightSourceDecision(source: .attentionCache, cachePath: request.cachePath)
        }
        if !request.supportsInt8Cache {
            decision.problem = .noInt8TensorOps
        } else if decision.source.isCachelessInt8 {
            if !request.allLayers {
                decision.problem = .streamWithLayerSkip
            } else if decision.source == .comfyInt8 && request.openH3 {
                decision.problem = .comfyWithOpenH3
            } else if decision.source == .comfyInt8 && request.adapterCount > 0 {
                decision.problem = .comfyWithAdapters
            } else if decision.source == .ggufInt8 && request.codecopsdCorrection {
                decision.problem = .ggufWithCodecCorrection
            }
        } else if request.cachePath == nil || !request.cacheExists {
            decision.problem = .cacheMissing
        }
        return decision
    }

    /// One job of a run for streamRequestProblem: the transformer it runs
    /// (Ref2VA or FL2VA) and its decision.
    struct Job: Equatable {
        var usesReferences: Bool
        var decision: WeightSourceDecision
    }

    /// Why an API body's "gguf_int8_stream": true is refused (a 400), from
    /// the jobs the run has - every clip of つなげて生成, in order, else the
    /// one job: a transformer one of them runs that cannot stream
    /// (`available`), else the first job's problem other than the cache
    /// file it does not need. A transformer no job runs is never asked.
    static func streamRequestProblem(jobs: [Job], available: (Bool) -> Bool,
                                     defaultLayers: Int) -> String? {
        for usesReferences in [false, true] where jobs.contains(where: { $0.usesReferences == usesReferences }) {
            if !available(usesReferences) {
                let transformer = usesReferences ? "Ref2VA" : "FL2VA"
                return "\"gguf_int8_stream\": the active model's \(transformer) transformer is neither a Q4_K/Q8_0 GGUF nor a ComfyUI int8 safetensors of plain MiniMax-H3, or this GPU has no int8 tensor ops"
            }
        }
        for job in jobs {
            guard let problem = job.decision.problem, problem != .cacheMissing else { continue }
            return problem == .streamWithLayerSkip
                ? "\"gguf_int8_stream\" cannot be combined with dit_layers below \(defaultLayers)"
                : problem.apiMessage
        }
        return nil
    }
}

extension GenerationViewModel {
    /// The weight source of a job on this model: `mode` and `usesReferences`
    /// for the transformer, `streamChoice` (the form's when nil), and the
    /// job's own adapters, layers and 参照補正.
    func weightSourceDecision(mode: ComputeMode, usesReferences: Bool, streamChoice: Bool? = nil,
                              adapterCount: Int, allLayers: Bool, codecopsdCorrection: Bool,
                              openH3: Bool = false) -> WeightSourceDecision {
        let cachePath = mode == .attentionCache ? attentionCachePath(usesReferences: usesReferences) : nil
        let choice = streamChoice ?? ggufInt8StreamChoice
        let streamSource = mode == .attentionCache ? int8StreamSource(usesReferences: usesReferences) : nil
        // The disk is asked only when decide reads the answer: the cache
        // source on a GPU with int8 tensor ops - not for int8 without a
        // cache file (the form asks on every redraw).
        let readsCache = mode == .attentionCache && supportsInt8Cache && !(choice && streamSource != nil)
        return WeightSourceRule.decide(WeightSourceRequest(
            computeMode: mode, usesReferences: usesReferences,
            streamChoice: choice, streamSource: streamSource,
            supportsInt8Cache: supportsInt8Cache, allLayers: allLayers,
            adapterCount: adapterCount, openH3: openH3, codecopsdCorrection: codecopsdCorrection,
            cachePath: cachePath,
            cacheExists: readsCache && (cachePath.map { FileManager.default.fileExists(atPath: $0) } ?? false)))
    }

    /// The jobs of the form's run as it is now: every clip's for つなげて
    /// 生成 (chainWeightSources), else the one job.
    var currentWeightSourceJobs: [WeightSourceRule.Job] {
        guard isChained else {
            return [WeightSourceRule.Job(usesReferences: currentUsesReferences, decision: currentWeightSource)]
        }
        let plans = chainClipImagePlans()
        let references = chainClipsUseReferences(plans, formReferences: effectiveReferenceImages)
        return zip(references, chainWeightSources(plans)).map {
            WeightSourceRule.Job(usesReferences: $0, decision: $1)
        }
    }

    /// The form's job as it is now (the first clip's, for a chain).
    var currentWeightSource: WeightSourceDecision {
        weightSourceDecision(mode: effectiveComputeMode, usesReferences: currentUsesReferences,
                             adapterCount: effectiveLoRAs.count,
                             allLayers: speedSettings.ditLayers >= Int32(defaultDitLayers),
                             codecopsdCorrection: useCodecOPSDCorrection)
    }
}

extension WeightSource {
    /// The short name a joined video's 計算方式 lists its clips by.
    var shortLabel: String {
        switch self {
        case .resident: return ComputeMode.resident.summaryLabel
        case .ssdBF16: return ComputeMode.ssdStreaming.summaryLabel
        case .attentionCache: return ComputeMode.attentionCache.summaryLabel
        case .ggufInt8: return String(localized: "GGUFから直接")
        case .comfyInt8: return String(localized: "ComfyUIのint8をそのまま")
        }
    }
}
