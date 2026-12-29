import Foundation

/// Where a video job's DiT weights come from. Decided once per job (the
/// app's WeightSourceRule) and carried by H3GenerationParams'
/// ssdStreaming / attentionCachePath / ggufInt8Stream / int8StreamSource,
/// which the engine turns into h3_params and the environment. The raw
/// values are what a video's record keeps ("weightSource").
public enum WeightSource: String, Codable, Sendable, CaseIterable {
    /// The BF16 DiT kept in memory, no cache file.
    case resident
    /// The BF16 blocks read from the model's file as they run.
    case ssdBF16
    /// The int8 attention cache file (H3AC), its MLP streamed.
    case attentionCache
    /// int8 made on the GPU from a Q4_K/Q8_0 GGUF, no cache file.
    case ggufInt8
    /// A ComfyUI int8 (ConvRot) safetensors' int8 values as stored, no
    /// cache file.
    case comfyInt8

    /// h3_params.plan_attention_cache for h3_plan_generation.
    public var planAttentionCache: Int32 {
        switch self {
        case .resident, .ssdBF16: return -1
        case .attentionCache: return 1
        case .ggufInt8: return 2
        case .comfyInt8: return 3
        }
    }

    /// Whether the job needs no cache file and still runs int8.
    public var isCachelessInt8: Bool { self == .ggufInt8 || self == .comfyInt8 }
}

extension H3GenerationParams {
    /// The source these params ask for. A stream the caller did not name
    /// (int8StreamSource nil) is told from the model's transformer: Ref2VA
    /// exactly when there are references.
    public func weightSource(modelDirectory: String) -> WeightSource {
        if ggufInt8Stream {
            let stream = int8StreamSource ?? H3Engine.int8StreamSource(
                modelDirectory: modelDirectory, usesReferences: !references.isEmpty)
            return stream == .comfyInt8 ? .comfyInt8 : .ggufInt8
        }
        if ssdStreaming { return .ssdBF16 }
        if attentionCachePath != nil { return .attentionCache }
        return .resident
    }

    /// The source when the caller decided it (every app job does), else nil.
    public var decidedWeightSource: WeightSource? {
        if ggufInt8Stream {
            switch int8StreamSource {
            case .gguf?: return .ggufInt8
            case .comfyInt8?: return .comfyInt8
            case nil: return nil
            }
        }
        if ssdStreaming { return .ssdBF16 }
        if attentionCachePath != nil { return .attentionCache }
        return .resident
    }
}

/// The values of some environment variables, taken now, to put back later
/// exactly as they were: unset stays unset, an empty value stays empty.
public struct H3EnvironmentSnapshot: Sendable {
    public let values: [(name: String, value: String?)]

    public init(names: [String]) {
        values = names.map { name in (name, getenv(name).map { String(cString: $0) }) }
    }

    public func unsetAll() {
        for entry in values { unsetenv(entry.name) }
    }

    public func restore() {
        for entry in values {
            if let value = entry.value { setenv(entry.name, value, 1) } else { unsetenv(entry.name) }
        }
    }
}

extension WeightSource {
    /// ProjectVideoRecord.weightSource of a joined video whose clips ran
    /// from more than one source.
    public static let mixedRecordName = "mixed"
    /// A clip whose record does not say (clipWeightSources).
    public static let unknownRecordName = "unknown"

    /// A joined video's weightSource: the clips' one source, "mixed" when
    /// they differ, nil when none says.
    public static func joinedRecordName(_ clips: [String?]) -> String? {
        let known = Set(clips.compactMap { $0 })
        if known.isEmpty { return nil }
        if known.count == 1 && !clips.contains(nil) { return known.first }
        return mixedRecordName
    }
}
