// Async Swift wrapper around libh3.a (see h3.h). Turns the C callback-driven
// h3_generate into an AsyncThrowingStream so SwiftUI can consume progress
// and frame events directly, in-process - no subprocess, no HTTP polling,
// unlike gui/server.py's job model.
import CH3
import Foundation
import Metal

public enum H3GenerationEvent: Sendable {
    case progress(phase: String, completed: Int, total: Int)
    case frame(index: Int, count: Int, width: Int, height: Int)
    case preview(step: Int, steps: Int)
    /// The model's estimate of the finished video latent while it denoises
    /// (see H3GenerationParams.latentPreviewEvery).
    case latentPreview(H3LatentPreview)
    case finished(H3GenerationResult)
}

/// x0 = x_t + sigma * v after a step's model evaluation: channel-major
/// [24, time, height, width] in the DiT's normalized latent space, for a
/// tiny preview decoder.
public struct H3LatentPreview: Sendable {
    public let step: Int
    public let steps: Int
    public let time: Int
    public let height: Int
    public let width: Int
    public let latent: [Float]
}

public struct H3AttentionCacheProgress: Sendable {
    public let completedBlocks: Int
    public let totalBlocks: Int
}

public struct H3DeviceInfo: Sendable {
    public let name: String
    public let architecture: String
    public let unifiedMemory: Bool
    public let metal4: Bool
    /// Highest Apple GPU family the device reports supporting (h3_metal.m
    /// probes MTLGPUFamilyApple1...10 and keeps the highest match). 10 is the
    /// family Apple introduced the Metal 4 hardware tensor/matmul units
    /// (Neural Accelerators) with, first shipping in M5 - this is the real
    /// capability the int8 attention cache path needs, not the device name.
    public let appleGPUFamily: Int
    /// True when this device has the hardware tensor units the int8
    /// attention cache path relies on - mirrors h3_gpu.m's
    /// h3_device_has_tensor_ops(), which checks -supportsFamily: rather than
    /// matching "M5" in the device's marketing name.
    public var hasTensorHardware: Bool { appleGPUFamily >= 10 }
}

/// h3_plan_generation's answer: what a generation's references add and
/// how much memory each stage should need, before anything runs.
public struct H3GenerationPlan: Sendable, Equatable {
    public enum Verdict: Sendable, Equatable {
        /// Fits in memory.
        case ok
        /// Runs, but near or past this Mac's memory: expect swapping.
        case tight
        /// Would not run, or would risk the whole Mac; the engine refuses it.
        case tooLarge
    }
    public let verdict: Verdict
    /// The Qwen text encoder's sequence and the image tokens in it.
    public let textTokens: Int
    public let visionTokens: Int
    public let textFastLimit: Int
    public let textTokenLimit: Int
    /// The DiT's sequence: all of it, the part being generated, and the
    /// reference rows.
    public let ditTokens: Int
    public let ditGeneratedTokens: Int
    public let ditReferenceTokens: Int
    /// DiT compute against the same generation without reference rows.
    public let ditCostRatio: Double
    /// The longest reference video as it will be read (0 frames: none).
    public let referenceVideoFrames: Int
    public let referenceVideoWidth: Int
    public let referenceVideoHeight: Int
    /// Reference pixel-frames the video VAE encodes.
    public let referencePixelFrames: Double
    public let peakBytes: UInt64
    public let memoryBytes: UInt64
    /// "video encoder", "vision encoder", "text encoder", "DiT" or
    /// "video decoder".
    public let peakStage: String
    /// The engine's English explanation; empty when the verdict is ok.
    public let message: String
    /// With CodecOPSD: the dense plan above is an upper bound.
    public var codecopsd: H3CodecOPSDPlan? = nil
}

extension H3GenerationPlan {
    /// From the engine's own plan (h3_plan_generation, h3_image_plan).
    init(_ plan: h3_plan) {
        let verdict: Verdict
        switch Int(plan.verdict) {
        case Int(H3_PLAN_TOO_LARGE.rawValue): verdict = .tooLarge
        case Int(H3_PLAN_TIGHT.rawValue): verdict = .tight
        default: verdict = .ok
        }
        self.init(
            verdict: verdict,
            textTokens: Int(plan.text_tokens),
            visionTokens: Int(plan.vision_tokens),
            textFastLimit: Int(plan.text_fast_limit),
            textTokenLimit: Int(plan.text_token_limit),
            ditTokens: Int(plan.dit_tokens),
            ditGeneratedTokens: Int(plan.dit_generated_tokens),
            ditReferenceTokens: Int(plan.dit_reference_tokens),
            ditCostRatio: plan.dit_cost_ratio,
            referenceVideoFrames: Int(plan.reference_video_frames),
            referenceVideoWidth: Int(plan.reference_video_width),
            referenceVideoHeight: Int(plan.reference_video_height),
            referencePixelFrames: plan.reference_pixel_frames,
            peakBytes: plan.peak_bytes,
            memoryBytes: plan.memory_bytes,
            peakStage: fixedCString(plan.peak_stage),
            message: fixedCString(plan.message))
    }
}

public struct H3GenerationResult: Sendable {
    public let frames: Int
    public let fps: Int
    public let seed: UInt64
    public let outputPath: String
    // The attention path that actually ran (h3_result): full-attention
    // calls served by ccv, and how many took the fast-mode direct path.
    // Both 0 on the standard path.
    public let ccvAttentionCalls: Int
    public let ccvAttentionDirectCalls: Int
    /// What CodecOPSD left out; nil when it was off.
    public var codecopsd: H3CodecOPSDRun? = nil
}

extension H3CodecOPSDRun {
    init(_ stats: h3_codecopsd_stats, config: h3_codecopsd_config) {
        var references: [Reference] = []
        withUnsafeBytes(of: stats.references) { raw in
            let all = raw.bindMemory(to: h3_codecopsd_reference_stats.self)
            for entry in all.prefix(min(Int(stats.reference_count), all.count)) {
                references.append(Reference(index: Int(entry.reference_index),
                                            ditTotal: Int(entry.dit_total),
                                            ditKept: Int(entry.dit_kept)))
            }
        }
        self.init(profileVersion: Int(config.profile_version),
                  maskAlgorithm: "native-v1",
                  textEncoderPruned: config.prune_text_encoder != 0,
                  references: references,
                  ditSequenceBefore: Int(stats.dit_sequence_before),
                  ditSequenceAfter: Int(stats.dit_sequence_after),
                  textRowsBefore: Int(stats.text_rows_before),
                  textRowsAfter: Int(stats.text_rows_after))
    }
}

public enum H3ReferenceKind: Sendable, Equatable {
    case image, video, audio, videoAudio
    /// A RefMod file (H3RefModInfo): a saved reference latent the DiT takes
    /// as a reference without Qwen being shown it.
    case refmod

    var cValue: h3_reference_kind {
        switch self {
        case .image: return H3_REFERENCE_IMAGE
        case .video: return H3_REFERENCE_VIDEO
        case .audio: return H3_REFERENCE_AUDIO
        case .videoAudio: return H3_REFERENCE_VIDEO_AUDIO
        case .refmod: return H3_REFERENCE_REFMOD
        }
    }
}

public struct H3ReferenceInput: Sendable, Identifiable {
    public let id = UUID()
    public var kind: H3ReferenceKind
    public var path: String
    public var audioPath: String?
    public var includeEmbeddedAudio: Bool
    /// RefMods only: 0 < strength <= 1 (1 = the stored latent as it is;
    /// below that it is mixed toward a blurred copy of itself).
    public var strength: Float
    /// RefMods only: the bundle member to use, or -1 for a single-latent
    /// file.
    public var member: Int32

    public init(kind: H3ReferenceKind = .image, path: String, audioPath: String? = nil,
                includeEmbeddedAudio: Bool = false, strength: Float = 1, member: Int32 = -1) {
        self.kind = kind
        self.path = path
        self.audioPath = audioPath
        self.includeEmbeddedAudio = includeEmbeddedAudio
        self.strength = strength
        self.member = member
    }
}

public struct H3LoRAInput: Sendable, Equatable {
    public var path: String
    /// Multiplies the adapter's own alpha/rank scale (1 = as trained).
    public var strength: Float

    public init(path: String, strength: Float = 1) {
        self.path = path
        self.strength = strength
    }
}

/// What h3_lora_inspect found in an adapter file (see h3.h).
public struct H3LoRAInfo: Sendable, Equatable {
    public let blocks: Int
    public let refinerBlocks: Int
    public let projections: Int
    public let unsupported: Int
    public let rankMin: Int
    public let rankMax: Int
    public let format: String
    public let baseModel: String
    /// The sampling the adapter's metadata recommends, when it records one
    /// (DMAD: "... audio shift 2, re-noise step rule ..."): the re-noise
    /// step rule, and an audio sigma shift other than the engine's 3.
    public let recommendsRenoise: Bool
    public let recommendedAudioShift: Double?
    /// A pi-H3 adapter (h3_lora_info.pi_h3): it brings its own 2- or 4-step
    /// time grid, and with its pixel head the frames come from the DiT's
    /// last evaluation instead of the video VAE decoder.
    public enum PiH3: Sendable, Equatable { case none, latent, pixels }
    public let piH3: PiH3
    /// AdaLN factors on the dense time embedding (issue #13's 8-step
    /// Turbo): a curve-form ("pruned") checkpoint takes them only with
    /// H3_TIME_EMBEDDER (h3_lora_info.dense_adaln).
    public let denseAdaLN: Bool

    /// Reads only the safetensors header - cheap enough to call from the UI.
    public static func inspect(path: String) throws -> H3LoRAInfo {
        var info = h3_lora_info()
        var errorBuffer = [CChar](repeating: 0, count: 512)
        let ok = errorBuffer.withUnsafeMutableBufferPointer { errorBuf in
            h3_lora_inspect(path, &info, errorBuf.baseAddress, errorBuf.count)
        }
        guard ok != 0 else { throw H3EngineError.unusableLoRA(String(cString: errorBuffer)) }
        return H3LoRAInfo(
            blocks: Int(info.blocks), refinerBlocks: Int(info.refiner_blocks),
            projections: Int(info.projections), unsupported: Int(info.unsupported),
            rankMin: Int(info.rank_min), rankMax: Int(info.rank_max),
            format: fixedCString(info.format), baseModel: fixedCString(info.base_model),
            recommendsRenoise: info.sampler == Int32(H3_SAMPLER_RENOISE),
            recommendedAudioShift: info.audio_sigma_shift > 0 ? Double(info.audio_sigma_shift) : nil,
            piH3: info.pi_h3 == Int32(H3_PI_H3_PIXELS) ? .pixels :
                  info.pi_h3 == Int32(H3_PI_H3_LATENT) ? .latent : .none,
            denseAdaLN: info.dense_adaln > 0)
    }
}

/// The models a generation leaves loaded for the next one (常駐): nothing,
/// the video decoder, or the prepared DiT and the video decoder.
public enum H3KeptModels: String, Sendable {
    case none, decoder, ditAndDecoder
}

public struct H3GenerationParams: Sendable {
    public var width: Int32 = 512
    public var height: Int32 = 512
    public var renderWidth: Int32 = 0
    public var renderHeight: Int32 = 0
    public var frames: Int32 = 56
    public var steps: Int32 = 20
    public var seed: UInt64 = 42
    public var ditLayers: Int32 = 50
    /// H3_DIT_LAYER_ORDER_HYPERFLOW (0) or H3_DIT_LAYER_ORDER_H3TINY (1).
    public var ditLayerOrder: Int32 = 0
    public var denoiseReuse: Int32 = 1
    public var coreReuse: Int32 = 1
    public var tokenReduction = false
    public var firstFrame: String?
    public var lastFrame: String?
    /// The latent the first/last frame image was generated as (a
    /// .latent.safetensors next to a project image): conditions the clip
    /// as it is when its size is the clip's canvas (h3_params.
    /// first_frame_latent); the engine encodes the image otherwise.
    public var firstFrameLatent: String?
    public var lastFrameLatent: String?
    public var references: [H3ReferenceInput] = []
    // libh3.a reads this from the environment rather than h3_params (see
    // H3_ATTENTION_CACHE in h3_dit.c), so H3Engine sets it just before each
    // call instead of once at process startup - different generation modes
    // (default/Ref2VA) need different prebuilt caches.
    public var attentionCachePath: String?
    // H3_ADALN_CURVE (h3_adaln_curve.h): a ~0.6 GiB curve-form stand-in for
    // the ~24 GiB of dense AdaLN projections, read from the environment like
    // attentionCachePath. Set to a directory: generate() uses
    // adaln_fl2va.curve or adaln_ref2va.curve there - whichever transformer
    // this job runs (Ref2VA exactly when there are references) - building
    // it first when it is missing or was built from other weights (~7 s,
    // reported as phase "AdaLN curve"), and falls back to the dense
    // projections if that fails. Works in every compute mode. nil: the
    // dense projections, as before.
    public var adalnCurveDirectory: String?
    // h3_params.loras: adapters added to the DiT weights, stacked in order.
    // Any published H3 LoRA layout (diffusers, ComfyUI, kohya, native) works
    // with every compute mode - the engine patches resident weights once at
    // load and streamed ones (int8 cache, SSD) as each block streams in.
    public var loras: [H3LoRAInput] = []
    // h3_params.ssd_streaming: keep only two original BF16 DiT blocks
    // resident and read the next from the checkpoint while the GPU runs the
    // current one. It's an alternative to attentionCachePath, not an
    // addition: it runs on the unquantized BF16 weights, so the int8 cache
    // (and H3_INT8_STREAM_MLP) don't apply - generate() clears those
    // instead of passing along a combination the engine would ignore.
    public var ssdStreaming = false
    // The DiT blocks' int8 weights from the model's own file, with no
    // cache file (experimental; H3Engine.int8StreamSource says which way):
    // H3_GGUF_INT8_STREAM=fused (docs/perf/GGUF_INT8_STREAM.ja.md) makes
    // them on the GPU from a GGUF's Q4_K/Q8_0 blocks - the same values as
    // the int8 attention cache; H3_COMFY_INT8_STREAM=1 streams a ComfyUI
    // int8 (ConvRot) safetensors DiT's int8 values as stored, rotating each
    // linear's input - not the cache's values. In place of
    // attentionCachePath and ssdStreaming (generate() and plan() pass SSD
    // streaming for it). Named for the first of the two.
    public var ggufInt8Stream = false
    // Which of the two ggufInt8Stream runs, as the caller decided it for
    // this job (the app's WeightSourceRule). nil: the engine reads the
    // model's transformer (H3Engine.int8StreamSource) itself.
    public var int8StreamSource: H3Engine.Int8StreamSource?
    // What the engine keeps for the next generation beyond the conditioning
    // (H3Engine.cacheTargets): the app's 常駐 setting, on a Mac with the
    // memory for it.
    public var keptModels = H3KeptModels.none
    // h3_params.video_hevc: the MP4's video in HEVC at a constant quality
    // instead of H.264 at an average bitrate.
    public var videoHEVC = false
    // h3_params.video_quality: HEVC's constant quality, 0-1 (0 = 0.85).
    public var videoQuality: Float = 0
    // h3_params.fast_attention: opt-in fast mode (experimental) - ccv's int8
    // attention on M5-class GPUs; see H3Engine.fastAttentionAvailable. The
    // same seed gives a different video than the standard mode. Separate
    // from the speed settings above and never turned on by them.
    public var fastAttention = false
    // h3_params.sparse_attention / sparse_attention_tau: opt-in Sol-Attn
    // (experimental) - ccv's int8 block-sparse attention, same machines as
    // fastAttention and never with it. nil: off; otherwise the threshold.
    public var solTau: Double? = nil
    // h3_params.sampler / audio_sigma_shift: the re-noise step rule and the
    // audio schedule shift a few-step adapter was trained with (DMAD), taken
    // from its metadata; the defaults are the engine's Euler rule and 3.0.
    // Re-noise evaluates every step, so it needs denoiseReuse 1.
    public var renoise = false
    public var audioSigmaShift: Float = 0
    // h3_params.sampler H3_SAMPLER_PIKA_FLEX: Pika-H3-Flex's fixed six-step
    // grid, for its FL2VA adapter alone in `loras`. The engine does not know
    // the adapter; the app turns this on for the published file only.
    public var pikaFlex = false
    var sampler: Int32 {
        Int32(pikaFlex ? H3_SAMPLER_PIKA_FLEX : renoise ? H3_SAMPLER_RENOISE : H3_SAMPLER_EULER)
    }
    // h3_params.forced_audio_path / forced_audio_offset: lip sync. This
    // file's audio, from forcedAudioOffset seconds on, is held as the
    // soundtrack through every denoising step, so only the picture is
    // generated, and the output carries that audio itself.
    public var forcedAudioPath: String?
    public var forcedAudioOffset: Double = 0
    // h3_params.save_latent_path / continue_latent_path / continue_frames:
    // keep this clip's latents (before decoding) for a later continuation,
    // and continue an earlier clip from its latent file - its last
    // continueFrames frames are pinned at the start of this one.
    public var saveLatentPath: String?
    public var continueLatentPath: String?
    public var continueFrames: Int32 = 22
    // h3_params.initial_latent_path / video_sigmas: regeneration from a
    // latent (Open-H3 refinement, hires-fix). The .h3lt must be at exactly
    // this generation's latent grid and frame count; denoising starts from
    // (1 - sigma0) * its video latent + sigma0 * noise with the custom
    // sigma list (strictly decreasing, first in (0, 1], last 0, steps =
    // count - 1), and its audio latent is carried through clean. Cannot be
    // combined with continueLatentPath.
    public var initialLatentPath: String?
    // h3_params.denoise (Issue #19 P2-4): ComfyUI's KSampler denoise from
    // initialLatentPath - 0 or 1 from noise (the latent's audio still
    // kept), below 1 the last steps + 1 sigmas of floor(steps / denoise).
    public var denoise: Float = 0
    public var videoSigmas: [Float] = []
    /// Deliver .latentPreview on every this-many-th model evaluation
    /// (reused steps are not counted; never the last step); 0 is off. Each
    /// costs one wait for the GPU.
    public var latentPreviewEvery: Int32 = 0
    // h3_params.text_projection / text_encoder_directory / text_encoder_lora
    // / text_encoder_lora_strength: a light text encoder in place of H3's
    // own (Qwen3-VL-32B) - a key or projection file,
    // the model folder it reads (a small Qwen3-VL or a Qwen3.5), and for a
    // Qwen3.5 its LoRA. nil: H3's own text encoder.
    public var textProjection: String?
    public var textEncoderDirectory: String?
    public var textEncoderLoRA: String?
    public var textEncoderLoRAStrength: Float = 1
    /// CodecOPSD ("compress references", experimental): leave out the
    /// reference rows the in-process analysis of the pictures and videos
    /// finds redundant (native-v1 masks), and with H3's own text encoder
    /// show it only the kept vision tokens.
    public var codecopsd = false
    /// With `codecopsd`: the reference-row LoRA (参照補正, CodecOPSD-H3-Ref2VA,
    /// checked by the app against its published SHA-256) applied to the kept
    /// reference rows at strength 1; nil runs the pruning alone. Only offered
    /// with Pika-H3-Flex's Ref2VA adapter.
    public var codecopsdAdapterPath: String?
    /// h3_params.external_text_*: text rows made elsewhere (GitHub issue
    /// #19) in place of the prompt and every text encoder. Handed to the
    /// engine only for the length of the C call.
    public var externalText: H3ExternalText? = nil
    /// h3_params.latent_only (GitHub issue #19 Phase 2): stop once the
    /// latents are in saveLatentPath (required) - no VAE, no video file.
    public var latentOnly = false
    public init() {}
}

/// Final latents (h3_av_latents, GitHub issue #19 Phase 2), checked by the
/// engine's reader: the video F32 [24, T, H, W] and the normalized audio
/// F32 [32, 2, A] a generation decodes (little-endian), with the frame
/// count and the size they decode to. The layout of ComfyUI's MiniMax H3
/// latents without their batch dimension.
public struct H3Latents: Sendable, Equatable {
    public var video: Data
    public var audio: Data
    public var latentT: Int
    public var latentH: Int
    public var latentW: Int
    public var audioT: Int
    public var frames: Int
    public var width: Int
    public var height: Int
    /// h3_av_latents_digest: the same latents, the same digest.
    public var sha256: String

    public static let formatVersion = H3_AV_LATENTS_FORMAT_VERSION
    public static let space = H3_AV_LATENTS_SPACE
    public static let family = H3_AV_LATENTS_FAMILY
    public static let maxHeaderBytes = Int(H3_AV_LATENTS_MAX_HEADER)

    init(_ latents: h3_av_latents) {
        let videoCount = 24 * Int(latents.latent_t) * Int(latents.latent_h) * Int(latents.latent_w)
        let audioCount = 64 * Int(latents.audio_t)
        video = Data(bytes: latents.video, count: videoCount * 4)
        audio = Data(bytes: latents.audio, count: audioCount * 4)
        latentT = Int(latents.latent_t)
        latentH = Int(latents.latent_h)
        latentW = Int(latents.latent_w)
        audioT = Int(latents.audio_t)
        frames = Int(latents.frames)
        width = Int(latents.width)
        height = Int(latents.height)
        sha256 = fixedCString(latents.digest)
    }

    /// The latents in a safetensors file held in memory, or why it was
    /// refused (h3_av_latents_parse).
    public static func parse(_ data: Data) -> Result<H3Latents, H3LatentsError> {
        var parsed = h3_av_latents()
        var message = [CChar](repeating: 0, count: 512)
        let ok = data.withUnsafeBytes { raw in
            h3_av_latents_parse(raw.baseAddress, raw.count, &parsed, &message, message.count)
        }
        defer { h3_av_latents_free(&parsed) }
        guard ok == 1, parsed.video != nil, parsed.audio != nil else {
            return .failure(H3LatentsError(message: String(cString: message)))
        }
        return .success(H3Latents(parsed))
    }

    /// The latents of a file a generation wrote (saveLatentPath).
    public static func read(latentFile path: String) -> Result<H3Latents, H3LatentsError> {
        var parsed = h3_av_latents()
        var message = [CChar](repeating: 0, count: 512)
        let ok = h3_av_latents_read_file(path, &parsed, &message, message.count)
        defer { h3_av_latents_free(&parsed) }
        guard ok == 1, parsed.video != nil, parsed.audio != nil else {
            return .failure(H3LatentsError(message: String(cString: message)))
        }
        return .success(H3Latents(parsed))
    }

    /// The latents as a file save_latent_path writes, for initialLatentPath
    /// (read back and compared before it is kept).
    public func writeLatentFile(to path: String) -> Result<Void, H3LatentsError> {
        var message = [CChar](repeating: 0, count: 512)
        let ok = withEngineLatents { latents in h3_av_latents_write_file(&latents, path, &message, message.count) }
        return ok == 1 ? .success(()) : .failure(H3LatentsError(message: String(cString: message)))
    }

    /// The values as the engine's struct, for the length of `body`.
    private func withEngineLatents(_ body: (inout h3_av_latents) -> Int32) -> Int32 {
        video.withUnsafeBytes { videoRaw in
            audio.withUnsafeBytes { audioRaw in
                var latents = h3_av_latents()
                latents.video = UnsafeMutablePointer(mutating: videoRaw.bindMemory(to: Float.self).baseAddress)
                latents.audio = UnsafeMutablePointer(mutating: audioRaw.bindMemory(to: Float.self).baseAddress)
                latents.latent_t = Int32(latentT)
                latents.latent_h = Int32(latentH)
                latents.latent_w = Int32(latentW)
                latents.audio_t = Int32(audioT)
                latents.frames = Int32(frames)
                latents.width = Int32(width)
                latents.height = Int32(height)
                return body(&latents)
            }
        }
    }

    /// The safetensors file h3_av_latents_parse reads (read back before
    /// it is returned).
    public func safetensors() -> Result<Data, H3LatentsError> {
        var message = [CChar](repeating: 0, count: 512)
        var bytes: UnsafeMutableRawPointer?
        var size = 0
        let ok = video.withUnsafeBytes { videoRaw in
            audio.withUnsafeBytes { audioRaw in
                var latents = h3_av_latents()
                latents.video = UnsafeMutablePointer(mutating: videoRaw.bindMemory(to: Float.self).baseAddress)
                latents.audio = UnsafeMutablePointer(mutating: audioRaw.bindMemory(to: Float.self).baseAddress)
                latents.latent_t = Int32(latentT)
                latents.latent_h = Int32(latentH)
                latents.latent_w = Int32(latentW)
                latents.audio_t = Int32(audioT)
                latents.frames = Int32(frames)
                latents.width = Int32(width)
                latents.height = Int32(height)
                return h3_av_latents_write(&latents, &bytes, &size, &message, message.count)
            }
        }
        guard ok == 1, let bytes else { return .failure(H3LatentsError(message: String(cString: message))) }
        return .success(Data(bytesNoCopy: bytes, count: size, deallocator: .free))
    }
}

/// Why latents were refused.
/// What a video or image file holds, as h3_media_probe reads it (POST
/// /api/encode/video, P2-5): its upright size and, for a video, its frame
/// count at 24 fps (0 for an image).
public struct H3MediaInfo: Sendable, Equatable {
    public var width: Int
    public var height: Int
    public var videoFrames: Int

    public static func probe(path: String) -> Result<H3MediaInfo, H3LatentsError> {
        var width: Int32 = 0, height: Int32 = 0, frames: Int32 = 0
        var message = [CChar](repeating: 0, count: 512)
        guard h3_media_probe(path, &width, &height, &frames, &message, message.count) == 1 else {
            return .failure(H3LatentsError(message: String(cString: message)))
        }
        return .success(H3MediaInfo(width: Int(width), height: Int(height), videoFrames: Int(frames)))
    }
}

public struct H3LatentsError: Error, Equatable, Sendable {
    public let message: String
}

/// Checked text rows for h3_params.external_text_*: BF16 [rows, 5120]
/// (little-endian), a tag per row, and the source_profile they came from.
public struct H3ExternalText: Sendable, Equatable {
    public var values: Data
    public var tags: Data
    public var rows: Int
    public var sourceProfile: String
    public init(values: Data, tags: Data, rows: Int, sourceProfile: String) {
        self.values = values
        self.tags = tags
        self.rows = rows
        self.sourceProfile = sourceProfile
    }
}

/// What H3's own text encoder gave for a prompt (h3_text_rows_encode,
/// GitHub issue #19 Phase 1b), already written as the safetensors file
/// POST /api/generate takes as positive_conditioning.
public struct H3EncodedText: Sendable, Equatable {
    public var rows: Int
    public var sourceProfile: String
    /// h3_text_rows_digest: what a generation from the file records.
    public var sha256: String
    public var safetensors: Data
    public init(rows: Int, sourceProfile: String, sha256: String, safetensors: Data) {
        self.rows = rows
        self.sourceProfile = sourceProfile
        self.sha256 = sha256
        self.safetensors = safetensors
    }
}

/// Carries the progress closure through the C callback's opaque pointer.
private final class TextEncodeProgress: @unchecked Sendable {
    let report: @Sendable (Int, Int) -> Void
    init(_ report: @escaping @Sendable (Int, Int) -> Void) { self.report = report }
}

private let textEncodeTrampoline: h3_text_rows_progress = { completed, total, opaque in
    guard let opaque else { return }
    Unmanaged<TextEncodeProgress>.fromOpaque(opaque).takeUnretainedValue().report(Int(completed), Int(total))
}

/// Carries POST /api/encode/video's progress and cancel through the C
/// callback's opaque pointer.
private final class EncodeProgress: @unchecked Sendable {
    let report: @Sendable (Int, Int) -> Void
    let isCancelled: @Sendable () -> Bool
    init(_ report: @escaping @Sendable (Int, Int) -> Void, _ isCancelled: @escaping @Sendable () -> Bool) {
        self.report = report
        self.isCancelled = isCancelled
    }
}

private let encodeTrampoline: h3_encode_progress = { done, total, opaque in
    guard let opaque else { return 0 }
    let box = Unmanaged<EncodeProgress>.fromOpaque(opaque).takeUnretainedValue()
    box.report(Int(done), Int(total))
    return box.isCancelled() ? 1 : 0
}

/// The CodecOPSD settings version this engine speaks
/// (H3_CODECOPSD_PROFILE_VERSION), for the API's capabilities.
public enum H3CodecOPSDProfile {
    public static let version = UInt32(H3_CODECOPSD_PROFILE_VERSION)
}

/// What a CodecOPSD run left out (h3_codecopsd_stats), for the project
/// record. References in input order, visual ones only.
public struct H3CodecOPSDRun: Sendable, Equatable, Codable {
    public struct Reference: Sendable, Equatable, Codable {
        /// Index into the request's references (0-based, all kinds).
        public let index: Int
        public let ditTotal: Int
        public let ditKept: Int
    }
    public var schemaVersion = 1
    public let profileVersion: Int
    /// "native-v1".
    public let maskAlgorithm: String
    /// The text encoder read only the kept vision tokens (H3's own text
    /// encoder; a light one reads them all).
    public let textEncoderPruned: Bool
    public let references: [Reference]
    public let ditSequenceBefore: Int
    public let ditSequenceAfter: Int
    public let textRowsBefore: Int
    public let textRowsAfter: Int
    /// 参照補正: the reference-row LoRA's strength and the SHA-256 of the
    /// file it was read from; nil (absent in older records): pruning alone.
    public var correctionStrength: Float? = nil
    public var correctionSHA256: String? = nil
}

/// h3_plan_generation_ex's answer beside the dense plan: the masks are not
/// known before the references are read.
public struct H3CodecOPSDPlan: Sendable, Equatable {
    /// The dense plan is too large but the masks could bring it in: the
    /// engine reads the references and decides then.
    public let needsMask: Bool
    /// The visual references are under 8% of the DiT's rows: little or no
    /// speed-up.
    public let limitedSpeedup: Bool
    /// The picture and video rows' share of the DiT's sequence.
    public let pictureShare: Double
}

extension H3GenerationParams {
    /// The engine's settings for `codecopsd`: native-v1 masks, no LoRA
    /// (withCodecOPSDConfig adds the 参照補正 file), text-encoder pruning
    /// with H3's own text encoder only.
    var codecopsdConfig: h3_codecopsd_config? {
        guard codecopsd else { return nil }
        var config = h3_codecopsd_config()
        config.struct_size = UInt32(MemoryLayout<h3_codecopsd_config>.size)
        config.profile_version = H3_CODECOPSD_PROFILE_VERSION
        config.strength = 0
        config.mask_method = 1
        config.prune_text_encoder = textProjection == nil ? 1 : 0
        return config
    }
}

/* Matches align_frames() in gui/server.py, itself matching h3_align_frame_count
 * (h3_host.c): the engine only accepts frame counts of the form 5 + 17*k, so a
 * caller offering a "seconds" control has to round up to one itself. Not
 * calling into libh3.a for this since h3_align_frame_count lives in the
 * internal h3_host.h, not the public h3.h surface CH3 exposes. */
public func h3AlignedFrameCount(seconds: Double) -> Int32 {
    /* Saturate rather than trap: `seconds` can come straight from a
     * project.json, so NaN, infinities and huge values must not crash. NaN
     * and anything at or below 5 frames become 5; anything at or above the
     * largest 5 + 17*k that fits Int32 becomes that. */
    let scaled = (seconds * 24).rounded()
    guard scaled > 5 else { return 5 }
    let largest = 2_147_483_644
    guard scaled < Double(largest) else { return Int32(largest) }
    var requested = Int(scaled)
    let remainder = (requested - 5) % 17
    if remainder != 0 {
        requested += 17 - remainder
    }
    return Int32(requested)
}

/* Calls `body` with a C string for `string`, or nil if `string` is nil. */
func withOptionalCString<R>(_ string: String?, _ body: (UnsafePointer<CChar>?) -> R) -> R {
    if let string {
        return string.withCString(body)
    }
    return body(nil)
}

/* The CodecOPSD settings for a call, nil when it is off: with
 * codecopsdAdapterPath the reference-row LoRA at strength 1, its path alive
 * until body returns (the plan and the generation see the same settings). */
func withCodecOPSDConfig<R>(_ params: H3GenerationParams,
                            _ body: (UnsafeMutablePointer<h3_codecopsd_config>?) -> R) -> R {
    guard var config = params.codecopsdConfig else { return body(nil) }
    return withOptionalCString(params.codecopsdAdapterPath) { adapter in
        config.adapter_path = adapter
        config.strength = adapter == nil ? 0 : 1
        return withUnsafeMutablePointer(to: &config) { body($0) }
    }
}

/* The light text encoder's three paths, alive for the call: sets them (and
 * the strength) on cParams before running body. */
private func withTextEncoder<R>(_ params: H3GenerationParams, _ cParams: inout h3_params,
                                _ body: (inout h3_params) -> R) -> R {
    withOptionalCString(params.textProjection) { projection in
        withOptionalCString(params.textEncoderDirectory) { directory in
            withOptionalCString(params.textEncoderLoRA) { lora in
                cParams.text_projection = projection
                cParams.text_encoder_directory = directory
                cParams.text_encoder_lora = lora
                cParams.text_encoder_lora_strength = params.textEncoderLoRAStrength
                return withExternalText(params.externalText, &cParams, body)
            }
        }
    }
}

/* The external rows' bytes, valid only inside body (the engine copies what
 * it keeps). A count that does not match the bytes hands over nothing. */
private func withExternalText<R>(_ text: H3ExternalText?, _ cParams: inout h3_params,
                                 _ body: (inout h3_params) -> R) -> R {
    guard let text, text.rows > 0, text.values.count == text.rows * Int(H3_EXTERNAL_TEXT_WIDTH) * 2, text.tags.count == text.rows else {
        cParams.external_text_values = nil
        cParams.external_text_tags = nil
        cParams.external_text_rows = 0
        cParams.external_text_source = nil
        return body(&cParams)
    }
    return text.values.withUnsafeBytes { values in
        text.tags.withUnsafeBytes { tags in
            text.sourceProfile.withCString { source in
                cParams.external_text_values = values.bindMemory(to: UInt16.self).baseAddress
                cParams.external_text_tags = tags.bindMemory(to: UInt8.self).baseAddress
                cParams.external_text_rows = text.rows
                cParams.external_text_source = source
                defer {
                    cParams.external_text_values = nil
                    cParams.external_text_tags = nil
                    cParams.external_text_rows = 0
                    cParams.external_text_source = nil
                }
                return body(&cParams)
            }
        }
    }
}

/* Same nesting trick as withReferenceArray below, for h3_lora paths. */
private func withLoRAArray<R>(_ loras: [H3LoRAInput], built: [h3_lora] = [],
                              _ body: (UnsafeBufferPointer<h3_lora>) -> R) -> R {
    guard let lora = loras.first else {
        return built.withUnsafeBufferPointer(body)
    }
    let rest = Array(loras.dropFirst())
    return lora.path.withCString { pathC in
        var next = built
        next.append(h3_lora(path: pathC, strength: lora.strength))
        return withLoRAArray(rest, built: next, body)
    }
}

/* Builds the h3_reference array by nesting one withCString/withOptionalCString
 * per path so all of them stay valid for the single call to `body`, without
 * resorting to manual strdup/free bookkeeping. */
private func withReferenceArray<R>(_ references: [H3ReferenceInput], built: [h3_reference] = [],
                                    _ body: (UnsafeBufferPointer<h3_reference>) -> R) -> R {
    guard let reference = references.first else {
        return built.withUnsafeBufferPointer(body)
    }
    let rest = Array(references.dropFirst())
    return reference.path.withCString { pathC in
        withOptionalCString(reference.audioPath) { audioC in
            var next = built
            next.append(h3_reference(kind: reference.kind.cValue, path: pathC, audio_path: audioC,
                                      include_embedded_audio: reference.includeEmbeddedAudio ? 1 : 0,
                                      strength: reference.strength, member: reference.member))
            return withReferenceArray(rest, built: next, body)
        }
    }
}

public enum H3EngineError: Error, LocalizedError {
    case loadFailed(String)
    case generationFailed(String)
    case cacheBuildFailed(String)
    case unusableLoRA(String)
    case unusableRefMod(String)
    case refModExtractFailed(String)
    case textEncodeFailed(String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .loadFailed(let message): return "Failed to load model: \(message)"
        case .generationFailed(let message): return "Generation failed: \(message)"
        case .cacheBuildFailed(let message): return "Attention cache build failed: \(message)"
        case .unusableLoRA(let message): return message
        case .unusableRefMod(let message): return message
        case .refModExtractFailed(let message): return message
        case .textEncodeFailed(let message): return message
        case .cancelled: return "Cancelled"
        }
    }
}

func fixedCString<T>(_ tuple: T) -> String {
    withUnsafeBytes(of: tuple) { raw in
        String(cString: raw.bindMemory(to: CChar.self).baseAddress!)
    }
}

/* A plain polling flag: the generation thread checks it from inside the C
 * callbacks, the caller (main actor) sets it when the user cancels. */
/// Also the image engine's (H3ImageEngine.swift).
final class CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    /// Handed to the engine as h3_params.cancel_requested, so the denoising
    /// loop sees a stop between DiT blocks instead of only at progress
    /// reports (it never sees on_progress's return value). An aligned
    /// 32-bit store, read from the engine's thread.
    let engineFlag: UnsafeMutablePointer<Int32> = {
        let flag = UnsafeMutablePointer<Int32>.allocate(capacity: 1)
        flag.initialize(to: 0)
        return flag
    }()
    var isCancelled: Bool {
        lock.lock(); defer { lock.unlock() }
        return value
    }
    func cancel() {
        lock.lock(); value = true; lock.unlock()
        engineFlag.pointee = 1
    }
    deinit {
        engineFlag.deinitialize(count: 1)
        engineFlag.deallocate()
    }
}

/* h3_frame_callback/h3_progress_callback are plain C function pointers, so
 * they can't capture Swift state directly. This bundles the stream
 * continuation and the cancel flag behind the `callback_opaque` pointer
 * instead, recovered on the other side with Unmanaged. */
private final class GenerationBridge: @unchecked Sendable {
    let continuation: AsyncThrowingStream<H3GenerationEvent, Error>.Continuation
    let cancelFlag: CancelFlag
    init(continuation: AsyncThrowingStream<H3GenerationEvent, Error>.Continuation, cancelFlag: CancelFlag) {
        self.continuation = continuation
        self.cancelFlag = cancelFlag
    }
}

private let h3ProgressTrampoline: h3_progress_callback = { phase, completed, total, opaque in
    guard let opaque else { return 0 }
    let bridge = Unmanaged<GenerationBridge>.fromOpaque(opaque).takeUnretainedValue()
    let phaseName = phase.map { String(cString: $0) } ?? ""
    bridge.continuation.yield(.progress(phase: phaseName, completed: Int(completed), total: Int(total)))
    return bridge.cancelFlag.isCancelled ? 1 : 0
}

/* Same bridging idea as GenerationBridge, for h3_build_attention_cache's
 * single progress callback (no frame callback, no generation result). */
/// Stops an int8 attention cache build started without an engine.
public final class H3CacheBuildStop: @unchecked Sendable {
    let flag = CancelFlag()
    public init() {}
    public func stop() { flag.cancel() }
    public var stopped: Bool { flag.isCancelled }
}

private final class AttentionCacheBridge: @unchecked Sendable {
    let continuation: AsyncThrowingStream<H3AttentionCacheProgress, Error>.Continuation
    let cancelFlag: CancelFlag
    init(continuation: AsyncThrowingStream<H3AttentionCacheProgress, Error>.Continuation, cancelFlag: CancelFlag) {
        self.continuation = continuation
        self.cancelFlag = cancelFlag
    }
}

private let h3AttentionCacheProgressTrampoline: h3_progress_callback = { _, completed, total, opaque in
    guard let opaque else { return 0 }
    let bridge = Unmanaged<AttentionCacheBridge>.fromOpaque(opaque).takeUnretainedValue()
    bridge.continuation.yield(H3AttentionCacheProgress(completedBlocks: Int(completed), totalBlocks: Int(total)))
    return bridge.cancelFlag.isCancelled ? 1 : 0
}

private let h3FrameTrampoline: h3_frame_callback = { framePtr, opaque in
    guard let framePtr, let opaque else { return 0 }
    let bridge = Unmanaged<GenerationBridge>.fromOpaque(opaque).takeUnretainedValue()
    let frame = framePtr.pointee
    if frame.denoise_step >= 0 {
        bridge.continuation.yield(.preview(step: Int(frame.denoise_step), steps: Int(frame.denoise_steps)))
    } else {
        bridge.continuation.yield(.frame(index: Int(frame.frame_index), count: Int(frame.frame_count),
                                          width: Int(frame.width), height: Int(frame.height)))
    }
    return bridge.cancelFlag.isCancelled ? 1 : 0
}

private let h3LatentPreviewTrampoline: h3_latent_preview_callback = { previewPtr, opaque in
    guard let previewPtr, let opaque else { return 0 }
    let bridge = Unmanaged<GenerationBridge>.fromOpaque(opaque).takeUnretainedValue()
    let p = previewPtr.pointee
    let count = Int(p.channels) * Int(p.time) * Int(p.height) * Int(p.width)
    if let latent = p.latent, count > 0 {
        bridge.continuation.yield(.latentPreview(H3LatentPreview(
            step: Int(p.step), steps: Int(p.steps), time: Int(p.time), height: Int(p.height),
            width: Int(p.width), latent: Array(UnsafeBufferPointer(start: latent, count: count)))))
    }
    return bridge.cancelFlag.isCancelled ? 1 : 0
}

/// What the engine keeps between generations, read at `takenAt` (on the
/// engine's queue, never during a generation). Not the GPU memory in use:
/// the model weights and the working buffers of a run are not in it.
public struct H3CacheInfo: Sendable, Equatable {
    public var conditioningEntries: Int
    public var conditioningBytes: Int
    public var refinedTextBytes: Int
    public var adalnBytes: Int
    /// A DiT or video decoder kept ready (their sizes are not counted).
    public var preparedDiT: Bool
    public var videoDecoder: Bool
    public var takenAt: Date

    public init(conditioningEntries: Int = 0, conditioningBytes: Int = 0, refinedTextBytes: Int = 0,
                adalnBytes: Int = 0, preparedDiT: Bool = false, videoDecoder: Bool = false, takenAt: Date) {
        self.conditioningEntries = conditioningEntries
        self.conditioningBytes = conditioningBytes
        self.refinedTextBytes = refinedTextBytes
        self.adalnBytes = adalnBytes
        self.preparedDiT = preparedDiT
        self.videoDecoder = videoDecoder
        self.takenAt = takenAt
    }

    init(_ raw: h3_cache_info, takenAt: Date) {
        self.init(conditioningEntries: Int(raw.embedding_entries), conditioningBytes: Int(raw.embedding_bytes),
                  refinedTextBytes: Int(raw.refined_text_bytes), adalnBytes: Int(raw.adaln_bytes),
                  preparedDiT: raw.prepared_dit != 0, videoDecoder: raw.video_decoder != 0, takenAt: takenAt)
    }

    /// The bytes counted: conditioning, refined text and AdaLN.
    public var countedBytes: Int { conditioningBytes + refinedTextBytes + adalnBytes }
}

public final class H3Engine: @unchecked Sendable {
    /// Every generation and cache build in the process runs on this one
    /// serial queue, so two can never overlap - not from a batch starting
    /// its next video, not from two windows (each has its own H3Engine).
    /// The engine's process-wide state (H3_* environment variables, the
    /// ccv attention backend's single global state, GPU memory) assumes one
    /// generation at a time; UI-level "is generating" checks don't cover
    /// other entry points.
    /// The image engine (H3ImageEngine.swift) runs on it too.
    static let workQueue = DispatchQueue(label: "h3.engine.work", qos: .userInitiated)

    private let ctx: OpaquePointer
    private let modelDirectory: String
    private var currentCancelFlag: CancelFlag?
    /// Generations asked of this engine and not yet finished, and the cache
    /// as last read on workQueue (GET /api/cache, POST /api/cache/clear).
    private let cacheStateLock = NSLock()
    private var pendingGenerations = 0
    private var lastCacheInfoValue: H3CacheInfo?
    private var currentCacheBuildCancelFlag: CancelFlag?
    private var currentRefModExtractCancelFlag: CancelFlag?

    public init(modelDirectory: String) throws {
        guard let ctx = h3_load_dir(modelDirectory) else {
            throw H3EngineError.loadFailed("h3_load_dir returned NULL")
        }
        self.ctx = ctx
        self.modelDirectory = modelDirectory
        h3_cache_set_targets(ctx, Self.cacheTargets(batch: false, kept: .none))
        Self.enginesLock.lock()
        Self.engines.add(self)
        Self.enginesLock.unlock()
    }

    /// What the engine keeps between generations. Always the prompt/
    /// reference conditioning and the token refiner's output (a few MB): a
    /// seed-only rerun or the next batch item skips the text encoder, Qwen
    /// vision, the reference VAE encoder and the refiner. During a batch
    /// also the AdaLN schedule (~150-400 MB, ~8 s per item). The prepared
    /// DiT and VAE decoder only when the generation asks to keep them
    /// (H3GenerationParams.keptModels, the app's 常駐 setting on a Mac with
    /// the memory for it): they save a few seconds on the next video with
    /// the same prompt and hold 4.7 GiB (M5, int8 cache) to 47 GiB (resident
    /// compute mode) between runs (docs/plans/ISSUE19_EXTERNAL_CONDITIONING.ja.md,
    /// Phase 3), too much for a 24 GB Mac. Keeping either keeps the AdaLN
    /// schedule too, which any prompt reuses.
    private static func cacheTargets(batch: Bool, kept: H3KeptModels) -> UInt32 {
        var targets = UInt32(H3_CACHE_CONDITIONING) | UInt32(H3_CACHE_REFINED_TEXT)
        if batch || kept != .none { targets |= UInt32(H3_CACHE_ADALN) }
        if kept != .none { targets |= UInt32(H3_CACHE_DECODER) }
        if kept == .ditAndDecoder { targets |= UInt32(H3_CACHE_DIT) }
        return targets
    }

    /// Between a batch's first and last video (setBatchReuse), and what the
    /// last generation asked to keep. On workQueue only.
    private var batchReuse = false
    private var keptModels = H3KeptModels.none

    /// Every engine alive, so that one starting work frees what the others
    /// keep: each window has its own engine, and only one may hold a model.
    private static let enginesLock = NSLock()
    private static let engines = NSHashTable<H3Engine>.weakObjects()

    /// Frees the prepared DiT and video decoder that engines other than
    /// `except` keep. On workQueue only.
    static func releaseKeptModels(except: H3Engine?) {
        enginesLock.lock()
        let all = engines.allObjects
        enginesLock.unlock()
        for engine in all where engine !== except && engine.keptModels != .none {
            engine.keptModels = .none
            h3_cache_set_targets(engine.ctx, cacheTargets(batch: engine.batchReuse, kept: .none))
        }
    }

    /// Frees the prepared DiT and video decoder every engine keeps, once the
    /// work queued ahead has run: when the 常駐 setting is turned off, and
    /// before other heavy work (images, upscaling) needs the memory.
    public static func releaseAllKeptModels() {
        workQueue.async { releaseKeptModels(except: nil) }
    }

    /// Call with true before the first video of a batch and false after the
    /// last (or a cancel). Queued behind any generation in flight.
    public func setBatchReuse(_ batch: Bool) {
        // Holds the engine (and so its context) until the block has run -
        // a job ahead of it can outlast the window that owns the engine.
        Self.workQueue.async { [self] in
            self.batchReuse = batch
            h3_cache_set_targets(self.ctx, Self.cacheTargets(batch: batch, kept: self.keptModels))
        }
    }

    deinit {
        h3_free(ctx)
    }

    /// The cache as last read: after each generation and each cacheInfo or
    /// clearCache call. nil before the first.
    public var lastCacheInfo: H3CacheInfo? {
        cacheStateLock.lock(); defer { cacheStateLock.unlock() }
        return lastCacheInfoValue
    }

    /// Whether a generation has been asked of this engine and not finished.
    public var hasPendingGeneration: Bool {
        cacheStateLock.lock(); defer { cacheStateLock.unlock() }
        return pendingGenerations > 0
    }

    /// Reads the cache on workQueue (so never during a generation) and
    /// keeps it as lastCacheInfo. Call on workQueue only.
    @discardableResult
    private func recordCacheInfo() -> H3CacheInfo {
        var raw = h3_cache_info()
        h3_cache_get_info(ctx, &raw)
        let info = H3CacheInfo(raw, takenAt: Date())
        cacheStateLock.lock()
        lastCacheInfoValue = info
        cacheStateLock.unlock()
        return info
    }

    /// The cache read on workQueue once the work ahead of it is done;
    /// `done` runs there.
    public func cacheInfo(_ done: @escaping @Sendable (H3CacheInfo) -> Void) {
        Self.workQueue.async { [self] in done(self.recordCacheInfo()) }
    }

    /// Frees what the engine keeps between generations (conditioning,
    /// refined text, AdaLN, a prepared DiT or decoder) on workQueue. If a
    /// generation of this engine has been asked for by then, nothing is
    /// freed and `done` gets cleared false. Models, LoRAs and uploads are
    /// not touched.
    public func clearCache(_ done: @escaping @Sendable (_ cleared: Bool, _ before: H3CacheInfo,
                                                       _ after: H3CacheInfo) -> Void) {
        Self.workQueue.async { [self] in
            let before = self.recordCacheInfo()
            guard !self.hasPendingGeneration else {
                done(false, before, before)
                return
            }
            h3_cache_clear(self.ctx)
            done(true, before, self.recordCacheInfo())
        }
    }

    private func generationAsked() {
        cacheStateLock.lock(); pendingGenerations += 1; cacheStateLock.unlock()
    }

    /// On workQueue at the end of a generation.
    private func generationEnded() {
        cacheStateLock.lock(); pendingGenerations -= 1; cacheStateLock.unlock()
        recordCacheInfo()
    }

    public var device: H3DeviceInfo? {
        guard let device = h3_device(ctx)?.pointee else { return nil }
        return H3DeviceInfo(
            name: fixedCString(device.name),
            architecture: fixedCString(device.architecture),
            unifiedMemory: device.unified_memory != 0,
            metal4: device.metal4 != 0,
            appleGPUFamily: Int(device.apple_gpu_family)
        )
    }

    public func cancelCurrentGeneration() {
        currentCancelFlag?.cancel()
    }

    /// Whether h3_params.fast_attention can be used here: the engine was
    /// built with the ccv backend and the GPU has the neural matrix
    /// accelerators it needs.
    public static var fastAttentionAvailable: Bool { h3_fast_attention_available() != 0 }

    /// Where H3GenerationParams.ggufInt8Stream takes the int8 blocks from.
    public enum Int8StreamSource: Sendable, Equatable {
        /// A GGUF whose block linears are all Q4_K or Q8_0.
        case gguf
        /// A safetensors DiT in ComfyUI's int8 (ConvRot) form. No LoRA or
        /// pi-H3 adapter with it.
        case comfyInt8
    }

    /// Which way H3GenerationParams.ggufInt8Stream can serve this model's
    /// FL2VA (usesReferences false) or Ref2VA transformer, or nil. Reads the
    /// tensor tables only. The engine refuses the stream also with layer
    /// skipping, HyperFlow and a GPU without int8 tensor ops.
    public static func int8StreamSource(modelDirectory: String, usesReferences: Bool) -> Int8StreamSource? {
        let ref2va: Int32 = usesReferences ? 1 : 0
        if h3_gguf_int8_stream_available(modelDirectory, ref2va) != 0 { return .gguf }
        if h3_comfy_int8_stream_available(modelDirectory, ref2va) != 0 { return .comfyInt8 }
        return nil
    }

    /// The environment variables that choose where a video job's DiT
    /// weights come from. generate() owns them for the length of a job;
    /// H3ImageEngine clears them for a still image.
    public static let weightSourceVariables = [
        "H3_GGUF_INT8_STREAM", "H3_COMFY_INT8_STREAM", "H3_ATTENTION_CACHE",
        "H3_ATTENTION_CACHE_DIR", "H3_INT8_STREAM_MLP",
    ]

    /// Whether the transformer the inputs use is curve-form ("pruned": no
    /// time_embedder), so a dense AdaLN LoRA needs H3_TIME_EMBEDDER.
    /// Reads safetensors/GGUF headers only.
    public static func transformerIsCurveForm(modelDirectory: String, usesReferences: Bool) -> Bool {
        let directory = modelDirectory + (usesReferences ? "/Ref2VA/transformer" : "/FL2VA/transformer")
        return h3_adaln_curve_in_dir(directory) != 0
    }

    /// The time embedder a pruned model's dense AdaLN LoRA reads, as the
    /// engine finds it (H3_TIME_EMBEDDER in the app's environment).
    public static var timeEmbedderOption: String? {
        guard let value = ProcessInfo.processInfo.environment["H3_TIME_EMBEDDER"], !value.isEmpty else { return nil }
        return value
    }

    /// Whether H3_LORA_NO_ADALN turns the LoRAs' AdaLN factors off, as
    /// h3_lora.c reads it: set, not empty and not "0".
    public static var loraAdaLNDisabled: Bool {
        guard let value = ProcessInfo.processInfo.environment["H3_LORA_NO_ADALN"] else { return false }
        return !value.isEmpty && value != "0"
    }

    public static func ggufInt8StreamAvailable(modelDirectory: String, usesReferences: Bool) -> Bool {
        int8StreamSource(modelDirectory: modelDirectory, usesReferences: usesReferences) != nil
    }

    /// h3_plan_generation for these settings: reads only the references'
    /// sizes and lengths and the tokenizer, so it takes a fraction of a
    /// second and can run beside a generation (not on workQueue). nil when
    /// the request cannot be planned (a reference that cannot be read, say);
    /// the generation then reports that itself.
    public func plan(prompt: String, params: H3GenerationParams) -> H3GenerationPlan? {
        let promptText = prompt.isEmpty && params.externalText == nil ? " " : prompt
        var cParams = h3_params()
        cParams.width = params.width
        cParams.height = params.height
        cParams.render_width = params.renderWidth
        cParams.render_height = params.renderHeight
        cParams.frames = params.frames
        cParams.steps = params.steps
        cParams.ssd_streaming = params.ssdStreaming || params.ggufInt8Stream ? 1 : 0
        // As generate() will set the environment for this job (below): the
        // plan may run before any generation has, or after one in another
        // mode.
        cParams.plan_text_prefetch_depth = getenv("H3_QWEN_PREFETCH_DEPTH") == nil ? 1 : 0
        cParams.plan_attention_cache = params.weightSource(modelDirectory: modelDirectory).planAttentionCache
        cParams.continue_frames = params.continueFrames
        // The LoRAs' factors are counted; the step rule and what it allows
        // are checked as generate() would.
        cParams.sampler = params.sampler
        cParams.audio_sigma_shift = params.audioSigmaShift
        cParams.dit_layers = params.ditLayers
        cParams.dit_layer_order = params.ditLayerOrder
        cParams.denoise_reuse = params.denoiseReuse
        cParams.core_reuse = params.coreReuse
        cParams.token_reduction = params.tokenReduction ? 1 : 0
        var plan = h3_plan()
        var codecopsdPlan: H3CodecOPSDPlan?
        let planned: Int32 = withLoRAArray(params.loras) { loraBuffer in
        withReferenceArray(params.references) { refBuffer in
            promptText.withCString { promptC in
                withOptionalCString(params.firstFrame) { firstFrameC in
                    withOptionalCString(params.lastFrame) { lastFrameC in
                        withOptionalCString(params.continueLatentPath) { continueLatentC in
                            cParams.first_frame = firstFrameC
                            cParams.last_frame = lastFrameC
                            cParams.continue_latent_path = continueLatentC
                            cParams.references = refBuffer.baseAddress
                            cParams.reference_count = refBuffer.count
                            cParams.loras = loraBuffer.baseAddress
                            cParams.lora_count = loraBuffer.count
                            return withTextEncoder(params, &cParams) { cParams in
                                withCodecOPSDConfig(params) { codec in
                                    guard let codec else {
                                        return h3_plan_generation(ctx, promptC, &cParams, &plan)
                                    }
                                    var codecPlan = h3_codecopsd_plan()
                                    codecPlan.struct_size = UInt32(MemoryLayout<h3_codecopsd_plan>.size)
                                    let planned = h3_plan_generation_ex(ctx, promptC, &cParams, codec, &codecPlan)
                                    plan = codecPlan.plan
                                    codecopsdPlan = H3CodecOPSDPlan(
                                        needsMask: codecPlan.needs_mask != 0,
                                        limitedSpeedup: codecPlan.limited_speedup != 0,
                                        pictureShare: codecPlan.picture_share)
                                    return planned
                                }
                            }
                        }
                    }
                }
            }
        }
        }
        guard planned != 0 else {
            let reason = withUnsafeBytes(of: plan.message) { String(cString: $0.bindMemory(to: CChar.self).baseAddress!) }
            NSLog("h3: the generation could not be planned - %@", reason)
            return nil
        }
        var answer = H3GenerationPlan(plan)
        answer.codecopsd = codecopsdPlan
        return answer
    }

    public func generate(prompt: String, outputPath: String,
                          params: H3GenerationParams) -> AsyncThrowingStream<H3GenerationEvent, Error> {
        return AsyncThrowingStream { continuation in
            let cancelFlag = CancelFlag()
            self.currentCancelFlag = cancelFlag
            let bridge = GenerationBridge(continuation: continuation, cancelFlag: cancelFlag)
            let bridgeHandle = Unmanaged.passRetained(bridge)
            self.generationAsked()

            Self.workQueue.async { [self] in
                defer {
                    self.generationEnded()
                    bridgeHandle.release()
                }
                // Read through self, so the engine - and the context h3_free
                // releases in deinit - lives until this job has finished.
                let ctx = self.ctx

                // What this generation keeps for the next (常駐), and only
                // this engine keeps a model: the other windows' engines
                // let go of theirs first.
                Self.releaseKeptModels(except: self)
                self.keptModels = params.keptModels
                h3_cache_set_targets(ctx, Self.cacheTargets(batch: self.batchReuse, kept: params.keptModels))

                // A GUI app that's occluded or in the background is eligible
                // for App Nap, which lowers CPU/disk I/O priority - measured
                // at ~1.5x slower on this pipeline (see taskpolicy -b trace).
                // Generation is user-requested work, so opt out for its
                // duration.
                let activity = ProcessInfo.processInfo.beginActivity(
                    options: [.userInitiated, .idleSystemSleepDisabled],
                    reason: "Generating video")
                defer { ProcessInfo.processInfo.endActivity(activity) }

                // The weight source's variables for this job only: all
                // five cleared, the source's own set, and every one put back
                // as it was (unset, empty or a value) on every way out of
                // this closure - finished, cancelled or failed - so nothing
                // reaches the next job (a still image's included). The
                // queue is serial, so no other job sees them meanwhile.
                let weightEnvironment = H3EnvironmentSnapshot(names: Self.weightSourceVariables)
                defer { weightEnvironment.restore() }
                weightEnvironment.unsetAll()
                // A transformer that is neither kind gets the GGUF
                // stream's refusal from h3_dit_setup.c.
                switch params.weightSource(modelDirectory: self.modelDirectory) {
                case .comfyInt8:
                    // In place of the cache: h3_dit_setup.c refuses the
                    // stream next to H3_ATTENTION_CACHE.
                    setenv("H3_COMFY_INT8_STREAM", "1", 1)
                case .ggufInt8:
                    setenv("H3_GGUF_INT8_STREAM", "fused", 1)
                case .attentionCache:
                    setenv("H3_ATTENTION_CACHE", params.attentionCachePath ?? "", 1)
                    // Same pairing gui/server.py always used with a cache:
                    // stream FC1/FC2 from it too instead of keeping ~10.8GiB
                    // of int8 MLP resident for every block, which on a 24GB
                    // machine turns into memory pressure on longer clips
                    // (and measured +10s of setup even on a short one).
                    setenv("H3_INT8_STREAM_MLP", "1", 1)
                case .ssdBF16, .resident:
                    // Exclusive with the int8 cache - see
                    // H3GenerationParams.ssdStreaming.
                    break
                }
                // gui/server.py also pins the Qwen text-encoder prefetch
                // depth to 1 (default is 3 on M5) to keep its footprint down.
                if getenv("H3_QWEN_PREFETCH_DEPTH") == nil {
                    setenv("H3_QWEN_PREFETCH_DEPTH", "1", 1)
                }

                if let curveDirectory = params.adalnCurveDirectory {
                    let ref2va = !params.references.isEmpty
                    let curvePath = curveDirectory +
                        (ref2va ? "/adaln_ref2va.curve" : "/adaln_fl2va.curve")
                    let transformerDirectory = self.modelDirectory +
                        (ref2va ? "/Ref2VA/transformer" : "/FL2VA/transformer")
                    if Self.prepareAdaLNCurve(path: curvePath,
                                              transformerDirectory: transformerDirectory,
                                              progressOpaque: bridgeHandle.toOpaque()) {
                        setenv("H3_ADALN_CURVE", curvePath, 1)
                    } else {
                        unsetenv("H3_ADALN_CURVE")
                    }
                    if cancelFlag.isCancelled {
                        continuation.finish(throwing: H3EngineError.cancelled)
                        return
                    }
                } else {
                    unsetenv("H3_ADALN_CURVE")
                }

                // The stream ends only after the pool below has drained, so a
                // caller that starts the next generation as soon as this one
                // ends (a batch) never overlaps its teardown.
                var endStream: () -> Void = { continuation.finish() }

                // One pool per generation, inside the background closure: a
                // system global queue sets up no per-item autorelease pool
                // (AutoreleaseFrequency.never), so without this the Metal
                // objects h3_generate autoreleases would outlive the run.
                // Covers the call and the result handling, and is left on
                // success, failure and cancel alike. It does not replace the
                // engine's own GPU-completion waits.
                autoreleasepool {
                var cParams = h3_params()
                cParams.width = params.width
                cParams.height = params.height
                cParams.render_width = params.renderWidth
                cParams.render_height = params.renderHeight
                cParams.frames = params.frames
                cParams.steps = params.steps
                cParams.seed = params.seed
                cParams.dit_layers = params.ditLayers
                cParams.dit_layer_order = params.ditLayerOrder
                cParams.denoise_reuse = params.denoiseReuse
                cParams.core_reuse = params.coreReuse
                cParams.token_reduction = params.tokenReduction ? 1 : 0
                cParams.ssd_streaming = params.ssdStreaming || params.ggufInt8Stream ? 1 : 0
                cParams.cancel_requested = UnsafePointer(cancelFlag.engineFlag)
                cParams.fast_attention = params.fastAttention ? 1 : 0
                cParams.sparse_attention = params.solTau == nil ? 0 : 1
                cParams.sparse_attention_tau = Float(params.solTau ?? 0)
                cParams.video_hevc = params.videoHEVC ? 1 : 0
                cParams.video_quality = params.videoQuality
                cParams.sampler = params.sampler
                cParams.audio_sigma_shift = params.audioSigmaShift
                cParams.forced_audio_offset = params.forcedAudioOffset
                cParams.continue_frames = params.continueFrames
                cParams.latent_only = params.latentOnly ? 1 : 0
                // The values actually handed to the engine (not the form's
                // labels), for checking presets and defaults end to end.
                NSLog("h3: generation params - %dx%d, %d frames, %d steps, dit_layers %d (order %d), denoise_reuse %d, core_reuse %d, token_reduction %d, fast_attention %d, sparse_attention %d (tau %.2f), ssd_streaming %d, sampler %d, audio_shift %.3g, forced_audio %d (offset %.3f s), continue %d (%d frames), latent preview every %d, seed %llu",
                      cParams.width, cParams.height, cParams.frames, cParams.steps,
                      cParams.dit_layers, cParams.dit_layer_order, cParams.denoise_reuse, cParams.core_reuse,
                      cParams.token_reduction, cParams.fast_attention,
                      cParams.sparse_attention, Double(cParams.sparse_attention_tau), cParams.ssd_streaming,
                      cParams.sampler, Double(cParams.audio_sigma_shift),
                      params.forcedAudioPath == nil ? 0 : 1, params.forcedAudioOffset,
                      params.continueLatentPath == nil ? 0 : 1, params.continueFrames,
                      params.latentPreviewEvery, cParams.seed)
                if let text = params.externalText {
                    NSLog("h3: external text rows - %d rows from %@", text.rows, text.sourceProfile)
                }
                if let projection = params.textProjection {
                    NSLog("h3: light text encoder - %@ on %@%@", projection,
                          params.textEncoderDirectory ?? "(none)",
                          params.textEncoderLoRA.map { " with the LoRA \($0) (\(params.textEncoderLoRAStrength))" } ?? "")
                }
                if params.initialLatentPath != nil || !params.videoSigmas.isEmpty {
                    NSLog("h3: regeneration - initial latent %@, sigmas %@, denoise %g",
                          params.initialLatentPath ?? "(none)",
                          params.videoSigmas.map { String(format: "%.6g", $0) }.joined(separator: ","),
                          Double(params.denoise))
                }
                cParams.denoise = params.denoise
                cParams.on_progress = h3ProgressTrampoline
                cParams.on_frame = h3FrameTrampoline
                if params.latentPreviewEvery > 0 {
                    cParams.latent_preview_every = params.latentPreviewEvery
                    cParams.on_latent_preview = h3LatentPreviewTrampoline
                }
                cParams.callback_opaque = bridgeHandle.toOpaque()

                var codecStats = h3_codecopsd_stats()
                let result: UnsafeMutablePointer<h3_result>? = withLoRAArray(params.loras) { loraBuffer in
                    withReferenceArray(params.references) { refBuffer in
                        outputPath.withCString { outputPathC in
                            prompt.withCString { promptC in
                                withOptionalCString(params.firstFrame) { firstFrameC in
                                    withOptionalCString(params.lastFrame) { lastFrameC in
                                    withOptionalCString(params.forcedAudioPath) { forcedAudioC in
                                    withOptionalCString(params.saveLatentPath) { saveLatentC in
                                    withOptionalCString(params.continueLatentPath) { continueLatentC in
                                    withOptionalCString(params.initialLatentPath) { initialLatentC in
                                    withOptionalCString(params.firstFrameLatent) { firstLatentC in
                                    withOptionalCString(params.lastFrameLatent) { lastLatentC in
                                    params.videoSigmas.withUnsafeBufferPointer { sigmas in
                                        cParams.first_frame_latent = firstLatentC
                                        cParams.last_frame_latent = lastLatentC
                                        cParams.initial_latent_path = initialLatentC
                                        cParams.video_sigmas = sigmas.isEmpty ? nil : sigmas.baseAddress
                                        cParams.video_sigma_count = Int32(sigmas.count)
                                        cParams.output_path = outputPathC
                                        cParams.forced_audio_path = forcedAudioC
                                        cParams.save_latent_path = saveLatentC
                                        cParams.continue_latent_path = continueLatentC
                                        cParams.first_frame = firstFrameC
                                        cParams.last_frame = lastFrameC
                                        cParams.references = refBuffer.baseAddress
                                        cParams.reference_count = refBuffer.count
                                        cParams.loras = loraBuffer.baseAddress
                                        cParams.lora_count = loraBuffer.count
                                        return withTextEncoder(params, &cParams) { cParams in
                                            withCodecOPSDConfig(params) { codec in
                                                guard let codec else {
                                                    return h3_generate(ctx, promptC, &cParams)
                                                }
                                                codecStats.struct_size = UInt32(MemoryLayout<h3_codecopsd_stats>.size)
                                                return h3_generate_ex(ctx, promptC, &cParams, codec, &codecStats)
                                            }
                                        }
                                    }
                                    }
                                    }
                                    }
                                    }
                                    }
                                    }
                                    }
                                }
                            }
                        }
                    }
                }

                if let result {
                    var genResult = H3GenerationResult(
                        frames: Int(result.pointee.frames),
                        fps: Int(result.pointee.fps),
                        seed: result.pointee.seed,
                        outputPath: outputPath,
                        ccvAttentionCalls: Int(result.pointee.ccv_attention_calls),
                        ccvAttentionDirectCalls: Int(result.pointee.ccv_attention_direct_calls)
                    )
                    if let codec = params.codecopsdConfig {
                        genResult.codecopsd = H3CodecOPSDRun(codecStats, config: codec)
                        if params.codecopsdAdapterPath != nil { genResult.codecopsd?.correctionStrength = 1 }
                        NSLog("h3: CodecOPSD - DiT %d -> %d rows, text %d -> %d rows",
                              Int(codecStats.dit_sequence_before), Int(codecStats.dit_sequence_after),
                              Int(codecStats.text_rows_before), Int(codecStats.text_rows_after))
                    }
                    h3_result_free(result)
                    let path = genResult.ccvAttentionCalls == 0 ? "standard" :
                        genResult.ccvAttentionDirectCalls == genResult.ccvAttentionCalls ?
                        "fast (direct)" : "ccv (mixed/bridge)"
                    NSLog("h3: generation finished - fast attention requested: %@, Sol-Attn requested: %@, attention path: %@ (%d ccv calls, %d direct)",
                          params.fastAttention ? "yes" : "no", params.solTau == nil ? "no" : "yes", path,
                          genResult.ccvAttentionCalls, genResult.ccvAttentionDirectCalls)
                    continuation.yield(.finished(genResult))
                } else {
                    let message = h3_last_error(ctx).map { String(cString: $0) } ?? "unknown error"
                    let error = cancelFlag.isCancelled
                        ? H3EngineError.cancelled : H3EngineError.generationFailed(message)
                    endStream = { continuation.finish(throwing: error) }
                }
                }
                // After the pool has drained: what is still allocated on the
                // GPU once this generation's objects are gone.
                if let device = MTLCreateSystemDefaultDevice() {
                    NSLog("h3: device allocated after generation: %.3f GiB",
                          Double(device.currentAllocatedSize) / 1_073_741_824)
                }
                endStream()
            }
        }
    }

    public func cancelCurrentCacheBuild() {
        currentCacheBuildCancelFlag?.cancel()
    }

    public func cancelCurrentRefModExtract() {
        currentRefModExtractCancelFlag?.cancel()
    }

    /// Makes a RefMod file from an image, video or audio file with the
    /// Ref2VA VAE (h3_refmod_extract): on the engine's queue, after any
    /// generation in flight. The stream carries the engine's progress
    /// phases ("refmod read", "video VAE encoder" / "audio VAE encoder",
    /// "refmod refine", "refmod write"; "refmod stack" between the images
    /// of a stack) and ends when the file is written;
    /// cancelCurrentRefModExtract() stops it with H3EngineError.cancelled.
    public func extractRefMod(_ request: H3RefModExtractRequest) -> AsyncThrowingStream<H3GenerationEvent, Error> {
        return AsyncThrowingStream { continuation in
            let cancelFlag = CancelFlag()
            self.currentRefModExtractCancelFlag = cancelFlag
            let bridge = GenerationBridge(continuation: continuation, cancelFlag: cancelFlag)
            let bridgeHandle = Unmanaged.passRetained(bridge)

            Self.workQueue.async { [self] in
                defer { bridgeHandle.release() }
                let activity = ProcessInfo.processInfo.beginActivity(
                    options: [.userInitiated, .idleSystemSleepDisabled],
                    reason: "Extracting a RefMod")
                defer { ProcessInfo.processInfo.endActivity(activity) }

                var errorBuffer = [CChar](repeating: 0, count: 512)
                // A stack's paths as C strings, alive until the call returns.
                let imagePaths: [UnsafePointer<CChar>?] = request.imagePaths.count > 1
                    ? request.imagePaths.map { UnsafePointer(strdup($0)) } : []
                defer { imagePaths.forEach { free(UnsafeMutablePointer(mutating: $0)) } }
                let ok = modelDirectory.withCString { modelC in
                    request.sourcePath.withCString { sourceC in
                        request.outputPath.withCString { outputC in
                            request.name.withCString { nameC in
                                request.description.withCString { descriptionC in
                                    errorBuffer.withUnsafeMutableBufferPointer { errorBuf in
                                        var params = h3_refmod_extract_params()
                                        params.model_dir = modelC
                                        params.source_path = sourceC
                                        params.output_path = outputC
                                        params.name = request.name.isEmpty ? nil : nameC
                                        params.kind = request.kind.cValue
                                        params.mode = Int32(request.mode.cValue.rawValue)
                                        params.resolution_cap = Int32(request.resolutionCap)
                                        params.latent_frames = Int32(request.latentFrames)
                                        params.pool_long_edge = Int32(request.poolLongEdge)
                                        params.optimize_steps = Int32(request.optimizeSteps)
                                        params.max_seconds = Int32(request.maxSeconds)
                                        params.description = request.description.isEmpty ? nil : descriptionC
                                        params.cancel_requested = UnsafePointer(cancelFlag.engineFlag)
                                        return imagePaths.withUnsafeBufferPointer { paths in
                                            params.image_paths = paths.baseAddress
                                            params.image_count = paths.count
                                            return h3_refmod_extract(&params, h3ProgressTrampoline,
                                                                     bridgeHandle.toOpaque(),
                                                                     errorBuf.baseAddress, errorBuf.count)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if ok != 0 {
                    continuation.finish()
                } else {
                    let message = String(cString: errorBuffer)
                    continuation.finish(throwing: cancelFlag.isCancelled
                        ? H3EngineError.cancelled : H3EngineError.refModExtractFailed(message))
                }
            }
        }
    }

    /// H3's own text encoder alone on `prompt` (h3_text_rows_encode): the
    /// rows a generation of that prompt without pictures reads, as the
    /// safetensors file a client sends back. On workQueue after any
    /// generation in flight; counted as a generation, so clearCache waits.
    /// `progress` gets the layers done and their count, on workQueue.
    public func encodeText(prompt: String,
                           progress: @escaping @Sendable (Int, Int) -> Void = { _, _ in }) async throws -> H3EncodedText {
        generationAsked()
        return try await withCheckedThrowingContinuation { continuation in
            Self.workQueue.async { [self] in
                defer { generationEnded() }
                let activity = ProcessInfo.processInfo.beginActivity(
                    options: [.userInitiated, .idleSystemSleepDisabled], reason: "Encoding a prompt")
                defer { ProcessInfo.processInfo.endActivity(activity) }
                let box = Unmanaged.passRetained(TextEncodeProgress(progress))
                defer { box.release() }
                var rows = h3_text_rows()
                defer { h3_text_rows_free(&rows) }
                let encoded = prompt.withCString { h3_text_rows_encode(ctx, $0, &rows, textEncodeTrampoline, box.toOpaque()) }
                guard encoded != 0 else {
                    let message = h3_last_error(ctx).map { String(cString: $0) } ?? "the text encoder failed"
                    continuation.resume(throwing: H3EngineError.textEncodeFailed(message))
                    return
                }
                var bytes: UnsafeMutableRawPointer?
                var size = 0
                var errorBuffer = [CChar](repeating: 0, count: 256)
                let written = errorBuffer.withUnsafeMutableBufferPointer {
                    h3_text_rows_write(&rows, &bytes, &size, $0.baseAddress, $0.count)
                }
                guard written != 0, let bytes else {
                    continuation.resume(throwing: H3EngineError.textEncodeFailed(String(cString: errorBuffer)))
                    return
                }
                let file = Data(bytesNoCopy: bytes, count: size, deallocator: .free)
                continuation.resume(returning: H3EncodedText(rows: rows.rows, sourceProfile: fixedCString(rows.source),
                                                             sha256: fixedCString(rows.digest), safetensors: file))
            }
        }
    }

    /// What POST /api/encode/video encodes (GitHub issue #19 P2-5).
    public enum EncodeSource: Sendable {
        /// A video or image file: a video's frames from `start` seconds on,
        /// with the sound under them, or a still of the image, with silence.
        case media(path: String, isImage: Bool, start: Double)
        /// Interleaved RGB24 [frames, height, width, 3] already at the
        /// latents' size, and optional stereo 32 kHz sound, channel-major
        /// F32 [2, samples] (nil: silence).
        case frames(rgb: Data, pcm: Data?, samples: Int)
    }

    /// Latents from `source` with FL2VA's video and audio VAEs, as
    /// ComfyUI's MiniMax H3 VAEs encode (h3_av_latents_encode /
    /// h3_av_latents_from_media). On workQueue after any generation in
    /// flight, counted as one. `progress` gets the steps done and their
    /// total; once `isCancelled` says so, the encoding stops at the next
    /// step and throws .cancelled.
    public func encodeLatents(_ source: EncodeSource, width: Int, height: Int, frames: Int,
                              isCancelled: @escaping @Sendable () -> Bool = { false },
                              progress: @escaping @Sendable (Int, Int) -> Void = { _, _ in }) async throws -> H3Latents {
        generationAsked()
        return try await withCheckedThrowingContinuation { continuation in
            Self.workQueue.async { [self] in
                defer { generationEnded() }
                let activity = ProcessInfo.processInfo.beginActivity(
                    options: [.userInitiated, .idleSystemSleepDisabled], reason: "Encoding latents")
                defer { ProcessInfo.processInfo.endActivity(activity) }
                let box = Unmanaged.passRetained(EncodeProgress(progress, isCancelled))
                defer { box.release() }
                var latents = h3_av_latents()
                defer { h3_av_latents_free(&latents) }
                var message = [CChar](repeating: 0, count: 512)
                let ok: Int32 = message.withUnsafeMutableBufferPointer { errorBuf in
                    switch source {
                    case .media(let path, let isImage, let start):
                        return h3_av_latents_from_media(modelDirectory, path, isImage ? 1 : 0, Int32(width),
                                                        Int32(height), Int32(frames), start, encodeTrampoline,
                                                        box.toOpaque(), &latents, errorBuf.baseAddress, errorBuf.count)
                    case .frames(let rgb, let pcm, let samples):
                        return rgb.withUnsafeBytes { pixels in
                            func run(_ sound: UnsafePointer<Float>?) -> Int32 {
                                h3_av_latents_encode(modelDirectory, pixels.bindMemory(to: UInt8.self).baseAddress,
                                                     Int32(frames), Int32(width), Int32(height), sound,
                                                     Int32(sound == nil ? 0 : samples), encodeTrampoline,
                                                     box.toOpaque(), &latents, errorBuf.baseAddress, errorBuf.count)
                            }
                            guard let pcm else { return run(nil) }
                            return pcm.withUnsafeBytes { run($0.bindMemory(to: Float.self).baseAddress) }
                        }
                    }
                }
                guard ok == 1, latents.video != nil, latents.audio != nil else {
                    let text = String(cString: message)
                    continuation.resume(throwing: isCancelled() ? H3EngineError.cancelled
                                                                : H3EngineError.generationFailed(text))
                    return
                }
                continuation.resume(returning: H3Latents(latents))
            }
        }
    }

    /// The video of `latents` (h3_decode_latents, GitHub issue #19 Phase
    /// 2): FL2VA's audio and video VAEs, written to `outputPath` at the
    /// size the latents decode to. On workQueue after any generation in
    /// flight, counted as one; cancelCurrentGeneration stops it. The
    /// stream gives progress and then .finished.
    public func decodeLatents(_ latents: H3Latents, outputPath: String, videoHEVC: Bool,
                              videoQuality: Float) -> AsyncThrowingStream<H3GenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            let cancelFlag = CancelFlag()
            self.currentCancelFlag = cancelFlag
            let bridge = GenerationBridge(continuation: continuation, cancelFlag: cancelFlag)
            let bridgeHandle = Unmanaged.passRetained(bridge)
            self.generationAsked()
            Self.workQueue.async { [self] in
                defer {
                    self.generationEnded()
                    bridgeHandle.release()
                }
                let ctx = self.ctx
                let activity = ProcessInfo.processInfo.beginActivity(
                    options: [.userInitiated, .idleSystemSleepDisabled], reason: "Decoding latents")
                defer { ProcessInfo.processInfo.endActivity(activity) }
                var endStream: () -> Void = { continuation.finish() }
                autoreleasepool {
                    var cParams = h3_params()
                    cParams.width = Int32(latents.width)
                    cParams.height = Int32(latents.height)
                    cParams.frames = Int32(latents.frames)
                    cParams.video_hevc = videoHEVC ? 1 : 0
                    cParams.video_quality = videoQuality
                    cParams.cancel_requested = UnsafePointer(cancelFlag.engineFlag)
                    cParams.on_progress = h3ProgressTrampoline
                    cParams.on_frame = h3FrameTrampoline
                    cParams.callback_opaque = bridgeHandle.toOpaque()
                    NSLog("h3: decoding latents - %dx%d, %d frames, sha256 %@", latents.width, latents.height,
                          latents.frames, latents.sha256)
                    let result: UnsafeMutablePointer<h3_result>? = latents.video.withUnsafeBytes { videoRaw in
                        latents.audio.withUnsafeBytes { audioRaw in
                            outputPath.withCString { outputC in
                                cParams.output_path = outputC
                                return h3_decode_latents(ctx, &cParams,
                                                         videoRaw.bindMemory(to: Float.self).baseAddress,
                                                         audioRaw.bindMemory(to: Float.self).baseAddress)
                            }
                        }
                    }
                    if let result {
                        let answer = H3GenerationResult(frames: Int(result.pointee.frames), fps: Int(result.pointee.fps),
                                                        seed: result.pointee.seed, outputPath: outputPath,
                                                        ccvAttentionCalls: 0, ccvAttentionDirectCalls: 0)
                        h3_result_free(result)
                        continuation.yield(.finished(answer))
                    } else {
                        let message = h3_last_error(ctx).map { String(cString: $0) } ?? "unknown error"
                        let error = cancelFlag.isCancelled
                            ? H3EngineError.cancelled : H3EngineError.generationFailed(message)
                        endStream = { continuation.finish(throwing: error) }
                    }
                }
                endStream()
            }
        }
    }

    /// For continuing a video that wasn't generated here: writes a latent
    /// file like a generation's own (h3_continuation_latent_from_video)
    /// from the end of `videoPath`, for a generation at renderWidth x
    /// renderHeight to continue. On the engine's queue, after any
    /// generation in flight.
    public func makeContinuationLatent(videoPath: String, renderWidth: Int, renderHeight: Int,
                                       carryFrames: Int = 22, latentPath: String) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            Self.workQueue.async { [self] in
                var errorBuffer = [CChar](repeating: 0, count: 512)
                let ok = errorBuffer.withUnsafeMutableBufferPointer { errorBuf in
                    h3_continuation_latent_from_video(modelDirectory, videoPath, Int32(renderWidth),
                                                      Int32(renderHeight), Int32(carryFrames), latentPath,
                                                      errorBuf.baseAddress, errorBuf.count)
                }
                if ok != 0 {
                    continuation.resume()
                } else {
                    continuation.resume(throwing: H3EngineError.generationFailed(String(cString: errorBuffer)))
                }
            }
        }
    }

    /// Makes sure `path` holds a curve-form AdaLN file built from
    /// `transformerDirectory`, building it if not. Progress goes to the
    /// generation's own stream (phase "AdaLN curve"), whose cancel flag
    /// also stops the build. Returns whether the file is usable; a failed
    /// build is logged, not fatal - the generation then uses the dense
    /// projections.
    private static func prepareAdaLNCurve(path: String, transformerDirectory: String,
                                          progressOpaque: UnsafeMutableRawPointer) -> Bool {
        if h3_adaln_curve_matches(path, transformerDirectory) != 0 { return true }
        // A curve-form checkpoint (an imported GGUF) carries its own curve;
        // the engine uses it whatever H3_ADALN_CURVE says.
        if h3_adaln_curve_in_dir(transformerDirectory) != 0 { return false }
        try? FileManager.default.createDirectory(
            atPath: (path as NSString).deletingLastPathComponent,
            withIntermediateDirectories: true)
        var errorBuffer = [CChar](repeating: 0, count: 512)
        let ok = errorBuffer.withUnsafeMutableBufferPointer { errorBuf in
            h3_build_adaln_curve(transformerDirectory, path, "h3_shaders.metal", 0, 0,
                                 h3ProgressTrampoline, progressOpaque,
                                 errorBuf.baseAddress, errorBuf.count)
        }
        if ok == 0 {
            NSLog("h3: AdaLN curve not built, using the dense projections: %@",
                  String(cString: errorBuffer))
            return false
        }
        return true
    }

    /// Builds the int8 attention cache the app is missing (see
    /// GenerationViewModel.validationMessage) directly, in-process - no
    /// separate build_attention_cache subprocess. Not tied to this
    /// engine's own ctx (h3_build_attention_cache opens its own GPU
    /// device), but lives here since the app always has an H3Engine
    /// instance already by the time it would offer this.
    public func buildAttentionCache(transformerDirectory: String,
                                    outputPath: String) -> AsyncThrowingStream<H3AttentionCacheProgress, Error> {
        let stop = H3CacheBuildStop()
        currentCacheBuildCancelFlag = stop.flag
        return Self.buildAttentionCache(transformerDirectory: transformerDirectory, outputPath: outputPath, stop: stop)
    }

    /// The same build without an engine (the creation guide makes a new
    /// model's cache before the model is loaded or registered). `stop`
    /// ends it; a stopped or failed build leaves no file at `outputPath`.
    public static func buildAttentionCache(transformerDirectory: String, outputPath: String,
                                           stop: H3CacheBuildStop) -> AsyncThrowingStream<H3AttentionCacheProgress, Error> {
        return AsyncThrowingStream { continuation in
            let cancelFlag = stop.flag
            let bridge = AttentionCacheBridge(continuation: continuation, cancelFlag: cancelFlag)
            let bridgeHandle = Unmanaged.passRetained(bridge)

            Self.workQueue.async {
                defer { bridgeHandle.release() }
                let activity = ProcessInfo.processInfo.beginActivity(
                    options: [.userInitiated, .idleSystemSleepDisabled],
                    reason: "Building attention cache")
                defer { ProcessInfo.processInfo.endActivity(activity) }

                var errorBuffer = [CChar](repeating: 0, count: 512)
                let ok = transformerDirectory.withCString { transformerDirC in
                    outputPath.withCString { outputPathC in
                        "h3_shaders.metal".withCString { shaderPathC in
                            errorBuffer.withUnsafeMutableBufferPointer { errorBuf in
                                h3_build_attention_cache(
                                    transformerDirC, outputPathC, shaderPathC,
                                    h3AttentionCacheProgressTrampoline,
                                    bridgeHandle.toOpaque(),
                                    errorBuf.baseAddress, errorBuf.count)
                            }
                        }
                    }
                }

                if ok != 0 {
                    continuation.finish()
                } else {
                    let message = String(cString: errorBuffer)
                    continuation.finish(throwing: cancelFlag.isCancelled
                        ? H3EngineError.cancelled : H3EngineError.cacheBuildFailed(message))
                }
            }
        }
    }
}
