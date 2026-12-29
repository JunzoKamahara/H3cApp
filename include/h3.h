/* Public API for the h3-metal MiniMax-H3 inference engine. */
#ifndef H3_H
#define H3_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define H3_VERSION "0.1.0-dev"
#define H3_DEFAULT_WIDTH 864
#define H3_DEFAULT_HEIGHT 480
#define H3_DEFAULT_FRAMES 56
#define H3_DEFAULT_STEPS 20
#define H3_DEFAULT_DIT_LAYERS 50
#define H3_MIN_DIT_LAYERS 35
/* Which blocks a layer count below 50 leaves out (h3_params.dit_layer_order). */
#define H3_DIT_LAYER_ORDER_HYPERFLOW 0
#define H3_DIT_LAYER_ORDER_H3TINY 1

typedef struct h3_ctx h3_ctx;
typedef struct h3_result h3_result;

typedef struct {
    size_t embedding_entries;
    size_t embedding_bytes;
    int prepared_dit;
    int video_decoder;
    size_t refined_text_bytes;
    size_t adaln_bytes;
} h3_cache_info;

typedef enum {
    H3_REFERENCE_IMAGE = 1,
    H3_REFERENCE_VIDEO = 2,
    H3_REFERENCE_AUDIO = 3,
    H3_REFERENCE_VIDEO_AUDIO = 4,
    /* A RefMod: a .safetensors file holding an already encoded reference
     * latent (image, video or audio; see h3_refmod.h). It joins the DiT's
     * references like the others but is not shown to Qwen, so the prompt
     * carries no <Picture n> label for it. */
    H3_REFERENCE_REFMOD = 5
} h3_reference_kind;

typedef struct {
    h3_reference_kind kind;
    const char *path;
    const char *audio_path;
    int include_embedded_audio;
    /* H3_REFERENCE_REFMOD only: 0 < strength <= 1 (1 = the stored latent;
     * below that it is mixed toward a blurred copy of itself, as the
     * upstream Apply node does), and member is the 0-based bundle member or
     * -1 for a single-latent file. Ignored for the other kinds. */
    float strength;
    int member;
} h3_reference;

typedef enum {
    H3_REFERENCE_IMAGE_MATCH = 0,
    H3_REFERENCE_IMAGE_MAX = 1
} h3_reference_image_size;

/* One LoRA adapter to apply to the DiT. Several stack additively. The file
 * may use any of the published H3 layouts: diffusers/PEFT (to_q/to_k/to_v,
 * ff.net.*), ComfyUI (diffusion_model.blocks.N.attn.qkv_proj...),
 * unprefixed native names, or kohya (lora_unet_blocks_N_...), with
 * lora_A/lora_B or lora_down/lora_up factors in BF16, F16 or F32. */
typedef struct {
    const char *path;
    /* Multiplies the adapter's own alpha/rank scale (1 = as trained). */
    float strength;
} h3_lora;

/* What h3_lora_inspect found in an adapter file. Tensors outside the DiT
 * block, token-refiner and supported AdaLN projections are counted
 * in `unsupported`. */
typedef struct {
    int blocks;          /* DiT blocks (of 50) with at least one projection */
    int refiner_blocks;  /* token-refiner blocks (of 2) touched */
    int projections;     /* block projections matched in total */
    int unsupported;     /* tensors that will not be applied */
    int rank_min;
    int rank_max;
    char format[16];     /* "diffusers", "comfyui", "native" or "kohya" */
    char base_model[96]; /* from metadata when the trainer recorded it */
    /* The adapter's recommended sampling, when its metadata records one in
     * the DMAD style ("sampling": "4 steps, ..., audio shift 2, re-noise
     * step rule, ..."): sampler is H3_SAMPLER_RENOISE when it names the
     * re-noise rule, audio_sigma_shift is 0 when not given. */
    int sampler;
    float audio_sigma_shift;
    /* DiT blocks with AdaLN factors (excludes final modulation).
     * Dense factors need the original time embedder. Curve factors
     * require a curve of matching width. */
    int adaln_blocks;
    /* A pi-H3 adapter (Lakonik/pi-H3, its single-file ComfyUI layout): the
     * LoRA factors of a 2- or 4-step student plus tensors that replace the
     * checkpoint's own - the AdaLN curve projections, the final layer and,
     * with the pixel head, the last blocks' projections. 0: not one,
     * H3_PI_H3_LATENT: the video VAE decodes its latents,
     * H3_PI_H3_PIXELS: it carries the DWD pixel head. It needs a
     * curve-form (rank 8) checkpoint and samples on its own time grid
     * (h3_pi_h3_schedule_build) in 2 or 4 steps. */
    int pi_h3;
    /* Of such a file's bytes, the two parts that are not LoRA factors kept
     * beside the blocks: the pixel head's weights (dwd_*, read after the
     * DiT) and the whole block projections it replaces (which take the
     * checkpoint's place - resident with the int8 attention cache, streamed
     * with SSD streaming). 0 for a plain LoRA. */
    uint64_t pixel_head_bytes;
    uint64_t replaced_bytes;
    /* The values of those projections: their bytes once resident in int8,
     * whatever the file stores them as (int8, or F16 in the diffusers
     * layout). */
    uint64_t replaced_values;
    /* AdaLN factors on the dense time embedding (adaln_blocks counts curve
     * factors too), final modulation included. A curve-form ("pruned")
     * checkpoint takes them only with H3_TIME_EMBEDDER. */
    int dense_adaln;
} h3_lora_info;

enum {
    H3_PI_H3_LATENT = 1,
    H3_PI_H3_PIXELS = 2
};

typedef struct {
    int width;
    int height;
    int stride;
    const uint8_t *rgb;
    int frame_index;
    int frame_count;
    /* Non-negative only for an intermediate denoising preview. */
    int denoise_step;
    int denoise_steps;
} h3_frame;

typedef int (*h3_frame_callback)(const h3_frame *frame, void *opaque);

/* The model's estimate of the finished video latent while it denoises
 * (x0 = x_t + sigma * v): channel-major F32 [24, time, height, width] in the
 * DiT's normalized latent space, valid only during the callback. For a tiny
 * caller-side preview decoder (such as TAEHV's taeh3); no VAE runs. */
typedef struct {
    const float *latent;
    int channels;
    int time;
    int height;
    int width;
    int step;   /* 1-based denoising step whose model evaluation this is */
    int steps;
} h3_latent_preview;

typedef int (*h3_latent_preview_callback)(const h3_latent_preview *preview,
                                          void *opaque);
typedef int (*h3_progress_callback)(const char *phase, int completed, int total,
                                    void *opaque);

typedef struct {
    int width;
    int height;
    int frames;
    int steps;
    uint64_t seed;
    const char *output_path;
    /* The MP4's video: 0 is H.264 at an average bitrate (width*height*5,
     * at least 9.5 Mbps), 1 is HEVC at a constant quality, which keeps dark
     * scenes from falling apart into blocks (H.264's rate control gives
     * them a fifth of the bitrate). */
    int video_hevc;
    /* HEVC's constant quality, 0-1 (0 = 0.85). Bright, smooth skin needs
     * about 0.9: at 0.85 the encoder spent 2.2 Mbps on a 768x768 close-up
     * and the 16-pixel blocks showed. */
    float video_quality;
    const char *first_frame;
    const char *last_frame;
    /* The latent a first/last frame image was generated as (a safetensors
     * file with "latent" F32 [24, height/16, width/16], normalized, as
     * h3_image_generate leaves it and the app keeps it next to the PNG).
     * When its size is the clip's latent canvas it conditions the clip as
     * it is, in place of encoding the image with the VAE; otherwise - a
     * different size, an unreadable or foreign file - the image is encoded
     * as usual. The image itself is still needed (the vision encoder reads
     * its pixels). NULL: none. */
    const char *first_frame_latent;
    const char *last_frame_latent;
    const h3_reference *references;
    size_t reference_count;
    h3_reference_image_size reference_image_size;
    /* Evaluate one of every N denoiser steps. 1 is the close-reference path,
     * 2 is the validated fast path, and 3 is the aggressive fast path. */
    int denoise_reuse;
    /* Number of DiT residual blocks to retain. 50 is exact. */
    int dit_layers;
    /* With dit_layers below 50, which blocks go first:
     * H3_DIT_LAYER_ORDER_HYPERFLOW (0, the default) drops HyperFlow H3
     * Flash's removed and most shrunk blocks; H3_DIT_LAYER_ORDER_H3TINY (1)
     * drops the blocks H3-Tiny measured as least influential, keeping the
     * ones the audio depends on (docs/plans/H3_TINY_PLAN.ja.md). */
    int dit_layer_order;
    /* Recompute the transformer core every N denoiser steps while refreshing
     * the timestep head each step. 1 is exact, 4 fast, and 6 aggressive. */
    int core_reuse;
    /* Pair adjacent horizontal video tokens through middle DiT blocks while
     * preserving their full-resolution residual. Early noisy evaluations use
     * a deeper reduced interval. This is a validated aggressive speed mode. */
    int token_reduction;
    /* Use one int8 activation scale per FC2 row and the M5 full-K kernel.
     * Faster, but more numerically aggressive than grouped int8. */
    int use_int8_row_fc2;
    /* Restore the released spatial RoPE grid at 256x256. The default applies
     * a visually validated half-scale grid only at that native canvas. */
    int use_reference_rope;
    /* Keep only two original BF16 DiT blocks in memory and overlap reading the
     * next block from the checkpoint with execution of the current block. */
    int ssd_streaming;
    /* How h3_plan_generation should expect the run to go when the caller
     * sets the environment only at generation time. plan_text_prefetch_depth:
     * the Qwen layers read ahead (0: as H3_QWEN_PREFETCH_DEPTH says now, else
     * 3 on M5 and 2 elsewhere). plan_attention_cache: 1 when the int8
     * attention cache will stream the DiT blocks, -1 when the transformer
     * will stay resident, 2 when, with ssd_streaming, the blocks will be
     * made in int8 from the GGUF as they stream (H3_GGUF_INT8_STREAM=fused),
     * 3 when, with ssd_streaming, a ComfyUI int8 checkpoint's int8 values
     * will stream as stored (H3_COMFY_INT8_STREAM=1), 0: as
     * H3_ATTENTION_CACHE, H3_GGUF_INT8_STREAM and H3_COMFY_INT8_STREAM say
     * now. h3_generate
     * ignores both. */
    int plan_text_prefetch_depth;
    int plan_attention_cache;
    /* Optional lower internal model canvas. Both must be zero (exact output
     * canvas) or valid same-aspect dimensions no larger than width/height.
     * The 768*1344 pixel limit applies to this canvas when set; the output
     * may then reach four times that limit. */
    int render_width;
    int render_height;
    /* Force the portable close-reference BF16/MPS MLP implementation instead
     * of the fastest validated native MLP supported by the current GPU. */
    int use_slower_bf16_mlp;
    /* Force the portable close-reference BF16 QKV projection. */
    int use_slower_bf16_qkv;
    /* Force the portable BF16 attention-output projection. */
    int use_slower_bf16_attention_output;
    /* Materialize row-major BF16 after SDPA before int8 quantization. */
    int use_slower_row_major_attention_output;
    /* Keep int8 projection-input quantization as standalone kernels. */
    int use_slower_unfused_int8_inputs;
    /* Keep Q/K norm and RoPE as a separate kernel after int8 QKV. */
    int use_slower_unfused_qkv_rope;
    /* Force scalar BF16 loads in the fused Q/K RMS reducer. */
    int use_slower_scalar_qkv_rms;
    /* Reread int8 dequantization scales from device memory per output. */
    int use_slower_uncached_int8_scales;
    /* Use the generic runtime-bound FC1 TensorOps K loop. */
    int use_slower_dynamic_fc1_k;
    /* Force the original 256-thread FC2 grouped activation quantizer. */
    int use_slower_grouped_quantizer;
    /* Decode and deliver one representative frame after every Euler step. */
    int preview_denoise;
    /* Hand on_latent_preview the clean-latent estimate on every this-many-th
     * model evaluation (reused steps are not counted; never the last step);
     * 0 is off. Each delivery waits for the GPU once. */
    int latent_preview_every;
    h3_latent_preview_callback on_latent_preview;
    h3_frame_callback on_frame;
    h3_progress_callback on_progress;
    void *callback_opaque;
    /* LoRA adapters, applied in every compute mode (resident, int8
     * attention cache, SSD streaming) by patching each block's weights on
     * the GPU as they are loaded or streamed - no fused cache files. */
    const h3_lora *loras;
    size_t lora_count;
    /* Opt-in fast mode (experimental): run the DiT's full attention with
     * ccv's int8 kernel directly on the BF16 head-major Q/K/V. Faster on
     * M5-class GPUs; the same seed gives a different video than the
     * default. Requires h3_fast_attention_available(); fixed for the whole
     * generation. Independent of the other speed settings above. */
    int fast_attention;
    /* Opt-in Sol attention (experimental): ccv's int8 block-sparse
     * attention for the DiT blocks after the first two, with the rows
     * before the target video (text, conditions, audio) kept exact - as
     * pi-H3's publishers apply it. Faster than fast_attention on long
     * sequences; the same seed gives a different video. Requires
     * h3_fast_attention_available() and excludes fast_attention.
     * sparse_attention_tau is ccv's routing threshold (higher keeps fewer
     * exact blocks); 0 means 0.5. */
    int sparse_attention;
    float sparse_attention_tau;
    /* Denoising step rule: H3_SAMPLER_EULER (0, the official pipeline's
     * Euler ODE step) or H3_SAMPLER_RENOISE, which predicts the clean latent
     * at every step and adds fresh seeded noise at the next sigma - the
     * DMD-style rule few-step students such as DMAD are trained with.
     * Re-noise evaluates every step, so it requires denoise_reuse 1.
     * H3_SAMPLER_PIKA_FLEX selects the fixed six-evaluation video/audio
     * grid and the same re-noise rule. Supply the matching FL2VA or
     * Ref2VA adapter at strength 1. No adapter is a schedule-only control.
     * This C option does not identify adapters or change any defaults. */
    int sampler;
    /* Audio sigma-schedule shift. 0 keeps the default (3.0; with a pi-H3
     * adapter, the video's 12, h3_pi_h3_schedule_build); some few-step
     * adapters were trained with another value (DMAD uses 2.0). */
    float audio_sigma_shift;
    /* Forced audio (lip sync): when set, the audio of this file from
     * forced_audio_offset seconds on, as long as the video, is encoded and
     * given to the DiT as clean audio (audio sigma 0) at every denoising
     * step, so only the picture is generated - to match what it hears. The
     * output carries that audio itself. Any format AVFoundation reads;
     * NULL is off. */
    const char *forced_audio_path;
    double forced_audio_offset;
    /* Clip continuation. save_latent_path: also write this generation's
     * final latents (before decoding) to that file. continue_latent_path: a
     * file written that way by an earlier generation at the same size; the
     * last continue_frames frames of it (5, 22, 39 or 56) are pinned at the
     * start of this clip, and the last continue_audio_frames frames' worth
     * of its sound (0 = continue_frames) end where they end, so this clip
     * carries on from it. Its first continue_frames frames repeat the
     * earlier clip's last ones: join the two by cross-fading those. Works
     * in the default (FL2VA) mode without a first frame; with forced audio
     * only the picture is pinned. */
    const char *save_latent_path;
    const char *continue_latent_path;
    int continue_frames;
    int continue_audio_frames;
    /* Optional stop request: when non-NULL, the caller may set *flag to
     * non-zero from any thread, and the generation stops at the next DiT
     * block or step (after finishing the GPU work already in flight) or the
     * next progress report, failing with "generation cancelled". Without
     * it, a stop is only seen at progress reports - the denoising loop
     * does not see on_progress's return value, so it ran to the end. */
    const volatile int *cancel_requested;
    /* Regeneration from a latent (refiners, hires-fix). initial_latent_path
     * is a file written by save_latent_path (or by h3_latent_upscale) at
     * exactly this generation's latent grid and frame count. Denoising then
     * starts from (1 - sigma0) * its video latent + sigma0 * the seeded
     * noise, sigma0 being the first video sigma, and its audio latent is
     * held clean (audio sigma 0) and carried into the output unchanged -
     * unless forced_audio_path replaces it. Cannot be combined with
     * continue_latent_path. */
    const char *initial_latent_path;
    /* How much of initial_latent_path's video is redrawn, as ComfyUI's
     * KSampler denoise (Issue #19 P2-4): 0 (unset) or 1 starts from noise
     * (sigma0 1, the latent's video unused, its audio still kept); a value
     * in (0, 1) runs the last steps + 1 sigmas of the model's own schedule
     * for floor(steps / denoise) steps. Needs initial_latent_path; not with
     * video_sigmas or a pi-H3 adapter (their own grids). */
    float denoise;
    /* Custom video sigma schedule: video_sigma_count values, finite and
     * strictly decreasing, the first in (0, 1], the last exactly 0, so
     * steps must equal video_sigma_count - 1. NULL keeps the released
     * shift-12 grid. The audio grid keeps its own shift at that step
     * count. */
    const float *video_sigmas;
    int video_sigma_count;
    /* A light text encoder in place of H3's own. A Qwen3.5 also reads
     * pictures (first and last frames, image references) with
     * its own vision tower; the others take text only, and none takes
     * reference videos or audio, given audio or a continuation (a
     * Qwen3.5 takes RefMods, which no text encoder is shown):
     * text_projection is a key or projection file (ClipProj, fit.py's
     * matrices, Plato's Key, the H3 projection of Qwen3.5), and
     * text_encoder_directory the model it reads - a small Qwen3-VL or a
     * Qwen3.5, told apart by its weights. text_encoder_lora is an optional
     * LoRA added to a Qwen3.5's layers, at text_encoder_lora_strength
     * (0 means 1). With text_projection NULL the H3_TEXT_PROJECTION
     * environment settings apply (diagnostics), else H3's own encoder. */
    const char *text_projection;
    const char *text_encoder_directory;
    const char *text_encoder_lora;
    float text_encoder_lora_strength;
    /* Text rows computed by another program (Issue #19: ComfyUI's MiniMax
     * H3 text encoder) in place of the prompt and of every text encoder:
     * BF16 [external_text_rows, 5120], what H3's own text encoder gives
     * (external_text_source names how they were made, one of
     * H3_EXTERNAL_TEXT_SOURCES), and external_text_tags [rows], 1 for a
     * language row (NULL: every row is language). Usually from
     * h3_text_rows_parse. Read during h3_plan_generation and h3_generate
     * only; the engine copies what it keeps (the conditioning cache, keyed
     * by the rows' content). The prompt may then be empty and is not read;
     * no tokenizer runs and no text encoder weights are read. Text only:
     * no pictures, references, given audio, continuation, initial latent,
     * light text encoder or CodecOPSD. */
    const uint16_t *external_text_values;
    const uint8_t *external_text_tags;
    size_t external_text_rows;
    const char *external_text_source;
    /* Issue #19 Phase 2: stop once the latents are written to
     * save_latent_path (required): no audio or video VAE, no output file,
     * no frames. The result gives the size, frame count and seed. With a
     * pi-H3 pixel-head adapter the file holds the velocity head's latent
     * (as H3_PI_H3_VAE=1 decodes), not what the pixel head would draw. */
    int latent_only;
} h3_params;

enum {
    H3_SAMPLER_EULER = 0,
    H3_SAMPLER_RENOISE = 1,
    H3_SAMPLER_PIKA_FLEX = 2
};

/* The step rules as a table (h3_sampler): what a front end needs to know
 * about one without naming it. */
typedef struct {
    int id;                    /* H3_SAMPLER_* */
    const char *name;          /* "euler", "renoise", "pika-flex" */
    /* It evaluates every step, so h3_params.denoise_reuse must be 1. */
    int evaluates_every_step;
} h3_sampler_info;

/* NULL for an id that is not a sampler. */
const h3_sampler_info *h3_sampler(int id);
int h3_sampler_count(void);

/* The ways the DiT's weights are held during the denoise, as a table
 * (h3_compute_mode). h3_generate picks one from h3_params.ssd_streaming and
 * whether an attention cache is given; a front end reads what each needs. */
enum {
    H3_COMPUTE_ATTENTION_CACHE = 0,  /* blocks streamed from the int8 attention cache */
    H3_COMPUTE_RESIDENT = 1,         /* the whole transformer in memory */
    H3_COMPUTE_SSD_STREAMING = 2     /* blocks streamed from the original weights */
};

typedef struct {
    int id;                    /* H3_COMPUTE_* */
    const char *name;          /* "attentionCache", "resident", "ssdStreaming" */
    int needs_tensor_ops;      /* only on a GPU with the int8 tensor-op path (M5) */
    int needs_cache_file;      /* runs from a cache built once per model */
    int streams_blocks;        /* holds one block at a time, not the transformer */
} h3_compute_mode_info;

/* NULL for an id that is not a compute mode. */
const h3_compute_mode_info *h3_compute_mode(int id);
int h3_compute_mode_count(void);

/* Model families: the kinds of transformer a model folder can hold, and
 * what each takes. The engine refuses a generation whose parameters ask a
 * family for something it cannot do (h3_model_family_problem); a front end
 * reads the same table to offer only what applies. */
enum {
    H3_FAMILY_H3 = 0,          /* MiniMax H3 and its plain re-publications */
    H3_FAMILY_HYPERFLOW = 1,   /* HyperFlow H3 Flash */
    H3_FAMILY_H3_IMAGE = 2     /* MiniMax H3 Image: still images (h3_image.h) */
};

enum {
    H3_CAN_LORA = 1u << 0,             /* h3_params.loras */
    H3_CAN_RENOISE = 1u << 1,          /* samplers other than Euler */
    H3_CAN_STEP_REUSE = 1u << 2,       /* denoise_reuse, core_reuse, token_reduction */
    H3_CAN_LAYER_SKIP = 1u << 3,       /* dit_layers below the default */
    H3_CAN_CUSTOM_SIGMAS = 1u << 4,    /* video_sigmas */
    H3_CAN_AUDIO_SHIFT = 1u << 5,      /* audio_sigma_shift other than the default */
    H3_CAN_ATTENTION_CACHE = 1u << 6,  /* the int8 attention cache */
    H3_CAN_ADALN_CURVE = 1u << 7       /* curve-form AdaLN files */
};

#define H3_FAMILY_MAX_STEP_CHOICES 8

typedef struct {
    int id;                    /* H3_FAMILY_* */
    const char *name;          /* "h3", "hyperflow": stable, for records */
    const char *label;         /* "MiniMax H3", "HyperFlow H3 Flash" */
    /* The step counts it samples in; step_choice_count 0 means any. */
    int step_choices[H3_FAMILY_MAX_STEP_CHOICES];
    int step_choice_count;
    int default_steps;
    unsigned capabilities;     /* H3_CAN_* */
} h3_model_family_info;

/* NULL for an id that is not a family. */
const h3_model_family_info *h3_model_family(int id);
int h3_model_family_count(void);

/* NULL when `params` ask the family for nothing it cannot do, else what
 * the first such thing is, as the rest of a sentence ("it samples in 4, 6
 * or 8 steps"). */
const char *h3_model_family_problem(const h3_model_family_info *family,
                                    const h3_params *params);

#define H3_PARAMS_DEFAULT { \
    .width = H3_DEFAULT_WIDTH, .height = H3_DEFAULT_HEIGHT, \
    .frames = H3_DEFAULT_FRAMES, .steps = H3_DEFAULT_STEPS, \
    .seed = UINT64_C(42), .reference_image_size = H3_REFERENCE_IMAGE_MATCH, \
    .denoise_reuse = 1, .dit_layers = H3_DEFAULT_DIT_LAYERS, .core_reuse = 1, \
    .sampler = H3_SAMPLER_EULER \
}

typedef struct {
    char name[128];
    char architecture[128];
    uint64_t physical_memory;
    uint64_t recommended_working_set;
    uint64_t max_buffer_length;
    int apple_gpu_family;
    int metal4;
    int unified_memory;
} h3_device_info;

typedef struct {
    uint64_t bytes;
    uint64_t tensor_bytes;
    size_t files;
    size_t tensors;
} h3_component_info;

typedef struct {
    h3_component_info text_encoder;
    h3_component_info fl2va_transformer;
    h3_component_info ref2va_transformer;
    h3_component_info video_vae;
    h3_component_info audio_vae;
} h3_model_info;

struct h3_result {
    int width;
    int height;
    int frames;
    int fps;
    int sample_rate;
    uint64_t seed;
    /* Full-attention calls this generation served by ccv, and how many of
     * those took the direct path (both 0 on the default MPS path) - the
     * attention path that actually ran, not just the one requested. */
    uint64_t ccv_attention_calls;
    uint64_t ccv_attention_direct_calls;
};

/* Load model metadata and initialize the Metal device. Weights remain unmapped. */
h3_ctx *h3_load_dir(const char *model_dir);
void h3_free(h3_ctx *ctx);

const char *h3_last_error(const h3_ctx *ctx);
const h3_device_info *h3_device(const h3_ctx *ctx);
const h3_model_info *h3_model(const h3_ctx *ctx);

/* Interactive-session reuse. Disabled by default so one-shot callers retain
 * the original phase-by-phase memory lifetime. Each target is kept for the
 * next h3_generate call whose request matches its key, one entry each:
 *   CONDITIONING  text/reference conditioning; host memory, a few MB.
 *                 Hit when only the seed (or DiT/decoder settings) changed.
 *   DIT           the prepared DiT; ~1.5 GiB more held between calls, and
 *                 its key does not cover the int8 attention-cache file or
 *                 LoRA file contents (only their environment/path).
 *   DECODER       the video VAE decoder; ~2.7 GiB held between calls.
 * h3_cache_set_enabled(ctx, 1) is all three; turning a target off frees it. */
enum {
    H3_CACHE_CONDITIONING = 1u << 0,
    H3_CACHE_DIT = 1u << 1,
    H3_CACHE_DECODER = 1u << 2,
    H3_CACHE_ALL = H3_CACHE_CONDITIONING | H3_CACHE_DIT | H3_CACHE_DECODER,
    /* Parts of preparing a DiT that don't depend on the seed, for when the
     * DiT itself is not kept (e.g. the items of a batch):
     *   REFINED_TEXT  the token refiner's output; a few MB of host memory.
     *                 Same model, embedding and LoRA files/strengths.
     *   ADALN         the AdaLN schedule, before layer pruning; time rows x
     *                 50 blocks of BF16, a few hundred MB. Same model, steps
     *                 and condition kinds - any prompt. */
    H3_CACHE_REFINED_TEXT = 1u << 3,
    H3_CACHE_ADALN = 1u << 4
};
void h3_cache_set_targets(h3_ctx *ctx, unsigned targets);
void h3_cache_set_enabled(h3_ctx *ctx, int enabled);
void h3_cache_clear(h3_ctx *ctx);
void h3_cache_get_info(const h3_ctx *ctx, h3_cache_info *info);

/* Continuing a video that wasn't generated here: writes a latent file like
 * the one save_latent_path writes, from the end of the video at
 * video_path, for a generation at render_width x render_height to continue
 * (continue_latent_path with continue_frames up to carry_frames: 22, 39 or
 * 56). Its last carry_frames frames (24 fps, scaled to fill the canvas and
 * centred) are encoded with the model's video VAE in the layout generated
 * clips have - 17-frame chunks and a 5-frame one, each starting afresh -
 * and the sound under them (silence without an audio track) with the audio
 * VAE. Returns 1 on success. */
int h3_continuation_latent_from_video(const char *model_dir,
                                      const char *video_path,
                                      int render_width, int render_height,
                                      int carry_frames,
                                      const char *latent_path,
                                      char *error, size_t error_size);

/* 1 when h3_params.fast_attention can be used: the engine was built with
 * the ccv backend (CCV_DIR) and this Mac's GPU has the neural matrix
 * accelerators it needs (M5 class). */
int h3_fast_attention_available(void);

/* What a generation will take, worked out before it runs (h3_plan_generation):
 * how many tokens its references add, and how much memory each stage
 * should need on this Mac. */
typedef enum {
    H3_PLAN_OK = 0,        /* fits in memory */
    H3_PLAN_TIGHT = 1,     /* runs, but near or past this Mac's memory:
                              expect swapping and a much slower run */
    H3_PLAN_TOO_LARGE = 2  /* would not run (or would risk the whole Mac);
                              h3_generate refuses it */
} h3_plan_verdict;

typedef struct {
    int verdict;              /* h3_plan_verdict */
    /* The Qwen text encoder's sequence: prompt, labels and image tokens. */
    size_t text_tokens;
    size_t vision_tokens;     /* of text_tokens: from reference images/videos */
    /* Past text_token_limit the encoder refuses (after any reference
     * video has already been encoded). text_fast_limit is the same number:
     * no length falls back to slower attention (until v0.13.2, 7936 was the
     * longest its fast kernel took and a slower fallback ran past it). */
    size_t text_fast_limit;
    size_t text_token_limit;
    /* The DiT's sequence, attended to on every evaluated step. */
    size_t dit_tokens;            /* all of it */
    size_t dit_generated_tokens;  /* the video and audio being generated */
    size_t dit_reference_tokens;  /* reference image, video and audio rows */
    /* DiT compute against the same generation without its references
     * (their rows and the image tokens they add to the text rows; 1
     * without references): attention grows with the square of the
     * sequence, everything else with its length. */
    double dit_cost_ratio;
    /* The longest reference video as it will be read and encoded. */
    int reference_video_frames;
    int reference_video_width;
    int reference_video_height;
    int reference_video_chunk_frames;   /* VAE encode chunk, 0 = one pass */
    /* Reference pixel-frames the video VAE encodes (images count once). */
    double reference_pixel_frames;
    /* Estimated peak memory footprint per stage, in bytes. */
    uint64_t video_encoder_bytes;
    uint64_t vision_encoder_bytes;
    uint64_t text_encoder_bytes;
    uint64_t dit_bytes;
    uint64_t video_decoder_bytes; /* the video VAE turning the latent to frames,
                                   * or a pi-H3 pixel head in its place */
    uint64_t peak_bytes;          /* the largest of them */
    uint64_t memory_bytes;        /* this Mac's RAM */
    char peak_stage[32];          /* "video encoder", "text encoder", "DiT",
                                   * "video decoder", ... */
    /* English: what limits it and what to change; empty when it is OK. */
    char message[512];
} h3_plan;

/* Plans h3_generate(ctx, prompt, params) without loading any weights or
 * decoding media: reads the references' sizes and lengths, counts the
 * text encoder's and DiT's tokens exactly as the generation will, and
 * estimates each stage's memory from measured per-token costs. Takes a
 * fraction of a second (it loads the tokenizer). Returns 1 with *plan
 * filled for every verdict, or 0 when the request itself is invalid or a
 * reference cannot be read (the reason in plan->message). Safe to call
 * while another generation runs on the same ctx.
 *
 * h3_generate runs this first and fails with plan->message when the
 * verdict is H3_PLAN_TOO_LARGE; H3_PREFLIGHT=0 in the environment skips
 * that check. */
int h3_plan_generation(const h3_ctx *ctx, const char *prompt,
                       const h3_params *params, h3_plan *plan);

/* External text rows (h3_params.external_text_values), as sent to H3cApp's
 * API: a safetensors file with `embedding` BF16 [rows, 5120], an optional
 * `tags` U8 [rows] (format 1: every tag 1, text only) and exactly these
 * `__metadata__` strings: format_version H3_EXTERNAL_TEXT_FORMAT_VERSION,
 * target_space H3_EXTERNAL_TEXT_TARGET_SPACE, source_profile one of
 * H3_EXTERNAL_TEXT_SOURCES and modality "text". */
#define H3_EXTERNAL_TEXT_FORMAT_VERSION "1"
#define H3_EXTERNAL_TEXT_TARGET_SPACE "minimax-h3-text-5120-pre-refiner"
/* H3's own text encoder: Qwen3-VL-32B, layer 50, before its final norm. */
#define H3_EXTERNAL_TEXT_SOURCE_QWEN3_VL_32B "qwen3-vl-32b-l50-pre-final-norm"
#define H3_EXTERNAL_TEXT_SOURCES { H3_EXTERNAL_TEXT_SOURCE_QWEN3_VL_32B }
#define H3_EXTERNAL_TEXT_WIDTH 5120
#define H3_EXTERNAL_TEXT_MAX_ROWS 2048
/* The largest safetensors header h3_text_rows_parse reads. */
#define H3_EXTERNAL_TEXT_MAX_HEADER (256u << 10)

typedef struct {
    uint16_t *values;   /* BF16 [rows, H3_EXTERNAL_TEXT_WIDTH], owned */
    uint8_t *tags;      /* [rows], owned; all 1 when the file had none */
    size_t rows;
    char source[64];    /* source_profile */
    /* SHA-256 (hex) of the normalized rows: h3_text_rows_digest. Two files
     * with the same rows, tags (given or left out) and source agree,
     * whatever their header's order or spacing. */
    char digest[65];
} h3_text_rows;

/* Checks `size` bytes of safetensors at `bytes` strictly (the header's
 * length, duplicate or unknown keys, dtype and shape, offsets that cover
 * the data exactly, overflow, non-finite values, tags, metadata) and copies
 * the rows out. Returns 1, or 0 with the reason in error and *rows empty. */
int h3_text_rows_parse(const void *bytes, size_t size, h3_text_rows *rows,
                       char *error, size_t error_size);
void h3_text_rows_free(h3_text_rows *rows);
/* The digest of h3_text_rows (64 hex digits and a NUL into digest), over
 * the source, the row count and width, the BF16 values and the tags (NULL:
 * every tag 1). The conditioning cache keys external rows by it. Returns 0
 * on invalid arguments. */
int h3_text_rows_digest(const uint16_t *values, const uint8_t *tags,
                        size_t rows, const char *source, char digest[65]);
/* The rows as the safetensors file h3_text_rows_parse reads (GitHub issue
 * #19, Phase 1b): `embedding` BF16 [rows, 5120], `tags` U8 [rows] and the
 * four metadata strings, the header padded with spaces to 8 bytes. The
 * file is read back with h3_text_rows_parse before it is returned, and
 * refused unless its digest is the rows' own. *bytes is the caller's
 * (free()). Returns 1, or 0 with the reason in error. */
int h3_text_rows_write(const h3_text_rows *rows, void **bytes, size_t *size,
                       char *error, size_t error_size);
/* Called after each of the text encoder's layers. */
typedef void (*h3_text_rows_progress)(int completed_layers, int total_layers,
                                      void *opaque);
/* H3's own text encoder alone on a prompt (Phase 1b): the rows a
 * generation of that prompt without pictures reads - tokenized as h3_generate
 * tokenizes it, through the first 50 layers of FL2VA's Qwen3-VL-32B - so
 * that sending them back as h3_params.external_text_values generates what
 * the prompt does. Loads nothing but the tokenizer and the text encoder,
 * and frees both before it returns. Refuses a prompt of more than
 * H3_EXTERNAL_TEXT_MAX_ROWS tokens before the encoder is loaded. Run it
 * where generations run (one at a time). Returns 1 with *rows filled
 * (source, digest; every tag 1), or 0 with the reason in h3_last_error. */
int h3_text_rows_encode(h3_ctx *ctx, const char *prompt, h3_text_rows *rows,
                        h3_text_rows_progress progress, void *opaque);

/* Issue #19 Phase 2: final latents (what save_latent_path writes and
 * h3_decode_latents reads) as a safetensors file: `video_latent` F32
 * [24, T, H, W], `audio_latent` F32 [32, 2, A] - the layout of ComfyUI's
 * MiniMax H3 latents without their batch dimension, both normalized - and
 * exactly these `__metadata__` strings: format_version
 * H3_AV_LATENTS_FORMAT_VERSION, latent_space H3_AV_LATENTS_SPACE,
 * model_family H3_AV_LATENTS_FAMILY, frames (17k + 5, 22 to 362), fps
 * "24", width and height (16 W and 16 H, the size the latents decode to).
 * T and A must be the frame count's (h3_generate's), and W x H within the
 * released 768 x 1344 canvas, both even. */
#define H3_AV_LATENTS_FORMAT_VERSION "1"
#define H3_AV_LATENTS_SPACE "minimax-h3-av-normalized"
#define H3_AV_LATENTS_FAMILY "minimax-h3"
/* The largest safetensors header h3_av_latents_parse reads. */
#define H3_AV_LATENTS_MAX_HEADER (64u << 10)

typedef struct {
    float *video;       /* F32 [24, latent_t, latent_h, latent_w], owned */
    float *audio;       /* F32 [32, 2, audio_t], owned */
    int latent_t, latent_h, latent_w, audio_t;
    int frames;         /* pixel frames at 24 fps */
    int width, height;  /* 16 * latent_w, 16 * latent_h */
    /* SHA-256 (hex) over the shape and the values (h3_av_latents_digest):
     * the same latents give the same digest whatever the header's layout. */
    char digest[65];
} h3_av_latents;

/* Checks `size` bytes of safetensors at `bytes` as strictly as
 * h3_text_rows_parse (header length, keys, dtype and shape, offsets that
 * cover the data exactly, overflow, non-finite values, metadata, and the
 * shape against the frame count and size) and copies the latents out.
 * Returns 1, or 0 with the reason in error and *latents empty. */
int h3_av_latents_parse(const void *bytes, size_t size,
                        h3_av_latents *latents, char *error,
                        size_t error_size);
/* A file save_latent_path wrote ("H3LT"), read and checked the same way. */
int h3_av_latents_read_file(const char *path, h3_av_latents *latents,
                            char *error, size_t error_size);
/* The latents as such a file (for initial_latent_path, P2-4), read back
 * and compared before it is kept; removed on failure. Returns 1, or 0 with
 * the reason. */
int h3_av_latents_write_file(const h3_av_latents *latents, const char *path,
                             char *error, size_t error_size);
void h3_av_latents_free(h3_av_latents *latents);
/* Latents from pictures and sound (POST /api/encode/video, P2-5), encoded
 * with the model's VAEs as ComfyUI's MiniMax H3 VAEs encode them: the video
 * in 17-frame clips, each from a fresh causal history and the last filled
 * up with copies of its final frame, so 17k + 5 frames give 5k + 2 steps;
 * the sound, stereo at 32 kHz, as one stretch of 800 samples a step.
 * `frames`: interleaved RGB24 [frame_count, height, width, 3] at the
 * latents' size (multiples of 32 within the 768*1344 canvas); frame_count
 * 17k + 5, 22 to 362. `pcm`: channel-major F32 [2, samples] at 32 kHz, cut
 * or padded with silence to the frames' length; NULL: silence, encoded as
 * such (all-zero audio latents are not silence: they decode to a hum).
 * The video encoder's form follows the reference videos'
 * (H3_REFERENCE_VIDEO_EXACT=1: Conv3d, else its 2D-convolution form).
 * `progress` (may be NULL) gets the steps done and their total, and stops
 * the encoding when it returns nonzero. Returns 1, or 0 with the reason
 * and *latents empty. */
typedef int (*h3_encode_progress)(int done, int total, void *opaque);
int h3_av_latents_encode(const char *model_dir, const uint8_t *frames,
                         int frame_count, int width, int height,
                         const float *pcm, int samples,
                         h3_encode_progress progress, void *opaque,
                         h3_av_latents *latents, char *error,
                         size_t error_size);
/* The same from a file: a video's frame_count frames at 24 fps from
 * start_seconds on, scaled to fill width x height and centred, with the
 * sound under them (silence where it has none or it ends); or, with
 * is_image, a still of the image (scaled and centred the same way) for
 * frame_count frames, with silence. */
/* What h3_av_latents_from_media would read: the first picture's upright
 * size (an image's, or a video's display size) and, for a video, its frame
 * count at 24 fps (0 for an image). Returns 1, or 0 with the reason. */
int h3_media_probe(const char *path, int *width, int *height,
                   int *video_frames, char *error, size_t error_size);
int h3_av_latents_from_media(const char *model_dir, const char *path,
                             int is_image, int width, int height,
                             int frame_count, double start_seconds,
                             h3_encode_progress progress, void *opaque,
                             h3_av_latents *latents, char *error,
                             size_t error_size);
/* The largest file h3_av_latents_parse takes: 362 frames at the full canvas. */
size_t h3_av_latents_max_file_size(void);
int h3_av_latents_digest(const h3_av_latents *latents, char digest[65]);
/* The latents as the safetensors file h3_av_latents_parse reads, the
 * header padded with spaces to 8 bytes, read back before it is returned.
 * *bytes is the caller's (free()). Returns 1, or 0 with the reason. */
int h3_av_latents_write(const h3_av_latents *latents, void **bytes,
                        size_t *size, char *error, size_t error_size);

/* Generate media, delivering decoded frames incrementally through on_frame. */
h3_result *h3_generate(h3_ctx *ctx, const char *prompt,
                       const h3_params *params);

/* Issue #19 Phase 2: the outputs of a generation from final latents made
 * elsewhere (latent_only, or another MiniMax H3 sampler such as ComfyUI's),
 * with the FL2VA audio and video VAEs: video F32 [24, T, H, W] and the
 * normalized audio F32 [32, 2, A], what save_latent_path writes, T, A and
 * H x W following from params->frames and the render size as in
 * h3_generate. Of params only the size (width, height, render_width,
 * render_height), frames, seed, output_path, video_hevc, video_quality,
 * on_frame, on_progress, callback_opaque and cancel_requested are read.
 * The latents are copied; the video VAE is kept like a generation's
 * (H3_CACHE_DECODER). */
h3_result *h3_decode_latents(h3_ctx *ctx, const h3_params *params,
                             const float *video_latent,
                             const float *audio_latent);
void h3_result_free(h3_result *result);

/* Reads only an adapter file's header and reports which layout it uses and
 * how much of the DiT it covers. Returns 0 (with error set) for files that
 * are not readable safetensors or match no known H3 projection. */
int h3_lora_inspect(const char *path, h3_lora_info *info,
                    char *error, size_t error_size);

/* Builds a pre-quantized int8 attention cache for one DiT transformer
 * directory (a path ending in "FL2VA/transformer" or "Ref2VA/transformer"),
 * the same cache format h3_generate reads via the H3_ATTENTION_CACHE
 * environment variable. Not tied to an h3_ctx - it opens its own GPU
 * device and weight store - so it can run before or independently of
 * h3_load_dir. Needs a GPU with the int8 tensor-op path
 * (h3_device(ctx)->apple_gpu_family >= 10, i.e. M5 or newer); fails with a
 * descriptive error otherwise rather than crashing.
 *
 * on_progress (optional) is called after each DiT block with phase
 * "attention cache", completed/total = blocks done/50 (mirrors h3_params'
 * on_progress convention: return non-zero to cancel, which deletes the
 * partial output file and fails the call). Takes roughly a minute on an
 * M5. */
int h3_build_attention_cache(const char *transformer_dir,
                             const char *output_path,
                             const char *shader_source_path,
                             h3_progress_callback on_progress,
                             void *callback_opaque,
                             char *error, size_t error_size);

/* Builds a curve-form AdaLN file (see h3_adaln_curve.h) for one DiT
 * transformer directory: a ~0.6 GiB stand-in for its ~24 GiB of dense
 * AdaLN projections that h3_generate reads via the H3_ADALN_CURVE
 * environment variable. grid/rank of 0 select the defaults (4097 / 32).
 * Like h3_build_attention_cache it opens its own GPU device (only for the
 * engine's own time embedding) and weight store, but works on any Apple
 * GPU, and writes through a ".partial" file renamed on success.
 * on_progress gets phase "AdaLN curve", completed/total = projections
 * done/51; non-zero cancels. */
int h3_build_adaln_curve(const char *transformer_dir,
                         const char *output_path,
                         const char *shader_source_path,
                         unsigned grid, unsigned rank,
                         h3_progress_callback on_progress,
                         void *callback_opaque,
                         char *error, size_t error_size);

/* 1 when curve_path is a readable curve-form AdaLN file built from the
 * transformer in transformer_dir (its weight fingerprint matches), so
 * H3_ADALN_CURVE can point at it; 0 otherwise (missing, unreadable, or
 * built from other weights - rebuild it then). Reads only headers. */
int h3_adaln_curve_matches(const char *curve_path, const char *transformer_dir);
/* 1 when the transformer carries its own curve-form AdaLN (a ComfyUI-
 * derived checkpoint such as unsloth's GGUFs): the engine reads the curve
 * from it, and no separate curve file can be built for it. */
int h3_adaln_curve_in_dir(const char *transformer_dir);

/* 1 when the model's FL2VA (ref2va 0) or Ref2VA (1) transformer is a GGUF
 * whose block linears are all Q4_K or Q8_0: H3_GGUF_INT8_STREAM can make
 * its int8 blocks while streaming, with no attention cache file. Reads
 * the file's tensor table only. */
int h3_gguf_int8_stream_available(const char *model_dir, int ref2va);

/* 1 when that transformer is a safetensors DiT in ComfyUI's int8 form whose
 * four dense linears in every block are int8 (ConvRot groups of up to 256
 * columns, a power of 4): H3_COMFY_INT8_STREAM can stream those int8
 * values as stored, with no attention cache file. Reads the tensor tables
 * and the comfy_quant records only. */
int h3_comfy_int8_stream_available(const char *model_dir, int ref2va);

/* What a GGUF file holds, from its tensor table alone (h3_gguf_inspect) -
 * for an importer to sort files into a model's parts. */
typedef enum {
    H3_GGUF_UNKNOWN = 0,
    H3_GGUF_DIT = 1,           /* a MiniMax H3 DiT (FL2VA or Ref2VA) */
    H3_GGUF_TEXT_ENCODER = 2,  /* Qwen3-VL language layers (maybe + vision) */
    H3_GGUF_VISION = 3,        /* a Qwen3-VL vision tower alone (mmproj) */
} h3_gguf_role;

typedef struct {
    h3_gguf_role role;
    int curve_adaln;      /* DiT: carries curve-form AdaLN (ComfyUI-derived) */
    int dense_adaln;      /* DiT: carries the dense AdaLN projections */
    int text_layers;      /* text encoder: language layers in the file */
    int has_vision;       /* text encoder: the vision tower is in it too */
    uint64_t file_bytes;
    uint64_t tensor_bytes;
    size_t tensors;
    char main_type[16];   /* format of most of the weight bytes, e.g. Q8_0 */
    char architecture[32];/* general.architecture, if any */
    char name[96];        /* general.name, if any */
    /* DiT: HyperFlow H3 Flash (h3_hyperflow.h) - the two-time embedder,
     * its block count (renumbered after pruning) and how many blocks have
     * factored (down/up) linears. 0 for an ordinary H3 DiT. */
    int hyperflow;
    int dit_blocks;
    int factored_blocks;
    /* DiT in a ComfyUI int8 safetensors file: 1 plain int8, 2 with ConvRot
     * (main_type "INT8" / "INT8 ConvRot"). 0 for a GGUF file. */
    int comfy_int8;
    /* DiT in a safetensors file: blocks whose four dense linears are all
     * int8. Some int8 files keep a few blocks in BF16 (fewer than
     * dit_blocks; so do HyperFlow's, whose factored blocks are BF16); 0 for
     * a BF16 / FP16 file and for GGUF. */
    int int8_blocks;
    /* DiT: the file says it serves as both transformers (a merge whose
     * "merge_strategy" metadata names FL2VA and Ref2VA) - an importer can
     * place the one file as both. */
    int both_transformers;
    /* DiT in a safetensors file: a still-image checkpoint (MiniMax H3
     * Image - no audio stream). Not a video model: it belongs in an image
     * model folder (h3_image.h), and a video importer leaves it out. */
    int still_image;
} h3_gguf_info;

/* `path` is a GGUF file, or a single-file safetensors DiT: ComfyUI's int8
 * (+ ConvRot) block linears (a few BF16 blocks allowed), or a whole BF16 /
 * FP16 checkpoint in one file, names with or without ComfyUI's
 * "model.diffusion_model." - the safetensors layouts an importer takes;
 * any other safetensors file is an error. */
int h3_gguf_inspect(const char *path, h3_gguf_info *info,
                    char *error, size_t error_size);

/* Writes a copy of a text-encoder GGUF with only its first `layers`
 * language layers and without the output head (the engine reads 50 of
 * Qwen3-VL-32B's 64 and no head), through a ".partial" file renamed on
 * success. Everything else - embeddings, vision tensors - is kept. The
 * copy keeps the source's string metadata. on_progress gets phase
 * "trim text encoder" with bytes copied in MiB; non-zero cancels. */
int h3_gguf_trim_text_encoder(const char *source_path, const char *output_path,
                              int layers, h3_progress_callback on_progress,
                              void *callback_opaque,
                              char *error, size_t error_size);

/* Copies the tensors whose names start with `prefix` out of a component
 * directory (safetensors and/or GGUF shards) into one safetensors file,
 * payloads unchanged - e.g. "model.visual." from a released text encoder,
 * to give an imported (GGUF) text encoder without a vision tower one.
 * Only F32/F16/BF16 tensors are copied (a quantized match fails the call).
 * Writes through a ".partial" file renamed on success; on_progress gets
 * phase "extract" with MiB copied; non-zero cancels. */
int h3_extract_tensors(const char *component_dir, const char *prefix,
                       const char *output_path,
                       h3_progress_callback on_progress, void *callback_opaque,
                       char *error, size_t error_size);

/* TEMPORARY diagnostic, not for production use: creates a standalone
 * h3_gpu (no model needed) and makes one throwaway call through the
 * experimental H3_ATTENTION_BACKEND=ccv_dense path, to isolate whether a
 * failure seen from a real generation reproduces purely from being called
 * inside a Swift process (vs a plain C/ObjC++ test binary). Returns 1 on
 * success, 0 on failure (message left in `error`). */
int h3_debug_ccv_warmup(const char *shader_source_path, char *error,
                        size_t error_size);

#ifdef __cplusplus
}
#endif
#endif
