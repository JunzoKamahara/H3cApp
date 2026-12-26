#include "h3_codec_layout.h"
#include "h3_codec_lora.h"
#include "h3_codec_mask.h"
#include "h3_private.h"
#if defined(H3_ISSUE18_TRACE)
#include "h3_issue18_trace.h"
#endif
static char h3_global_error[512];

void h3_set_error(h3_ctx *ctx, const char *format, ...) {
    char *destination = ctx ? ctx->error : h3_global_error;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(destination, 512, format, arguments);
    va_end(arguments);
}

/* Matches the local `h3_core_fail()` helper every other module in this codebase
 * defines for its own `char *error, size_t error_size` out-parameters -
 * needed here now that h3_stream_encode_chunk (below) has to fill one of
 * its own rather than going through h3_set_error's ctx-bound buffer. */
void h3_core_fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int h3_is_file(const char *path) {
    struct stat status;
    return stat(path, &status) == 0 && S_ISREG(status.st_mode);
}

char *h3_path(const char *root, const char *relative) {
    size_t size = strlen(root) + strlen(relative) + 2;
    char *result = malloc(size);
    if (result) snprintf(result, size, "%s/%s", root, relative);
    return result;
}

static int h3_require_file(h3_ctx *ctx, const char *relative) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving model path");
        return 0;
    }
    int exists = h3_is_file(path);
    if (!exists) h3_set_error(ctx, "missing required model file: %s", path);
    free(path);
    return exists;
}

static int h3_inventory(h3_ctx *ctx, const char *relative,
                        h3_component_info *info) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving component path");
        return 0;
    }
    char detail[384];
    int ok = h3_st_inventory_dir(path, info, detail, sizeof(detail));
    if (!ok) h3_set_error(ctx, "%s", detail);
    free(path);
    return ok;
}

/* 1 when the model folder has H3's own text encoder for this mode. */
static int h3_text_encoder_present(const char *root, int ref2va) {
    char *path = h3_path(root, ref2va ? "Ref2VA/text_encoder" :
                                        "FL2VA/text_encoder");
    struct stat info;
    int present = path && stat(path, &info) == 0 && S_ISDIR(info.st_mode);
    free(path);
    return present;
}

/* 1 when a component directory holds a file with this suffix. */
static int h3_dir_has_suffix(const char *root, const char *component,
                             const char *suffix) {
    char *directory = h3_path(root, component);
    if (!directory) return 0;
    DIR *stream = opendir(directory);
    free(directory);
    if (!stream) return 0;
    int found = 0;
    size_t suffix_length = strlen(suffix);
    struct dirent *entry;
    while (!found && (entry = readdir(stream)) != NULL) {
        size_t length = strlen(entry->d_name);
        found = entry->d_name[0] != '.' && length > suffix_length &&
                !strcmp(entry->d_name + length - suffix_length, suffix);
    }
    closedir(stream);
    return found;
}

/* An imported (GGUF) Ref2VA transformer has no safetensors index. */
int h3_dir_has_gguf(const char *root, const char *component) {
    return h3_dir_has_suffix(root, component, ".gguf");
}

h3_ctx *h3_load_dir(const char *model_dir) {
    h3_global_error[0] = '\0';
    if (!model_dir || !*model_dir) {
        h3_set_error(NULL, "model directory is required");
        return NULL;
    }
    h3_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        h3_set_error(NULL, "out of memory creating H3 context");
        return NULL;
    }
    ctx->model_dir = strdup(model_dir);
    if (!ctx->model_dir) {
        h3_set_error(NULL, "out of memory copying model path");
        free(ctx);
        return NULL;
    }
    /* H3's own text encoder (Qwen3-VL-32B) may be absent: a model folder
     * set up for a light text encoder only (h3_params.text_projection).
     * A generation that needs it then says so. */
    char *text_encoder_dir = h3_path(ctx->model_dir, "FL2VA/text_encoder");
    struct stat text_encoder_stat;
    int has_text_encoder = text_encoder_dir &&
        stat(text_encoder_dir, &text_encoder_stat) == 0 &&
        S_ISDIR(text_encoder_stat.st_mode);
    free(text_encoder_dir);
    if (!h3_require_file(ctx, "FL2VA/transformer/config.json") ||
        !h3_require_file(ctx, "FL2VA/tokenizer/tokenizer.json") ||
        (has_text_encoder &&
         !h3_inventory(ctx, "FL2VA/text_encoder", &ctx->model.text_encoder)) ||
        !h3_inventory(ctx, "FL2VA/transformer", &ctx->model.fl2va_transformer) ||
        !h3_inventory(ctx, "FL2VA/video_vae/source", &ctx->model.video_vae) ||
        !h3_inventory(ctx, "FL2VA/audio_vae", &ctx->model.audio_vae)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    /* Ref2VA is selected only by ordered-reference requests. Keep prompt-only
     * FL2VA usable while that optional 62 GiB checkpoint is not installed. */
    char *ref_index = h3_path(
        ctx->model_dir, "Ref2VA/transformer/model.safetensors.index.json");
    if (!ref_index) {
        h3_set_error(ctx, "out of memory resolving optional Ref2VA path");
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    /* ... nor has a single-file ComfyUI checkpoint (model.safetensors). */
    int has_ref2va = h3_is_file(ref_index) ||
                     h3_dir_has_gguf(ctx->model_dir, "Ref2VA/transformer") ||
                     h3_dir_has_suffix(ctx->model_dir, "Ref2VA/transformer",
                                       ".safetensors");
    free(ref_index);
    if (has_ref2va && !h3_inventory(
            ctx, "Ref2VA/transformer", &ctx->model.ref2va_transformer)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    char metal_error[256];
    if (!h3_metal_probe(&ctx->device, metal_error, sizeof(metal_error))) {
        h3_set_error(ctx, "%s", metal_error);
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    return ctx;
}

void h3_free(h3_ctx *ctx) {
    if (!ctx) return;
    h3_cache_clear(ctx);
    h3_dit_prep_free(ctx->dit_prep);
    free(ctx->model_dir);
    free(ctx);
}

const char *h3_last_error(const h3_ctx *ctx) {
    return ctx ? ctx->error : h3_global_error;
}

const h3_device_info *h3_device(const h3_ctx *ctx) {
    return ctx ? &ctx->device : NULL;
}

const h3_model_info *h3_model(const h3_ctx *ctx) {
    return ctx ? &ctx->model : NULL;
}

/* H3_DEBUG_HASHES=1: log an FNV-1a hash of each intermediate result, to find
 * where two runs with the same request and seed first diverge. Off by
 * default; costs one pass over each buffer when on. */
static int h3_debug_hashes_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) enabled = h3_option("H3_DEBUG_HASHES") != NULL;
    return enabled;
}

static uint64_t h3_fnv1a(uint64_t hash, const void *data, size_t bytes) {
    const unsigned char *bytes_ptr = data;
    for (size_t i = 0; i < bytes; i++) {
        hash ^= bytes_ptr[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static void h3_debug_hash(const char *name, const void *data, size_t bytes) {
    if (!h3_debug_hashes_enabled() || !data) return;
    fprintf(stderr, "h3: hash %s %016llx (%zu bytes)\n", name,
            (unsigned long long)h3_fnv1a(1469598103934665603ULL, data, bytes),
            bytes);
}

void h3_debug_hash_frames(h3_debug_video_hash *state,
                                 const uint8_t *rgb, size_t frames,
                                 size_t frame_bytes) {
    if (!h3_debug_hashes_enabled() || !rgb) return;
    if (!state->frames) state->hash = 1469598103934665603ULL;
    state->hash = h3_fnv1a(state->hash, rgb, frames * frame_bytes);
    state->frames += frames;
}

static void h3_debug_hash_video_done(const h3_debug_video_hash *state) {
    if (!h3_debug_hashes_enabled()) return;
    fprintf(stderr, "h3: hash rgb video %016llx (%zu frames)\n",
            (unsigned long long)state->hash, state->frames);
}

void h3_progress_emit(h3_generation_progress *state, const char *phase,
                             int completed, int total) {
    if (!state || state->cancelled) return;
    h3_memory_phase(phase);
    if (state->params->cancel_requested && *state->params->cancel_requested) {
        state->cancelled = 1;
        h3_set_error(state->ctx, "generation cancelled during %s", phase);
        return;
    }
    if (!state->params->on_progress) return;
    if (state->params->on_progress(phase, completed, total,
                                   state->params->callback_opaque)) {
        state->cancelled = 1;
        h3_set_error(state->ctx, "generation cancelled during %s", phase);
    }
}

static void h3_text_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "text encoder", completed, total);
}

static void h3_dit_progress_bridge(const char *phase, int completed, int total,
                                   void *opaque) {
    h3_progress_emit(opaque, phase, completed, total);
}

static void h3_vae_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "video VAE load", completed, total);
}

static void h3_pixel_head_progress_bridge(int completed, int total,
                                          void *opaque) {
    h3_progress_emit(opaque, "pixel head", completed, total);
}

static void h3_preview_vae_progress_bridge(int completed, int total,
                                           void *opaque) {
    h3_progress_emit(opaque, "preview VAE load", completed, total);
}

static void h3_audio_vae_progress_bridge(int completed, int total,
                                         void *opaque) {
    h3_progress_emit(opaque, "audio VAE", completed, total);
}

static void h3_audio_encoder_progress_bridge(int completed, int total,
                                             void *opaque) {
    h3_progress_emit(opaque, "audio VAE encoder", completed, total);
}

static void h3_video_encoder_progress_bridge(int completed, int total,
                                             void *opaque) {
    h3_progress_emit(opaque, "video VAE encoder", completed, total);
}

static h3_video_vae_decoder *h3_acquire_video_decoder(
        h3_ctx *ctx, const char *key, const char *weight_directory,
        int latent_height, int latent_width, h3_video_vae_progress progress,
        void *progress_opaque, int *cached, char *error, size_t error_size) {
    *cached = 0;
    if (h3_cache_target(ctx, H3_CACHE_DECODER) && ctx->video_decoder &&
        ctx->video_decoder_key && !strcmp(ctx->video_decoder_key, key)) {
        *cached = 1;
        fprintf(stderr, "h3: video VAE cache hit\n");
        return ctx->video_decoder;
    }
    if (h3_cache_target(ctx, H3_CACHE_DECODER)) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    h3_video_vae_decoder *decoder = h3_video_vae_decoder_load(
        weight_directory, "h3_shaders.metal", latent_height, latent_width,
        progress, progress_opaque, error, error_size);
    if (!decoder || !h3_cache_target(ctx, H3_CACHE_DECODER)) return decoder;
    char *key_copy = strdup(key);
    if (!key_copy) {
        fprintf(stderr, "h3: warning: could not retain video VAE cache key\n");
        return decoder;
    }
    ctx->video_decoder = decoder;
    ctx->video_decoder_key = key_copy;
    *cached = 1;
    fprintf(stderr, "h3: video VAE cache miss; decoder retained\n");
    return decoder;
}

static void h3_vision_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "Qwen vision", completed, total);
}

uint8_t *h3_rgb_f32_to_u8(const float *rgb, size_t count) {
    uint8_t *output = malloc(count);
    if (!output) return NULL;
    for (size_t index = 0; index < count; index++) {
        float scaled = rgb[index] * 255.0f;
        if (scaled < 0.0f) scaled = 0.0f;
        if (scaled > 255.0f) scaled = 255.0f;
        output[index] = (uint8_t)lrintf(scaled);
    }
    return output;
}

typedef struct {
    h3_generation_progress *progress;
    h3_video_vae_decoder *decoder;
    int latent_t;
    int latent_h;
    int latent_w;
    int output_frames;
    int output_width;
    int output_height;
    int failed;
} h3_live_preview;

/* h3_dit's latent preview handed on as h3_params.on_latent_preview. */
static int h3_deliver_latent_preview(int completed_steps, int total_steps,
                                     const float *clean_video, int time,
                                     int height, int width, void *opaque) {
    const h3_params *params = opaque;
    h3_latent_preview preview = {clean_video, 24, time, height, width,
                                 completed_steps, total_steps};
    return params->on_latent_preview(&preview, params->callback_opaque);
}

static int h3_deliver_denoise_preview(int completed_steps, int total_steps,
                                      const float *video_latent,
                                      size_t video_elements, void *opaque) {
    h3_live_preview *preview = opaque;
    if (!preview || !preview->progress || !preview->decoder || !video_latent) {
        if (preview && preview->progress)
            h3_set_error(preview->progress->ctx,
                         "invalid denoising preview latent");
        if (preview) preview->failed = 1;
        return 1;
    }
    size_t expected = (size_t)24 * (size_t)preview->latent_t *
                      (size_t)preview->latent_h * (size_t)preview->latent_w;
    if (video_elements != expected) {
        h3_set_error(preview->progress->ctx,
                     "invalid denoising preview latent size");
        preview->failed = 1;
        return 1;
    }
    char detail[512];
    h3_video_frames decoded;
    memset(&decoded, 0, sizeof(decoded));
    int frame_index = 0;
    if (!h3_video_vae_decoder_preview(
            preview->decoder, video_latent, preview->latent_t,
            &decoded, &frame_index, detail, sizeof(detail))) {
        h3_set_error(preview->progress->ctx,
                     "cannot decode denoising preview: %s", detail);
        preview->failed = 1;
        return 1;
    }
    size_t count = (size_t)decoded.width * (size_t)decoded.height * 3;
    uint8_t *rgb = h3_rgb_f32_to_u8(decoded.rgb, count);
    h3_video_frames_free(&decoded);
    if (!rgb) {
        h3_set_error(preview->progress->ctx,
                     "out of memory converting denoising preview");
        preview->failed = 1;
        return 1;
    }
    int source_width = preview->latent_w * H3_VAE_SPATIAL_RATIO;
    int source_height = preview->latent_h * H3_VAE_SPATIAL_RATIO;
    if (source_width != preview->output_width ||
        source_height != preview->output_height) {
        uint8_t *resized = NULL;
        if (!h3_resize_rgb24_high_quality(
                rgb, 1, source_width, source_height,
                preview->output_width, preview->output_height, &resized)) {
            free(rgb);
            h3_set_error(preview->progress->ctx,
                         "cannot resize denoising preview");
            preview->failed = 1;
            return 1;
        }
        free(rgb);
        rgb = resized;
    }
    h3_frame frame = {
        preview->output_width, preview->output_height,
        preview->output_width * 3, rgb, frame_index,
        preview->output_frames, completed_steps - 1, total_steps
    };
    int cancelled = preview->progress->params->on_frame(
        &frame, preview->progress->params->callback_opaque);
    free(rgb);
    if (cancelled) {
        h3_set_error(preview->progress->ctx,
                     "generation cancelled during denoising preview %d",
                     completed_steps);
        preview->failed = 1;
        return 1;
    }
    return 0;
}

int h3_fast_attention_available(void) {
    return h3_gpu_ccv_dense_attention_available() &&
           h3_gpu_ccv_attention_supported();
}

/* The attention path for one generation, decided once up front: the
 * caller's fast_attention flag; otherwise, for diagnostics only, the
 * H3_ATTENTION_BACKEND / H3_CCV_DIRECT environment (never set by the app). */
static h3_dit_attention_mode h3_resolve_attention_mode(const h3_params *params) {
    if (params->fast_attention) return H3_DIT_ATTENTION_CCV_INT8_DIRECT;
    if (params->sparse_attention) return H3_DIT_ATTENTION_CCV_SOL;
    const char *backend = h3_option("H3_ATTENTION_BACKEND");
    if (backend && !strcmp(backend, "ccv_dense")) {
        const char *direct = h3_option("H3_CCV_DIRECT");
        return direct && *direct == '1' ? H3_DIT_ATTENTION_CCV_INT8_DIRECT
                                        : H3_DIT_ATTENTION_CCV_INT8;
    }
    if (backend && !strcmp(backend, "ccv_fp16")) return H3_DIT_ATTENTION_CCV_FP16;
    if (backend && !strcmp(backend, "ccv_sol")) return H3_DIT_ATTENTION_CCV_SOL;
    return H3_DIT_ATTENTION_MPS;
}

/* What unit 1 of CodecOPSD supports (docs/plans/CODECOPSD_SPEC.ja.md): Ref2VA
 * with at least one picture or video reference, fixed masks on those, no
 * reference-row LoRA yet. */
static int h3_codecopsd_check(h3_ctx *ctx, const h3_params *params,
                              const h3_codecopsd_config *codec) {
    if (!codec) return 1;
    if (params->sampler == H3_SAMPLER_PIKA_FLEX) {
        h3_set_error(ctx, "Pika H3 Flex P0 cannot use CodecOPSD");
        return 0;
    }
    if (codec->struct_size < sizeof(*codec) ||
        codec->profile_version != H3_CODECOPSD_PROFILE_VERSION) {
        h3_set_error(ctx, "CodecOPSD settings of an unknown version");
        return 0;
    }
    if (!(codec->strength >= 0.0f) || codec->strength > 4.0f ||
        (codec->strength > 0.0f && !codec->adapter_path)) {
        h3_set_error(ctx, "CodecOPSD strength must be 0 to 4, and a positive "
                     "one needs the adapter file");
        return 0;
    }
    if (codec->strength > 0.0f &&
        (params->token_reduction || params->fast_attention ||
         params->sparse_attention)) {
        h3_set_error(ctx, "CodecOPSD reference-row LoRA runs without token "
                     "reduction, fast attention or Sol attention");
        return 0;
    }
    if (!params->reference_count) {
        h3_set_error(ctx, "CodecOPSD needs Ref2VA picture or video references");
        return 0;
    }
    size_t visual = 0;
    for (size_t index = 0; index < params->reference_count; index++) {
        h3_reference_kind kind = params->references[index].kind;
        if (kind == H3_REFERENCE_REFMOD) {
            h3_set_error(ctx, "CodecOPSD does not take RefMod references yet");
            return 0;
        }
        if (kind != H3_REFERENCE_AUDIO) visual++;
    }
    if (!visual || visual > H3_CODECOPSD_MAX_REFERENCES) {
        h3_set_error(ctx, "CodecOPSD needs 1 to %d picture or video references",
                     H3_CODECOPSD_MAX_REFERENCES);
        return 0;
    }
    if (params->continue_latent_path) {
        h3_set_error(ctx, "CodecOPSD does not take clip continuation yet");
        return 0;
    }
    if (codec->mask_count && !codec->masks) {
        h3_set_error(ctx, "CodecOPSD masks are missing");
        return 0;
    }
    if (codec->mask_method > H3_CODEC_MASK_NATIVE_V2 ||
        (codec->prune_text_encoder && !codec->mask_method)) {
        h3_set_error(ctx, "CodecOPSD: unknown mask method, or text encoder "
                     "pruning without one");
        return 0;
    }

    for (size_t i = 0; i < codec->mask_count; i++) {
        const h3_codecopsd_mask *mask = &codec->masks[i];
        if (mask->reference_index >= params->reference_count ||
            params->references[mask->reference_index].kind == H3_REFERENCE_AUDIO ||
            !mask->dit_keep || !mask->count) {
            h3_set_error(ctx, "CodecOPSD mask %zu names no picture or video "
                         "reference", i);
            return 0;
        }
        for (size_t j = 0; j < i; j++)
            if (codec->masks[j].reference_index == mask->reference_index) {
                h3_set_error(ctx, "CodecOPSD masks name reference %zu twice",
                             mask->reference_index + 1);
                return 0;
            }
    }
    return 1;
}

/* Leaves the rows the masks drop out of the layout and of the (already
 * augmented) video condition rows. The n-th H3_SEG_REF_IMAGE segment is
 * the n-th reference whose layout kind is a picture or a video
 * (h3_layout_build emits them in reference order). */
static int h3_codecopsd_apply(h3_ctx *ctx, const h3_params *params,
                              const h3_codecopsd_config *codec,
                              const h3_layout_ref *layout_references,
                              h3_layout *layout, float **condition_rows,
                              size_t *condition_elements,
                              h3_codecopsd_stats *stats,
                              uint32_t **reference_rows,
                              size_t *reference_row_count,
                              const uint8_t *text_keep) {
    h3_codec_keep keeps[H3_CODECOPSD_MAX_REFERENCES];
    size_t reference_of[H3_CODECOPSD_MAX_REFERENCES];
    size_t visual = 0;
    for (size_t index = 0; index < params->reference_count; index++) {
        if (layout_references[index].kind == H3_LAYOUT_REF_AUDIO) continue;
        if (visual == H3_CODECOPSD_MAX_REFERENCES) {
            h3_set_error(ctx, "CodecOPSD: too many visual references");
            return 0;
        }
        const h3_layout_ref *ref = &layout_references[index];
        size_t rows = (size_t)ref->latent_t * (size_t)(ref->latent_h / 2) *
                      (size_t)(ref->latent_w / 2);
        keeps[visual] = (h3_codec_keep){NULL, rows};
        for (size_t i = 0; i < codec->mask_count; i++)
            if (codec->masks[i].reference_index == index) {
                if (codec->masks[i].count != rows) {
                    h3_set_error(ctx, "CodecOPSD mask for reference %zu has %zu "
                                 "rows; the reference has %zu (%d x %d x %d)",
                                 index + 1, codec->masks[i].count, rows,
                                 ref->latent_t, ref->latent_h / 2,
                                 ref->latent_w / 2);
                    return 0;
                }
                keeps[visual].keep = codec->masks[i].dit_keep;
            }
        reference_of[visual++] = index;
    }
    /* References without a mask keep every row. */
    uint8_t *all = NULL;
    size_t largest = 0;
    for (size_t v = 0; v < visual; v++)
        if (!keeps[v].keep && keeps[v].count > largest) largest = keeps[v].count;
    if (largest) {
        all = malloc(largest);
        if (!all) {
            h3_set_error(ctx, "out of memory for CodecOPSD masks");
            return 0;
        }
        memset(all, 1, largest);
        for (size_t v = 0; v < visual; v++)
            if (!keeps[v].keep) keeps[v].keep = all;
    }
    char detail[512];
    h3_codec_compaction compaction;
    int ok = h3_layout_compact(layout, keeps, visual, text_keep, &compaction,
                               detail, sizeof(detail));
    free(all);
    if (!ok) {
        h3_set_error(ctx, "CodecOPSD: %s", detail);
        return 0;
    }
    enum { ROW = 96 };
    if (*condition_elements != compaction.dense_condition_rows * ROW) {
        h3_codec_compaction_free(&compaction);
        h3_set_error(ctx, "CodecOPSD: %zu video condition values for %zu rows",
                     *condition_elements, compaction.dense_condition_rows);
        return 0;
    }
    float *kept = malloc((compaction.condition_rows ? compaction.condition_rows : 1) *
                         ROW * sizeof(*kept));
    if (!kept || !h3_codec_gather_rows(*condition_rows,
                                       compaction.dense_condition_rows, ROW,
                                       compaction.condition_source_rows,
                                       compaction.condition_rows, kept)) {
        free(kept);
        h3_codec_compaction_free(&compaction);
        h3_set_error(ctx, "CodecOPSD: cannot gather the kept condition rows");
        return 0;
    }
    size_t total = 0;
    for (size_t v = 0; v < visual; v++)
        total += compaction.reference_ranges[v].stop -
                 compaction.reference_ranges[v].start;
    uint32_t *row_list = malloc((total ? total : 1) * sizeof(*row_list));
    if (!row_list) {
        free(kept);
        h3_codec_compaction_free(&compaction);
        h3_set_error(ctx, "out of memory for the CodecOPSD rows");
        return 0;
    }
    size_t filled = 0;
    for (size_t v = 0; v < visual; v++)
        for (size_t row = compaction.reference_ranges[v].start;
             row < compaction.reference_ranges[v].stop; row++)
            row_list[filled++] = (uint32_t)row;
    free(*reference_rows);
    *reference_rows = row_list;
    *reference_row_count = total;
    h3_codecopsd_stats local;
    memset(&local, 0, sizeof(local));
    local.text_rows_before = (size_t)layout->signature[0];
    local.text_rows_after = (size_t)compaction.layout.signature[0];
    local.reference_count = visual;
    local.dit_sequence_before = layout->seq_len;
    local.dit_sequence_after = compaction.layout.seq_len;
    for (size_t v = 0; v < visual; v++) {
        local.references[v].reference_index = reference_of[v];
        local.references[v].dit_total = keeps[v].count;
        local.references[v].dit_kept = compaction.reference_ranges[v].stop -
                                       compaction.reference_ranges[v].start;
        fprintf(stderr, "h3: CodecOPSD reference %zu keeps %zu of %zu DiT rows\n",
                reference_of[v] + 1, local.references[v].dit_kept,
                local.references[v].dit_total);
    }
    fprintf(stderr, "h3: CodecOPSD DiT sequence %zu -> %zu rows\n",
            local.dit_sequence_before, local.dit_sequence_after);
    free(*condition_rows);
    *condition_rows = kept;
    *condition_elements = compaction.condition_rows * ROW;
    h3_layout_free(layout);
    *layout = compaction.layout;
    memset(&compaction.layout, 0, sizeof(compaction.layout));
    h3_codec_compaction_free(&compaction);
    if (stats) {
        uint32_t size = stats->struct_size;
        *stats = local;
        stats->struct_size = size;
    }
    return 1;
}

/* The reference-row LoRA's GPU footprint: its BF16 factors and the row
 * scratch (measured 1.2 to 1.3 GiB for 1.22 GiB of factors). */
static uint64_t h3_codec_resident_bytes(const h3_codecopsd_config *codec) {
    if (!codec || !(codec->strength > 0.0f)) return 0;
    uint64_t factors = h3_codec_lora_bytes(codec->adapter_path);
    return factors + factors / 16 + (64ull << 20);
}

/* Rows a given mask leaves out. */
static size_t h3_codec_mask_dropped(const h3_codecopsd_mask *mask) {
    size_t kept = 0;
    for (size_t t = 0; t < mask->count; t++) kept += mask->dit_keep[t] != 0;
    return mask->count - kept;
}

int h3_plan_generation_ex(const h3_ctx *ctx, const char *prompt,
                          const h3_params *params,
                          const h3_codecopsd_config *codec,
                          h3_codecopsd_plan *plan) {
    if (!plan || plan->struct_size < sizeof(*plan)) return 0;
    uint32_t size = plan->struct_size;
    memset(plan, 0, sizeof(*plan));
    plan->struct_size = size;
    if (codec && params && params->sampler == H3_SAMPLER_PIKA_FLEX) {
        snprintf(plan->plan.message, sizeof(plan->plan.message),
                 "Pika H3 Flex P0 cannot use CodecOPSD");
        return 0;
    }
    h3_plan_adjust adjust;
    memset(&adjust, 0, sizeof(adjust));
    adjust.extra_resident_bytes = h3_codec_resident_bytes(codec);
    for (size_t i = 0; codec && codec->masks && i < codec->mask_count; i++)
        adjust.dit_dropped += h3_codec_mask_dropped(&codec->masks[i]);
    if (!h3_plan_generation_adjusted(ctx, prompt, params, &adjust, &plan->plan))
        return 0;
    plan->floor = plan->plan;
    size_t pictures = adjust.picture_tokens;
    /* The share counts the reference videos' rows too (what masks can
     * drop); the floor below drops pictures only, a video keeping at
     * least one token per block is not modelled. */
    plan->picture_share = plan->plan.dit_tokens ?
        (double)(pictures + adjust.video_tokens) /
        (double)plan->plan.dit_tokens : 0.0;
    plan->limited_speedup = plan->picture_share < 0.08;
    if (codec && codec->mask_method && adjust.picture_count) {
        h3_plan_adjust floor = adjust;
        size_t most = pictures - adjust.picture_count;
        if (floor.dit_dropped < most) floor.dit_dropped = most;
        floor.text_dropped = codec->prune_text_encoder ? most : 0;
        if (!h3_plan_generation_adjusted(ctx, prompt, params, &floor,
                                         &plan->floor)) return 0;
        plan->needs_mask = plan->plan.verdict == H3_PLAN_TOO_LARGE &&
                           plan->floor.verdict != H3_PLAN_TOO_LARGE;
    }
    return 1;
}

/* Once the masks are known (computed, or restored with the conditioning):
 * the plan with the rows they leave out, before the text encoder. Returns
 * 0 with the error set when it would be refused. *text_tokens and
 * *dit_tokens get its counts, the ones the generation must have once the
 * masks' rows are left out; *planned becomes 0 when no plan can be made.
 * known_text_dropped: the text encoder rows left out as the encoded
 * presentation counts them (a conditioning cache hit), SIZE_MAX to count
 * them from the masks (text_dropped: a video's count in Qwen's blocks). */
static int h3_codec_actual_plan(h3_ctx *ctx, const char *prompt,
                                const h3_params *params,
                                const h3_codecopsd_config *codec,
                                uint8_t *const *dit, uint8_t *const *vlm,
                                const size_t *tokens,
                                const size_t *text_dropped,
                                size_t known_text_dropped,
                                size_t *text_tokens, size_t *dit_tokens,
                                int *planned) {
    h3_plan_adjust adjust;
    memset(&adjust, 0, sizeof(adjust));
    adjust.extra_resident_bytes = h3_codec_resident_bytes(codec);
    h3_codec_mask_drops(codec, params->reference_count, dit, vlm, tokens,
                        text_dropped, known_text_dropped,
                        &adjust.dit_dropped, &adjust.text_dropped);
    h3_plan plan;
    if (!h3_plan_generation_adjusted(ctx, prompt, params, &adjust, &plan)) {
        *planned = 0;   /* the generation reports what it cannot read */
        return 1;
    }
    *text_tokens = plan.text_tokens;
    *dit_tokens = plan.dit_tokens;
    fprintf(stderr, "h3: plan (CodecOPSD, actual counts): text encoder %zu "
            "tokens, DiT %zu tokens (%zu from references), peak about %.1f "
            "GiB in the %s\n", plan.text_tokens, plan.dit_tokens,
            plan.dit_reference_tokens,
            (double)plan.peak_bytes / (1024.0 * 1024.0 * 1024.0),
            plan.peak_stage);
    if (plan.verdict == H3_PLAN_TOO_LARGE) {
        h3_set_error(ctx, "%s", plan.message);
        return 0;
    }
    if (plan.verdict == H3_PLAN_TIGHT)
        fprintf(stderr, "h3: plan: %s\n", plan.message);
    return 1;
}

#if defined(H3_ISSUE18_TRACE)
/* Issue #18 C4 (test builds only): the last `parts` components of a path,
 * so that the model files are named without where the app found them. */
static const char *h3_trace_tail(const char *path, int parts) {
    if (!path) return NULL;
    const char *tail = path + strlen(path);
    while (tail > path && parts > 0) {
        tail--;
        if (*tail == '/' && --parts == 0) return tail + 1;
    }
    return path;
}

/* The settings every compared run must share: no paths of inputs. */
static void h3_trace_video_settings(const char *prompt, const h3_params *params,
                                    const h3_codecopsd_config *codec,
                                    const char *dit_path, const char *text_path,
                                    const char *vae_path) {
    char key[64];
    h3_trace_setting_str("prompt", prompt);
    h3_trace_setting_str("mode", params->reference_count ? "ref2va" :
                         params->first_frame || params->last_frame ? "fl2va" : "text");
    h3_trace_setting_int("width", params->width);
    h3_trace_setting_int("height", params->height);
    h3_trace_setting_int("render_width", params->render_width);
    h3_trace_setting_int("render_height", params->render_height);
    h3_trace_setting_int("frames", params->frames);
    h3_trace_setting_int("steps", params->steps);
    h3_trace_setting_int("seed", (long long)params->seed);
    h3_trace_setting_int("first_frame", params->first_frame != NULL);
    h3_trace_setting_int("last_frame", params->last_frame != NULL);
    h3_trace_setting_int("first_frame_latent", params->first_frame_latent != NULL);
    h3_trace_setting_int("last_frame_latent", params->last_frame_latent != NULL);
    h3_trace_setting_int("reference_count", (long long)params->reference_count);
    for (size_t i = 0; i < params->reference_count; i++) {
        snprintf(key, sizeof(key), "reference_kind.%zu", i);
        h3_trace_setting_int(key, params->references[i].kind);
        snprintf(key, sizeof(key), "reference_strength.%zu", i);
        h3_trace_setting_float(key, params->references[i].strength);
        snprintf(key, sizeof(key), "reference_embedded_audio.%zu", i);
        h3_trace_setting_int(key, params->references[i].include_embedded_audio);
    }
    h3_trace_setting_int("reference_image_size", params->reference_image_size);
    h3_trace_setting_int("dit_layers", params->dit_layers);
    h3_trace_setting_int("dit_layer_order", params->dit_layer_order);
    h3_trace_setting_int("denoise_reuse", params->denoise_reuse);
    h3_trace_setting_int("core_reuse", params->core_reuse);
    h3_trace_setting_int("token_reduction", params->token_reduction);
    h3_trace_setting_int("use_int8_row_fc2", params->use_int8_row_fc2);
    h3_trace_setting_int("use_reference_rope", params->use_reference_rope);
    h3_trace_setting_int("ssd_streaming", params->ssd_streaming);
    h3_trace_setting_int("fast_attention", params->fast_attention);
    h3_trace_setting_int("sparse_attention", params->sparse_attention);
    h3_trace_setting_float("sparse_attention_tau", params->sparse_attention_tau);
    h3_trace_setting_int("sampler", params->sampler);
    h3_trace_setting_float("audio_sigma_shift", params->audio_sigma_shift);
    h3_trace_setting_int("video_sigma_count", params->video_sigma_count);
    h3_trace_setting_int("lora_count", (long long)params->lora_count);
    for (size_t i = 0; i < params->lora_count; i++) {
        snprintf(key, sizeof(key), "lora.%zu", i);
        h3_trace_setting_str(key, h3_trace_tail(params->loras[i].path, 1));
        snprintf(key, sizeof(key), "lora_strength.%zu", i);
        h3_trace_setting_float(key, params->loras[i].strength);
    }
    h3_trace_setting_str("text_projection", h3_trace_tail(params->text_projection, 1));
    h3_trace_setting_str("text_encoder_directory",
                         h3_trace_tail(params->text_encoder_directory, 1));
    h3_trace_setting_int("forced_audio", params->forced_audio_path != NULL);
    h3_trace_setting_int("continue_latent", params->continue_latent_path != NULL);
    h3_trace_setting_int("initial_latent", params->initial_latent_path != NULL);
    h3_trace_setting_int("codecopsd", codec != NULL);
    if (codec) {
        h3_trace_setting_int("codecopsd_mask_method", codec->mask_method);
        h3_trace_setting_int("codecopsd_prune_text_encoder", codec->prune_text_encoder);
        h3_trace_setting_float("codecopsd_strength", codec->strength);
        h3_trace_setting_int("codecopsd_given_masks", (long long)codec->mask_count);
    }
    h3_trace_setting_str("dit", h3_trace_tail(dit_path, 3));
    h3_trace_setting_str("text_encoder", h3_trace_tail(text_path, 3));
    h3_trace_setting_str("vae", h3_trace_tail(vae_path, 4));
    h3_trace_setting_str("conditioning_cache", "bypassed");
}

/* A reference's FP32 pixels as the next stage reads them: [3,H,W] for a
 * picture, [T,3,H,W] for a video. */
static void h3_trace_pixels(const char *stage, long ref, const float *pixels,
                            int frames, int height, int width) {
    if (frames <= 1) {
        const size_t shape[] = {3, (size_t)height, (size_t)width};
        h3_trace_tensor(stage, ref, "f32", "CHW", shape, 3, pixels);
    } else {
        const size_t shape[] = {(size_t)frames, 3, (size_t)height, (size_t)width};
        h3_trace_tensor(stage, ref, "f32", "TCHW", shape, 4, pixels);
    }
}

static void h3_trace_vision(long ref, const h3_vision_output *output) {
    const size_t shape[] = {output->tokens, output->width ? output->width :
                                            H3_VISION_OUTPUT_WIDTH};
    h3_trace_tensor("vision_merged", ref, "bf16", "NK", shape, 2, output->merged);
    static const char *const names[H3_VISION_DEEPSTACKS] = {
        "vision_deepstack_0", "vision_deepstack_1", "vision_deepstack_2"};
    for (unsigned i = 0; i < H3_VISION_DEEPSTACKS; i++)
        if (output->deepstack[i])
            h3_trace_tensor(names[i], ref, "bf16", "NK", shape, 2,
                            output->deepstack[i]);
}
#endif

/* The outputs of a generation from its final latents: the audio VAE (or
 * forced audio), the video VAE or pi-H3's pixel head, and the MP4 and frame
 * callbacks. Shared by h3_generate and h3_decode_latents. The buffers in
 * state are the caller's: video and audio are freed (and set to NULL) as
 * they are used, forced_pcm is taken by the waveform, and the decoder,
 * waveform, frames and rgb8 come back for the caller to free. Returns the
 * result, or NULL with ctx's error set (or progress cancelled). */
typedef struct {
    float *video, *audio, *forced_pcm;
    int forced_samples;
    h3_temporal_shape temporal;
    int latent_h, latent_w;
    uint16_t *pixel_rows;
    float *pixel_modulation;
    const char *pixel_adapter;
    int pixel_t, pixel_h, pixel_w;
    h3_video_vae_decoder *preview_decoder;
    int decoder_is_cached;
    const char *decoder_key, *vae_path, *audio_vae_path;
    uint64_t ccv_calls, ccv_direct_calls;
    h3_audio_waveform waveform;
    h3_video_frames frames;
    uint8_t *rgb8;
} h3_decode_state;

static h3_result *h3_decode_outputs(h3_ctx *ctx, const h3_params *params,
                                    h3_generation_progress *progress,
                                    h3_decode_state *state) {
    char detail[512];
    float *video = state->video, *audio = state->audio;
    float *forced_pcm = state->forced_pcm;
    int forced_samples = state->forced_samples;
    h3_temporal_shape temporal = state->temporal;
    int latent_h = state->latent_h, latent_w = state->latent_w;
    uint16_t *pixel_rows = state->pixel_rows;
    float *pixel_modulation = state->pixel_modulation;
    const char *pixel_adapter = state->pixel_adapter;
    int pixel_t = state->pixel_t, pixel_h = state->pixel_h;
    int pixel_w = state->pixel_w;
    h3_video_vae_decoder *preview_decoder = state->preview_decoder;
    int decoder_is_cached = state->decoder_is_cached;
    const char *decoder_key = state->decoder_key;
    const char *vae_path = state->vae_path;
    const char *audio_vae_path = state->audio_vae_path;
    uint64_t ccv_calls = state->ccv_calls;
    uint64_t ccv_direct_calls = state->ccv_direct_calls;
    h3_audio_waveform waveform = state->waveform;
    h3_video_frames frames = state->frames;
    uint8_t *rgb8 = state->rgb8;
    h3_result *result = NULL;
    h3_video_vae_set_cancel(params->cancel_requested);
    const char *decode_forced = h3_option("H3_FORCED_AUDIO_DECODE");
    if (forced_pcm && !(decode_forced && *decode_forced &&
                        strcmp(decode_forced, "0"))) {
        /* The file's own audio, not its trip through the audio VAE (set
         * H3_FORCED_AUDIO_DECODE=1 to hear the decoded latent instead). */
        waveform.channels = 2;
        waveform.samples = forced_samples;
        waveform.sample_rate = 32000;
        waveform.pcm = forced_pcm;
        forced_pcm = NULL;
    } else {
        const char *audio_dump = h3_option("H3_DUMP_AUDIO_LATENT");
        if (audio_dump && *audio_dump) {
            /* [32, 2, audio_t] F32, as the audio VAE reads it. */
            FILE *file = fopen(audio_dump, "wb");
            size_t count = (size_t)32 * 2 * temporal.audio_t;
            if (!file || fwrite(audio, sizeof(*audio), count, file) != count)
                fprintf(stderr, "h3: could not write %s\n", audio_dump);
            if (file) fclose(file);
        }
        h3_progress_emit(progress, "audio VAE", 0, 7);
        if (!h3_audio_vae_decode(audio_vae_path, "h3_shaders.metal", audio,
                                 temporal.audio_t,
                                 h3_audio_vae_progress_bridge, progress,
                                 &waveform, detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto done;
        }
    }
    /* The PCM handed to the encoder (the AAC track itself is not bit-exact). */
    h3_debug_hash("audio waveform", waveform.pcm,
                  (size_t)waveform.channels * (size_t)waveform.samples *
                      sizeof(*waveform.pcm));
    free(audio);
    audio = NULL;
    if (progress->cancelled) goto done;
    if (!pixel_rows && !preview_decoder &&
        h3_cache_target(ctx, H3_CACHE_DECODER)) {
        h3_progress_emit(progress, "video VAE load", 0, 36);
        preview_decoder = h3_acquire_video_decoder(
            ctx, decoder_key, vae_path, latent_h, latent_w,
            h3_vae_progress_bridge, progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (preview_decoder && ctx->video_decoder == preview_decoder)
            h3_progress_emit(progress, "video VAE load", 36, 36);
        if (!preview_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto done;
        }
    }
    if (preview_decoder || pixel_rows) {
        /* Chunked path: decode, upscale, and mux/deliver one ~17-frame
         * chunk at a time (see h3_stream_encode_chunk above) instead of
         * retaining the whole video, so encoding chunk N overlaps with
         * decoding chunk N+1 and peak host memory for the video drops from
         * the full output to about one chunk. */
        int native_height = pixel_h * 32, native_width = pixel_w * 32;
        if (!pixel_rows)
            h3_video_vae_decoder_pixel_size(preview_decoder, &native_height,
                                            &native_width);
        int output_width = params->width, output_height = params->height;
        int chunks = (temporal.video_t - 2) / 5;
        int total_frames = chunks * 17 + 5;
        h3_av_writer *writer = NULL;
        if (params->output_path && *params->output_path) {
            writer = h3_av_writer_open(
                params->output_path, output_width, output_height, H3_FPS,
                waveform.pcm, waveform.samples, waveform.channels,
                waveform.sample_rate, params->video_hevc,
                params->video_quality, detail, sizeof(detail));
            if (!writer) {
                h3_set_error(ctx, "%s", detail);
                goto done;
            }
            /* The pixel head gives its first frame only after its 8
             * layers: "encode" starts counting then. */
            if (!pixel_rows)
                h3_progress_emit(progress, "encode", 0, total_frames);
        }
        h3_stream_encode_ctx stream = {
            writer, params->on_frame, params->callback_opaque, progress,
            output_width, output_height,
            native_width != output_width || native_height != output_height,
            total_frames, 0, {0, 0}
        };
        if (pixel_rows)
            fprintf(stderr, "h3: frames from the pi-H3 pixel head (no video "
                    "VAE decoder)\n");
        int video_ok = pixel_rows ?
            h3_pixel_head_decode(
                pixel_adapter, "h3_shaders.metal", pixel_rows,
                pixel_modulation, pixel_t, pixel_h, pixel_w,
                h3_stream_encode_chunk, &stream,
                h3_pixel_head_progress_bridge, progress, detail,
                sizeof(detail)) :
            h3_video_vae_decoder_decode_streamed(
                preview_decoder, video, temporal.video_t,
                h3_stream_encode_chunk, &stream, NULL, detail, sizeof(detail));
        free(video);
        video = NULL;
        if (writer) {
            char close_detail[512];
            close_detail[0] = '\0';
            if (!h3_av_writer_close(writer, close_detail,
                                        sizeof(close_detail)) && video_ok) {
                video_ok = 0;
                snprintf(detail, sizeof(detail), "%s", close_detail);
            }
        }
        if (!video_ok) {
            h3_set_error(ctx, "%s", detail);
            goto done;
        }
        h3_debug_hash_video_done(&stream.rgb_hash);
        if (writer)
            h3_progress_emit(progress, "encode", total_frames, total_frames);
        if (progress->cancelled) goto done;
        result = calloc(1, sizeof(*result));
        if (!result) {
            h3_set_error(ctx, "out of memory creating generation result");
            goto done;
        }
        result->width = output_width;
        result->height = output_height;
        result->frames = total_frames;
        result->fps = H3_FPS;
        result->sample_rate = waveform.sample_rate;
        result->seed = params->seed;
        result->ccv_attention_calls = ccv_calls;
        result->ccv_attention_direct_calls = ccv_direct_calls;
    } else {
        /* No resident decoder (video VAE caching disabled): fall back to
         * the original monolithic decode-then-mux path. */
        if (!h3_video_vae_decode(
                vae_path, "h3_shaders.metal", video,
                temporal.video_t, latent_h, latent_w,
                h3_vae_progress_bridge, progress, &frames,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto done;
        }
        free(video);
        video = NULL;
        if (progress->cancelled) goto done;
        size_t rgb_count = (size_t)frames.frames * (size_t)frames.height *
                           (size_t)frames.width * 3;
        rgb8 = h3_rgb_f32_to_u8(frames.rgb, rgb_count);
        if (!rgb8) {
            h3_set_error(ctx, "out of memory converting generated RGB frames");
            goto done;
        }
        int output_width = frames.width;
        int output_height = frames.height;
        if (output_width != params->width || output_height != params->height) {
            uint8_t *resized = NULL;
            if (!h3_resize_rgb24_high_quality(
                    rgb8, frames.frames, output_width, output_height,
                    params->width, params->height, &resized)) {
                h3_set_error(ctx, "cannot resize generated RGB frames");
                goto done;
            }
            free(rgb8);
            rgb8 = resized;
            output_width = params->width;
            output_height = params->height;
        }
        h3_debug_video_hash rgb_hash = {0, 0};
        h3_debug_hash_frames(&rgb_hash, rgb8, (size_t)frames.frames,
                             (size_t)output_width * (size_t)output_height * 3);
        h3_debug_hash_video_done(&rgb_hash);
        if (params->on_frame) {
            size_t frame_bytes = (size_t)output_width * (size_t)output_height * 3;
            for (int index = 0; index < frames.frames; index++) {
                h3_frame frame = {output_width, output_height, output_width * 3,
                                  rgb8 + (size_t)index * frame_bytes,
                                  index, frames.frames, -1, 0};
                if (params->on_frame(&frame, params->callback_opaque)) {
                    h3_set_error(ctx, "generation cancelled while delivering frame %d",
                                 index);
                    goto done;
                }
            }
        }
        if (params->output_path && *params->output_path) {
            h3_progress_emit(progress, "encode", 0, frames.frames);
            if (!h3_av_write_rgb24_f32(
                    params->output_path, rgb8, frames.frames, output_width,
                    output_height, H3_FPS, waveform.pcm, waveform.samples,
                    waveform.channels, waveform.sample_rate,
                    params->video_hevc, params->video_quality, detail,
                    sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto done;
            }
            h3_progress_emit(progress, "encode", frames.frames, frames.frames);
        }
        result = calloc(1, sizeof(*result));
        if (!result) {
            h3_set_error(ctx, "out of memory creating generation result");
            goto done;
        }
        result->width = output_width;
        result->height = output_height;
        result->frames = frames.frames;
        result->fps = H3_FPS;
        result->sample_rate = waveform.sample_rate;
        result->seed = params->seed;
        result->ccv_attention_calls = ccv_calls;
        result->ccv_attention_direct_calls = ccv_direct_calls;
    }

done:
    state->video = video;
    state->audio = audio;
    state->forced_pcm = forced_pcm;
    state->preview_decoder = preview_decoder;
    state->decoder_is_cached = decoder_is_cached;
    state->waveform = waveform;
    state->frames = frames;
    state->rgb8 = rgb8;
    return result;
}

static h3_result *h3_generate_impl(h3_ctx *ctx, const char *prompt,
                                   const h3_params *params,
                                   const h3_codecopsd_config *codec,
                                   h3_codecopsd_stats *codec_stats) {
    if (!ctx) return NULL;
    ctx->error[0] = '\0';
    if (codec_stats) {
        uint32_t size = codec_stats->struct_size;
        memset(codec_stats, 0, sizeof(*codec_stats));
        codec_stats->struct_size = size;
    }
    /* External text rows (Issue #19) stand for the prompt and for every
     * text encoder: the prompt may then be empty and is not read. */
    int external = h3_external_text_given(params);
    if (external) {
        char external_error[512];
        if (!h3_external_text_check(params, external_error,
                                    sizeof(external_error))) {
            h3_set_error(ctx, "%s", external_error);
            return NULL;
        }
        if (codec) {
            h3_set_error(ctx, "external text rows cannot be combined with "
                         "CodecOPSD");
            return NULL;
        }
        prompt = "";
    } else if (!prompt || !*prompt) {
        h3_set_error(ctx, "prompt must not be empty");
        return NULL;
    }
    if (!h3_valid_params(ctx, params)) return NULL;
    if (!h3_codecopsd_check(ctx, params, codec)) return NULL;
    h3_codecopsd_stats codec_run;
    memset(&codec_run, 0, sizeof(codec_run));
    uint32_t *codec_rows = NULL;
    size_t codec_row_count = 0;
    /* Native masks: computed from the decoded references, a function of
     * what the conditioning key names plus the mask profile, so they are
     * kept with the cached conditioning and the profile extends its key.
     * Per reference index; NULL where none. */
    int codec_native = codec && codec->mask_method;
    /* Reference videos in 17-frame clips (h3_reference_video_clips). */
    int video_clips = h3_reference_video_clips();
    uint8_t *native_dit[H3_CODECOPSD_MAX_REFERENCES] = {0};
    uint8_t *native_vlm[H3_CODECOPSD_MAX_REFERENCES] = {0};
    size_t native_tokens[H3_CODECOPSD_MAX_REFERENCES] = {0};
    /* A video's text encoder masks, one per two-frame block Qwen reads,
     * and the vision tokens they leave out (SIZE_MAX: none, a picture's
     * count is its token grid's). */
    uint8_t *native_vlm_blocks[H3_CODECOPSD_MAX_REFERENCES] = {0};
    size_t native_text_dropped[H3_CODECOPSD_MAX_REFERENCES];
    for (size_t i = 0; i < H3_CODECOPSD_MAX_REFERENCES; i++)
        native_text_dropped[i] = SIZE_MAX;
    h3_codecopsd_mask codec_masks[H3_CODECOPSD_MAX_REFERENCES];
    h3_codecopsd_config codec_effective;
    if (codec) codec_effective = *codec;
    h3_memory_watch_start();
    int planned = 0, codec_preflight = 0;
    size_t planned_text_tokens = 0, planned_dit_tokens = 0;
    {
        /* Refuse what cannot run before loading anything - a reference
         * that only fails at the text encoder would otherwise do so after
         * encoding it for many minutes, and one past this Mac's memory can
         * take the whole system down. A plan that cannot be made (say, an
         * unreadable file) is left for the generation to report. */
        const char *preflight = h3_option("H3_PREFLIGHT");
        h3_plan plan;
        h3_codecopsd_plan codec_plan;
        codec_plan.struct_size = sizeof(codec_plan);
        /* External rows are always planned, and a plan that cannot be
         * made refuses them: nothing later reports for them. */
        codec_preflight = external || !preflight || strcmp(preflight, "0");
        planned = codec_preflight && (codec ?
            h3_plan_generation_ex(ctx, prompt, params, codec, &codec_plan) :
            h3_plan_generation(ctx, prompt, params, &plan));
        if (external && !planned) {
            h3_set_error(ctx, "%s", plan.message[0] ? plan.message :
                         "cannot plan the generation");
            return NULL;
        }
        if (planned && codec) {
            plan = codec_plan.plan;
            fprintf(stderr, "h3: plan (CodecOPSD, upper bound): pictures and videos are "
                    "%.1f%% of the DiT's rows%s\n", 100.0 * codec_plan.picture_share,
                    codec_plan.limited_speedup ? ": little or no speed-up" : "");
            if (codec_plan.needs_mask) {
                fprintf(stderr, "h3: plan: with every row: %s; deciding with "
                        "the masks\n", plan.message);
                plan.verdict = H3_PLAN_OK;
            }
        }
        if (planned) {
            planned_text_tokens = plan.text_tokens;
            planned_dit_tokens = plan.dit_tokens;
            fprintf(stderr, "h3: plan: text encoder %zu tokens (%zu from "
                    "images and video), DiT %zu tokens (%zu from references, "
                    "cost x%.2f), peak about %.1f GiB in the %s\n",
                    plan.text_tokens, plan.vision_tokens, plan.dit_tokens,
                    plan.dit_reference_tokens, plan.dit_cost_ratio,
                    (double)plan.peak_bytes / (1024.0 * 1024.0 * 1024.0),
                    plan.peak_stage);
            if (plan.verdict == H3_PLAN_TOO_LARGE) {
                h3_set_error(ctx, "%s", plan.message);
                return NULL;
            }
            if (plan.verdict == H3_PLAN_TIGHT)
                fprintf(stderr, "h3: plan: %s\n", plan.message);
        }
    }
    int render_width = params->render_width ? params->render_width :
                                               params->width;
    int render_height = params->render_height ? params->render_height :
                                                 params->height;
    if (h3_align_frame_count(params->frames) < 22) {
        h3_set_error(ctx,
            "generation requires at least one trained 22-frame decoder chunk");
        return NULL;
    }
    int ref2va = params->reference_count != 0;
    if (ref2va && !ctx->model.ref2va_transformer.files) {
        h3_set_error(ctx, "ordered references require the Ref2VA checkpoint");
        return NULL;
    }
    h3_generation_progress progress = {ctx, params, 0};
    h3_temporal_shape temporal = h3_temporal(params->frames);
    int latent_w, latent_h;
    h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
    h3_tokenizer *tokenizer = NULL;
    uint32_t *ids = NULL;
    size_t token_count = 0;
    size_t visual_capacity = ref2va ? params->reference_count :
        (size_t)(params->first_frame != NULL) +
        (size_t)(params->last_frame != NULL);
    size_t visual_count = 0;
    float **condition_pixels = NULL;
    /* Per visual condition: the frame's own latent file, if it has one
     * (h3_params.first_frame_latent); not owned. */
    const char **condition_latent_paths = NULL;
    int *condition_widths = NULL;
    int *condition_heights = NULL;
    int *condition_frames = NULL;
    size_t *visual_reference_indices = NULL;
    size_t *reference_visual_indices = NULL;
    h3_vision_output *vision_outputs = NULL;
    size_t vision_output_count = 0;
    h3_reference_presentation *presentations = NULL;
    h3_qwen35_picture *qwen35_pictures = NULL;
    size_t qwen35_picture_count = 0;
    double **presentation_timestamps = NULL;
    h3_layout_ref *layout_references = NULL;
    int keyframes[2 + 17] = {0};
    h3_continuation continuation;
    memset(&continuation, 0, sizeof(continuation));
    size_t keyframe_count = 0;
    float *condition_video_rows = NULL;
    size_t condition_video_elements = 0;
    float *condition_audio_rows = NULL;
    size_t condition_audio_elements = 0;
    h3_text_embedding text;
    memset(&text, 0, sizeof(text));
    h3_layout layout;
    memset(&layout, 0, sizeof(layout));
    h3_dit *dit = NULL;
    h3_video_vae_decoder *preview_decoder = NULL;
    h3_live_preview live_preview;
    memset(&live_preview, 0, sizeof(live_preview));
    float *video = NULL, *audio = NULL;
    /* pi-H3 with the pixel head: the last block's video rows and the head's
     * AdaLN, taken from the DiT after the last step (h3_pixel_head.h). */
    uint16_t *pixel_rows = NULL;
    float *pixel_modulation = NULL;
    const char *pixel_adapter = NULL;
    int pixel_t = 0, pixel_h = 0, pixel_w = 0;
    float *forced_pcm = NULL, *forced_latent = NULL;
    int forced_samples = 0;
    h3_video_frames frames;
    memset(&frames, 0, sizeof(frames));
    h3_audio_waveform waveform;
    memset(&waveform, 0, sizeof(waveform));
    uint8_t *rgb8 = NULL;
    h3_result *result = NULL;
    char *conditioning_key = NULL;
    char *prepared_key = NULL;
    char *decoder_key = NULL;
    int conditioning_hit = 0;
    int conditioned = 0;
    int dit_is_cached = 0;
    int decoder_is_cached = 0;
    char *tokenizer_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/tokenizer/tokenizer.json" : "FL2VA/tokenizer/tokenizer.json");
    char *text_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/text_encoder" : "FL2VA/text_encoder");
    char *dit_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/transformer" : "FL2VA/transformer");
    char *vae_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/video_vae/source" : "FL2VA/video_vae/source");
    char *audio_vae_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/audio_vae" : "FL2VA/audio_vae");
    if (!tokenizer_path || !text_path || !dit_path || !vae_path ||
        !audio_vae_path) {
        h3_set_error(ctx, "out of memory resolving generation model paths");
        goto cleanup;
    }
#if defined(H3_ISSUE18_TRACE)
    h3_trace_begin("video");
    h3_trace_video_settings(prompt, params, codec, dit_path, text_path,
                            vae_path);
    h3_trace_info_str("model_dir", ctx->model_dir);
#endif
    /* The transformer's family (h3_model_family.h). HyperFlow H3 Flash (a
     * GGUF transformer) brings its own 4/6/8-step sampler and supports none
     * of the H3 speed-ups that change blocks or steps; whatever the family
     * cannot do is refused before any work. */
    const h3_model_family_desc *family = h3_model_family_of(0);
    char hyperflow_detail[512] = {0};
    if (h3_dir_has_gguf(ctx->model_dir, ref2va ? "Ref2VA/transformer"
                                               : "FL2VA/transformer")) {
        h3_weight_store *store = h3_weight_store_open(dit_path, hyperflow_detail,
                                                      sizeof(hyperflow_detail));
        h3_hyperflow_info hyperflow_info;
        int inspected = store && h3_hyperflow_inspect(
            store, &hyperflow_info, hyperflow_detail, sizeof(hyperflow_detail));
        h3_weight_store_free(store);
        if (!inspected) {
            h3_set_error(ctx, "%s", hyperflow_detail);
            goto cleanup;
        }
        family = h3_model_family_of(hyperflow_info.two_time);
    }
    {
        const char *problem = h3_model_family_problem(&family->info, params);
        if (problem) {
            h3_set_error(ctx, "%s checkpoint: %s", family->info.label, problem);
            goto cleanup;
        }
    }
    /* H3_TEXT_PROJECTION (diagnostic): the text rows from a small model
     * and a projection instead of H3's own text encoder. Only where the
     * prompt is all the text encoder reads. H3's dialogue tags are refused
     * by the encoder unless the projection was fitted with them. */
    h3_text_projection_choice text_choice;
    char choice_error[256] = "";
    if (!h3_text_projection_choose(params, &text_choice, choice_error,
                                   sizeof(choice_error))) {
        h3_set_error(ctx, "%s", choice_error);
        goto cleanup;
    }
    const char *text_projection = text_choice.projection;
    if (codec && codec->prune_text_encoder &&
        (text_projection || h3_option("H3_TEXT_ROWS_FILE"))) {
        h3_set_error(ctx, "CodecOPSD text encoder pruning runs on the standard "
                     "text encoder");
        goto cleanup;
    }
    const char *text_projection_encoder = text_choice.encoder;
    const char *text_projection_lora = text_choice.lora;
    float text_projection_lora_strength = text_choice.strength;
    int text_projection_qwen35 = 0;
    if (text_projection) {
        const char *problem = NULL;
        if (text_projection_encoder)
            text_projection_qwen35 =
                h3_qwen35_is_model(text_projection_encoder);
        if (!text_projection_encoder)
            problem = "needs the folder of the model its projection was "
                      "fitted on (H3_TEXT_PROJECTION_ENCODER)";
        else if (text_projection_lora && !text_projection_qwen35)
            problem = "takes a LoRA only on a Qwen3.5 encoder";
        else if (params->forced_audio_path || params->continue_latent_path ||
                 params->initial_latent_path)
            problem = "takes pictures (a first or last frame, image "
                      "references) but no given audio and no earlier clip or "
                      "latent to start from";
        for (size_t index = 0; !problem && ref2va &&
                               index < params->reference_count;
             index++)
            if (params->references[index].kind != H3_REFERENCE_IMAGE &&
                params->references[index].kind != H3_REFERENCE_REFMOD)
                problem = "takes image references and RefMods only: no "
                          "reference video or audio";
        if (problem) {
            h3_set_error(ctx, "the light text encoder %s", problem);
            goto cleanup;
        }
    } else if (!external && !h3_text_encoder_present(ctx->model_dir, ref2va)) {
        h3_set_error(ctx, "this model folder has no text encoder (%s): choose "
                     "a light text encoder", ref2va ? "Ref2VA/text_encoder" :
                     "FL2VA/text_encoder");
        goto cleanup;
    }
    /* H3_TEXT_ROWS_FILE (diagnostic): the text rows as computed elsewhere,
     * in place of the text encoder and of Qwen's vision tower.
     * H3_TEXT_INPUT_DUMP (diagnostic): a folder that receives what the text
     * encoder is given and the rows it gives (h3_text_rows.c). Neither
     * describes a reference video's frames. */
    const char *text_rows_file = h3_option("H3_TEXT_ROWS_FILE");
    const char *text_input_dump = h3_option("H3_TEXT_INPUT_DUMP");
    if (text_rows_file && !text_rows_file[0]) text_rows_file = NULL;
    if (text_input_dump && !text_input_dump[0]) text_input_dump = NULL;
    if (text_rows_file || text_input_dump) {
        const char *problem = NULL;
        if (text_rows_file && text_projection)
            problem = "H3_TEXT_ROWS_FILE and H3_TEXT_PROJECTION both give "
                      "the text rows: set one";
        for (size_t index = 0; ref2va && index < params->reference_count;
             index++)
            if (params->references[index].kind == H3_REFERENCE_VIDEO ||
                params->references[index].kind == H3_REFERENCE_VIDEO_AUDIO)
                problem = "H3_TEXT_ROWS_FILE and H3_TEXT_INPUT_DUMP take "
                          "image references only, not a reference video";
        if (problem) {
            h3_set_error(ctx, "%s", problem);
            goto cleanup;
        }
    }
    size_t text_dumped_images = 0;
    char plan_error[512];
    if (!h3_continuation_plan(params, latent_h, latent_w, temporal,
                              &continuation, plan_error, sizeof(plan_error)) ||
        !h3_initial_latent_check(params, latent_h, latent_w, temporal,
                                 plan_error, sizeof(plan_error))) {
        h3_set_error(ctx, "%s", plan_error);
        goto cleanup;
    }
    conditioning_key = h3_conditioning_key(
        prompt, params, render_width, render_height, ref2va);
    if (!conditioning_key) {
        h3_set_error(ctx, "out of memory constructing conditioning cache key");
        goto cleanup;
    }
    if (video_clips && ref2va) {
        int videos = 0;
        for (size_t index = 0; index < params->reference_count; index++)
            videos += params->references[index].kind == H3_REFERENCE_VIDEO ||
                      params->references[index].kind == H3_REFERENCE_VIDEO_AUDIO;
        h3_key extended = {0};
        int ok = !videos || h3_key_append(&extended, "%s|video-clips=%d:%s",
                                          conditioning_key,
                                          H3_VIDEO_ENCODER_CLIP_FRAMES,
                                          h3_reference_video_fast() ?
                                              "2d" : "conv3d");
        if (videos) {
            free(conditioning_key);
            conditioning_key = ok ? extended.text : NULL;
            if (!ok) free(extended.text);
        }
        if (!conditioning_key) {
            h3_set_error(ctx, "out of memory constructing conditioning cache key");
            goto cleanup;
        }
    }
    if (codec_native) {
        h3_codec_mask_profile profile =
            h3_codec_mask_default((h3_codec_mask_method)codec->mask_method);
        h3_key extended = {0};
        int ok = h3_key_append(&extended, "%s|codec-mask=%s:%.9g:%.9g:%d:"
                               "%.9g:%.9g:%.9g:%d|codec-prune=%u",
                               conditioning_key,
                               h3_codec_mask_name(profile.method),
                               (double)profile.threshold,
                               (double)profile.vlm_scale, profile.qp,
                               (double)profile.video_residual,
                               (double)profile.video_motion,
                               (double)profile.video_drop,
                               h3_option("H3_CODECOPSD_VLM_KEEP_ALL") != NULL,
                               codec->prune_text_encoder);
        free(conditioning_key);
        conditioning_key = ok ? extended.text : NULL;
        if (!ok) free(extended.text);
        if (!conditioning_key) {
            h3_set_error(ctx, "out of memory constructing conditioning cache key");
            goto cleanup;
        }
    }
    prepared_key = h3_prepared_key(
        conditioning_key, params, render_width, render_height);
    if (prepared_key && codec) {
        char *codec_key = h3_codec_prepared_key(prepared_key, codec);
        free(prepared_key);
        prepared_key = codec_key;
    }
    if (!prepared_key) {
        h3_set_error(ctx, "out of memory constructing prepared-model cache key");
        goto cleanup;
    }
    h3_key decoder_cache_key = {0};
    if (!h3_key_append(&decoder_cache_key, "%s|%dx%d", vae_path,
                       latent_h, latent_w)) {
        h3_set_error(ctx, "out of memory constructing decoder cache key");
        goto cleanup;
    }
    decoder_key = decoder_cache_key.text;
    if (ctx->video_decoder && (!h3_cache_target(ctx, H3_CACHE_DECODER) ||
        !ctx->video_decoder_key || strcmp(ctx->video_decoder_key, decoder_key))) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    if (ctx->dit && (!h3_cache_target(ctx, H3_CACHE_DIT) ||
        !ctx->dit_key || strcmp(ctx->dit_key, prepared_key))) {
        h3_dit_free(ctx->dit);
        ctx->dit = NULL;
        free(ctx->dit_key);
        ctx->dit_key = NULL;
    }
    if (ctx->conditioning_key && !h3_cache_target(ctx, H3_CACHE_CONDITIONING))
        h3_conditioning_cache_clear(ctx);
    conditioning_hit = h3_cache_target(ctx, H3_CACHE_CONDITIONING) &&
        ctx->conditioning_key &&
        !strcmp(ctx->conditioning_key, conditioning_key);
#if defined(H3_ISSUE18_TRACE)
    /* Every compared run encodes its references itself. */
    if (h3_trace_active() && conditioning_hit) {
        fprintf(stderr, "h3: issue18 trace: conditioning cache bypassed\n");
        conditioning_hit = 0;
    }
#endif
    char detail[512];
    if (conditioning_hit) {
        size_t cached_reference_count = 0;
        if (!h3_conditioning_cache_load(
                ctx, &text, &condition_video_rows, &condition_video_elements,
                &condition_audio_rows, &condition_audio_elements,
                &layout_references, &cached_reference_count, &conditioned) ||
            cached_reference_count != (ref2va ? params->reference_count : 0)) {
            h3_set_error(ctx, "cannot restore cached conditioning");
            goto cleanup;
        }
        if (codec_native && ref2va &&
            !h3_conditioning_cache_load_codec(
                ctx, native_dit, native_vlm, native_tokens,
                params->reference_count < H3_CODECOPSD_MAX_REFERENCES ?
                    params->reference_count : H3_CODECOPSD_MAX_REFERENCES)) {
            h3_set_error(ctx, "cannot restore cached CodecOPSD masks");
            goto cleanup;
        }
        if (codec_native && ref2va && codec_preflight) {
            /* The text encoder rows the cached presentation left out; the
             * per-block counts of its videos are not kept, and the DiT's
             * masks would count a video's rows, not Qwen's. */
            size_t text_left_out = SIZE_MAX;
            if (!h3_codec_text_dropped(text.dense_keep, text.dense_rows,
                                       text.tokens, &text_left_out))
                fprintf(stderr, "h3: warning: the cached text encoder rows "
                        "do not add up (%zu of %zu kept); planning from the "
                        "masks\n", text.tokens, text.dense_rows);
            if (!h3_codec_actual_plan(ctx, prompt, params, codec, native_dit,
                                      native_vlm, native_tokens, NULL,
                                      text_left_out, &planned_text_tokens,
                                      &planned_dit_tokens, &planned))
                goto cleanup;
        }
        if (!ref2va) {
            if (params->first_frame) keyframes[keyframe_count++] = 0;
            if (params->last_frame)
                keyframes[keyframe_count++] = temporal.frame_count - 1;
        }
        for (int step = 0; continuation.active &&
                           step < continuation.steps; step++)
            keyframes[keyframe_count++] = continuation.keyframes[step];
        fprintf(stderr, "h3: conditioning cache hit\n");
    } else {
    if (visual_capacity) {
        condition_pixels = calloc(visual_capacity, sizeof(*condition_pixels));
        condition_latent_paths = calloc(visual_capacity,
                                        sizeof(*condition_latent_paths));
        condition_widths = calloc(visual_capacity, sizeof(*condition_widths));
        condition_heights = calloc(visual_capacity, sizeof(*condition_heights));
        condition_frames = calloc(visual_capacity, sizeof(*condition_frames));
        visual_reference_indices = calloc(
            visual_capacity, sizeof(*visual_reference_indices));
        reference_visual_indices = malloc(
            params->reference_count * sizeof(*reference_visual_indices));
        if (reference_visual_indices)
            for (size_t index = 0; index < params->reference_count; index++)
                reference_visual_indices[index] = SIZE_MAX;
        if (ref2va) {
            layout_references = calloc(visual_capacity,
                                       sizeof(*layout_references));
            presentations = calloc(params->reference_count,
                                   sizeof(*presentations));
            presentation_timestamps = calloc(
                params->reference_count, sizeof(*presentation_timestamps));
        }
        if (!condition_pixels || !condition_latent_paths ||
            !condition_widths || !condition_heights ||
            !condition_frames || !visual_reference_indices ||
            !reference_visual_indices ||
            (ref2va && (!layout_references || !presentations ||
                        !presentation_timestamps))) {
            h3_set_error(ctx, "out of memory preparing visual references");
            goto cleanup;
        }
    }
    /* External rows: no tokenizer, no pictures (h3_external_text_check). */
    if (!external) {
    h3_progress_emit(&progress, "tokenizer", 0, 1);
    tokenizer = h3_tokenizer_load(tokenizer_path, detail, sizeof(detail));
    if (!tokenizer) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_progress_emit(&progress, "tokenizer", 1, 1);
    if (progress.cancelled) goto cleanup;
    }
    if (ref2va) {
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            if (reference->kind == H3_REFERENCE_REFMOD) {
                h3_refmod_member member;
                if (!h3_refmod_reference(reference, index,
                                         &layout_references[index], &member,
                                         detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                presentations[index].kind = H3_PRESENTATION_HIDDEN;
                (void)member;
                continue;
            }
            if (reference->kind == H3_REFERENCE_AUDIO) {
                presentations[index].kind = H3_PRESENTATION_AUDIO;
                layout_references[index] = (h3_layout_ref){
                    H3_LAYOUT_REF_AUDIO, 0, 0, 0, 0};
                continue;
            }
            int source_width, source_height, media_width, media_height;
            if (!h3_av_visual_size(reference->path,
                                        &source_width, &source_height,
                                        detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (!h3_reference_canvas(ctx, params, reference, render_width,
                                     render_height, source_width,
                                     source_height, &media_width,
                                     &media_height)) {
                h3_set_error(ctx, "cannot resolve reference %s %zu canvas",
                             reference->kind == H3_REFERENCE_IMAGE ?
                                 "image" : "video", index + 1);
                goto cleanup;
            }
            if (reference->kind == H3_REFERENCE_IMAGE) {
#if defined(H3_ISSUE18_TRACE)
                h3_trace_reference((long)index, "reference", reference->path);
#endif
                if (!h3_av_read_image_f32(
                        reference->path, media_width, media_height,
                        H3_IMAGE_FIT_STRETCH, &condition_pixels[visual_count],
                        detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                condition_frames[visual_count] = 1;
                presentations[index].kind = H3_PRESENTATION_IMAGE;
                presentations[index].vision_count = 1;
                vision_output_count++;
            } else {
                if (!h3_av_read_video_f32(
                        reference->path, media_width, media_height,
                        temporal.frame_count, &condition_pixels[visual_count],
                        &condition_frames[visual_count],
                        detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                size_t samples = ((size_t)condition_frames[visual_count] + 11) / 12;
                size_t blocks = (samples + 1) / 2;
                if (vision_output_count > SIZE_MAX - blocks) {
                    h3_set_error(ctx, "reference video vision count overflows");
                    goto cleanup;
                }
                presentation_timestamps[index] = malloc(
                    blocks * sizeof(*presentation_timestamps[index]));
                if (!presentation_timestamps[index]) {
                    h3_set_error(ctx,
                        "out of memory allocating reference video timestamps");
                    goto cleanup;
                }
                for (size_t block = 0; block < blocks; block++) {
                    size_t first = 2 * block;
                    size_t second = first + 1 < samples ? first + 1 : first;
                    presentation_timestamps[index][block] =
                        ((double)first + (double)second) / 4.0;
                }
                presentations[index].kind = H3_PRESENTATION_VIDEO;
                presentations[index].vision_count = blocks;
                presentations[index].timestamps = presentation_timestamps[index];
                vision_output_count += blocks;
            }
            condition_widths[visual_count] = media_width;
            condition_heights[visual_count] = media_height;
            visual_reference_indices[visual_count] = index;
            reference_visual_indices[index] = visual_count;
            int ref_latent_w, ref_latent_h;
            h3_latent_canvas(media_width, media_height,
                             &ref_latent_w, &ref_latent_h);
            layout_references[index] = (h3_layout_ref){
                reference->kind == H3_REFERENCE_IMAGE ?
                    H3_LAYOUT_REF_IMAGE : H3_LAYOUT_REF_VIDEO,
                h3_reference_video_latent_t(condition_frames[visual_count],
                                            video_clips),
                ref_latent_h, ref_latent_w, 0};
            visual_count++;
        }

        if (!h3_reference_limits(params, layout_references,
                                 detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        if (codec_native && ref2va) {
            h3_codec_mask_profile profile =
                h3_codec_mask_default((h3_codec_mask_method)codec->mask_method);
            for (size_t v = 0; v < visual_count; v++) {
                size_t index = visual_reference_indices[v];
                if (index >= H3_CODECOPSD_MAX_REFERENCES) continue;
                int is_video = params->references[index].kind != H3_REFERENCE_IMAGE;
                if (is_video && (!video_clips ||
                              profile.method != H3_CODEC_MASK_NATIVE_V1)) {
                    fprintf(stderr, "h3: CodecOPSD: reference %zu is a video: "
                            "kept whole (%s)\n", index + 1, video_clips ?
                            "videos have native-v1 masks only" :
                            "H3_REFERENCE_VIDEO_CLIPS=0");
                    continue;
                }
                int w = condition_widths[v], h = condition_heights[v];
                int clip_frames = condition_frames[v];
                size_t tokens = is_video ?
                    h3_codec_mask_video_tokens(clip_frames, w, h) :
                    (size_t)((h + 31) / 32) * (size_t)((w + 31) / 32);
                native_tokens[index] = tokens;
                native_dit[index] = malloc(tokens);
                native_vlm[index] = malloc(tokens);
                if (!native_dit[index] || !native_vlm[index] ||
                    !(is_video ?
                      h3_codec_mask_video(condition_pixels[v], clip_frames, w, h,
                                          &profile, native_dit[index],
                                          native_vlm[index], NULL, NULL) :
                      h3_codec_mask_picture(condition_pixels[v], w, h, &profile,
                                            native_dit[index], native_vlm[index],
                                            NULL))) {
                    h3_set_error(ctx, "CodecOPSD: cannot analyse reference %zu",
                                 index + 1);
                    goto cleanup;
                }
                if (h3_option("H3_CODECOPSD_VLM_KEEP_ALL"))
                    memset(native_vlm[index], 1, tokens);
#if defined(H3_ISSUE18_TRACE)
                h3_trace_pixels("mask_input", (long)index, condition_pixels[v],
                                clip_frames, h, w);
                h3_trace_tensor("dit_keep", (long)index, "u8", "N",
                                &tokens, 1, native_dit[index]);
                h3_trace_tensor("vlm_keep", (long)index, "u8", "N",
                                &tokens, 1, native_vlm[index]);
#endif
                size_t dit_kept = 0, vlm_kept = 0;
                for (size_t t = 0; t < tokens; t++) {
                    dit_kept += native_dit[index][t];
                    vlm_kept += native_vlm[index][t];
                }
                fprintf(stderr, "h3: CodecOPSD %s reference %zu (%dx%d%s): DiT "
                        "keeps %zu of %zu tokens, text encoder %zu\n",
                        h3_codec_mask_name(profile.method), index + 1, w, h,
                        is_video ? ", video" : "", dit_kept, tokens, vlm_kept);
                if (codec->prune_text_encoder && !is_video) {
                    presentations[index].vision_keep = native_vlm[index];
                    presentations[index].keep_h = (uint32_t)((h + 31) / 32);
                    presentations[index].keep_w = (uint32_t)((w + 31) / 32);
                } else if (codec->prune_text_encoder) {
                    /* One mask per two-frame block Qwen reads: the token
                     * frames of the source frames the block covers, OR-ed
                     * (upstream vlm_drop.py: a block runs from the frame
                     * after the previous block's last sample to its own
                     * last sample; samples every 12 frames). */
                    size_t th = (size_t)((h + 31) / 32), tw = (size_t)((w + 31) / 32);
                    size_t plane = th * tw;
                    size_t groups = tokens / plane;
                    size_t blocks = presentations[index].vision_count;
                    size_t samples = ((size_t)clip_frames + 11) / 12;
                    int starts[512];
                    if (groups > 512 ||
                        h3_codec_frame_groups(clip_frames, starts, 512) != groups) {
                        h3_set_error(ctx, "CodecOPSD: reference %zu has an "
                                     "unexpected token grid", index + 1);
                        goto cleanup;
                    }
                    uint8_t *per_block = calloc(blocks * plane, 1);
                    if (!per_block) {
                        h3_set_error(ctx, "out of memory for CodecOPSD masks");
                        goto cleanup;
                    }
                    for (size_t b = 0; b < blocks; b++) {
                        size_t first = b == 0 ? 0 : 12 * (2 * b - 1) + 1;
                        size_t last_sample = 2 * b + 2 < samples ? 2 * b + 2 : samples;
                        size_t last = 12 * (last_sample - 1);
                        for (size_t g = 0; g < groups; g++) {
                            size_t g_first = (size_t)starts[g];
                            size_t g_last = g + 1 < groups ?
                                            (size_t)starts[g + 1] - 1 : (size_t)clip_frames - 1;
                            if (g_last < first || g_first > last) continue;
                            for (size_t t = 0; t < plane; t++)
                                per_block[b * plane + t] |= native_vlm[index][g * plane + t];
                        }
                    }
                    native_vlm_blocks[index] = per_block;
                    size_t block_kept = 0;
                    for (size_t t = 0; t < blocks * plane; t++)
                        block_kept += per_block[t];
                    native_text_dropped[index] = blocks * plane - block_kept;
                    fprintf(stderr, "h3: CodecOPSD reference %zu: the text "
                            "encoder reads %zu of %zu tokens in %zu blocks\n",
                            index + 1, block_kept, blocks * plane, blocks);
                    presentations[index].vision_keep = per_block;
                    presentations[index].keep_h = (uint32_t)th;
                    presentations[index].keep_w = (uint32_t)tw;
                }
            }
            if (codec_preflight &&
                !h3_codec_actual_plan(ctx, prompt, params, codec, native_dit,
                                      native_vlm, native_tokens,
                                      native_text_dropped, SIZE_MAX,
                                      &planned_text_tokens,
                                      &planned_dit_tokens, &planned))
                goto cleanup;
        }
        size_t total_audio_samples = 0;
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            const char *audio_path = NULL;
            int video_sound = 0;
            if (reference->kind == H3_REFERENCE_REFMOD) {
                if (layout_references[index].kind != H3_LAYOUT_REF_AUDIO)
                    continue;
                /* An audio RefMod: the audio VAE's latent, already in the
                 * normalized space the rows carry; packed exactly as an
                 * encoded soundtrack is below. */
                h3_refmod_latent refmod;
                if (!h3_refmod_load(reference->path, reference->member,
                                    reference->strength, &refmod, NULL,
                                    detail, sizeof(detail))) {
                    h3_set_error(ctx, "RefMod %zu: %s", index + 1, detail);
                    goto cleanup;
                }
                size_t refmod_samples = (size_t)refmod.audio_t * 800;
                size_t elements = (size_t)refmod.audio_t * 2 * 32;
                if (refmod_samples > (size_t)32000 * 15 - total_audio_samples) {
                    h3_refmod_latent_free(&refmod);
                    h3_set_error(ctx,
                        "ordered reference audio exceeds 15 seconds in total");
                    goto cleanup;
                }
                float *grown = realloc(
                    condition_audio_rows,
                    (condition_audio_elements + elements) * sizeof(*grown));
                if (!grown) {
                    h3_refmod_latent_free(&refmod);
                    h3_set_error(ctx,
                        "out of memory packing reference audio conditions");
                    goto cleanup;
                }
                condition_audio_rows = grown;
                float *rows = condition_audio_rows + condition_audio_elements;
                int length = refmod.audio_t;
                for (int stereo = 0; stereo < 2; stereo++)
                    for (int time = 0; time < length; time++)
                        for (int channel = 0; channel < 32; channel++)
                            rows[((size_t)stereo * length + time) * 32 + channel] =
                                refmod.values[((size_t)channel * 2 + stereo) *
                                              length + time];
                condition_audio_elements += elements;
                total_audio_samples += refmod_samples;
                layout_references[index].audio_t = length;
                h3_refmod_latent_free(&refmod);
                continue;
            }
            if (reference->kind == H3_REFERENCE_AUDIO) {
                audio_path = reference->path;
            } else if (reference->kind == H3_REFERENCE_VIDEO_AUDIO) {
                audio_path = reference->audio_path;
                video_sound = 1;
            } else if (reference->kind == H3_REFERENCE_VIDEO &&
                       reference->include_embedded_audio) {
                audio_path = reference->path;
                video_sound = 1;
            }
            if (!audio_path) continue;
            int video_frames = 0, truncate = 0;
            if (video_sound) {
                size_t visual = reference_visual_indices[index];
                if (visual == SIZE_MAX) {
                    h3_set_error(ctx,
                        "video soundtrack %zu has no decoded video", index + 1);
                    goto cleanup;
                }
                video_frames = condition_frames[visual];
            }
            int max_samples = h3_reference_sound_limit(params, video_frames,
                                                       &truncate);
            if (max_samples < 64000) {
                h3_set_error(ctx,
                    "video soundtrack %zu requires at least 2 seconds; "
                    "request at least 56 output frames", index + 1);
                goto cleanup;
            }
            float *pcm = NULL;
            int samples = 0;
            if (!h3_av_read_audio_f32(
                    audio_path, max_samples, truncate, &pcm, &samples,
                    detail, sizeof(detail))) {
                free(pcm);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if ((size_t)samples > (size_t)32000 * 15 - total_audio_samples) {
                free(pcm);
                h3_set_error(ctx,
                    "ordered reference audio exceeds 15 seconds in total");
                goto cleanup;
            }
            h3_audio_latent latent;
            memset(&latent, 0, sizeof(latent));
            if (!h3_pooled_audio_encode(
                    audio_vae_path, pcm, samples,
                    h3_audio_encoder_progress_bridge, &progress, &latent,
                    detail, sizeof(detail))) {
                free(pcm);
                h3_audio_latent_free(&latent);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            free(pcm);
            if (latent.channels != 32 || latent.stereo != 2 ||
                latent.length < 1 ||
                (size_t)latent.length > SIZE_MAX / 2 / 32) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx,
                    "reference audio encoder produced invalid geometry");
                goto cleanup;
            }
            size_t elements = (size_t)latent.length * 2 * 32;
            if (condition_audio_elements > SIZE_MAX - elements ||
                condition_audio_elements + elements >
                    SIZE_MAX / sizeof(*condition_audio_rows)) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx, "reference audio row count overflows");
                goto cleanup;
            }
            float *grown = realloc(
                condition_audio_rows,
                (condition_audio_elements + elements) * sizeof(*grown));
            if (!grown) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx,
                    "out of memory packing reference audio conditions");
                goto cleanup;
            }
            condition_audio_rows = grown;
            float *rows = condition_audio_rows + condition_audio_elements;
            for (int stereo = 0; stereo < 2; stereo++)
                for (int time = 0; time < latent.length; time++)
                    for (int channel = 0; channel < 32; channel++) {
                        size_t source = ((size_t)channel * 2 +
                                         (size_t)stereo) * latent.length +
                                        (size_t)time;
                        size_t destination = ((size_t)stereo * latent.length +
                                              (size_t)time) * 32 +
                                             (size_t)channel;
                        rows[destination] = latent.values[source];
                    }
            condition_audio_elements += elements;
            total_audio_samples += (size_t)samples;
            layout_references[index].audio_t = latent.length;
            presentations[index].has_audio = 1;
            h3_audio_latent_free(&latent);
            if (progress.cancelled) goto cleanup;
        }
    } else {
        if (params->first_frame) {
            keyframes[keyframe_count++] = 0;
#if defined(H3_ISSUE18_TRACE)
            h3_trace_reference((long)visual_count, "first", params->first_frame);
#endif
            /* Center-crop to the render aspect ratio instead of stretching,
             * matching last_frame below - an input whose aspect differs
             * from render_width/render_height no longer gets squashed. */
            if (!h3_av_read_image_f32(
                    params->first_frame, render_width, render_height,
                    H3_IMAGE_FIT_COVER, &condition_pixels[visual_count],
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            condition_widths[visual_count] = render_width;
            condition_heights[visual_count] = render_height;
            condition_frames[visual_count] = 1;
            condition_latent_paths[visual_count] = params->first_frame_latent;
            visual_count++;
        }
        if (params->last_frame) {
            keyframes[keyframe_count++] = temporal.frame_count - 1;
#if defined(H3_ISSUE18_TRACE)
            h3_trace_reference((long)visual_count, "last", params->last_frame);
#endif
            if (!h3_av_read_image_f32(
                    params->last_frame, render_width, render_height,
                    H3_IMAGE_FIT_COVER, &condition_pixels[visual_count],
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            condition_widths[visual_count] = render_width;
            condition_heights[visual_count] = render_height;
            condition_frames[visual_count] = 1;
            condition_latent_paths[visual_count] = params->last_frame_latent;
            visual_count++;
        }
        vision_output_count = visual_count;
    }
    if (vision_output_count) {
        vision_outputs = calloc(vision_output_count, sizeof(*vision_outputs));
        if (!vision_outputs) {
            h3_set_error(ctx, "out of memory allocating Qwen vision outputs");
            goto cleanup;
        }
    }

    if (visual_count || ref2va) {
        /* Reference rows in request order: Ref2VA walks the references
         * (the DiT consumes its reference segments in that order), FL2VA
         * its frame anchors. */
        size_t pass_count = ref2va ? params->reference_count : visual_count;
        for (size_t pass = 0; pass < pass_count; pass++) {
            size_t rows;
            if (ref2va) {
                const h3_layout_ref *reference = &layout_references[pass];
                if (reference->kind == H3_LAYOUT_REF_AUDIO) continue;
                rows = (size_t)reference->latent_t *
                       (size_t)reference->latent_h *
                       (size_t)reference->latent_w / 4;
            } else {
                int image_latent_w, image_latent_h;
                h3_latent_canvas(condition_widths[pass], condition_heights[pass],
                                 &image_latent_w, &image_latent_h);
                rows = (size_t)h3_video_encoder_latent_t(condition_frames[pass]) *
                       (size_t)image_latent_h * (size_t)image_latent_w / 4;
            }
            if (rows > SIZE_MAX / 96 ||
                condition_video_elements > SIZE_MAX - rows * 96) {
                h3_set_error(ctx, "condition row count overflows");
                goto cleanup;
            }
            condition_video_elements += rows * 96;
        }
        if (condition_video_elements > SIZE_MAX /
                                       sizeof(*condition_video_rows)) {
            h3_set_error(ctx, "condition storage size overflows");
            goto cleanup;
        }
        if (condition_video_elements) {
            condition_video_rows = malloc(condition_video_elements *
                                          sizeof(*condition_video_rows));
            if (!condition_video_rows) {
                h3_set_error(ctx,
                    "out of memory allocating visual condition rows");
                goto cleanup;
            }
        }
        size_t condition_offset = 0;
        for (size_t pass = 0; pass < pass_count; pass++) {
            size_t image = pass;
            if (ref2va) {
                const h3_reference *reference = &params->references[pass];
                const h3_layout_ref *entry = &layout_references[pass];
                if (entry->kind == H3_LAYOUT_REF_AUDIO) continue;
                if (reference->kind == H3_REFERENCE_REFMOD) {
                    size_t row_elements = (size_t)entry->latent_t *
                                          (size_t)entry->latent_h *
                                          (size_t)entry->latent_w / 4 * 96;
                    h3_refmod_latent refmod;
                    if (!h3_refmod_load(reference->path, reference->member,
                                        reference->strength, &refmod, NULL,
                                        detail, sizeof(detail))) {
                        h3_set_error(ctx, "RefMod %zu: %s", pass + 1, detail);
                        goto cleanup;
                    }
                    if (refmod.kind == H3_REFMOD_AUDIO ||
                        refmod.time != entry->latent_t ||
                        refmod.height != entry->latent_h ||
                        refmod.width != entry->latent_w) {
                        h3_refmod_latent_free(&refmod);
                        h3_set_error(ctx,
                            "RefMod %zu changed between planning and loading",
                            pass + 1);
                        goto cleanup;
                    }
                    float *rows = condition_video_rows + condition_offset;
                    if (!h3_dit_patchify_video(
                            refmod.values, 24, refmod.time, refmod.height,
                            refmod.width, rows, row_elements)) {
                        h3_refmod_latent_free(&refmod);
                        h3_set_error(ctx, "cannot patchify RefMod latent");
                        goto cleanup;
                    }
                    h3_refmod_latent_free(&refmod);
                    condition_offset += row_elements;
                    continue;
                }
                image = reference_visual_indices[pass];
                if (image == SIZE_MAX) {
                    h3_set_error(ctx, "reference %zu has no decoded media",
                                 pass + 1);
                    goto cleanup;
                }
            }
            int image_latent_w, image_latent_h;
            h3_latent_canvas(condition_widths[image], condition_heights[image],
                             &image_latent_w, &image_latent_h);
            int image_latent_t = h3_reference_video_latent_t(
                condition_frames[image], video_clips);
            size_t row_elements = (size_t)image_latent_t *
                                  (size_t)image_latent_h *
                                  (size_t)image_latent_w / 4 * 96;
            /* The frame's own latent, when it has one of this canvas:
             * the image was generated as it, and encoding the decoded
             * picture again would only approximate it. */
            if (condition_latent_paths[image] && image_latent_t == 1) {
                size_t frame_values = (size_t)24 * (size_t)image_latent_h *
                                      (size_t)image_latent_w;
                float *own = malloc(frame_values * sizeof(*own));
                char reason[256] = "";
                int used = own && h3_frame_latent_load(
                    condition_latent_paths[image], image_latent_h,
                    image_latent_w, own, reason, sizeof(reason)) &&
                    h3_dit_patchify_video(own, 24, 1, image_latent_h,
                                          image_latent_w,
                                          condition_video_rows + condition_offset,
                                          row_elements);
#if defined(H3_ISSUE18_TRACE)
                if (used) {
                    long trace_ref = ref2va ? (long)visual_reference_indices[image]
                                            : (long)image;
                    const size_t latent_shape[] = {24, 1, (size_t)image_latent_h,
                                                   (size_t)image_latent_w};
                    const size_t row_shape[] = {row_elements / 96, 96};
                    h3_trace_tensor("saved_latent", trace_ref, "f32", "CTHW",
                                    latent_shape, 4, own);
                    h3_trace_tensor("condition_rows", trace_ref, "f32", "NK",
                                    row_shape, 2,
                                    condition_video_rows + condition_offset);
                    h3_trace_latent_source("saved");
                }
#endif
                free(own);
                if (used) {
                    fprintf(stderr, "h3: visual condition %zu from its own "
                            "latent (%s)\n", image + 1,
                            condition_latent_paths[image]);
                    condition_offset += row_elements;
                    continue;
                }
                fprintf(stderr, "h3: visual condition %zu: its latent is not "
                        "used (%s); encoding the image\n", image + 1,
                        reason[0] ? reason : "out of memory");
            }
#if defined(H3_ISSUE18_TRACE)
            long trace_ref = ref2va ? (long)visual_reference_indices[image]
                                    : (long)image;
            h3_trace_pixels("vae_input", trace_ref, condition_pixels[image],
                            condition_frames[image], condition_heights[image],
                            condition_widths[image]);
#endif
            h3_video_latent latent;
            memset(&latent, 0, sizeof(latent));
            if (!(video_clips && condition_frames[image] > 1 ?
                  h3_pooled_video_encode_clips : h3_pooled_video_encode)(
                    vae_path, condition_pixels[image],
                    condition_frames[image], condition_heights[image],
                    condition_widths[image],
                    h3_video_encoder_progress_bridge, &progress,
                    &latent, detail, sizeof(detail))) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (latent.time != image_latent_t ||
                latent.height != image_latent_h ||
                latent.width != image_latent_w) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx,
                    "visual condition VAE produced unexpected latent geometry");
                goto cleanup;
            }
            float *rows = condition_video_rows + condition_offset;
            if (!h3_dit_patchify_video(
                    latent.values, 24, image_latent_t,
                    image_latent_h, image_latent_w,
                    rows, row_elements)) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx, "cannot patchify visual condition latent");
                goto cleanup;
            }
#if defined(H3_ISSUE18_TRACE)
            {
                const size_t latent_shape[] = {24, (size_t)latent.time,
                                               (size_t)latent.height,
                                               (size_t)latent.width};
                const size_t row_shape[] = {row_elements / 96, 96};
                h3_trace_tensor("vae_latent", trace_ref, "f32", "CTHW",
                                latent_shape, 4, latent.values);
                h3_trace_tensor("condition_rows", trace_ref, "f32", "NK",
                                row_shape, 2, rows);
                h3_trace_latent_source("vae");
            }
#endif
            h3_video_latent_free(&latent);
            condition_offset += row_elements;
            if (progress.cancelled) goto cleanup;
        }
        if (condition_offset != condition_video_elements) {
            h3_set_error(ctx, "visual condition packing size mismatch");
            goto cleanup;
        }
        size_t vision_cursor = 0;
        if (text_projection_qwen35 && visual_count) {
            qwen35_pictures = calloc(visual_count, sizeof(*qwen35_pictures));
            if (!qwen35_pictures) {
                h3_set_error(ctx, "out of memory listing the pictures");
                goto cleanup;
            }
        }
        for (size_t image = 0; image < visual_count; image++) {
            size_t reference_index = visual_reference_indices[image];
            if (!ref2va ||
                params->references[reference_index].kind == H3_REFERENCE_IMAGE) {
                if (text_input_dump && !h3_text_dump_image(
                        text_input_dump, ++text_dumped_images,
                        condition_pixels[image], condition_heights[image],
                        condition_widths[image], detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                if (text_projection_qwen35) {
                    /* Qwen3.5's own vision tower reads the picture with
                     * the prompt, below. */
                    qwen35_pictures[qwen35_picture_count++] =
                        (h3_qwen35_picture){condition_pixels[image],
                                            condition_heights[image],
                                            condition_widths[image]};
                    if (ref2va)
                        presentations[reference_index].vision = NULL;
                    vision_cursor++;
                    continue;
                }
                /* A small Qwen3-VL behind a projection reads the picture
                 * with its own vision tower. */
#if defined(H3_ISSUE18_TRACE)
                long trace_ref = ref2va ? (long)reference_index : (long)image;
                if (!text_rows_file)
                    h3_trace_pixels("vision_input", trace_ref,
                                    condition_pixels[image], 1,
                                    condition_heights[image],
                                    condition_widths[image]);
#endif
                if (!text_rows_file && !h3_pooled_vision_encode(
                        text_projection ? text_projection_encoder : text_path,
                        condition_pixels[image],
                        1, condition_heights[image], condition_widths[image],
                        h3_vision_progress_bridge, &progress,
                        &vision_outputs[vision_cursor], detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
#if defined(H3_ISSUE18_TRACE)
                if (!text_rows_file)
                    h3_trace_vision(trace_ref, &vision_outputs[vision_cursor]);
#endif
                if (ref2va)
                    presentations[reference_index].vision =
                        &vision_outputs[vision_cursor];
                vision_cursor++;
            } else {
                size_t blocks = presentations[reference_index].vision_count;
                presentations[reference_index].vision =
                    &vision_outputs[vision_cursor];
                size_t samples = ((size_t)condition_frames[image] + 11) / 12;
                for (size_t block = 0; block < blocks; block++) {
                    size_t first_sample = 2 * block;
                    size_t second_sample = first_sample + 1 < samples ?
                                           first_sample + 1 : first_sample;
                    int first = (int)(first_sample * 12);
                    int second = (int)(second_sample * 12);
                    float *pair = h3_extract_vision_pair(
                        condition_pixels[image], condition_frames[image],
                        condition_heights[image], condition_widths[image],
                        first, second);
                    if (!pair) {
                        h3_set_error(ctx,
                            "out of memory extracting Qwen video pair");
                        goto cleanup;
                    }
                    int ok = h3_pooled_vision_encode(
                        text_path, pair, 2,
                        condition_heights[image], condition_widths[image],
                        h3_vision_progress_bridge, &progress,
                        &vision_outputs[vision_cursor], detail, sizeof(detail));
                    free(pair);
                    if (!ok) {
                        h3_set_error(ctx, "%s", detail);
                        goto cleanup;
                    }
                    vision_cursor++;
                    if (progress.cancelled) goto cleanup;
                }
            }
            free(condition_pixels[image]);
            condition_pixels[image] = NULL;
            if (progress.cancelled) goto cleanup;
        }
        if (vision_cursor != vision_output_count) {
            h3_set_error(ctx, "Qwen reference vision count mismatch");
            goto cleanup;
        }
#if defined(H3_ISSUE18_TRACE)
        /* With CodecOPSD the rows it keeps come later: stop there. */
        if ((!codec || h3_trace_error()) && h3_trace_stop_requested()) {
            h3_set_error(ctx, "%s", h3_trace_error() ? h3_trace_error() :
                         "issue18 trace: stopped after the references");
            goto cleanup;
        }
#endif
        for (size_t image = 0; !text_projection_qwen35 &&
                               image < vision_output_count; image++) {
            size_t bytes = vision_outputs[image].tokens * H3_VISION_OUTPUT_WIDTH *
                           sizeof(uint16_t);
            h3_debug_hash("vision merged", vision_outputs[image].merged, bytes);
            h3_debug_hash("vision deepstack0", vision_outputs[image].deepstack[0], bytes);
        }
        h3_progress_emit(&progress, "text encoder", 0, 50);
        void *text_pool = h3_autorelease_push();
        if (text_rows_file)
            fprintf(stderr, "h3: text rows from the file %s\n",
                    text_rows_file);
        if (text_projection)
            fprintf(stderr, "h3: text rows from the projection %s on %s%s%s, "
                    "with %zu picture%s\n",
                    text_projection, text_projection_encoder,
                    text_projection_lora ? " with the LoRA " : "",
                    text_projection_lora ? text_projection_lora : "",
                    qwen35_picture_count, qwen35_picture_count == 1 ? "" : "s");
        int text_ok = text_rows_file ? h3_text_rows_load(
                text_rows_file, &text, detail, sizeof(detail)) :
            text_projection_qwen35 ? h3_qwen35_encode_pictures_bf16(
                text_projection_encoder, text_projection, text_projection_lora,
                text_projection_lora_strength, "h3_shaders.metal", prompt,
                qwen35_pictures, qwen35_picture_count, NULL,
                h3_text_progress_bridge, &progress, &text, NULL, NULL,
                detail, sizeof(detail)) :
            text_projection && ref2va ?
            h3_multimodal_encode_ref2va_projected_bf16(
                tokenizer, text_projection_encoder, text_projection,
                "h3_shaders.metal", prompt, presentations,
                params->reference_count, h3_text_progress_bridge, &progress,
                &text, detail, sizeof(detail)) :
            text_projection ? h3_multimodal_encode_fl2va_projected_bf16(
                tokenizer, text_projection_encoder, text_projection,
                "h3_shaders.metal", prompt, vision_outputs, visual_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail)) :
            ref2va ? h3_multimodal_encode_ref2va_bf16(
                tokenizer, text_path, "h3_shaders.metal", prompt,
                presentations, params->reference_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail)) :
            h3_multimodal_encode_fl2va_bf16(
                tokenizer, text_path, "h3_shaders.metal", prompt,
                vision_outputs, visual_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail));
        h3_autorelease_pop(text_pool);
        if (!text_ok) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        for (size_t image = 0; image < vision_output_count; image++)
            h3_vision_output_free(&vision_outputs[image]);
        for (size_t image = 0; text_projection_qwen35 && image < visual_count;
             image++) {
            free(condition_pixels[image]);
            condition_pixels[image] = NULL;
        }
    } else if (external) {
        /* The engine's own copy of the given rows: what the DiT reads and
         * what the conditioning cache keeps. */
        size_t rows = params->external_text_rows;
        size_t count = rows * H3_TEXT_HIDDEN_SIZE;
        text.values = malloc(count * sizeof(*text.values));
        text.tags = malloc(rows);
        if (!text.values || !text.tags) {
            h3_set_error(ctx, "out of memory copying the external text rows");
            goto cleanup;
        }
        memcpy(text.values, params->external_text_values,
               count * sizeof(*text.values));
        if (params->external_text_tags)
            memcpy(text.tags, params->external_text_tags, rows);
        else
            memset(text.tags, 1, rows);
        text.tokens = rows;
        text.width = H3_TEXT_HIDDEN_SIZE;
        fprintf(stderr, "h3: text rows given by the caller (%zu rows, %s); "
                "no text encoder\n", rows, params->external_text_source);
        h3_progress_emit(&progress, "text encoder", 50, 50);
    } else {
        if (!h3_tokenizer_encode(tokenizer, prompt, 1, &ids, &token_count,
                                 detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_progress_emit(&progress, "text encoder", 0, 50);
        void *text_pool = h3_autorelease_push();
        if (text_projection)
            fprintf(stderr, "h3: text rows from the projection %s on %s%s%s\n",
                    text_projection, text_projection_encoder,
                    text_projection_lora ? " with the LoRA " : "",
                    text_projection_lora ? text_projection_lora : "");
        if (text_rows_file)
            fprintf(stderr, "h3: text rows from the file %s\n",
                    text_rows_file);
        int text_ok = text_rows_file ? h3_text_rows_load(
                text_rows_file, &text, detail, sizeof(detail)) :
            text_projection && text_projection_qwen35 ?
            h3_qwen35_encode_projected_bf16(
                text_projection_encoder, text_projection, text_projection_lora,
                text_projection_lora_strength, "h3_shaders.metal", prompt,
                h3_text_progress_bridge, &progress, &text, NULL, NULL,
                detail, sizeof(detail)) :
            text_projection ? h3_text_encode_projected_bf16(
                text_projection_encoder, text_projection, "h3_shaders.metal",
                ids, token_count, h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail)) :
            h3_text_encode_bf16(
                text_path, "h3_shaders.metal", ids, token_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail));
        h3_autorelease_pop(text_pool);
        if (!text_ok) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    if (text_input_dump && !h3_text_dump_rows(
            text_input_dump, prompt, text_dumped_images, &text,
            detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (continuation.active) {
        /* With Ref2VA references the pinned steps go before the reference
         * rows; otherwise after a last frame's - the order the keyframes
         * (and h3_layout_build) have them in. */
        float *pinned_video = NULL, *pinned_audio = NULL;
        size_t pinned_video_elements = 0, pinned_audio_elements = 0;
        detail[0] = '\0';
        if (!h3_continuation_rows(params, &continuation,
                                  &pinned_video, &pinned_video_elements,
                                  &pinned_audio, &pinned_audio_elements,
                                  detail, sizeof(detail)) ||
            !h3_join_rows(&condition_video_rows, &condition_video_elements,
                          pinned_video, pinned_video_elements, ref2va) ||
            !h3_join_rows(&condition_audio_rows, &condition_audio_elements,
                          pinned_audio, pinned_audio_elements, ref2va)) {
            free(pinned_video);
            free(pinned_audio);
            h3_set_error(ctx, "%s", detail[0] ? detail :
                         "out of memory pinning the continued clip");
            goto cleanup;
        }
        free(pinned_video);
        free(pinned_audio);
        for (int step = 0; step < continuation.steps; step++)
            keyframes[keyframe_count++] = continuation.keyframes[step];
        fprintf(stderr, "h3: continuing a %d-frame clip: %d frames pinned "
                "(%d latent steps), %d audio steps\n",
                continuation.file_frames, params->continue_frames,
                continuation.steps, continuation.audio_t);
    }
    conditioned = visual_count != 0 || condition_video_elements != 0 ||
                  condition_audio_elements != 0;
    if (h3_cache_target(ctx, H3_CACHE_CONDITIONING)) {
        if (!h3_conditioning_cache_store(
                ctx, conditioning_key, &text,
                condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                layout_references, ref2va ? params->reference_count : 0,
                conditioned) ||
            (codec_native && ref2va && !h3_conditioning_cache_store_codec(
                ctx, native_dit, native_vlm, native_tokens,
                params->reference_count < H3_CODECOPSD_MAX_REFERENCES ?
                    params->reference_count : H3_CODECOPSD_MAX_REFERENCES))) {
            h3_conditioning_cache_clear(ctx);
            fprintf(stderr, "h3: warning: could not retain conditioning cache\n");
        } else
            fprintf(stderr, "h3: conditioning cache miss; stored exact BF16\n");
    }
    }
    if (codec_native && ref2va) {
        /* The DiT masks: the given ones, then the computed ones. */
        size_t count = 0;
        for (size_t i = 0; i < codec->mask_count; i++) codec_masks[count++] = codec->masks[i];
        for (size_t index = 0; index < params->reference_count &&
                               index < H3_CODECOPSD_MAX_REFERENCES; index++) {
            int given = 0;
            for (size_t i = 0; i < codec->mask_count; i++)
                given |= codec->masks[i].reference_index == index;
            if (native_dit[index] && !given && count < H3_CODECOPSD_MAX_REFERENCES) {
                const h3_layout_ref *ref = &layout_references[index];
                codec_masks[count++] = (h3_codecopsd_mask){
                    index, native_dit[index],
                    (size_t)ref->latent_t * (size_t)(ref->latent_h / 2) *
                        (size_t)(ref->latent_w / 2)};
            }
        }
        codec_effective.masks = codec_masks;
        codec_effective.mask_count = count;
    }
    h3_debug_hash("text", text.values,
                  text.tokens * text.width * sizeof(*text.values));
    h3_debug_hash("text tags", text.tags, text.tags ? text.tokens : 0);
    h3_debug_hash("condition video", condition_video_rows,
                  condition_video_elements * sizeof(*condition_video_rows));
    h3_debug_hash("condition audio", condition_audio_rows,
                  condition_audio_elements * sizeof(*condition_audio_rows));
    if (conditioned && !h3_augment_conditions(
            params, ref2va, render_width, render_height, layout_references,
            keyframe_count,
            continuation.active ? (size_t)continuation.audio_t * 2 * 32 : 0,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements)) {
        h3_set_error(ctx, "cannot apply seeded condition augmentation");
        goto cleanup;
    }
    if (conditioned)
        h3_debug_hash("augmented condition video", condition_video_rows,
                      condition_video_elements * sizeof(*condition_video_rows));
    if (progress.cancelled) goto cleanup;

    if (params->forced_audio_path) {
        /* As long as the decoder's own soundtrack would be, so the writer
         * muxes it exactly where generated audio would have gone. */
        forced_samples = temporal.audio_t * 800;
        if (!h3_av_read_audio_range_f32(
                params->forced_audio_path, params->forced_audio_offset,
                forced_samples, &forced_pcm, detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_audio_latent latent;
        memset(&latent, 0, sizeof(latent));
        if (!h3_pooled_audio_encode(
                audio_vae_path, forced_pcm,
                forced_samples, h3_audio_encoder_progress_bridge, &progress,
                &latent, detail, sizeof(detail))) {
            h3_audio_latent_free(&latent);
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        if (latent.channels != 32 || latent.stereo != 2 ||
            latent.length != temporal.audio_t) {
            h3_audio_latent_free(&latent);
            h3_set_error(ctx, "forced audio encoder produced invalid geometry");
            goto cleanup;
        }
        forced_latent = latent.values;
        latent.values = NULL;
        h3_audio_latent_free(&latent);
        h3_debug_hash("forced audio", forced_latent,
                      (size_t)temporal.audio_t * 2 * 32 *
                          sizeof(*forced_latent));
        if (progress.cancelled) goto cleanup;
    }

    /* With a pruned text encoder, the layout is the dense presentation's
     * (positions as released) and CodecOPSD leaves the dropped rows out. */
    h3_layout_spec spec = {text.dense_keep ? (int)text.dense_rows : (int)text.tokens,
                           temporal.video_t, latent_h,
                           latent_w, temporal.audio_t, temporal.frame_count,
                           keyframes, keyframe_count,
                           layout_references,
                           ref2va ? params->reference_count : 0,
                           continuation.audio_t, continuation.audio_start};
    if (!h3_layout_build(&spec, &layout, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (codec) {
        if (!h3_codecopsd_apply(ctx, params, &codec_effective, layout_references, &layout,
                                &condition_video_rows,
                                &condition_video_elements, &codec_run,
                                &codec_rows, &codec_row_count, text.dense_keep))
            goto cleanup;
        h3_debug_hash("codecopsd condition video", condition_video_rows,
                      condition_video_elements * sizeof(*condition_video_rows));
#if defined(H3_ISSUE18_TRACE)
        if (h3_trace_active()) {
            const size_t row_shape[] = {condition_video_elements / 96, 96};
            const size_t text_shape[] = {text.tokens, text.width};
            if (condition_video_elements)
                h3_trace_tensor("codec_rows", -1, "f32", "NK", row_shape, 2,
                                condition_video_rows);
            h3_trace_tensor("text_rows", -1, "bf16", "NK", text_shape, 2,
                            text.values);
        }
        if (h3_trace_stop_requested()) {
            h3_set_error(ctx, "%s", h3_trace_error() ? h3_trace_error() :
                         "issue18 trace: stopped after the references");
            goto cleanup;
        }
#endif
    }
    /* The plan counts the rows the masks leave out (given masks in the
     * first plan, computed or restored ones once known): compare with the
     * layout after they are left out. */
    if (planned && h3_codec_rows_differ(planned_text_tokens,
                                        planned_dit_tokens, text.tokens,
                                        layout.seq_len))
        fprintf(stderr, "h3: warning: the plan counted %zu text and %zu DiT "
                "tokens, the generation has %zu and %zu\n",
                planned_text_tokens, planned_dit_tokens, text.tokens,
                layout.seq_len);
    h3_sigma_schedule sigmas;
    int flex = params->sampler == H3_SAMPLER_PIKA_FLEX;
    int step_rule;
    if (!h3_video_sampling_build(family, params, h3_audio_sigma_shift(params),
                                 &sigmas, &step_rule)) {
        h3_set_error(ctx, "cannot construct the requested sigma schedule");
        goto cleanup;
    }
    if (flex)
        fprintf(stderr, "h3: Pika H3 Flex v1, 6 steps, re-noise, shifts 12/3, %s\n",
                params->lora_count ? "manual adapter" : "no adapter (control)");
    if (family->log_name)
        fprintf(stderr, "h3: %s %d-step schedule\n", family->log_name,
                params->steps);
    /* A pi-H3 adapter among the LoRAs brings its own time grid. */
    int pi_h3 = 0, pi_h3_version = 0;
    /* Flex already rejected pi-H3 in h3_check_pika_flex. */
    for (size_t index = 0; !flex && index < params->lora_count && !pi_h3; index++) {
        h3_lora_info lora_info;
        char ignored[256];
        if (h3_lora_inspect(params->loras[index].path, &lora_info, ignored,
                            sizeof(ignored)))
            pi_h3 = lora_info.pi_h3;
        if (pi_h3 == H3_PI_H3_PIXELS) pixel_adapter = params->loras[index].path;
        /* 1.5 keeps 1.0's tensor names; the version only shows in the
         * name (h3_pi_h3_version_for_path). A renamed 1.5 file still
         * falls back to the 1.0 schedule. */
        if (pi_h3 && !pi_h3_version)
            pi_h3_version =
                h3_pi_h3_version_for_path(params->loras[index].path);
    }
    if (pi_h3) {
        /* An audio shift given with the request (or H3_PI_H3_AUDIO_SHIFT)
         * replaces the default, the video's; 3 is LakonLab's own. */
        const char *audio_shift = h3_option("H3_PI_H3_AUDIO_SHIFT");
        double shift = params->audio_sigma_shift > 0.0f
            ? (double)params->audio_sigma_shift
            : audio_shift ? strtod(audio_shift, NULL) : 0.0;
        if (!h3_pi_h3_schedule_build(params->steps, shift, pi_h3_version,
                                     &sigmas)) {
            h3_set_error(ctx, "a pi-H3 adapter samples in 2 or 4 steps, "
                         "not %d", params->steps);
            goto cleanup;
        }
        fprintf(stderr, "h3: pi-H3 %s %d-step schedule, video sigmas from "
                "%.4f to %.4f, audio from %.4f to %.4f\n",
                pi_h3_version ? "1.5" : "1.0", params->steps,
                (double)sigmas.video[0],
                (double)sigmas.video[params->steps - 1],
                (double)sigmas.audio[0],
                (double)sigmas.audio[params->steps - 1]);
    }
    /* Its few steps are each evaluated whole: with token reduction the
     * picture breaks (doubled subjects, seams), and the pixel head reads
     * the last evaluation itself. */
    int token_reduction = params->token_reduction;
    int core_reuse = params->core_reuse, denoise_reuse = params->denoise_reuse;
    if (pi_h3 && (token_reduction || core_reuse != 1 || denoise_reuse != 1)) {
        fprintf(stderr, "h3: a pi-H3 adapter evaluates every step whole: "
                "token reduction and step reuse are off\n");
        token_reduction = 0;
        core_reuse = denoise_reuse = 1;
    }
    if (params->denoise > 0.0f && params->denoise < 1.0f) {
        /* ComfyUI's KSampler denoise: the model's own schedule for
         * floor(steps / denoise) steps, its last steps + 1 video sigmas. */
        if (pi_h3 || flex) {
            h3_set_error(ctx, "denoise below 1 cannot be used with %s: it "
                         "brings its own time grid",
                         pi_h3 ? "a pi-H3 adapter" : "Pika H3 Flex");
            goto cleanup;
        }
        h3_params longer = *params;
        longer.steps = (int)((double)params->steps / (double)params->denoise);
        h3_sigma_schedule full;
        int full_rule;
        if (longer.steps < params->steps || longer.steps > H3_MAX_STEPS ||
            !h3_video_sampling_build(family, &longer,
                                     h3_audio_sigma_shift(params), &full,
                                     &full_rule)) {
            h3_set_error(ctx, "cannot construct the sigma schedule for "
                         "denoise %.6g", (double)params->denoise);
            goto cleanup;
        }
        int skip = longer.steps - params->steps;
        for (int step = 0; step <= sigmas.steps; step++)
            sigmas.video[step] = full.video[skip + step];
        fprintf(stderr, "h3: denoise %.6g: the last %d of %d steps, video "
                "sigmas", (double)params->denoise, params->steps,
                longer.steps);
        for (int step = 0; step <= sigmas.steps; step++)
            fprintf(stderr, "%s%.9g", step ? "," : " ",
                    (double)sigmas.video[step]);
        fprintf(stderr, "\n");
    }
    if (params->video_sigmas) {
        for (int step = 0; step <= sigmas.steps; step++)
            sigmas.video[step] = params->video_sigmas[step];
        fprintf(stderr, "h3: custom video sigmas, starting at %.6g\n",
                (double)sigmas.video[0]);
    }
    if (h3_forced_audio_clean(params)) {
        for (int step = 0; step <= sigmas.steps; step++) sigmas.audio[step] = 0.0f;
        fprintf(stderr, "h3: %s is held clean (audio sigma 0)\n",
                params->forced_audio_path ? "forced audio"
                                          : "the initial latent's audio");
    }
    float spatial_rope_scale = !params->use_reference_rope &&
        render_width == 256 && render_height == 256 ? 0.5f : 1.0f;
    h3_dit_prep *dit_prep =
        h3_cache_target(ctx, H3_CACHE_REFINED_TEXT | H3_CACHE_ADALN)
            ? ctx->dit_prep : NULL;
    if (h3_cache_target(ctx, H3_CACHE_DIT) && ctx->dit && ctx->dit_key &&
        !strcmp(ctx->dit_key, prepared_key)) {
        dit = ctx->dit;
        dit_is_cached = 1;
        if (!h3_dit_reset_run(
                dit, condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        fprintf(stderr, "h3: prepared DiT cache hit\n");
    } else if (conditioned) {
        dit = h3_dit_load_conditioned(
            dit_path, "h3_shaders.metal", &text, &layout, &sigmas,
            h3_dit_active_blocks_arg(params), (unsigned)core_reuse,
            token_reduction,
            params->ssd_streaming,
            spatial_rope_scale,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer,
            params->use_int8_row_fc2,
            params->loras, params->lora_count, dit_prep,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements,
            h3_dit_progress_bridge, &progress, detail, sizeof(detail));
    } else {
        dit = h3_dit_load_t2va(
            dit_path, "h3_shaders.metal", &text, &layout, &sigmas,
            h3_dit_active_blocks_arg(params), (unsigned)core_reuse,
            token_reduction,
            params->ssd_streaming,
            spatial_rope_scale,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer,
            params->use_int8_row_fc2,
            params->loras, params->lora_count, dit_prep,
            h3_dit_progress_bridge, &progress, detail, sizeof(detail));
    }
    if (!dit) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (!dit_is_cached && codec && codec->strength > 0.0f) {
        h3_codec_lora *codec_lora = h3_codec_lora_load(
            h3_dit_gpu(dit), codec->adapter_path, codec->strength, detail,
            sizeof(detail));
        if (!codec_lora || !h3_dit_set_codec_lora(
                dit, codec_lora, codec_rows, (uint32_t)codec_row_count,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        fprintf(stderr, "h3: CodecOPSD LoRA strength %.3g on %zu reference "
                "rows: %.2f GiB of factors read in %.1f s\n",
                (double)codec->strength, codec_row_count,
                (double)codec_lora->bytes / (1024.0 * 1024.0 * 1024.0),
                codec_lora->load_seconds);
    }
    if (h3_cache_target(ctx, H3_CACHE_DIT) && !dit_is_cached) {
        char *key_copy = strdup(prepared_key);
        if (!key_copy) {
            fprintf(stderr, "h3: warning: could not retain prepared DiT key\n");
        } else {
            ctx->dit = dit;
            ctx->dit_key = key_copy;
            dit_is_cached = 1;
            fprintf(stderr, "h3: prepared DiT cache miss; model retained\n");
        }
    }
    h3_text_embedding_free(&text);
    free(condition_video_rows);
    condition_video_rows = NULL;
    free(condition_audio_rows);
    condition_audio_rows = NULL;
    if (progress.cancelled) goto cleanup;
    if (params->preview_denoise) {
        h3_progress_emit(&progress, "preview VAE load", 0, 36);
        preview_decoder = h3_acquire_video_decoder(
            ctx, decoder_key, vae_path, latent_h, latent_w,
            h3_preview_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (preview_decoder && ctx->video_decoder == preview_decoder)
            h3_progress_emit(&progress, "preview VAE load", 36, 36);
        if (!preview_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        live_preview.progress = &progress;
        live_preview.decoder = preview_decoder;
        live_preview.latent_t = temporal.video_t;
        live_preview.latent_h = latent_h;
        live_preview.latent_w = latent_w;
        live_preview.output_frames = temporal.frame_count;
        live_preview.output_width = params->width;
        live_preview.output_height = params->height;
        if (progress.cancelled) goto cleanup;
    }
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    video = malloc(video_count * sizeof(*video));
    audio = malloc(audio_count * sizeof(*audio));
    if (!video || !audio) {
        h3_set_error(ctx, "out of memory allocating joint H3 noise");
        goto cleanup;
    }
    /* The released server initializes each modality from a separate generator
     * carrying the same requested seed. */
    h3_rng video_rng, audio_rng;
    h3_rng_seed(&video_rng, params->seed);
    h3_rng_seed(&audio_rng, params->seed);
    h3_rng_fill_normal(&video_rng, video, video_count);
    h3_rng_fill_normal(&audio_rng, audio, audio_count);
    h3_debug_hash("noise video", video, video_count * sizeof(*video));
    h3_debug_hash("noise audio", audio, audio_count * sizeof(*audio));
    if (params->initial_latent_path) {
        float *initial_audio = NULL;
        if (video_count != (size_t)24 * temporal.video_t * latent_h * latent_w ||
            audio_count != (size_t)32 * 2 * temporal.audio_t) {
            h3_set_error(ctx, "the DiT's latent layout does not match the "
                              "initial latent file");
            goto cleanup;
        }
        if (!h3_initial_latent_apply(params->initial_latent_path, video,
                                     video_count, sigmas.video[0],
                                     audio_count, &initial_audio,
                                     detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        if (forced_latent) {
            free(initial_audio);
        } else {
            /* All-zero audio latents (ComfyUI's Empty MiniMax H3 AV Latent)
             * decode to a steady hum, not silence: pin the latent of silence
             * instead, so the output's sound is silent (Issue #19). */
            size_t index = 0;
            while (index < audio_count && initial_audio[index] == 0.0f) index++;
            if (index == audio_count) {
                float *silence = NULL;
                if (!h3_audio_latent_of_wave(audio_vae_path, NULL, 0,
                                             temporal.audio_t, &silence,
                                             detail, sizeof(detail))) {
                    free(initial_audio);
                    h3_set_error(ctx, "encoding silence for the initial "
                                      "latent's empty sound: %s", detail);
                    goto cleanup;
                }
                free(initial_audio);
                initial_audio = silence;
                fprintf(stderr, "h3: the initial latent's sound is all zeros; "
                                "using the latent of silence\n");
            }
            forced_latent = initial_audio;
            memcpy(audio, forced_latent, audio_count * sizeof(*audio));
        }
        h3_debug_hash("initial video", video, video_count * sizeof(*video));
    }
    h3_dit_set_attention_mode(dit, h3_resolve_attention_mode(params));
    h3_dit_set_sol_tau(dit, params->sparse_attention_tau);
    h3_dit_set_sampler(dit, step_rule, params->seed);
    /* Set on every run, so a retained DiT never carries it over. */
    if (!h3_dit_set_forced_audio(dit, forced_latent,
                                 forced_latent ? audio_count : 0,
                                 detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    uint64_t ccv_calls_before = h3_gpu_ccv_attention_dispatch_count();
    uint64_t ccv_direct_before = h3_gpu_ccv_attention_direct_count();
    h3_dit_set_cancel(dit, params->cancel_requested);
    /* Set on every run (and cleared below), so a retained DiT never keeps a
     * callback into an earlier request. */
    h3_dit_set_latent_preview(dit, params->latent_preview_every,
                              params->latent_preview_every > 0
                                  ? h3_deliver_latent_preview : NULL,
                              (void *)params);
    int denoised = h3_dit_denoise_euler_preview(
            dit, video, audio, denoise_reuse,
            h3_dit_progress_bridge, &progress,
            preview_decoder ? h3_deliver_denoise_preview : NULL,
            preview_decoder ? &live_preview : NULL,
            detail, sizeof(detail));
    h3_dit_set_latent_preview(dit, 0, NULL, NULL);
    if (!denoised) {
        if (!live_preview.failed) h3_set_error(ctx, "%s", detail);
        h3_dit_set_cancel(dit, NULL);
        h3_dit_release_backend_scratch(dit);
        if (dit_is_cached) {
            ctx->dit = NULL;
            free(ctx->dit_key);
            ctx->dit_key = NULL;
            dit_is_cached = 0;
        }
        goto cleanup;
    }
    h3_dit_set_cancel(dit, NULL);
    h3_dit_release_backend_scratch(dit);
    h3_dit_set_forced_audio(dit, NULL, 0, NULL, 0);
    /* The pixel head reads the last evaluation, not the denoised latent.
     * H3_PI_H3_VAE=1 decodes that latent with the video VAE instead (the
     * adapter keeps its velocity head), to compare the two. */
    const char *head_off = h3_option("H3_PI_H3_VAE");
    if (pixel_adapter && h3_dit_has_pixel_head(dit) &&
        !(head_off && *head_off && strcmp(head_off, "0"))) {
        pixel_modulation = malloc(2 * H3_PIXEL_HEAD_FEATURE *
                                  sizeof(*pixel_modulation));
        if (!pixel_modulation ||
            !h3_dit_pixel_head_input(dit, &pixel_rows, pixel_modulation,
                                     &pixel_t, &pixel_h, &pixel_w, detail,
                                     sizeof(detail))) {
            h3_set_error(ctx, "%s", pixel_modulation ? detail :
                         "out of memory for the pixel head's input");
            if (!dit_is_cached) h3_dit_free(dit);
            dit = NULL;
            goto cleanup;
        }
    }
    h3_debug_hash("denoised video", video, video_count * sizeof(*video));
    h3_debug_hash("denoised audio", audio, audio_count * sizeof(*audio));
#if defined(H3_ISSUE18_TRACE)
    h3_trace_tensor("denoised_video", -1, "f32", "N", &video_count, 1, video);
    h3_trace_tensor("denoised_audio", -1, "f32", "N", &audio_count, 1, audio);
#endif
    if (params->save_latent_path &&
        !h3_latent_file_write(params->save_latent_path, video,
                              temporal.video_t, latent_h, latent_w, audio,
                              temporal.audio_t, temporal.frame_count,
                              detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    uint64_t ccv_calls = h3_gpu_ccv_attention_dispatch_count() -
                         ccv_calls_before;
    uint64_t ccv_direct_calls = h3_gpu_ccv_attention_direct_count() -
                                ccv_direct_before;
    if (!dit_is_cached) h3_dit_free(dit);
    dit = NULL;
    if (progress.cancelled) goto cleanup;
    if (params->latent_only) {
        /* Phase 2: the latents are the output (save_latent_path). */
        result = calloc(1, sizeof(*result));
        if (!result) {
            h3_set_error(ctx, "out of memory creating generation result");
            goto cleanup;
        }
        result->width = params->width;
        result->height = params->height;
        result->frames = temporal.frame_count;
        result->fps = H3_FPS;
        result->seed = params->seed;
        result->ccv_attention_calls = ccv_calls;
        result->ccv_attention_direct_calls = ccv_direct_calls;
        goto cleanup;
    }
    {
        h3_decode_state state = {
            video, audio, forced_pcm, forced_samples, temporal,
            latent_h, latent_w, pixel_rows, pixel_modulation, pixel_adapter,
            pixel_t, pixel_h, pixel_w, preview_decoder, decoder_is_cached,
            decoder_key, vae_path, audio_vae_path, ccv_calls,
            ccv_direct_calls, waveform, frames, rgb8
        };
        result = h3_decode_outputs(ctx, params, &progress, &state);
        video = state.video;
        audio = state.audio;
        forced_pcm = state.forced_pcm;
        preview_decoder = state.preview_decoder;
        decoder_is_cached = state.decoder_is_cached;
        waveform = state.waveform;
        frames = state.frames;
        rgb8 = state.rgb8;
    }

cleanup:
#if defined(H3_ISSUE18_TRACE)
    h3_trace_end(result != NULL);
#endif
    for (size_t i = 0; i < H3_CODECOPSD_MAX_REFERENCES; i++) {
        free(native_dit[i]);
        free(native_vlm[i]);
        free(native_vlm_blocks[i]);
    }
    /* Filled only when a result was made (every path that makes one). */
    if (result && codec && codec_stats &&
        codec_stats->struct_size >= sizeof(*codec_stats)) {
        *codec_stats = codec_run;
        codec_stats->struct_size = (uint32_t)sizeof(*codec_stats);
    }
    free(codec_rows);
    h3_memory_phase(NULL);
    h3_video_vae_set_cancel(NULL);
    free(pixel_rows);
    free(pixel_modulation);
    free(forced_pcm);
    free(forced_latent);
    free(conditioning_key);
    free(prepared_key);
    free(decoder_key);
    free(tokenizer_path); free(text_path); free(dit_path); free(vae_path);
    free(audio_vae_path);
    h3_tokenizer_free(tokenizer);
    h3_tokenizer_ids_free(ids);
    for (size_t image = 0; image < visual_capacity; image++) {
        if (condition_pixels) free(condition_pixels[image]);
    }
    for (size_t image = 0; image < vision_output_count; image++)
        if (vision_outputs) h3_vision_output_free(&vision_outputs[image]);
    for (size_t index = 0; index < params->reference_count; index++)
        if (presentation_timestamps) free(presentation_timestamps[index]);
    free(condition_pixels);
    free(condition_latent_paths);
    free(condition_widths);
    free(condition_heights);
    free(condition_frames);
    free(visual_reference_indices);
    free(reference_visual_indices);
    free(vision_outputs);
    free(presentations);
    free(qwen35_pictures);
    free(presentation_timestamps);
    free(layout_references);
    free(condition_video_rows);
    free(condition_audio_rows);
    h3_text_embedding_free(&text);
    h3_layout_free(&layout);
    if (!dit_is_cached) h3_dit_free(dit);
    if (!decoder_is_cached) h3_video_vae_decoder_free(preview_decoder);
    free(video); free(audio); free(rgb8);
    h3_video_frames_free(&frames);
    h3_audio_waveform_free(&waveform);
    return result;
}

h3_result *h3_generate(h3_ctx *ctx, const char *prompt,
                       const h3_params *params) {
    return h3_generate_impl(ctx, prompt, params, NULL, NULL);
}

h3_result *h3_generate_ex(h3_ctx *ctx, const char *prompt,
                          const h3_params *params,
                          const h3_codecopsd_config *codec,
                          h3_codecopsd_stats *stats) {
    return h3_generate_impl(ctx, prompt, params, codec, stats);
}

h3_result *h3_decode_latents(h3_ctx *ctx, const h3_params *params,
                             const float *video_latent,
                             const float *audio_latent) {
    if (!ctx) return NULL;
    ctx->error[0] = '\0';
    if (!params || !video_latent || !audio_latent) {
        h3_set_error(ctx, "decoding needs parameters and both latents");
        return NULL;
    }
    /* Only the output settings count: check them with the rest at their
     * defaults. */
    h3_params check = H3_PARAMS_DEFAULT;
    check.width = params->width;
    check.height = params->height;
    check.render_width = params->render_width;
    check.render_height = params->render_height;
    check.frames = params->frames;
    if (!h3_valid_params(ctx, &check)) return NULL;
    if (h3_align_frame_count(params->frames) < 22) {
        h3_set_error(ctx,
            "decoding requires at least one trained 22-frame decoder chunk");
        return NULL;
    }
    int render_width = params->render_width ? params->render_width :
                                               params->width;
    int render_height = params->render_height ? params->render_height :
                                                 params->height;
    h3_temporal_shape temporal = h3_temporal(params->frames);
    int latent_w, latent_h;
    h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
    size_t video_count = (size_t)24 * temporal.video_t * latent_h * latent_w;
    size_t audio_count = (size_t)32 * 2 * temporal.audio_t;
    h3_generation_progress progress = {ctx, params, 0};
    h3_result *result = NULL;
    h3_decode_state state;
    memset(&state, 0, sizeof(state));
    char *vae_path = h3_path(ctx->model_dir, "FL2VA/video_vae/source");
    char *audio_vae_path = h3_path(ctx->model_dir, "FL2VA/audio_vae");
    h3_key decoder_cache_key = {0};
    if (!vae_path || !audio_vae_path ||
        !h3_key_append(&decoder_cache_key, "%s|%dx%d", vae_path, latent_h,
                       latent_w)) {
        h3_set_error(ctx, "out of memory resolving the decoders");
        goto cleanup;
    }
    if (ctx->video_decoder && (!h3_cache_target(ctx, H3_CACHE_DECODER) ||
        !ctx->video_decoder_key ||
        strcmp(ctx->video_decoder_key, decoder_cache_key.text))) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    state.video = malloc(video_count * sizeof(float));
    state.audio = malloc(audio_count * sizeof(float));
    if (!state.video || !state.audio) {
        h3_set_error(ctx, "out of memory copying the latents");
        goto cleanup;
    }
    memcpy(state.video, video_latent, video_count * sizeof(float));
    memcpy(state.audio, audio_latent, audio_count * sizeof(float));
    h3_debug_hash("denoised video", state.video, video_count * sizeof(float));
    h3_debug_hash("denoised audio", state.audio, audio_count * sizeof(float));
    state.temporal = temporal;
    state.latent_h = latent_h;
    state.latent_w = latent_w;
    state.decoder_key = decoder_cache_key.text;
    state.vae_path = vae_path;
    state.audio_vae_path = audio_vae_path;
    fprintf(stderr, "h3: decoding given latents (%d frames, latent %dx%d)\n",
            temporal.frame_count, latent_w, latent_h);
    result = h3_decode_outputs(ctx, params, &progress, &state);
    if (!result && progress.cancelled && !ctx->error[0])
        h3_set_error(ctx, "decoding cancelled");

cleanup:
    h3_video_vae_set_cancel(NULL);
    if (!state.decoder_is_cached)
        h3_video_vae_decoder_free(state.preview_decoder);
    free(state.video);
    free(state.audio);
    free(state.forced_pcm);
    free(state.rgb8);
    h3_video_frames_free(&state.frames);
    h3_audio_waveform_free(&state.waveform);
    free(decoder_cache_key.text);
    free(vae_path);
    free(audio_vae_path);
    return result;
}

void h3_result_free(h3_result *result) {
    free(result);
}

int h3_debug_ccv_warmup(const char *shader_source_path, char *error,
                        size_t error_size) {
    h3_gpu *gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!gpu) return 0;
    uint32_t rows = 3211, heads = 56, head_dim = 128;
    size_t count = (size_t)rows * heads * head_dim;
    h3_gpu_tensor *q = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *k = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *v = h3_gpu_tensor_new_bf16(gpu, count);
    h3_gpu_tensor *o = h3_gpu_tensor_new_bf16(gpu, count);
    uint16_t *zeros = calloc(count, sizeof(uint16_t));
    if (!q || !k || !v || !o || !zeros) {
        free(zeros);
        h3_gpu_free(gpu);
        snprintf(error, error_size, "h3_debug_ccv_warmup: allocation failed");
        return 0;
    }
    h3_gpu_tensor_write_bf16(q, zeros, count);
    h3_gpu_tensor_write_bf16(k, zeros, count);
    h3_gpu_tensor_write_bf16(v, zeros, count);
    free(zeros);
    if (!h3_gpu_begin(gpu)) {
        snprintf(error, error_size, "h3_debug_ccv_warmup: h3_gpu_begin failed");
        h3_gpu_free(gpu);
        return 0;
    }
    int ok = h3_gpu_ccv_dense_attention_bf16(
        gpu, o, q, k, v, rows, heads, head_dim, 1.0f / sqrtf((float)head_dim),
        1, NULL);
    if (!ok) snprintf(error, error_size, "h3_debug_ccv_warmup: ccv call failed");
    h3_gpu_free(gpu);
    return ok;
}

/* ---- Phase 1b (GitHub issue #19): the text encoder alone ---- */

int h3_text_rows_encode(h3_ctx *ctx, const char *prompt, h3_text_rows *rows,
                        h3_text_rows_progress progress, void *opaque) {
    if (rows) memset(rows, 0, sizeof(*rows));
    if (!ctx) return 0;
    ctx->error[0] = '\0';
    if (!rows) {
        h3_set_error(ctx, "invalid text rows arguments");
        return 0;
    }
    if (!prompt || !*prompt) {
        h3_set_error(ctx, "prompt must not be empty");
        return 0;
    }
    if (!h3_text_encoder_present(ctx->model_dir, 0)) {
        h3_set_error(ctx, "this model folder has no text encoder "
                     "(FL2VA/text_encoder)");
        return 0;
    }
    char detail[512];
    int ok = 0;
    h3_tokenizer *tokenizer = NULL;
    uint32_t *ids = NULL;
    size_t token_count = 0;
    h3_text_embedding text;
    memset(&text, 0, sizeof(text));
    /* What h3_generate reads for a prompt without pictures. */
    char *tokenizer_path = h3_path(ctx->model_dir,
                                   "FL2VA/tokenizer/tokenizer.json");
    char *text_path = h3_path(ctx->model_dir, "FL2VA/text_encoder");
    if (!tokenizer_path || !text_path) {
        h3_set_error(ctx, "out of memory building the text encoder's paths");
        goto cleanup;
    }
    tokenizer = h3_tokenizer_load(tokenizer_path, detail, sizeof(detail));
    if (!tokenizer ||
        !h3_tokenizer_encode(tokenizer, prompt, 1, &ids, &token_count,
                             detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_tokenizer_free(tokenizer);
    tokenizer = NULL;
    if (!token_count || token_count > H3_EXTERNAL_TEXT_MAX_ROWS) {
        h3_set_error(ctx, "the prompt is %zu tokens; rows from 1 to %u can be "
                     "sent back", token_count, H3_EXTERNAL_TEXT_MAX_ROWS);
        goto cleanup;
    }
    fprintf(stderr, "h3: text encoder alone: %zu tokens\n", token_count);
    void *pool = h3_autorelease_push();
    int encoded = h3_text_encode_bf16(text_path, "h3_shaders.metal", ids,
                                      token_count, progress, opaque, &text,
                                      detail, sizeof(detail));
    h3_autorelease_pop(pool);
    if (!encoded) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (text.width != H3_EXTERNAL_TEXT_WIDTH || !text.tokens ||
        text.tokens > H3_EXTERNAL_TEXT_MAX_ROWS || !text.values) {
        h3_set_error(ctx, "the text encoder gave %zu rows of %zu values",
                     text.tokens, text.width);
        goto cleanup;
    }
    for (size_t i = 0; text.tags && i < text.tokens; i++)
        if (text.tags[i] != 1) {
            h3_set_error(ctx, "the text encoder tagged row %zu as a picture's", i);
            goto cleanup;
        }
    rows->tags = malloc(text.tokens);
    if (!rows->tags) {
        h3_set_error(ctx, "out of memory keeping %zu rows", text.tokens);
        goto cleanup;
    }
    memset(rows->tags, 1, text.tokens);
    rows->values = text.values;
    text.values = NULL;
    rows->rows = text.tokens;
    snprintf(rows->source, sizeof(rows->source), "%s",
             H3_EXTERNAL_TEXT_SOURCE_QWEN3_VL_32B);
    if (!h3_text_rows_digest(rows->values, rows->tags, rows->rows,
                             rows->source, rows->digest)) {
        h3_set_error(ctx, "cannot name the rows");
        goto cleanup;
    }
    ok = 1;
cleanup:
    if (!ok) h3_text_rows_free(rows);
    h3_text_embedding_free(&text);
    h3_tokenizer_free(tokenizer);
    h3_tokenizer_ids_free(ids);
    free(tokenizer_path);
    free(text_path);
    return ok;
}
