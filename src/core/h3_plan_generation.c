/* h3_plan_generation: what a generation will need, worked out the way h3_generate will (token counts, reference geometry, memory per stage) without loading weights. The arithmetic is in h3_plan.c. Split out of h3.c. */
#include "h3_private.h"
#include "h3_dit_schedule.h"
#include "h3_gguf_int8.h"

#include <sys/stat.h>
/* Whether h3_gpu.m will run dense attention as one MPSGraph call (its
 * policy: Apple10 GPUs on macOS 26 or later, unless H3_SDPA_MODE says). */
static int h3_plan_full_sdpa(const h3_ctx *ctx) {
    const char *mode = h3_option("H3_SDPA_MODE");
    if (mode && *mode) return !strcmp(mode, "full");
    if (h3_device(ctx)->apple_gpu_family < 10) return 0;
    if (__builtin_available(macOS 26.0, *)) return 1;
    return 0;
}

/* Resident DiT block bytes of a HyperFlow H3 Flash transformer (0 for
 * any other checkpoint), the way h3_dit.c loads it: dense linears int8 on a
 * GPU with tensor units (BF16 elsewhere), factored linears and the dense
 * half of a half-factored MLP in BF16. Matches the 18 GiB plain-H3 figure,
 * which also counts block weights only. */
static uint64_t h3_hyperflow_resident_bytes(const h3_ctx *ctx, int ref2va) {
    if (!h3_dir_has_gguf(ctx->model_dir, ref2va ? "Ref2VA/transformer"
                                                : "FL2VA/transformer"))
        return 0;
    char *path = h3_path(ctx->model_dir, ref2va ? "Ref2VA/transformer"
                                                : "FL2VA/transformer");
    char detail[512];
    h3_weight_store *store = path ?
        h3_weight_store_open(path, detail, sizeof(detail)) : NULL;
    free(path);
    h3_hyperflow_info info;
    int ok = store && h3_hyperflow_inspect(store, &info, detail,
                                           sizeof(detail)) && info.two_time;
    h3_weight_store_free(store);
    if (!ok) return 0;
    enum { HIDDEN = 5376, INNER = 7168, FFN = 14336 };
    static const uint64_t in[H3_HF_LINEARS] = {
        HIDDEN, HIDDEN, HIDDEN, INNER, HIDDEN, FFN};
    static const uint64_t out[H3_HF_LINEARS] = {
        INNER, INNER, INNER, HIDDEN, 2 * FFN, HIDDEN};
    uint64_t dense = h3_device(ctx)->apple_gpu_family >= 10 ? 1 : 2;
    uint64_t bytes = 0;
    for (uint32_t block = 0; block < info.block_count; block++) {
        const uint32_t *rank = info.rank[block];
        int mixed_mlp = rank[H3_HF_FC1] || rank[H3_HF_FC2];
        for (int linear = 0; linear < H3_HF_LINEARS; linear++) {
            int mlp = linear == H3_HF_FC1 || linear == H3_HF_FC2;
            if (rank[linear])
                bytes += 2ull * rank[linear] * (in[linear] + out[linear]);
            else
                bytes += (mlp && mixed_mlp ? 2 : dense) *
                         in[linear] * out[linear];
        }
    }
    return bytes;
}

/* What H3_GGUF_INT8_STREAM's buffers take beyond the two int8 slots the
 * attention cache streams through, the way h3_dit_allocate_gguf_int8 sizes
 * them: two raw slots (each projection as large as its largest payload),
 * the shared BF16 work area and one int8 slot in place of two; with
 * =fused also the row maxima (11.62 MiB). 340 MiB for a Q4_K checkpoint,
 * 707 for a Q8_0 one, the DiT stage's measured growth over the cache
 * (docs/perf/GGUF_INT8_STREAM.ja.md). 0 where the transformer is not a GGUF whose
 * blocks it can convert: h3_dit_setup.c refuses it then. */
static uint64_t h3_gguf_int8_stream_scan(const char *model_dir, int ref2va,
                                         int fused, int *available) {
    *available = 0;
    const char *part = ref2va ? "Ref2VA/transformer" : "FL2VA/transformer";
    if (!model_dir || !h3_dir_has_gguf(model_dir, part)) return 0;
    char *path = h3_path(model_dir, part);
    char detail[512];
    h3_weight_store *store = path ?
        h3_weight_store_open(path, detail, sizeof(detail)) : NULL;
    free(path);
    uint64_t largest[H3_GGUF_INT8_MATRICES] = {0};
    uint64_t work = 0, maxima = 0;
    int ok = store != NULL;
    for (unsigned block = 0; ok && block < H3_DIT_BLOCKS; block++)
        for (unsigned linear = 0; ok && linear < H3_GGUF_INT8_MATRICES;
             linear++) {
            h3_gguf_int8_matrix matrix;
            ok = h3_gguf_int8_describe(store, block, linear, &matrix, detail,
                                       sizeof(detail)) &&
                 (matrix.quant == H3_QUANT_Q4_K ||
                  matrix.quant == H3_QUANT_Q8_0);
            if (!ok) break;
            if (matrix.bytes > largest[linear]) largest[linear] = matrix.bytes;
            uint64_t values = (uint64_t)matrix.rows * matrix.columns;
            if (values > work) work = values;
            if (fused) maxima += (uint64_t)matrix.rows * sizeof(float);
        }
    h3_weight_store_free(store);
    if (!ok) return 0;
    *available = 1;
    enum { HIDDEN = 5376, INNER = 7168, FFN = 14336 };
    uint64_t raw = 0;
    for (unsigned linear = 0; linear < H3_GGUF_INT8_MATRICES; linear++)
        raw += largest[linear];
    uint64_t slot = (uint64_t)INNER * 3 * HIDDEN + (uint64_t)HIDDEN * INNER +
        (uint64_t)FFN * 2 * HIDDEN + (uint64_t)HIDDEN * FFN +
        ((uint64_t)INNER * 3 + HIDDEN + (uint64_t)FFN * 2 + HIDDEN) *
            sizeof(float);
    uint64_t bytes = 2 * raw + 2 * work + maxima;
    return bytes > slot ? bytes - slot : 0;
}

static uint64_t h3_gguf_int8_stream_bytes(const h3_ctx *ctx, int ref2va,
                                          int fused) {
    int available;
    uint64_t bytes = h3_gguf_int8_stream_scan(ctx->model_dir, ref2va, fused,
                                              &available);
    return available ? (bytes ? bytes : 1) : 0;
}

int h3_gguf_int8_stream_available(const char *model_dir, int ref2va) {
    int available;
    h3_gguf_int8_stream_scan(model_dir, ref2va, 1, &available);
    return available;
}

/* As h3_dit_comfy_direct_available and h3_dit_prepare_comfy_block judge
 * the loaded blocks, from the tensor tables alone. */
int h3_comfy_int8_stream_available(const char *model_dir, int ref2va) {
    const char *part = ref2va ? "Ref2VA/transformer" : "FL2VA/transformer";
    if (!model_dir || h3_dir_has_gguf(model_dir, part)) return 0;
    char *path = h3_path(model_dir, part);
    char detail[512];
    h3_weight_store *store = path ?
        h3_weight_store_open(path, detail, sizeof(detail)) : NULL;
    free(path);
    enum { HIDDEN = 5376, INNER = 7168, FFN = 14336 };
    static const struct {
        const char *name;
        uint64_t rows, columns;
    } linears[] = {
        {"attn.qkv_proj.weight", INNER * 3, HIDDEN},
        {"attn.out_proj.weight", HIDDEN, INNER},
        {"mlp.fc1.weight", FFN * 2, HIDDEN},
        {"mlp.fc2.weight", HIDDEN, FFN},
    };
    int ok = store != NULL;
    for (unsigned block = 0; ok && block < H3_DIT_BLOCKS; block++)
        for (unsigned linear = 0; ok && linear < 4; linear++) {
            char name[96];
            snprintf(name, sizeof(name), "blocks.%u.%s", block,
                     linears[linear].name);
            const h3_st_tensor *tensor = h3_weight_find(store, name, NULL);
            uint32_t group = 0, power = 4;
            ok = tensor && tensor->ndim == 2 &&
                 tensor->shape[0] == linears[linear].rows &&
                 tensor->shape[1] == linears[linear].columns &&
                 h3_weight_comfy_int8_group(store, tensor, &group);
            while (ok && power < group) power *= 4;
            ok = ok && (!group || (group <= 256 && power == group));
        }
    h3_weight_store_free(store);
    return ok;
}

int h3_plan_generation(const h3_ctx *ctx, const char *prompt,
                       const h3_params *params, h3_plan *plan) {
    return h3_plan_generation_adjusted(ctx, prompt, params, NULL, plan);
}

int h3_plan_generation_adjusted(const h3_ctx *ctx, const char *prompt,
                                const h3_params *params,
                                h3_plan_adjust *adjust, h3_plan *plan) {
    if (adjust) {
        adjust->picture_tokens = 0;
        adjust->picture_count = 0;
        adjust->video_tokens = 0;
    }
    if (!plan) return 0;
    memset(plan, 0, sizeof(*plan));
    char *message = plan->message;
    size_t message_size = sizeof(plan->message);
    /* External text rows (Issue #19) stand for the prompt: it may then be
     * empty, and no tokenizer is read. */
    int external = h3_external_text_given(params);
    if (!ctx || !params || (!external && (!prompt || !*prompt))) {
        snprintf(message, message_size,
                 "planning needs a context, a prompt and parameters");
        return 0;
    }
    if (external && !h3_external_text_check(params, message, message_size))
        return 0;
    if (!prompt) prompt = "";
    if (!h3_check_pika_flex(params, message, message_size)) return 0;
    int render_width = params->render_width ? params->render_width :
                                               params->width;
    int render_height = params->render_height ? params->render_height :
                                                 params->height;
    if (render_width < 32 || render_height < 32 ||
        render_width % H3_CANVAS_MULTIPLE || render_height % H3_CANVAS_MULTIPLE ||
        params->frames < 5 || h3_align_frame_count(params->frames) > 362 ||
        (params->reference_count && !params->references)) {
        snprintf(message, message_size,
                 "invalid canvas, frame count or references");
        return 0;
    }
    int ref2va = params->reference_count != 0;
    h3_temporal_shape temporal = h3_temporal(params->frames);
    int latent_w, latent_h;
    h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
    h3_continuation continuation;
    if (!h3_continuation_plan(params, latent_h, latent_w, temporal,
                              &continuation, message, message_size))
        return 0;

    size_t reference_count = ref2va ? params->reference_count : 0;
    size_t visual_capacity = ref2va ? reference_count :
        (size_t)(params->first_frame != NULL) +
        (size_t)(params->last_frame != NULL);
    /* At most this many Qwen vision calls: one per image, one per
     * two-frame block of a video (362 frames: 31 samples, 16 blocks). */
    size_t vision_capacity = visual_capacity * 16 + 1;
    h3_plan_visual *visuals = calloc(visual_capacity + 1, sizeof(*visuals));
    h3_vision_output *visions = calloc(vision_capacity, sizeof(*visions));
    double *timestamps = calloc(vision_capacity, sizeof(*timestamps));
    h3_reference_presentation *presentations =
        calloc(reference_count + 1, sizeof(*presentations));
    h3_layout_ref *layout_references =
        calloc(reference_count + 1, sizeof(*layout_references));
    char *tokenizer_path = h3_path(ctx->model_dir, ref2va ?
        "Ref2VA/tokenizer/tokenizer.json" : "FL2VA/tokenizer/tokenizer.json");
    h3_tokenizer *tokenizer = NULL;
    h3_layout layout;
    memset(&layout, 0, sizeof(layout));
    int ok = 0;
    if (!visuals || !visions || !timestamps || !presentations ||
        !layout_references || !tokenizer_path) {
        snprintf(message, message_size, "out of memory planning the generation");
        goto done;
    }

    size_t visual_count = 0, vision_count = 0, vision_tokens = 0;
    size_t reference_rows = 0;
    size_t audio_samples_total = 0;
    char detail[512];
    for (size_t index = 0; index < reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (!reference->path || !*reference->path) {
            snprintf(message, message_size, "reference %zu has no file",
                     index + 1);
            goto done;
        }
        int64_t samples = 0;
        if (reference->kind == H3_REFERENCE_REFMOD) {
            /* A saved latent: its geometry comes from the file, it costs no
             * encoder or Qwen work, and Qwen gets no label for it. */
            h3_refmod_member member;
            if (!h3_refmod_reference(reference, index, &layout_references[index],
                                     &member, detail, sizeof(detail))) {
                snprintf(message, message_size, "%s", detail);
                goto done;
            }
            presentations[index].kind = H3_PRESENTATION_HIDDEN;
            if (member.kind == H3_REFMOD_AUDIO)
                samples = (int64_t)member.latent_t * 800;
            else
                reference_rows += member.tokens;
        } else if (reference->kind == H3_REFERENCE_AUDIO) {
            if (!h3_av_audio_sample_count(reference->path, &samples,
                                          detail, sizeof(detail))) {
                snprintf(message, message_size, "%s", detail);
                goto done;
            }
            int cut = 0;
            int limit = h3_reference_sound_limit(params, 0, &cut);
            if (cut && samples > limit) samples = limit;
            presentations[index].kind = H3_PRESENTATION_AUDIO;
            presentations[index].has_audio = 1;
            layout_references[index] = (h3_layout_ref){
                H3_LAYOUT_REF_AUDIO, 0, 0, 0, 0};
        } else {
            int source_width, source_height, width, height;
            if (!h3_av_visual_size(reference->path, &source_width,
                                   &source_height, detail, sizeof(detail))) {
                snprintf(message, message_size, "%s", detail);
                goto done;
            }
            if (!h3_reference_canvas(ctx, params, reference, render_width,
                                     render_height, source_width,
                                     source_height, &width, &height)) {
                snprintf(message, message_size,
                         "cannot resolve reference %zu canvas", index + 1);
                goto done;
            }
            size_t block_tokens = (size_t)(width / 32) * (size_t)(height / 32);
            int frames = 1;
            if (reference->kind == H3_REFERENCE_IMAGE) {
                presentations[index].kind = H3_PRESENTATION_IMAGE;
                presentations[index].vision = &visions[vision_count];
                presentations[index].vision_count = 1;
                visions[vision_count++] = (h3_vision_output){
                    height / 16, width / 16, block_tokens, NULL, {NULL}, {0},
                    H3_VISION_OUTPUT_WIDTH};
                vision_tokens += block_tokens;
                if (adjust) {
                    adjust->picture_tokens += block_tokens;
                    adjust->picture_count++;
                }
            } else {
                if (!h3_av_video_frame_count(reference->path, &frames,
                                             detail, sizeof(detail))) {
                    snprintf(message, message_size, "%s", detail);
                    goto done;
                }
                if (frames > temporal.frame_count) frames = temporal.frame_count;
                if (frames < 5) {
                    snprintf(message, message_size,
                             "reference videos require at least 5 decoded "
                             "frames");
                    goto done;
                }
                while (frames % 17 != 5) frames--;
                /* As h3_generate samples Qwen's view of the video. */
                size_t sampled = ((size_t)frames + 11) / 12;
                size_t blocks = (sampled + 1) / 2;
                presentations[index].kind = H3_PRESENTATION_VIDEO;
                presentations[index].vision = &visions[vision_count];
                presentations[index].vision_count = blocks;
                presentations[index].timestamps = &timestamps[vision_count];
                for (size_t block = 0; block < blocks; block++) {
                    size_t first = 2 * block;
                    size_t second = first + 1 < sampled ? first + 1 : first;
                    timestamps[vision_count] =
                        ((double)first + (double)second) / 4.0;
                    visions[vision_count++] = (h3_vision_output){
                        height / 16, width / 16, block_tokens, NULL, {NULL},
                        {0}, H3_VISION_OUTPUT_WIDTH};
                    vision_tokens += block_tokens;
                }
                const char *audio_path =
                    reference->kind == H3_REFERENCE_VIDEO_AUDIO ?
                        reference->audio_path :
                    reference->include_embedded_audio ? reference->path : NULL;
                if (audio_path) {
                    int cut = 0;
                    int limit = h3_reference_sound_limit(params, frames, &cut);
                    if (limit < 64000) {
                        snprintf(message, message_size,
                                 "video soundtrack %zu requires at least 2 "
                                 "seconds; request at least 56 output frames",
                                 index + 1);
                        goto done;
                    }
                    if (!h3_av_audio_sample_count(audio_path, &samples,
                                                  detail, sizeof(detail))) {
                        snprintf(message, message_size, "%s", detail);
                        goto done;
                    }
                    if (samples > limit) samples = limit;
                    presentations[index].has_audio = 1;
                }
            }
            int clips = h3_reference_video_clips();
            visuals[visual_count++] = (h3_plan_visual){
                width, height, frames,
                clips && frames > 1 ? H3_VIDEO_ENCODER_CLIP_FRAMES : 0};
            layout_references[index] = (h3_layout_ref){
                reference->kind == H3_REFERENCE_IMAGE ?
                    H3_LAYOUT_REF_IMAGE : H3_LAYOUT_REF_VIDEO,
                h3_reference_video_latent_t(frames, clips),
                height / 16, width / 16, 0};
            reference_rows += (size_t)layout_references[index].latent_t *
                              (size_t)(height / 32) * (size_t)(width / 32);
            if (adjust && frames > 1)
                adjust->video_tokens += (size_t)layout_references[index].latent_t *
                                        (size_t)(height / 32) * (size_t)(width / 32);
        }
        if (samples > 0) {
            if ((uint64_t)samples > (uint64_t)32000 * 15 - audio_samples_total) {
                snprintf(message, message_size,
                         "ordered reference audio exceeds 15 seconds in total");
                goto done;
            }
            audio_samples_total += (size_t)samples;
            /* The AudioVAE encoder's hop is 800 samples (2*4*4*5*5). */
            layout_references[index].audio_t = (int)((samples + 799) / 800);
            reference_rows += (size_t)layout_references[index].audio_t * 2;
        }
    }
    if (reference_count &&
        !h3_reference_limits(params, layout_references, message, message_size))
        goto done;

    int keyframes[2 + 17] = {0};
    size_t keyframe_count = 0;
    if (!ref2va) {
        const char *anchors[2] = {params->first_frame, params->last_frame};
        for (int anchor = 0; anchor < 2; anchor++) {
            if (!anchors[anchor]) continue;
            int source_width, source_height;
            if (!h3_av_visual_size(anchors[anchor], &source_width,
                                   &source_height, detail, sizeof(detail))) {
                snprintf(message, message_size, "%s", detail);
                goto done;
            }
            keyframes[keyframe_count++] =
                anchor ? temporal.frame_count - 1 : 0;
            size_t tokens = (size_t)(render_width / 32) *
                            (size_t)(render_height / 32);
            visions[vision_count++] = (h3_vision_output){
                render_height / 16, render_width / 16, tokens, NULL, {NULL},
                {0}, H3_VISION_OUTPUT_WIDTH};
            vision_tokens += tokens;
            visuals[visual_count++] =
                (h3_plan_visual){render_width, render_height, 1, 0};
        }
    }
    for (int step = 0; continuation.active && step < continuation.steps; step++)
        keyframes[keyframe_count++] = continuation.keyframes[step];

    size_t text_tokens = 0;
    int counted;
    if (external) {
        /* The rows as given: text only, so no picture or reference rows. */
        text_tokens = params->external_text_rows;
        goto counted_rows;
    }
    tokenizer = h3_tokenizer_load(tokenizer_path, detail, sizeof(detail));
    if (!tokenizer) {
        snprintf(message, message_size, "%s", detail);
        goto done;
    }
    /* A Qwen3.5 text encoder (H3_TEXT_PROJECTION) cuts the prompt with its
     * own tokenizer, another vocabulary than H3's, and presents the
     * pictures its own way. */
    h3_tokenizer *own = NULL;
    {
        h3_text_projection_choice choice;
        char choice_error[256];
        if (h3_text_projection_choose(params, &choice, choice_error,
                                      sizeof(choice_error)) &&
            choice.projection && choice.encoder &&
            h3_qwen35_is_model(choice.encoder)) {
            char *own_path = h3_path(choice.encoder, "tokenizer.json");
            own = own_path ? h3_tokenizer_load(own_path, detail,
                                               sizeof(detail)) : NULL;
            free(own_path);
        }
    }
    if (own) {
        h3_qwen35_picture *pictures = vision_count ?
            calloc(vision_count, sizeof(*pictures)) : NULL;
        if (vision_count && !pictures) {
            snprintf(detail, sizeof(detail), "out of memory");
            counted = 0;
        } else {
            for (size_t index = 0; index < vision_count; index++)
                pictures[index] = (h3_qwen35_picture){
                    NULL, visions[index].grid_h * 16,
                    visions[index].grid_w * 16};
            counted = h3_qwen35_row_count(own, prompt, pictures, vision_count,
                                          NULL, &text_tokens, detail,
                                          sizeof(detail));
        }
        free(pictures);
    } else if (ref2va) {
        counted = h3_multimodal_ref2va_token_count(
            tokenizer, prompt, presentations, reference_count, &text_tokens,
            detail, sizeof(detail));
    } else if (vision_count) {
        counted = h3_multimodal_fl2va_token_count(
            tokenizer, prompt, visions, vision_count, &text_tokens,
            detail, sizeof(detail));
    } else {
        uint32_t *ids = NULL;
        counted = h3_tokenizer_encode(tokenizer, prompt, 1, &ids,
                                      &text_tokens, detail, sizeof(detail));
        h3_tokenizer_ids_free(ids);
    }
    h3_tokenizer_free(own);
    if (!counted || text_tokens > INT_MAX) {
        snprintf(message, message_size, "%s",
                 counted ? "the prompt is too long" : detail);
        goto done;
    }
counted_rows:;

    h3_layout_spec spec = {(int)text_tokens, temporal.video_t, latent_h,
                           latent_w, temporal.audio_t, temporal.frame_count,
                           keyframes, keyframe_count, layout_references,
                           reference_count, continuation.audio_t,
                           continuation.audio_start};
    if (!h3_layout_build(&spec, &layout, detail, sizeof(detail))) {
        snprintf(message, message_size, "%s", detail);
        goto done;
    }
    size_t generated_rows = 0;
    for (size_t segment = 0; segment < layout.segment_count; segment++) {
        const h3_segment *part = &layout.segments[segment];
        if (part->kind == H3_SEG_VIDEO || part->kind == H3_SEG_AUDIO)
            generated_rows += part->stop - part->start;
    }
    /* As h3_text_encoder.c reads ahead: 3 layers on M5, 2 elsewhere. */
    const char *prefetch = h3_option("H3_QWEN_PREFETCH_DEPTH");
    int prefetch_depth = params->plan_text_prefetch_depth > 0 ?
        params->plan_text_prefetch_depth :
        prefetch && *prefetch ? atoi(prefetch) :
        h3_device(ctx)->apple_gpu_family >= 10 ? 3 : 2;
    if (prefetch_depth < 1) prefetch_depth = 1;
    if (prefetch_depth > 6) prefetch_depth = 6;
    /* Resident mode: neither SSD streaming nor the attention cache. Int8
     * on a GPU with tensor units (~18 GiB, like the cache file), BF16
     * elsewhere (~37 GiB). */
    const char *cache = h3_option("H3_ATTENTION_CACHE");
    int cached = params->plan_attention_cache ?
        params->plan_attention_cache == 1 : (cache && *cache);
    uint64_t hyperflow_resident = h3_hyperflow_resident_bytes(ctx, ref2va);
    /* HyperFlow never uses the attention cache (h3_dit.c ignores it). */
    if (hyperflow_resident && params->sampler == H3_SAMPLER_PIKA_FLEX) {
        snprintf(message, message_size, "Pika H3 Flex cannot use HyperFlow");
        goto done;
    }
    if (hyperflow_resident) cached = 0;
    /* H3_GGUF_INT8_STREAM=two_stage or fused with SSD streaming
     * (h3_dit_setup.c): the blocks stream in int8 as with the attention
     * cache, made on the GPU from the GGUF's own blocks, in buffers of
     * their own. Where h3_dit_setup.c would refuse it, counted as SSD
     * streaming. plan_attention_cache 2 asks for =fused whatever the
     * environment says now; 1 and -1, for neither. */
    const char *gguf_int8 = params->plan_attention_cache == 2 ? "fused" :
        params->plan_attention_cache ? NULL :
        h3_option("H3_GGUF_INT8_STREAM");
    uint64_t gguf_int8_bytes =
        gguf_int8 && (!strcmp(gguf_int8, "two_stage") ||
                      !strcmp(gguf_int8, "fused")) &&
        params->ssd_streaming && !cached && !hyperflow_resident &&
        h3_device(ctx)->apple_gpu_family >= 10 &&
        !params->use_slower_bf16_mlp && !params->use_slower_bf16_qkv &&
        !params->use_slower_bf16_attention_output ?
        h3_gguf_int8_stream_bytes(ctx, ref2va, !strcmp(gguf_int8, "fused")) : 0;
    /* H3_COMFY_INT8_STREAM=1 with SSD streaming: a ComfyUI int8
     * checkpoint's int8 values stream through the same two slots as the
     * attention cache's, with its scales resident (0.01 GiB) - the cache's
     * DiT stage, measured equal. plan_attention_cache 3 asks for it
     * whatever the environment says. Where h3_dit_setup.c would refuse it
     * (also with a LoRA), counted as SSD streaming. */
    const char *comfy_asked = h3_option("H3_COMFY_INT8_STREAM");
    int comfy_int8 =
        (params->plan_attention_cache == 3 ||
         (!params->plan_attention_cache && comfy_asked &&
          !strcmp(comfy_asked, "1"))) &&
        params->ssd_streaming && !cached && !gguf_int8_bytes &&
        !hyperflow_resident && !params->lora_count &&
        h3_device(ctx)->apple_gpu_family >= 10 &&
        !params->use_slower_bf16_mlp && !params->use_slower_bf16_qkv &&
        !params->use_slower_bf16_attention_output &&
        h3_comfy_int8_stream_available(ctx->model_dir, ref2va);
    /* The DiT's blocks stream in int8: the attention cache or a stream. */
    int int8_blocks = cached || gguf_int8_bytes || comfy_int8;
    uint64_t resident = params->ssd_streaming || cached ? 0 :
        hyperflow_resident ? hyperflow_resident :
        h3_device(ctx)->apple_gpu_family >= 10 ? 18ull << 30 : 37ull << 30;
    /* As h3_video_vae.c picks its block linears (int8 where the GPU's
     * tensor units are in use), and as h3_generate decodes: the whole video
     * kept as F32 frames until it is written, or, with a decoder that is
     * kept or shows the denoise, a 17-frame chunk and its 5-frame overlap
     * at a time. */
    const char *nax = h3_option("H3_NAX");
    const char *vae_int8 = h3_option("H3_VAE_INT8");
    int decoder_int8 = h3_device(ctx)->apple_gpu_family >= 10 &&
        !(nax && !strcmp(nax, "0")) && !(vae_int8 && !strcmp(vae_int8, "0"));
    int decoded_frames = temporal.frame_count;
    if ((params->preview_denoise || h3_cache_target(ctx, H3_CACHE_DECODER)) &&
        decoded_frames > 17 + 5)
        decoded_frames = 17 + 5;
    double decoded_pixel_frames = (double)H3_VAE_SPATIAL_RATIO * latent_h *
        H3_VAE_SPATIAL_RATIO * latent_w * decoded_frames;
    /* A pi-H3 adapter with its pixel head gives the frames itself, as
     * h3_generate decides (H3_PI_H3_VAE=1 keeps the decoder): one token for
     * each 16-pixel cell of each latent step. */
    size_t pixel_head_tokens = 0;
    const char *head_off = h3_option("H3_PI_H3_VAE");
    /* A LoRA's factors stay on the GPU beside the blocks they patch
     * (h3_lora.h): 1.61 GiB measured for a 1.29 GiB file. Of a pi-H3
     * adapter's 2.04 GiB file only 0.44 GiB is that: 0.60 GiB is the pixel
     * head, read after the DiT (its stage has it), and 1.00 GiB the last
     * blocks' projections, which take the checkpoint's place - beside the
     * streamed blocks, resident in int8, with the attention cache or the
     * GGUF int8 stream; streamed themselves with SSD streaming; among the
     * resident blocks otherwise. */
    uint64_t lora_bytes = 0;
    for (size_t index = 0; index < params->lora_count; index++) {
        const char *path = params->loras[index].path;
        struct stat status;
        if (!path || stat(path, &status) != 0) continue;
        uint64_t factors = (uint64_t)status.st_size;
        h3_lora_info lora_info;
        if (h3_lora_inspect(path, &lora_info, detail, sizeof(detail))) {
            uint64_t apart = lora_info.pixel_head_bytes +
                             lora_info.replaced_bytes;
            factors = apart < factors ? factors - apart : 0;
            if (int8_blocks) lora_bytes += lora_info.replaced_values;
            if (lora_info.pi_h3 == H3_PI_H3_PIXELS &&
                !(head_off && *head_off && strcmp(head_off, "0")))
                pixel_head_tokens =
                    (size_t)temporal.video_t * latent_h * latent_w;
        }
        lora_bytes += (uint64_t)((double)factors * 1.3);
    }
    h3_plan_input input = {
        h3_device(ctx)->physical_memory,
        params->ssd_streaming && !gguf_int8_bytes && !comfy_int8,
        h3_plan_full_sdpa(ctx), prefetch_depth,
        resident + lora_bytes + gguf_int8_bytes,
        text_tokens, vision_tokens, layout.seq_len,
        generated_rows, reference_rows,
        visuals, visual_count,
        /* As h3_dit_setup.c picks the int8 kernels. */
        h3_device(ctx)->apple_gpu_family >= 10 &&
            (!params->ssd_streaming || gguf_int8_bytes || comfy_int8) &&
            !hyperflow_resident && !params->use_slower_bf16_mlp &&
            !params->use_slower_bf16_qkv &&
            !params->use_slower_bf16_attention_output,
        decoder_int8, decoded_pixel_frames, params->preview_denoise != 0,
        pixel_head_tokens, 0, 0, 0, 0};
    {
        /* A light text encoder: its own footprint, not the 32B's. */
        h3_text_projection_choice choice;
        char choice_error[256];
        if (h3_text_projection_choose(params, &choice, choice_error,
                                      sizeof(choice_error)) &&
            choice.projection && choice.encoder) {
            h3_component_info weights;
            char inventory_error[256];
            memset(&weights, 0, sizeof(weights));
            struct stat projection_stat;
            uint64_t projection_bytes =
                stat(choice.projection, &projection_stat) == 0 ?
                (uint64_t)projection_stat.st_size : 0;
            int qwen35 = h3_qwen35_is_model(choice.encoder);
            if (!h3_st_inventory_dir(choice.encoder, &weights, inventory_error,
                                     sizeof(inventory_error)))
                memset(&weights, 0, sizeof(weights));
            input.light_text_encoder_bytes = h3_plan_light_text_encoder_bytes(
                qwen35, weights.tensor_bytes, projection_bytes);
            input.light_text_encoder_qwen35 = qwen35;
        }
    }
    if (external) {
        /* No text encoder runs: the given rows, the engine's copy of them
         * and the conditioning cache's copy are what the text stage holds. */
        input.external_text = 1;
        input.external_text_bytes = (uint64_t)3 * text_tokens *
            ((uint64_t)H3_EXTERNAL_TEXT_WIDTH * sizeof(uint16_t) + 1);
    }
    if (adjust) {
        /* CodecOPSD: its factors beside the blocks, and the rows its masks
         * leave out - of the text encoder's sequence (the Qwen vision
         * tower still reads every patch) and of the DiT's (its reference
         * rows, and the text rows the text encoder no longer gives). */
        input.dit_resident_bytes += adjust->extra_resident_bytes;
        size_t text_dropped = adjust->text_dropped < input.text_tokens ?
            adjust->text_dropped : 0;
        size_t dit_dropped = adjust->dit_dropped <= input.dit_reference_tokens ?
            adjust->dit_dropped : 0;
        input.text_tokens -= text_dropped;
        input.dit_reference_tokens -= dit_dropped;
        input.dit_tokens -= dit_dropped + text_dropped;
    }
    h3_plan_compute(&input, plan);
    ok = 1;

done:
    h3_layout_free(&layout);
    h3_tokenizer_free(tokenizer);
    free(tokenizer_path);
    free(layout_references);
    free(presentations);
    free(timestamps);
    free(visions);
    free(visuals);
    return ok;
}
