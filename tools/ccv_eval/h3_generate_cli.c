// Plain-C generation driver, mirroring native/H3Spike/Sources/H3Spike/main.swift
// closely enough to reproduce the same run, but without Swift/SwiftPM - built
// to sidestep a real, still-unexplained interaction between the Swift runtime
// and ccv's Metal shader JIT-compilation (see docs/plans/SPEEDUP_ROADMAP.md item 5):
// the exact same H3_ATTENTION_BACKEND=ccv_dense call that works from a plain
// C or Objective-C++ process fails with a garbled/corrupted-looking Metal
// shader compile error every time it is made from H3Spike (a Swift binary),
// even in the most minimal possible reproduction (no model loaded, called
// immediately after h3_gpu_create). Root cause not found after extensive
// isolation (ruled out: GPU memory pressure up to ~62GB in both few-large and
// many-small buffer patterns, buffer array size bugs, h3's own shader library
// being compiled first, thread races, matching -mmacosx-version-min, and
// merely linking libswiftXPC/libswiftCore without an actual Swift runtime).
// This tool lets real end-to-end generation-level validation proceed without
// waiting on that root cause.
//
// Build: see tools/ccv_eval/README.md (same CCV_DIR pattern as the Makefile).
// Usage: same env vars as H3Spike (H3SPIKE_SIZE/FRAMES/STEPS/SEED/...),
//   H3_ATTENTION_BACKEND=ccv_dense to select the experimental backend,
//   H3SPIKE_DUMP=<path> to also write raw packed RGB24 frames for PSNR
//   comparison against a baseline run, plus this repo's other H3_* env
//   vars (H3_ATTENTION_CACHE, H3_DUMP_ATTENTION_QKV, etc.) all work as-is
//   since this drives the exact same public h3.h API H3Spike does.
#include "h3.h"
#include "h3_codecopsd.h"
#include "h3_gpu.h"
#include "h3_host.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}
static double g_start;

static FILE *g_dump = NULL;
static int g_frames_received = 0;
static int g_previews_received = 0;

static int on_progress(const char *phase, int completed, int total, void *opaque) {
    (void)opaque;
    printf("[%7.2fs] [progress] %s %d/%d\n", now() - g_start, phase, completed, total);
    return 0;
}

static int on_frame(const h3_frame *frame, void *opaque) {
    (void)opaque;
    if (frame->denoise_step >= 0) {
        g_previews_received++;
        printf("[preview] denoise step %d/%d\n", frame->denoise_step + 1, frame->denoise_steps);
        return 0;
    }
    g_frames_received++;
    printf("[%7.2fs] [frame] %d/%d\n", now() - g_start, frame->frame_index + 1, frame->frame_count);
    if (g_dump && frame->rgb) {
        int row_bytes = frame->width * 3;
        for (int row = 0; row < frame->height; row++)
            fwrite(frame->rgb + (size_t)row * frame->stride, 1, (size_t)row_bytes, g_dump);
    }
    return 0;
}


/* CodecOPSD development harness (docs/plans/CODECOPSD_SPEC.ja.md, unit 1):
 * H3SPIKE_CODECOPSD=1 runs h3_generate_ex with CodecOPSD on; without
 * masks every reference row is kept (through the compaction path).
 * H3SPIKE_CODECOPSD_MASKS=<file>: one line per masked reference,
 * "<reference index, 0-based>: <0/1 characters>" (spaces ignored), the
 * characters in DiT row order (t, y, x). */
static h3_codecopsd_mask g_masks[H3_CODECOPSD_MAX_REFERENCES];
static size_t g_mask_count;

static int read_masks(const char *path) {
    FILE *file = fopen(path, "r");
    if (!file) { fprintf(stderr, "cannot open %s\n", path); return 0; }
    char *line = NULL;
    size_t capacity = 0;
    ssize_t length;
    while ((length = getline(&line, &capacity, file)) > 0) {
        char *colon = strchr(line, ':');
        if (!colon || line[0] == '#') continue;
        if (g_mask_count == H3_CODECOPSD_MAX_REFERENCES) break;
        uint8_t *keep = malloc((size_t)length);
        size_t count = 0;
        for (char *c = colon + 1; *c; c++)
            if (*c == '0' || *c == '1') keep[count++] = (uint8_t)(*c - '0');
        g_masks[g_mask_count++] = (h3_codecopsd_mask){
            (size_t)strtoul(line, NULL, 10), keep, count};
    }
    free(line);
    fclose(file);
    return 1;
}

static int env_int(const char *name, int fallback) {
    const char *v = getenv(name);
    return v && *v ? atoi(v) : fallback;
}

int main(int argc, char **argv) {
    g_start = now();
    setvbuf(stdout, NULL, _IOLBF, 0);

    const char *model_dir = argc > 1 ? argv[1] : NULL;
    char default_model_dir[1024];
    if (!model_dir) {
        snprintf(default_model_dir, sizeof(default_model_dir), "%s/models/MiniMax-H3",
                 getenv("HOME") ? getenv("HOME") : "");
        model_dir = default_model_dir;
    }
    const char *output_path = argc > 2 ? argv[2] : "/tmp/h3cli_output.mp4";
    const char *prompt = argc > 3 ? argv[3] : "A cat playing with a ball of yarn.";

    printf("== h3c-app plain-C generation CLI ==\n");
    printf("Model dir: %s\n", model_dir);

    /* Issue #19 P2-5: H3SPIKE_ENCODE_MEDIA=<video or image> encodes it
     * into latents (h3_av_latents_from_media) and writes them to the
     * output path as a latent file, without loading the model:
     * H3SPIKE_ENCODE_IMAGE=1 for an image, H3SPIKE_WIDTH/HEIGHT (or
     * H3SPIKE_SIZE), H3SPIKE_FRAMES (17k + 5), H3SPIKE_ENCODE_START in
     * seconds. */
    const char *encode_media = getenv("H3SPIKE_ENCODE_MEDIA");
    if (encode_media && *encode_media) {
        int size = env_int("H3SPIKE_SIZE", 256);
        int width = env_int("H3SPIKE_WIDTH", size);
        int height = env_int("H3SPIKE_HEIGHT", size);
        int frames = env_int("H3SPIKE_FRAMES", 22);
        double start = getenv("H3SPIKE_ENCODE_START") ? atof(getenv("H3SPIKE_ENCODE_START")) : 0;
        h3_av_latents latents;
        char error[512] = "";
        double began = now();
        /* H3SPIKE_ENCODE_CONTINUATION=1: the continuation latent of the
         * video's end instead (h3_continuation_latent_from_video, 22, 39
         * or 56 frames), for comparing the two. */
        if (env_int("H3SPIKE_ENCODE_CONTINUATION", 0)) {
            int ok = h3_continuation_latent_from_video(model_dir, encode_media, width,
                                                       height, frames, output_path,
                                                       error, sizeof(error));
            printf("Continuation latent of %s: %d frames at %dx%d, %.2f s%s%s\n",
                   encode_media, frames, width, height, now() - began,
                   ok ? "" : ": ", ok ? "" : error);
            return ok ? 0 : 1;
        }
        /* H3SPIKE_ENCODE_RGB=1: the file is raw RGB24 frames at the size
         * (h3_av_latents_encode, as the API's "frames" part), with
         * H3SPIKE_ENCODE_PCM=<F32 [2, samples] file> or silence. */
        int encoded;
        if (env_int("H3SPIKE_ENCODE_RGB", 0)) {
            size_t rgb_bytes = (size_t)frames * width * height * 3, pcm_bytes = 0;
            uint8_t *rgb = malloc(rgb_bytes);
            float *pcm = NULL;
            FILE *file = fopen(encode_media, "rb");
            int read_ok = rgb && file && fread(rgb, 1, rgb_bytes, file) == rgb_bytes;
            if (file) fclose(file);
            const char *pcm_path = getenv("H3SPIKE_ENCODE_PCM");
            if (read_ok && pcm_path && *pcm_path && (file = fopen(pcm_path, "rb"))) {
                fseek(file, 0, SEEK_END);
                pcm_bytes = (size_t)ftell(file);
                fseek(file, 0, SEEK_SET);
                pcm = malloc(pcm_bytes ? pcm_bytes : 1);
                read_ok = pcm && fread(pcm, 1, pcm_bytes, file) == pcm_bytes;
                fclose(file);
            }
            encoded = read_ok && h3_av_latents_encode(model_dir, rgb, frames, width, height, pcm,
                                                      (int)(pcm_bytes / 8), NULL, NULL, &latents,
                                                      error, sizeof(error));
            if (!read_ok) snprintf(error, sizeof(error), "cannot read the raw frames or sound");
            free(rgb);
            free(pcm);
        } else {
            encoded = h3_av_latents_from_media(model_dir, encode_media,
                                               env_int("H3SPIKE_ENCODE_IMAGE", 0), width,
                                               height, frames, start, NULL, NULL,
                                               &latents, error, sizeof(error));
        }
        if (!encoded) {
            fprintf(stderr, "encode failed: %s\n", error);
            return 1;
        }
        double took = now() - began;
        int written = h3_av_latents_write_file(&latents, output_path, error,
                                               sizeof(error));
        printf("Encoded %s: %d frames at %dx%d -> video [24,%d,%d,%d], audio "
               "[32,2,%d], sha256 %s, %.2f s%s%s\n", encode_media,
               latents.frames, latents.width, latents.height, latents.latent_t,
               latents.latent_h, latents.latent_w, latents.audio_t,
               latents.digest, took, written ? "" : "; not written: ",
               written ? "" : error);
        h3_av_latents_free(&latents);
        return written ? 0 : 1;
    }

    h3_ctx *ctx = h3_load_dir(model_dir);
    if (!ctx) { fprintf(stderr, "h3_load_dir returned NULL\n"); return 1; }

    const h3_device_info *device = h3_device(ctx);
    if (device) {
        printf("Device: %s (%s)\n", device->name, device->architecture);
        printf("  unified memory: %d, metal4: %d\n", device->unified_memory, device->metal4);
    }
    const h3_model_info *model = h3_model(ctx);
    if (model) {
        printf("FL2VA transformer: %llu bytes, %zu tensors\n",
               (unsigned long long)model->fl2va_transformer.bytes,
               model->fl2va_transformer.tensors);
    }

    if (!getenv("H3_ATTENTION_CACHE") && !getenv("H3SPIKE_SSD")) {
        char cache_path[1024];
        snprintf(cache_path, sizeof(cache_path), "%s/models/cache/dit_int8_v2.cache",
                 getenv("HOME") ? getenv("HOME") : "");
        setenv("H3_ATTENTION_CACHE", cache_path, 0);
    }

    const char *dump_path = getenv("H3SPIKE_DUMP");
    if (dump_path) g_dump = fopen(dump_path, "wb");

    h3_params params = H3_PARAMS_DEFAULT;
    params.output_path = output_path;
    int size = env_int("H3SPIKE_SIZE", 256);
    params.width = env_int("H3SPIKE_WIDTH", size);
    params.height = env_int("H3SPIKE_HEIGHT", size);
    params.first_frame = getenv("H3SPIKE_FIRST_FRAME");
    params.last_frame = getenv("H3SPIKE_LAST_FRAME");
    /* Forced audio (lip sync): H3SPIKE_FORCED_AUDIO=<file>, optional
     * H3SPIKE_FORCED_AUDIO_OFFSET=<seconds>. */
    params.forced_audio_path = getenv("H3SPIKE_FORCED_AUDIO");
    if (getenv("H3SPIKE_FORCED_AUDIO_OFFSET"))
        params.forced_audio_offset = atof(getenv("H3SPIKE_FORCED_AUDIO_OFFSET"));
    /* Clip continuation: H3SPIKE_SAVE_LATENT=<file> keeps this clip's
     * latents; H3SPIKE_CONTINUE_LATENT=<file> continues one (pinning
     * H3SPIKE_CONTINUE_FRAMES, default 22, and optionally
     * H3SPIKE_CONTINUE_AUDIO_FRAMES of sound). */
    params.save_latent_path = getenv("H3SPIKE_SAVE_LATENT");
    /* Issue #19 Phase 2: H3SPIKE_LATENT_ONLY=1 stops once the latents are in
     * H3SPIKE_SAVE_LATENT (no VAE, no output file). */
    params.latent_only = env_int("H3SPIKE_LATENT_ONLY", 0);
    params.continue_latent_path = getenv("H3SPIKE_CONTINUE_LATENT");
    params.continue_frames = env_int("H3SPIKE_CONTINUE_FRAMES", 22);
    params.continue_audio_frames = env_int("H3SPIKE_CONTINUE_AUDIO_FRAMES", 0);
    params.frames = env_int("H3SPIKE_FRAMES", 9);
    params.steps = env_int("H3SPIKE_STEPS", 4);
    params.seed = (uint64_t)env_int("H3SPIKE_SEED", 42);
    params.dit_layers = env_int("H3SPIKE_LAYERS", 50);
    params.ssd_streaming = getenv("H3SPIKE_SSD") && !strcmp(getenv("H3SPIKE_SSD"), "1");
    params.denoise_reuse = env_int("H3SPIKE_REUSE", 1);
    params.core_reuse = env_int("H3SPIKE_CORE_REUSE", 1);
    params.token_reduction = env_int("H3SPIKE_TOKEN_REDUCTION", 0);
    params.fast_attention = env_int("H3SPIKE_FAST_ATTENTION", 0);
    params.sparse_attention = env_int("H3SPIKE_SOL", 0);
    if (getenv("H3SPIKE_SOL_TAU"))
        params.sparse_attention_tau = (float)atof(getenv("H3SPIKE_SOL_TAU"));
    params.use_int8_row_fc2 = env_int("H3SPIKE_INT8_ROW_FC2", 0);
    /* Ref2VA with one reference image: H3SPIKE_REF_IMAGE=<file>. */
    h3_reference reference = {H3_REFERENCE_IMAGE, getenv("H3SPIKE_REF_IMAGE"),
                              NULL, 0};
    if (reference.path && *reference.path) {
        params.references = &reference;
        params.reference_count = 1;
    }
    /* Several references: H3SPIKE_REF_IMAGES=<file>;<file>;... in order;
     * "video:<file>" is a video, "video+audio:<file>" a video with its
     * own sound. */
    static h3_reference references[8];
    if (getenv("H3SPIKE_REF_IMAGES") && *getenv("H3SPIKE_REF_IMAGES")) {
        char *list = strdup(getenv("H3SPIKE_REF_IMAGES"));
        size_t count = 0;
        for (char *item = strtok(list, ";"); item && count < 8;
             item = strtok(NULL, ";")) {
            memset(&references[count], 0, sizeof(references[count]));
            references[count].kind = H3_REFERENCE_IMAGE;
            if (!strncmp(item, "video:", 6)) {
                references[count].kind = H3_REFERENCE_VIDEO;
                item += 6;
            } else if (!strncmp(item, "video+audio:", 12)) {
                references[count].kind = H3_REFERENCE_VIDEO;
                references[count].include_embedded_audio = 1;
                item += 12;
            }
            references[count++].path = item;   /* list is kept alive for the run */
        }
        params.references = references;
        params.reference_count = count;
    }
    /* One LoRA: H3SPIKE_LORA=<file>, H3SPIKE_LORA_STRENGTH (default 1);
     * H3SPIKE_SAMPLER=1 for the re-noise step rule, H3SPIKE_AUDIO_SHIFT. */
    h3_lora lora = {getenv("H3SPIKE_LORA"),
                    getenv("H3SPIKE_LORA_STRENGTH") ?
                        (float)atof(getenv("H3SPIKE_LORA_STRENGTH")) : 1.0f};
    if (lora.path && *lora.path) {
        params.loras = &lora;
        params.lora_count = 1;
    }
    /* Several: H3SPIKE_LORAS=<file>[@strength];<file>[@strength];... */
    static h3_lora loras[8];   /* H3_MAX_LORAS */
    if (getenv("H3SPIKE_LORAS") && *getenv("H3SPIKE_LORAS")) {
        char *list = strdup(getenv("H3SPIKE_LORAS"));
        size_t count = 0;
        for (char *item = strtok(list, ";"); item && count < 8;
             item = strtok(NULL, ";")) {
            char *at = strrchr(item, '@');
            loras[count].strength = 1.0f;
            if (at && at[1] && strspn(at + 1, "0123456789.-") == strlen(at + 1)) {
                loras[count].strength = (float)atof(at + 1);
                *at = '\0';
            }
            loras[count++].path = item;   /* list is kept alive for the run */
        }
        params.loras = loras;
        params.lora_count = count;
    }
    params.sampler = env_int("H3SPIKE_SAMPLER", params.sampler);
    /* Regeneration: H3SPIKE_INITIAL_LATENT=<.h3lt at this exact size/frames>
     * and H3SPIKE_SIGMAS=0.909375,0.857143,0.666667,0 (steps + 1 values;
     * H3SPIKE_STEPS is set from the list). */
    params.initial_latent_path = getenv("H3SPIKE_INITIAL_LATENT");
    static float sigmas[H3_MAX_STEPS + 1];
    if (getenv("H3SPIKE_SIGMAS") && *getenv("H3SPIKE_SIGMAS")) {
        char *list = strdup(getenv("H3SPIKE_SIGMAS"));
        int count = 0;
        for (char *item = strtok(list, ", "); item && count <= H3_MAX_STEPS;
             item = strtok(NULL, ", "))
            sigmas[count++] = (float)atof(item);
        free(list);
        params.video_sigmas = sigmas;
        params.video_sigma_count = count;
        params.steps = count - 1;
    }
    /* H3SPIKE_DENOISE=0.6 with H3SPIKE_INITIAL_LATENT: ComfyUI's denoise
     * (the last H3SPIKE_STEPS of floor(steps / denoise) steps). */
    if (getenv("H3SPIKE_DENOISE"))
        params.denoise = (float)atof(getenv("H3SPIKE_DENOISE"));
    if (getenv("H3SPIKE_AUDIO_SHIFT"))
        params.audio_sigma_shift = (float)atof(getenv("H3SPIKE_AUDIO_SHIFT"));
    /* H3SPIKE_REF_IMAGE_SIZE=max: pictures up to a 2048 short edge. */
    params.reference_image_size = getenv("H3SPIKE_REF_IMAGE_SIZE") &&
        !strcmp(getenv("H3SPIKE_REF_IMAGE_SIZE"), "max") ?
        H3_REFERENCE_IMAGE_MAX : H3_REFERENCE_IMAGE_MATCH;
    params.on_progress = on_progress;
    params.on_frame = on_frame;
    params.callback_opaque = NULL;

    printf("Generating %dx%d, %d frames, %d steps...\n", params.width, params.height,
           params.frames, params.steps);
    h3_codecopsd_config codec = {sizeof(codec), H3_CODECOPSD_PROFILE_VERSION,
                                 0.0f, NULL, 0, NULL, 0, 0};
    /* H3SPIKE_CODECOPSD_LORA=<adapter>, H3SPIKE_CODECOPSD_STRENGTH (1). */
    codec.adapter_path = getenv("H3SPIKE_CODECOPSD_LORA");
    if (codec.adapter_path && *codec.adapter_path)
        codec.strength = getenv("H3SPIKE_CODECOPSD_STRENGTH") ?
            (float)atof(getenv("H3SPIKE_CODECOPSD_STRENGTH")) : 1.0f;
    h3_codecopsd_stats codec_stats;
    memset(&codec_stats, 0, sizeof(codec_stats));
    codec_stats.struct_size = sizeof(codec_stats);
    int codecopsd = env_int("H3SPIKE_CODECOPSD", 0);
    /* H3SPIKE_CODECOPSD_MASK=v1|v2: native picture masks;
     * H3SPIKE_CODECOPSD_VLM=1: the text encoder reads only their tokens. */
    const char *mask_method = getenv("H3SPIKE_CODECOPSD_MASK");
    codec.mask_method = !mask_method ? 0 : !strcmp(mask_method, "v2") ? 2u :
                        !strcmp(mask_method, "v1") ? 1u : 0u;
    codec.prune_text_encoder = (uint32_t)env_int("H3SPIKE_CODECOPSD_VLM", 0);
    if (codecopsd && getenv("H3SPIKE_CODECOPSD_MASKS")) {
        if (!read_masks(getenv("H3SPIKE_CODECOPSD_MASKS"))) return 1;
        codec.masks = g_masks;
        codec.mask_count = g_mask_count;
    }
    /* H3SPIKE_TEXT_ROWS=<file.safetensors>: external text rows (Issue #19)
     * in place of the prompt and the text encoder, read strictly as H3cApp's
     * API reads them (h3_text_rows_parse). The prompt argument is then not
     * used. */
    h3_text_rows external_rows;
    memset(&external_rows, 0, sizeof(external_rows));
    const char *text_rows_path = getenv("H3SPIKE_TEXT_ROWS");
    if (text_rows_path && *text_rows_path) {
        FILE *file = fopen(text_rows_path, "rb");
        long length = -1;
        unsigned char *bytes = NULL;
        if (file && fseek(file, 0, SEEK_END) == 0) length = ftell(file);
        if (file && length >= 0 && fseek(file, 0, SEEK_SET) == 0)
            bytes = malloc(length ? (size_t)length : 1);
        int read_ok = bytes && fread(bytes, 1, (size_t)length, file) ==
                                   (size_t)length;
        if (file) fclose(file);
        char error[512] = "";
        if (!read_ok || !h3_text_rows_parse(bytes, (size_t)length,
                                            &external_rows, error,
                                            sizeof(error))) {
            fprintf(stderr, "H3SPIKE_TEXT_ROWS %s: %s\n", text_rows_path,
                    read_ok ? error : "cannot read the file");
            free(bytes);
            return 1;
        }
        free(bytes);
        params.external_text_values = external_rows.values;
        params.external_text_tags = external_rows.tags;
        params.external_text_rows = external_rows.rows;
        params.external_text_source = external_rows.source;
        prompt = "";
        printf("External text rows: %zu rows, %s, sha256 %s\n",
               external_rows.rows, external_rows.source, external_rows.digest);
    }
    /* Issue #19 Phase 2: H3SPIKE_DECODE_LATENT=<file> decodes the latents
     * of a file save_latent_path wrote (h3_decode_latents) instead of
     * generating: H3SPIKE_FRAMES defaults to its frame count, the size
     * settings must give its latent grid. */
    float *decode_video = NULL, *decode_audio = NULL;
    const char *decode_path = getenv("H3SPIKE_DECODE_LATENT");
    if (decode_path && *decode_path) {
        int32_t header[9];
        FILE *file = fopen(decode_path, "rb");
        int ok = file && fread(header, sizeof(header), 1, file) == 1 &&
                 header[0] == 0x544c3348 && header[1] == 1 &&
                 header[2] == 24 && header[6] == 32 && header[3] > 0 &&
                 header[4] > 0 && header[5] > 0 && header[7] > 0;
        size_t video_count = ok ? (size_t)24 * header[3] * header[4] *
                                      header[5] : 0;
        size_t audio_count = ok ? (size_t)64 * header[7] : 0;
        if (ok) {
            decode_video = malloc(video_count * sizeof(float));
            decode_audio = malloc(audio_count * sizeof(float));
            ok = decode_video && decode_audio &&
                 fread(decode_video, sizeof(float), video_count, file) ==
                     video_count &&
                 fread(decode_audio, sizeof(float), audio_count, file) ==
                     audio_count;
        }
        if (file) fclose(file);
        if (!ok) {
            fprintf(stderr, "H3SPIKE_DECODE_LATENT %s: not a readable H3 "
                    "latent file\n", decode_path);
            return 1;
        }
        if (!getenv("H3SPIKE_FRAMES")) params.frames = header[8];
        printf("Decoding latents: %d frames, latent %dx%dx%d, audio %d\n",
               header[8], header[3], header[4], header[5], header[7]);
    }
    h3_result *result = decode_video
        ? h3_decode_latents(ctx, &params, decode_video, decode_audio)
        : codecopsd
        ? h3_generate_ex(ctx, prompt, &params, &codec, &codec_stats)
        : h3_generate(ctx, prompt, &params);
    free(decode_video);
    free(decode_audio);
    if (result && codecopsd) {
        printf("CodecOPSD: DiT %zu -> %zu rows, text %zu -> %zu rows\n",
               codec_stats.dit_sequence_before, codec_stats.dit_sequence_after,
               codec_stats.text_rows_before, codec_stats.text_rows_after);
        for (size_t i = 0; i < codec_stats.reference_count; i++)
            printf("CodecOPSD: reference %zu keeps %zu of %zu\n",
                   codec_stats.references[i].reference_index + 1,
                   codec_stats.references[i].dit_kept,
                   codec_stats.references[i].dit_total);
    }
    if (!result) {
        fprintf(stderr, "h3_generate failed: %s\n", h3_last_error(ctx));
        h3_free(ctx);
        return 1;
    }
    printf("Done in %.1fs\n", now() - g_start);
    printf("Result: %d frames @ %dfps, seed=%llu\n", result->frames, result->fps,
           (unsigned long long)result->seed);
    printf("Attention: %llu ccv calls (%llu direct)\n",
           (unsigned long long)result->ccv_attention_calls,
           (unsigned long long)result->ccv_attention_direct_calls);
    printf("Frames delivered via on_frame: %d, previews: %d\n", g_frames_received,
           g_previews_received);
    if (getenv("H3_ATTENTION_BACKEND"))
        printf("ccv attention dispatch count: %llu\n",
               (unsigned long long)h3_gpu_ccv_attention_dispatch_count());
    printf("Output written to: %s\n", output_path);
    h3_result_free(result);
    h3_text_rows_free(&external_rows);
    if (g_dump) fclose(g_dump);
    h3_free(ctx);
    return 0;
}
