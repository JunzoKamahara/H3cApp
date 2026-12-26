/* Latents from pictures and sound (POST /api/encode/video, Issue #19 P2-5):
 * the model's video and audio VAEs, in the layout ComfyUI's MiniMax H3 VAEs
 * encode in, into h3_av_latents. */
#include "h3_private.h"
#include "h3_metal.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { H3_ENCODE_CLIP = H3_VIDEO_ENCODER_CLIP_FRAMES };
/* Clips given to one encoder call. Each clip starts from a fresh causal
 * history, so the result does not depend on how they are grouped; one clip
 * a call lets progress and cancelling come every 17 frames (a call cannot
 * be stopped, and 20 clips at 672x384 take six minutes) and keeps one
 * clip's F32 pixels (at most 210 MB at 1344x768) in memory. */
enum { H3_ENCODE_CLIPS_PER_CALL = 1 };

static double now(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (double)time.tv_sec + (double)time.tv_nsec * 1e-9;
}

static int fail(char *error, size_t error_size, const char *format, ...)
    __attribute__((format(printf, 3, 4)));
static int fail(char *error, size_t error_size, const char *format, ...) {
    if (error && error_size) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, error_size, format, args);
        va_end(args);
    }
    return 0;
}

static int h3_encode_check(int frame_count, int width, int height,
                           char *error, size_t error_size) {
    if (frame_count < 22 || frame_count > 362 ||
        h3_align_frame_count(frame_count) != frame_count)
        return fail(error, error_size, "%d frames: latents need 17k + 5 frames, "
                    "from 22 to 362", frame_count);
    if (width < 32 || height < 32 || width % H3_CANVAS_MULTIPLE ||
        height % H3_CANVAS_MULTIPLE || (int64_t)width * height > H3_MAX_PIXELS)
        return fail(error, error_size, "%dx%d: width and height must be "
                    "multiples of 32 within the released 768*1344 canvas",
                    width, height);
    return 1;
}

int h3_audio_latent_of_wave(const char *audio_vae_path, const float *pcm,
                            int samples, int audio_t, float **values,
                            char *error, size_t error_size) {
    *values = NULL;
    if (!audio_vae_path || audio_t < 1 || (pcm && samples < 0))
        return fail(error, error_size, "invalid sound encoding arguments");
    /* The sound as one stretch of exactly audio_t steps: cut, or padded
     * with silence. */
    const int wave_samples = audio_t * 800;
    float *wave = calloc((size_t)2 * wave_samples, sizeof(*wave));
    if (!wave) return fail(error, error_size, "out of memory for the sound");
    if (pcm) {
        int take = samples < wave_samples ? samples : wave_samples;
        for (int channel = 0; channel < 2; channel++)
            memcpy(wave + (size_t)channel * wave_samples,
                   pcm + (size_t)channel * samples, (size_t)take * sizeof(*wave));
    }
    h3_audio_latent sound;
    memset(&sound, 0, sizeof(sound));
    void *pool = h3_autorelease_push();
    int heard = h3_audio_vae_encode(audio_vae_path, "h3_shaders.metal", wave,
                                    wave_samples, NULL, NULL, &sound, error,
                                    error_size);
    h3_autorelease_pop(pool);
    free(wave);
    if (heard && (sound.channels != 32 || sound.stereo != 2 || sound.length != audio_t)) {
        fail(error, error_size, "the audio VAE gave [%d, %d, %d], not [32, 2, %d]",
             sound.channels, sound.stereo, sound.length, audio_t);
        heard = 0;
    }
    if (heard) {
        *values = sound.values;
        sound.values = NULL;
    }
    h3_audio_latent_free(&sound);
    return heard;
}

int h3_av_latents_encode(const char *model_dir, const uint8_t *frames,
                         int frame_count, int width, int height,
                         const float *pcm, int samples,
                         h3_encode_progress progress, void *opaque,
                         h3_av_latents *latents, char *error,
                         size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (latents) memset(latents, 0, sizeof(*latents));
    if (!model_dir || !frames || !latents || (pcm && samples < 0))
        return fail(error, error_size, "invalid encode arguments");
    if (!h3_encode_check(frame_count, width, height, error, error_size))
        return 0;
    const h3_temporal_shape temporal = h3_temporal(frame_count);
    int latent_w, latent_h;
    h3_latent_canvas(width, height, &latent_w, &latent_h);
    const int steps = temporal.video_t, audio_t = temporal.audio_t;
    const size_t area = (size_t)width * height;
    const size_t plane = (size_t)latent_w * latent_h;
    const int clips = (frame_count + H3_ENCODE_CLIP - 1) / H3_ENCODE_CLIP;
    size_t clip_bytes = (size_t)3 * H3_ENCODE_CLIP * area * sizeof(float);
    const int clips_per_call = H3_ENCODE_CLIPS_PER_CALL;
    const int calls = (clips + clips_per_call - 1) / clips_per_call;
    const int total = calls + 1;   /* the video calls and the sound */
    const int fast = h3_reference_video_fast();

    char *vae_path = h3_path(model_dir, "FL2VA/video_vae/source");
    char *audio_vae_path = h3_path(model_dir, "FL2VA/audio_vae");
    float *pixels = NULL, *video = NULL, *audio = NULL;
    int ok = 0;
    if (!vae_path || !audio_vae_path) {
        fail(error, error_size, "out of memory resolving model paths");
        goto done;
    }
    video = malloc((size_t)24 * steps * plane * sizeof(*video));
    pixels = malloc((size_t)clips_per_call * clip_bytes);
    if (!video || !pixels) {
        fail(error, error_size, "out of memory encoding the video");
        goto done;
    }
    const double began = now();
    for (int call = 0, step = 0; call < calls; call++) {
        if (progress && progress(call, total, opaque)) {
            fail(error, error_size, "encoding cancelled");
            goto done;
        }
        int first = call * clips_per_call * H3_ENCODE_CLIP;
        int count = clips_per_call * H3_ENCODE_CLIP;
        if (count > frame_count - first) count = frame_count - first;
        const float scale = 1.0f / 255.0f;
        for (int time = 0; time < count; time++) {
            const uint8_t *source = frames + (size_t)(first + time) * area * 3;
            for (int channel = 0; channel < 3; channel++) {
                float *dest = pixels + ((size_t)channel * count + time) * area;
                for (size_t pixel = 0; pixel < area; pixel++)
                    dest[pixel] = (float)source[pixel * 3 + channel] * scale;
            }
        }
        h3_video_latent latent;
        memset(&latent, 0, sizeof(latent));
        void *pool = h3_autorelease_push();
        int encoded = h3_video_vae_encode_clips(vae_path, "h3_shaders.metal",
                                                pixels, count, height, width,
                                                fast, NULL, NULL, &latent,
                                                error, error_size);
        h3_autorelease_pop(pool);
        if (!encoded) {
            h3_video_latent_free(&latent);
            goto done;
        }
        int call_steps = h3_reference_video_latent_t(count, 1);
        if (latent.time != call_steps || latent.height != latent_h ||
            latent.width != latent_w || step + call_steps > steps) {
            h3_video_latent_free(&latent);
            fail(error, error_size, "the video VAE gave an unexpected latent shape");
            goto done;
        }
        for (int channel = 0; channel < 24; channel++)
            memcpy(video + ((size_t)channel * steps + step) * plane,
                   latent.values + (size_t)channel * call_steps * plane,
                   (size_t)call_steps * plane * sizeof(*video));
        h3_video_latent_free(&latent);
        step += call_steps;
        if (call == calls - 1 && step != steps) {
            fail(error, error_size, "the video VAE gave %d steps, not %d", step, steps);
            goto done;
        }
    }
    free(pixels);
    pixels = NULL;
    const double video_done = now();

    if (progress && progress(calls, total, opaque)) {
        fail(error, error_size, "encoding cancelled");
        goto done;
    }
    if (!h3_audio_latent_of_wave(audio_vae_path, pcm, samples, audio_t, &audio,
                                 error, error_size))
        goto done;
    latents->video = video;
    latents->audio = audio;
    video = audio = NULL;
    latents->latent_t = steps;
    latents->latent_h = latent_h;
    latents->latent_w = latent_w;
    latents->audio_t = audio_t;
    latents->frames = frame_count;
    latents->width = width;
    latents->height = height;
    if (!h3_av_latents_digest(latents, latents->digest)) {
        h3_av_latents_free(latents);
        fail(error, error_size, "cannot work out the latents' digest");
        goto done;
    }
    fprintf(stderr, "h3: encoded %d frames at %dx%d (%d encoder call%s, %s): "
            "video %.2f s, sound %.2f s\n", frame_count, width, height, calls,
            calls == 1 ? "" : "s", fast ? "2D form" : "Conv3d",
            video_done - began, now() - video_done);
    if (progress) progress(total, total, opaque);
    ok = 1;
done:
    free(audio); free(video); free(pixels);
    free(vae_path); free(audio_vae_path);
    return ok;
}

int h3_av_latents_from_media(const char *model_dir, const char *path,
                             int is_image, int width, int height,
                             int frame_count, double start_seconds,
                             h3_encode_progress progress, void *opaque,
                             h3_av_latents *latents, char *error,
                             size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (latents) memset(latents, 0, sizeof(*latents));
    if (!model_dir || !path || !latents || !isfinite(start_seconds) ||
        start_seconds < 0)
        return fail(error, error_size, "invalid encode arguments");
    if (!h3_encode_check(frame_count, width, height, error, error_size))
        return 0;
    const size_t frame_bytes = (size_t)width * height * 3;
    uint8_t *rgb = NULL;
    float *pcm = NULL;
    int samples = 0;
    if (is_image) {
        float *still = NULL;
        if (!h3_av_read_image_f32(path, width, height, H3_IMAGE_FIT_COVER,
                                  &still, error, error_size))
            return 0;
        rgb = malloc((size_t)frame_count * frame_bytes);
        if (!rgb) {
            free(still);
            return fail(error, error_size, "out of memory for the still");
        }
        const size_t area = (size_t)width * height;
        for (size_t pixel = 0; pixel < area; pixel++)
            for (int channel = 0; channel < 3; channel++) {
                float value = still[(size_t)channel * area + pixel] * 255.0f;
                rgb[pixel * 3 + channel] = (uint8_t)lrintf(
                    value < 0 ? 0 : value > 255 ? 255 : value);
            }
        free(still);
        for (int time = 1; time < frame_count; time++)
            memcpy(rgb + (size_t)time * frame_bytes, rgb, frame_bytes);
    } else {
        double first = 0;
        if (!h3_av_read_video_span_rgb24(path, width, height, start_seconds,
                                         frame_count, &rgb, &first, error,
                                         error_size))
            return 0;
        samples = h3_temporal(frame_count).audio_t * 800;
        char reason[512];
        if (!h3_av_read_audio_range_f32(path, first, samples, &pcm, reason,
                                        sizeof(reason))) {
            fprintf(stderr, "h3: encoding the video without its sound (%s)\n", reason);
            pcm = NULL;
            samples = 0;
        }
    }
    int ok = h3_av_latents_encode(model_dir, rgb, frame_count, width, height,
                                  pcm, samples, progress, opaque, latents,
                                  error, error_size);
    free(rgb);
    free(pcm);
    return ok;
}

int h3_media_probe(const char *path, int *width, int *height,
                   int *video_frames, char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!path || !width || !height || !video_frames)
        return fail(error, error_size, "invalid probe arguments");
    *video_frames = 0;
    if (!h3_av_visual_size(path, width, height, error, error_size)) return 0;
    int frames = 0;
    char reason[256];
    if (h3_av_video_frame_count(path, &frames, reason, sizeof(reason)) && frames > 0)
        *video_frames = frames;
    return 1;
}
