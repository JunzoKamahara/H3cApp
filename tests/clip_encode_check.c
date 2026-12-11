/* Reference videos in 17-frame clips (docs/plans/CODECOPSD_SPEC.ja.md section 6,
 * T06): h3_video_vae_encode_clips on the first 5, 22, 56 and 124 frames of
 * a video must give 5n + 2 steps, the steps of a clip must equal that clip
 * encoded on its own, the last clip's two steps (its 5 frames filled up to
 * 17) must equal those 5 frames encoded alone, and the first clip must
 * equal the one-pass encode (h3_video_vae_encode) where both have seen the
 * same frames. Prints the largest differences and the time per encode;
 * H3_ENCODER_CLIP_TRACE=1 adds the footprint after each clip.
 *
 * usage: h3_clip_encode_check <model dir> <video> [width height]
 * Needs the released weights; not in `make test`. */
#include "h3_av_reader.h"
#include "h3_host.h"
#include "h3_video_encoder.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* Frames [first, first + count) of channel-major [3,frames,H,W] pixels. */
static float *slice(const float *pixels, int frames, size_t area, int first,
                    int count) {
    float *out = malloc((size_t)3 * count * area * sizeof(*out));
    if (!out) return NULL;
    for (int channel = 0; channel < 3; channel++)
        memcpy(out + (size_t)channel * count * area,
               pixels + ((size_t)channel * frames + first) * area,
               (size_t)count * area * sizeof(*out));
    return out;
}

/* Largest |a - b| over steps [a_first, a_first + steps) of a and
 * [b_first, ...) of b, both [24,T,h,w]. */
static double step_diff(const h3_video_latent *a, int a_first,
                        const h3_video_latent *b, int b_first, int steps) {
    size_t plane = (size_t)a->height * a->width;
    double largest = 0;
    for (int channel = 0; channel < 24; channel++)
        for (int step = 0; step < steps; step++) {
            const float *x = a->values + ((size_t)channel * a->time + a_first + step) * plane;
            const float *y = b->values + ((size_t)channel * b->time + b_first + step) * plane;
            for (size_t i = 0; i < plane; i++) {
                double d = fabs((double)x[i] - (double)y[i]);
                if (d > largest) largest = d;
            }
        }
    return largest;
}

static double step_rms(const h3_video_latent *a, int step) {
    size_t plane = (size_t)a->height * a->width;
    double sum = 0;
    for (int channel = 0; channel < 24; channel++) {
        const float *x = a->values + ((size_t)channel * a->time + step) * plane;
        for (size_t i = 0; i < plane; i++) sum += (double)x[i] * x[i];
    }
    return sqrt(sum / (24.0 * (double)plane));
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model dir> <video> [width height]\n", argv[0]);
        return 2;
    }
    int width = argc > 4 ? atoi(argv[3]) : 672;
    int height = argc > 4 ? atoi(argv[4]) : 384;
    char vae[4096];
    snprintf(vae, sizeof(vae), "%s/Ref2VA/video_vae/source", argv[1]);
    float *pixels = NULL;
    int frames = 0;
    char error[1024] = "";
    if (!h3_av_read_video_f32(argv[2], width, height, 124, &pixels, &frames,
                              error, sizeof(error))) {
        fprintf(stderr, "cannot read %s: %s\n", argv[2], error);
        return 1;
    }
    size_t area = (size_t)width * height;
    printf("%s: %d frames at %dx%d\n", argv[2], frames, width, height);
    int failures = 0;
    const int lengths[] = {5, 22, 56, 124};
    for (int n = 0; n < 4; n++) {
        int count = lengths[n];
        if (count > frames) break;
        float *part = slice(pixels, frames, area, 0, count);
        h3_video_latent clips, once;
        memset(&clips, 0, sizeof(clips));
        memset(&once, 0, sizeof(once));
        double t0 = now();
        int ok = part && h3_video_vae_encode_clips(vae, "h3_shaders.metal", part,
                     count, height, width, 0, NULL, NULL, &clips, error, sizeof(error));
        double t1 = now();
        ok = ok && h3_video_vae_encode(vae, "h3_shaders.metal", part, count,
                     height, width, NULL, NULL, &once, error, sizeof(error));
        double t2 = now();
        if (!ok) {
            fprintf(stderr, "encode of %d frames failed: %s\n", count, error);
            return 1;
        }
        int expected = h3_video_latent_t(count);
        int good = clips.time == expected;
        printf("%3d frames: clips %d steps (expected %d) %s in %.1f s; one pass "
               "%d steps in %.1f s\n", count, clips.time, expected,
               good ? "ok" : "WRONG", t1 - t0, once.time, t2 - t1);
        failures += !good;
        int first_clip = count < 17 ? clips.time : 5;
        double head = step_diff(&clips, 0, &once, 0, first_clip);
        printf("           first clip = one pass, steps 0-%d: max |d| %.3g\n",
               first_clip - 1, head);
        failures += head > 1e-3;
        if (count > 17) {
            /* Where the two grids part: the one pass's step 5 is frames
             * 17-20 with the history, the clips' is frame 17 alone. */
            printf("           step 5: clips rms %.3f, one pass rms %.3f, "
                   "max |d| %.3g\n", step_rms(&clips, 5), step_rms(&once, 5),
                   step_diff(&clips, 5, &once, 5, 1));
            /* Each clip on its own; the last (5 frames) unfilled. */
            for (int first = 17, step = 5; first < count; first += 17) {
                int length = count - first < 17 ? count - first : 17;
                float *alone_pixels = slice(pixels, frames, area, first, length);
                h3_video_latent alone;
                memset(&alone, 0, sizeof(alone));
                if (!alone_pixels || !h3_video_vae_encode(
                        vae, "h3_shaders.metal", alone_pixels, length, height,
                        width, NULL, NULL, &alone, error, sizeof(error))) {
                    fprintf(stderr, "clip at %d failed: %s\n", first, error);
                    return 1;
                }
                double d = step_diff(&clips, step, &alone, 0, alone.time);
                if (length < 17 || first == 17)
                    printf("           clip at frame %d (%d frames%s) = alone: "
                           "max |d| %.3g\n", first, length,
                           length < 17 ? ", filled to 17 in clips" : "", d);
                failures += d > 1e-3;
                step += alone.time;
                h3_video_latent_free(&alone);
                free(alone_pixels);
            }
        }
        h3_video_latent_free(&clips);
        h3_video_latent_free(&once);
        free(part);
    }
    free(pixels);
    printf("h3_clip_encode_check: %s\n", failures ? "FAILED" : "passed");
    return failures != 0;
}
