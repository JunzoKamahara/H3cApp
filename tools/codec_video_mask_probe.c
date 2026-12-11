/* CodecOPSD masks of a reference video (docs/plans/CODECOPSD_SPEC.ja.md §4.2):
 *   h3_codec_video_mask_probe <video> [width height [frames]]
 * Reads the video at width x height (default 672 x 384), at most `frames`
 * (default 124, trimmed to 17n + 5 as h3_generate does); prints the time,
 * the share the thresholds keep, the kept tokens per token frame and the
 * masks of the token frames around each clip's start ('#' kept). */
#include "h3_av_reader.h"
#include "h3_codec_layout.h"
#include "h3_codec_mask.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <video> [width height [frames]]\n", argv[0]);
        return 2;
    }
    int width = argc > 3 ? atoi(argv[2]) : 672, height = argc > 3 ? atoi(argv[3]) : 384;
    int most = argc > 4 ? atoi(argv[4]) : 124;
    float *pixels = NULL;
    int frames = 0;
    char error[512];
    if (!h3_av_read_video_f32(argv[1], width, height, most, &pixels, &frames,
                              error, sizeof(error))) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    h3_codec_mask_profile profile = h3_codec_mask_default(H3_CODEC_MASK_NATIVE_V1);
    size_t tokens = h3_codec_mask_video_tokens(frames, width, height);
    int tw = (width + 31) / 32, th = (height + 31) / 32;
    size_t plane = (size_t)tw * th, groups = tokens / plane;
    uint8_t *keep = malloc(tokens);
    float *residual = malloc(tokens * sizeof(*residual));
    float *motion = malloc(tokens * sizeof(*motion));
    int starts[512];
    h3_codec_frame_groups(frames, starts, 512);
    double t0 = now();
    if (!keep || !residual || !motion ||
        !h3_codec_mask_video(pixels, frames, width, height, &profile, keep, NULL,
                             residual, motion)) {
        fprintf(stderr, "cannot analyse\n");
        return 1;
    }
    double seconds = now() - t0;
    size_t kept = 0, by_threshold = 0;
    double motion_threshold = profile.video_motion *
        sqrt((double)height * width / (480.0 * 640.0));
    for (size_t t = 0; t < tokens; t++) {
        kept += keep[t];
        by_threshold += motion[t] >= motion_threshold || residual[t] > profile.video_residual;
    }
    printf("%s: %d frames at %dx%d, %zu token frames x %d x %d = %zu tokens, %.2f s\n",
           argv[1], frames, width, height, groups, th, tw, tokens, seconds);
    printf("thresholds (residual > %.2f or motion >= %.2f px) keep %zu (%.1f%%); "
           "kept %zu (%.1f%%)\n", profile.video_residual, motion_threshold,
           by_threshold, 100.0 * (double)by_threshold / (double)tokens, kept,
           100.0 * (double)kept / (double)tokens);
    printf("kept per token frame (first frame):");
    for (size_t g = 0; g < groups; g++) {
        size_t n = 0;
        for (size_t t = 0; t < plane; t++) n += keep[g * plane + t];
        printf("%s%zu(%d)", g % 10 ? " " : "\n  ", n, starts[g]);
    }
    printf("\n");
    for (size_t g = 0; g < groups; g++) {
        int first = starts[g];
        if (!(g < 2 || (first % 17 == 0 && first) || (first % 17 == 1 && first > 1) ||
              (argc > 5 && atoi(argv[5]) == first))) continue;
        printf("token frame %zu (frames %d-%d):\n", g, first,
               g + 1 < groups ? starts[g + 1] - 1 : frames - 1);
        for (int y = 0; y < th; y++) {
            printf("  ");
            for (int x = 0; x < tw; x++)
                putchar(keep[g * plane + (size_t)y * tw + x] ? '#' : '.');
            printf("\n");
        }
    }
    free(keep); free(residual); free(motion); free(pixels);
    return 0;
}
