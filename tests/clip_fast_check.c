/* Reference videos in 17-frame clips with the encoder's 2D-convolution
 * form (h3_video_vae_encode_fast's arithmetic) against
 * Conv3d: the time of each and, per latent step, the largest difference
 * and the RMS difference relative to the RMS of the latent.
 *
 * usage: h3_clip_fast_check <model dir> <video> [width height [frames]]
 * Needs the released weights; not in `make test`. */
#include "h3_av_reader.h"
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

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model dir> <video> [width height [frames]]\n", argv[0]);
        return 2;
    }
    int width = argc > 4 ? atoi(argv[3]) : 672, height = argc > 4 ? atoi(argv[4]) : 384;
    int most = argc > 5 ? atoi(argv[5]) : 124;
    char vae[4096];
    snprintf(vae, sizeof(vae), "%s/Ref2VA/video_vae/source", argv[1]);
    float *pixels = NULL;
    int frames = 0;
    char error[1024] = "";
    if (!h3_av_read_video_f32(argv[2], width, height, most, &pixels, &frames,
                              error, sizeof(error))) {
        fprintf(stderr, "cannot read %s: %s\n", argv[2], error);
        return 1;
    }
    h3_video_latent exact, fast;
    memset(&exact, 0, sizeof(exact));
    memset(&fast, 0, sizeof(fast));
    double t0 = now();
    int ok = h3_video_vae_encode_clips(vae, "h3_shaders.metal", pixels, frames,
                                       height, width, 0, NULL, NULL, &exact,
                                       error, sizeof(error));
    double t1 = now();
    ok = ok && h3_video_vae_encode_clips(vae, "h3_shaders.metal", pixels, frames,
                                         height, width, 1, NULL, NULL, &fast,
                                         error, sizeof(error));
    double t2 = now();
    if (!ok || exact.time != fast.time) {
        fprintf(stderr, "encode failed: %s\n", error);
        return 1;
    }
    printf("%s: %d frames at %dx%d, %d steps; Conv3d %.1f s, 2D %.1f s (x%.2f)\n",
           argv[2], frames, width, height, exact.time, t1 - t0, t2 - t1,
           (t1 - t0) / (t2 - t1));
    size_t plane = (size_t)exact.height * exact.width;
    double worst = 0, all_d = 0, all_v = 0;
    for (int step = 0; step < exact.time; step++) {
        double largest = 0, d2 = 0, v2 = 0;
        for (int c = 0; c < 24; c++) {
            const float *x = exact.values + ((size_t)c * exact.time + step) * plane;
            const float *y = fast.values + ((size_t)c * exact.time + step) * plane;
            for (size_t i = 0; i < plane; i++) {
                double d = (double)x[i] - (double)y[i];
                if (fabs(d) > largest) largest = fabs(d);
                d2 += d * d;
                v2 += (double)x[i] * x[i];
            }
        }
        all_d += d2;
        all_v += v2;
        if (largest > worst) worst = largest;
        printf("  step %2d: max |d| %.3g, rms d / rms %.3g\n", step, largest, sqrt(d2 / v2));
    }
    printf("all steps: max |d| %.3g, rms d / rms %.3g\n", worst, sqrt(all_d / all_v));
    h3_video_latent_free(&exact);
    h3_video_latent_free(&fast);
    free(pixels);
    return 0;
}
