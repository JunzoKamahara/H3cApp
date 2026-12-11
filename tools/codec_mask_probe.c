/* CodecOPSD picture masks of image files (docs/plans/CODECOPSD_SPEC.ja.md §4):
 *   h3_codec_mask_probe <v1|v2> <qp> <threshold> <width> <height> <image>...
 * Each image is read at width x height (stretched, as h3_generate reads a
 * reference at its canvas); prints the kept share of the DiT and text
 * encoder masks, the median signal and the DiT mask ('#' kept). */
#include "h3_av_reader.h"
#include "h3_codec_mask.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int compare(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s <v1|v2> <qp> <threshold> <width> <height> <image>...\n", argv[0]);
        return 2;
    }
    h3_codec_mask_profile profile = h3_codec_mask_default(
        strcmp(argv[1], "v1") ? H3_CODEC_MASK_NATIVE_V2 : H3_CODEC_MASK_NATIVE_V1);
    profile.qp = atoi(argv[2]);
    profile.threshold = (float)atof(argv[3]);
    int width = atoi(argv[4]), height = atoi(argv[5]);
    int tw = (width + 31) / 32, th = (height + 31) / 32, tokens = tw * th;
    for (int i = 6; i < argc; i++) {
        float *pixels = NULL;
        char error[512];
        if (!h3_av_read_image_f32(argv[i], width, height, H3_IMAGE_FIT_STRETCH,
                                  &pixels, error, sizeof(error))) {
            fprintf(stderr, "%s: %s\n", argv[i], error);
            return 1;
        }
        uint8_t *dit = malloc((size_t)tokens), *vlm = malloc((size_t)tokens);
        float *signal = malloc(sizeof(float) * (size_t)tokens);
        if (!h3_codec_mask_picture(pixels, width, height, &profile, dit, vlm, signal)) return 1;
        int kept = 0, vkept = 0;
        for (int t = 0; t < tokens; t++) { kept += dit[t]; vkept += vlm[t]; }
        qsort(signal, (size_t)tokens, sizeof(float), compare);
        printf("%s %s qp %d thr %.2f %dx%d: DiT keeps %d/%d (%.0f%%), text encoder %d (%.0f%%), signal median %.2f p90 %.2f\n",
               argv[i], h3_codec_mask_name(profile.method), profile.qp,
               (double)profile.threshold, width, height, kept, tokens,
               100.0 * kept / tokens, vkept, 100.0 * vkept / tokens,
               (double)signal[tokens / 2], (double)signal[tokens * 9 / 10]);
        if (getenv("PROBE_OUT")) {   /* the DiT mask as '0'/'1' rows */
            FILE *out = fopen(getenv("PROBE_OUT"), "w");
            for (int y = 0; out && y < th; y++) {
                for (int x = 0; x < tw; x++) fputc('0' + dit[y * tw + x], out);
                fputc('\n', out);
            }
            if (out) fclose(out);
        }
        if (getenv("PROBE_MAP"))
            for (int y = 0; y < th; y++) {
                for (int x = 0; x < tw; x++) putchar(dit[y * tw + x] ? '#' : vlm[y * tw + x] ? '+' : '.');
                putchar('\n');
            }
        free(pixels); free(dit); free(vlm); free(signal);
    }
    return 0;
}
