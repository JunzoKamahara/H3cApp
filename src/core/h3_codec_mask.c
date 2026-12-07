#include "h3_codec_mask.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { TOKEN = 32, BLOCK = 4 };

h3_codec_mask_profile h3_codec_mask_default(h3_codec_mask_method method) {
    h3_codec_mask_profile profile = {method, 1.5f, 0.25f, 32};
    return profile;
}

const char *h3_codec_mask_name(h3_codec_mask_method method) {
    switch (method) {
    case H3_CODEC_MASK_NATIVE_V1: return "native-v1";
    case H3_CODEC_MASK_NATIVE_V2: return "native-v2";
    }
    return "unknown";
}

uint8_t h3_codec_to_u8(float value) {
    if (!(value > 0.0f)) return 0;        /* NaN too */
    if (value >= 1.0f) return 255;
    return (uint8_t)rintf(value * 255.0f);  /* default mode: nearest even */
}

/* H.264 4 x 4 forward core transform (rows, then columns). */
static void forward4(const int in[16], int out[16]) {
    int tmp[16];
    for (int i = 0; i < 4; i++) {
        const int *x = in + 4 * i;
        int s0 = x[0] + x[3], s1 = x[1] + x[2], d0 = x[0] - x[3], d1 = x[1] - x[2];
        tmp[4 * i + 0] = s0 + s1;
        tmp[4 * i + 1] = 2 * d0 + d1;
        tmp[4 * i + 2] = s0 - s1;
        tmp[4 * i + 3] = d0 - 2 * d1;
    }
    for (int j = 0; j < 4; j++) {
        int x0 = tmp[j], x1 = tmp[4 + j], x2 = tmp[8 + j], x3 = tmp[12 + j];
        int s0 = x0 + x3, s1 = x1 + x2, d0 = x0 - x3, d1 = x1 - x2;
        out[j] = s0 + s1;
        out[4 + j] = 2 * d0 + d1;
        out[8 + j] = s0 - s1;
        out[12 + j] = d0 - 2 * d1;
    }
}

/* Arithmetic shift right that floors for negatives on any compiler. */
static int shr(int value, int bits) {
    return value >= 0 ? value >> bits : -((-value + (1 << bits) - 1) >> bits);
}

/* H.264 4 x 4 inverse transform with the final (x + 32) >> 6. */
static void inverse4(const int in[16], int out[16]) {
    int tmp[16];
    for (int i = 0; i < 4; i++) {
        const int *w = in + 4 * i;
        int e0 = w[0] + w[2], e1 = w[0] - w[2];
        int e2 = shr(w[1], 1) - w[3], e3 = w[1] + shr(w[3], 1);
        tmp[4 * i + 0] = e0 + e3;
        tmp[4 * i + 1] = e1 + e2;
        tmp[4 * i + 2] = e1 - e2;
        tmp[4 * i + 3] = e0 - e3;
    }
    for (int j = 0; j < 4; j++) {
        int w0 = tmp[j], w1 = tmp[4 + j], w2 = tmp[8 + j], w3 = tmp[12 + j];
        int e0 = w0 + w2, e1 = w0 - w2;
        int e2 = shr(w1, 1) - w3, e3 = w1 + shr(w3, 1);
        out[j] = shr(e0 + e3 + 32, 6);
        out[4 + j] = shr(e1 + e2 + 32, 6);
        out[8 + j] = shr(e1 - e2 + 32, 6);
        out[12 + j] = shr(e0 - e3 + 32, 6);
    }
}

/* Quantize then dequantize at qp (flat scaling, intra dead zone 1/3). */
static void quantize4(int coefficients[16], int qp) {
    static const int mf[6][3] = {
        {13107, 5243, 8066}, {11916, 4660, 7490}, {10082, 4194, 6554},
        {9362, 3647, 5825}, {8192, 3355, 5243}, {7282, 2893, 4559}};
    static const int v[6][3] = {
        {10, 16, 13}, {11, 18, 14}, {13, 20, 16},
        {14, 23, 18}, {16, 25, 20}, {18, 29, 23}};
    int qbits = 15 + qp / 6, rem = qp % 6;
    long long dead = (1LL << qbits) / 3;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            int position = (i % 2 == 0 && j % 2 == 0) ? 0 :
                           (i % 2 == 1 && j % 2 == 1) ? 1 : 2;
            int c = coefficients[4 * i + j];
            long long magnitude = c < 0 ? -(long long)c : c;
            int level = (int)((magnitude * mf[rem][position] + dead) >> qbits);
            int dequantized = (level * v[rem][position]) << (qp / 6);
            coefficients[4 * i + j] = c < 0 ? -dequantized : dequantized;
        }
}

int h3_codec_mask_picture(const float *pixels, int width, int height,
                          const h3_codec_mask_profile *profile,
                          uint8_t *dit_keep, uint8_t *vlm_keep,
                          float *signal) {
    if (!pixels || width < 1 || height < 1 || !profile ||
        (profile->method != H3_CODEC_MASK_NATIVE_V1 &&
         profile->method != H3_CODEC_MASK_NATIVE_V2) ||
        profile->qp < 0 || profile->qp > 51) return 0;
    int pw = (width + BLOCK - 1) / BLOCK * BLOCK;
    int ph = (height + BLOCK - 1) / BLOCK * BLOCK;
    int tw = (width + TOKEN - 1) / TOKEN, th = (height + TOKEN - 1) / TOKEN;
    size_t plane = (size_t)pw * ph, area = (size_t)width * height;
    uint8_t *luma = malloc(plane), *rec = malloc(plane);
    double *sum = calloc((size_t)tw * th, sizeof(*sum));
    if (!luma || !rec || !sum) {
        free(luma); free(rec); free(sum);
        return 0;
    }
    /* Luma of the 8-bit pixels; the padding repeats the last row/column. */
    for (int y = 0; y < ph; y++)
        for (int x = 0; x < pw; x++) {
            int sx = x < width ? x : width - 1, sy = y < height ? y : height - 1;
            size_t at = (size_t)sy * width + sx;
            int r = h3_codec_to_u8(pixels[at]);
            int g = h3_codec_to_u8(pixels[area + at]);
            int b = h3_codec_to_u8(pixels[2 * area + at]);
            luma[(size_t)y * pw + x] = (uint8_t)((77 * r + 150 * g + 29 * b + 128) >> 8);
        }
    int v2 = profile->method == H3_CODEC_MASK_NATIVE_V2;
    const uint8_t *neighbours = v2 ? rec : luma;
    for (int by = 0; by < ph; by += BLOCK)
        for (int bx = 0; bx < pw; bx += BLOCK) {
            int has_top = by > 0, has_left = bx > 0;
            int top[4], left[4], dc_sum = 0, dc_count = 0;
            for (int k = 0; k < 4; k++) {
                if (has_top) {
                    top[k] = neighbours[(size_t)(by - 1) * pw + bx + k];
                    dc_sum += top[k]; dc_count++;
                }
                if (has_left) {
                    left[k] = neighbours[(size_t)(by + k) * pw + bx - 1];
                    dc_sum += left[k]; dc_count++;
                }
            }
            /* Nearest integer, halves up (dc_count is 0, 4 or 8). */
            int dc = dc_count ? (dc_sum + dc_count / 2) / dc_count : 128;
            int original[16];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    original[4 * i + j] = luma[(size_t)(by + i) * pw + bx + j];
            /* Candidates in tie order: DC, vertical, horizontal. */
            int best_mode = 0, best_sad = -1;
            for (int mode = 0; mode < 3; mode++) {
                if ((mode == 1 && !has_top) || (mode == 2 && !has_left)) continue;
                int sad = 0;
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++) {
                        int p = mode == 0 ? dc : mode == 1 ? top[j] : left[i];
                        sad += abs(original[4 * i + j] - p);
                    }
                if (best_sad < 0 || sad < best_sad) { best_sad = sad; best_mode = mode; }
            }
            int prediction[16], residual[16];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) {
                    prediction[4 * i + j] = best_mode == 0 ? dc :
                                            best_mode == 1 ? top[j] : left[i];
                    residual[4 * i + j] = original[4 * i + j] - prediction[4 * i + j];
                }
            if (v2) {
                int coefficients[16];
                forward4(residual, coefficients);
                quantize4(coefficients, profile->qp);
                inverse4(coefficients, residual);
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++) {
                        int value = prediction[4 * i + j] + residual[4 * i + j];
                        rec[(size_t)(by + i) * pw + bx + j] =
                            (uint8_t)(value < 0 ? 0 : value > 255 ? 255 : value);
                    }
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) {
                    int y = by + i, x = bx + j;
                    if (y >= height || x >= width) continue;
                    sum[(size_t)(y / TOKEN) * tw + x / TOKEN] += abs(residual[4 * i + j]);
                }
        }
    int short_side = width < height ? width : height;
    double threshold = profile->threshold *
        sqrt(1024.0 / (short_side > 1024 ? short_side : 1024));
    int any = 0;
    for (int ty = 0; ty < th; ty++)
        for (int tx = 0; tx < tw; tx++) {
            int cw = (tx + 1) * TOKEN <= width ? TOKEN : width - tx * TOKEN;
            int ch = (ty + 1) * TOKEN <= height ? TOKEN : height - ty * TOKEN;
            size_t t = (size_t)ty * tw + tx;
            double mean = sum[t] / ((double)cw * ch);
            int dit = mean > threshold;
            any |= dit;
            if (signal) signal[t] = (float)mean;
            if (dit_keep) dit_keep[t] = (uint8_t)dit;
            if (vlm_keep)
                vlm_keep[t] = (uint8_t)(dit || mean > profile->vlm_scale * threshold);
        }
    if (!any) {
        if (dit_keep) dit_keep[0] = 1;
        if (vlm_keep) vlm_keep[0] = 1;
    }
    free(luma); free(rec); free(sum);
    return 1;
}
