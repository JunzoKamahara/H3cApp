#include "h3_codec_mask.h"
#include "h3_codec_layout.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { TOKEN = 32, BLOCK = 4 };

h3_codec_mask_profile h3_codec_mask_default(h3_codec_mask_method method) {
    h3_codec_mask_profile profile = {method, 1.5f, 0.25f, 32, 1.0f, 5.0f, 0.70f};
    /* Experiment only (not for main): the author's examples drop 0.66. */
    const char *drop = getenv("H3_EXP_VIDEO_DROP");
    if (drop && atof(drop) > 0.0 && atof(drop) < 1.0)
        profile.video_drop = (float)atof(drop);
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

/* ---- Videos ---- */

enum { MB = 16, COARSE = 8, COARSE_STEP = 4, FINE = 3 };

size_t h3_codec_mask_video_tokens(int frames, int width, int height) {
    if (frames < 1 || width < 1 || height < 1) return 0;
    return h3_codec_frame_groups(frames, NULL, 0) *
           (size_t)((height + TOKEN - 1) / TOKEN) * (size_t)((width + TOKEN - 1) / TOKEN);
}

/* The best of the three 4 x 4 intra predictions of the block at (bx, by),
 * from the original neighbours (as in h3_codec_mask_picture, native-v1);
 * writes the prediction and returns its SAD. */
static int intra4(const uint8_t *luma, int pw, int bx, int by, int prediction[16]) {
    int has_top = by > 0, has_left = bx > 0;
    int top[4] = {0}, left[4] = {0}, dc_sum = 0, dc_count = 0;
    for (int k = 0; k < 4; k++) {
        if (has_top) { top[k] = luma[(size_t)(by - 1) * pw + bx + k]; dc_sum += top[k]; dc_count++; }
        if (has_left) { left[k] = luma[(size_t)(by + k) * pw + bx - 1]; dc_sum += left[k]; dc_count++; }
    }
    int dc = dc_count ? (dc_sum + dc_count / 2) / dc_count : 128;
    int best_mode = 0, best_sad = -1;
    for (int mode = 0; mode < 3; mode++) {
        if ((mode == 1 && !has_top) || (mode == 2 && !has_left)) continue;
        int sad = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) {
                int p = mode == 0 ? dc : mode == 1 ? top[j] : left[i];
                sad += abs(luma[(size_t)(by + i) * pw + bx + j] - p);
            }
        if (best_sad < 0 || sad < best_sad) { best_sad = sad; best_mode = mode; }
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            prediction[4 * i + j] = best_mode == 0 ? dc : best_mode == 1 ? top[j] : left[i];
    return best_sad;
}

static int block_sad(const uint8_t *cur, const uint8_t *ref, int pw, int bx, int by,
                     int dx, int dy, int limit) {
    int sad = 0;
    for (int i = 0; i < MB && sad < limit; i++) {
        const uint8_t *a = cur + (size_t)(by + i) * pw + bx;
        const uint8_t *b = ref + (size_t)(by + dy + i) * pw + bx + dx;
        for (int j = 0; j < MB; j++) sad += abs(a[j] - b[j]);
    }
    return sad;
}

/* Is (dx, dy) better than the best so far: a smaller SAD, then the shorter
 * vector, then the smaller dy, then the smaller dx. */
static int better(int sad, int dx, int dy, int best_sad, int bdx, int bdy) {
    if (best_sad < 0 || sad != best_sad) return best_sad < 0 || sad < best_sad;
    int length = dx * dx + dy * dy, best_length = bdx * bdx + bdy * bdy;
    if (length != best_length) return length < best_length;
    if (dy != bdy) return dy < bdy;
    return dx < bdx;
}

/* Percentile ranks in [0, 1], ties at their mean rank; all 0 when the
 * values do not vary. */
static int percentile_ranks(const float *values, size_t n, double *ranks) {
    size_t *order = malloc((n ? n : 1) * sizeof(*order));
    if (!order) return 0;
    for (size_t i = 0; i < n; i++) order[i] = i;
    /* Insertion-free: a stable merge sort by value. */
    size_t *scratch = malloc((n ? n : 1) * sizeof(*scratch));
    if (!scratch) { free(order); return 0; }
    for (size_t width = 1; width < n; width *= 2)
        for (size_t lo = 0; lo < n; lo += 2 * width) {
            size_t mid = lo + width < n ? lo + width : n;
            size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
            size_t a = lo, b = mid, k = lo;
            while (a < mid && b < hi)
                scratch[k++] = values[order[b]] < values[order[a]] ? order[b++] : order[a++];
            while (a < mid) scratch[k++] = order[a++];
            while (b < hi) scratch[k++] = order[b++];
            memcpy(order + lo, scratch + lo, (hi - lo) * sizeof(*order));
        }
    free(scratch);
    int varies = n > 1 && values[order[0]] != values[order[n - 1]];
    for (size_t i = 0; i < n;) {
        size_t j = i;
        while (j < n && values[order[j]] == values[order[i]]) j++;
        double mean = ((double)i + (double)(j - 1)) / 2.0;
        for (size_t k = i; k < j; k++)
            ranks[order[k]] = varies ? mean / (double)(n - 1) : 0.0;
        i = j;
    }
    free(order);
    return 1;
}

static size_t round_half_even(double value) {
    double floor_value = floor(value), fraction = value - floor_value;
    size_t base = (size_t)floor_value;
    if (fraction > 0.5) return base + 1;
    if (fraction < 0.5) return base;
    return base % 2 ? base + 1 : base;
}

int h3_codec_mask_video(const float *pixels, int frames, int width, int height,
                        const h3_codec_mask_profile *profile,
                        uint8_t *dit_keep, uint8_t *vlm_keep,
                        float *residual_out, float *motion_out) {
    if (!pixels || frames < 1 || width < 1 || height < 1 || !profile ||
        profile->method != H3_CODEC_MASK_NATIVE_V1 ||
        !(profile->video_drop > 0.0f && profile->video_drop < 1.0f)) return 0;
    size_t group_count = h3_codec_frame_groups(frames, NULL, 0);
    int *starts = malloc(group_count * sizeof(*starts));
    if (!starts) return 0;
    h3_codec_frame_groups(frames, starts, group_count);
    int pw = (width + MB - 1) / MB * MB, ph = (height + MB - 1) / MB * MB;
    int tw = (width + TOKEN - 1) / TOKEN, th = (height + TOKEN - 1) / TOKEN;
    size_t plane = (size_t)pw * ph, area = (size_t)width * height;
    size_t token_plane = (size_t)tw * th, tokens = group_count * token_plane;
    uint8_t *previous = malloc(plane), *current = malloc(plane);
    double *frame_sum = malloc(token_plane * sizeof(*frame_sum));
    int *frame_motion = malloc(token_plane * sizeof(*frame_motion));
    float *res = calloc(tokens, sizeof(*res)), *mot = calloc(tokens, sizeof(*mot));
    double *rank_r = malloc(tokens * sizeof(*rank_r)), *rank_m = malloc(tokens * sizeof(*rank_m));
    uint8_t *keep = malloc(tokens);
    int ok = previous && current && frame_sum && frame_motion && res && mot &&
             rank_r && rank_m && keep;
    for (int f = 0, group = 0; ok && f < frames; f++) {
        while (group + 1 < (int)group_count && starts[group + 1] <= f) group++;
        /* Luma of the 8-bit pixels; the padding repeats the last row/column. */
        for (int y = 0; y < ph; y++)
            for (int x = 0; x < pw; x++) {
                int sx = x < width ? x : width - 1, sy = y < height ? y : height - 1;
                size_t at = ((size_t)f * height + sy) * width + sx;
                size_t channel = (size_t)frames * area;
                int r = h3_codec_to_u8(pixels[at]);
                int g = h3_codec_to_u8(pixels[channel + at]);
                int b = h3_codec_to_u8(pixels[2 * channel + at]);
                current[(size_t)y * pw + x] = (uint8_t)((77 * r + 150 * g + 29 * b + 128) >> 8);
            }
        memset(frame_sum, 0, token_plane * sizeof(*frame_sum));
        memset(frame_motion, 0, token_plane * sizeof(*frame_motion));
        for (int by = 0; by < ph; by += MB)
            for (int bx = 0; bx < pw; bx += MB) {
                /* The block's intra predictions, 16 blocks of 4 x 4. */
                int intra[MB * MB], intra_sad = 0;
                for (int sy = 0; sy < MB; sy += BLOCK)
                    for (int sx = 0; sx < MB; sx += BLOCK) {
                        int prediction[16];
                        intra_sad += intra4(current, pw, bx + sx, by + sy, prediction);
                        for (int i = 0; i < 4; i++)
                            for (int j = 0; j < 4; j++)
                                intra[(sy + i) * MB + sx + j] = prediction[4 * i + j];
                    }
                int use_inter = 0, mdx = 0, mdy = 0;
                if (f > 0) {
                    int best = -1, bdx = 0, bdy = 0;
                    for (int dy = -COARSE; dy <= COARSE; dy += COARSE_STEP)
                        for (int dx = -COARSE; dx <= COARSE; dx += COARSE_STEP) {
                            if (bx + dx < 0 || by + dy < 0 || bx + dx + MB > pw ||
                                by + dy + MB > ph) continue;
                            int sad = block_sad(current, previous, pw, bx, by, dx, dy, 1 << 30);
                            if (better(sad, dx, dy, best, bdx, bdy)) { best = sad; bdx = dx; bdy = dy; }
                        }
                    int cx = bdx, cy = bdy;
                    for (int dy = cy - FINE; dy <= cy + FINE; dy++)
                        for (int dx = cx - FINE; dx <= cx + FINE; dx++) {
                            if (dx < -COARSE || dx > COARSE || dy < -COARSE || dy > COARSE ||
                                (dx == cx && dy == cy) ||
                                bx + dx < 0 || by + dy < 0 || bx + dx + MB > pw ||
                                by + dy + MB > ph) continue;
                            int sad = block_sad(current, previous, pw, bx, by, dx, dy, 1 << 30);
                            if (better(sad, dx, dy, best, bdx, bdy)) { best = sad; bdx = dx; bdy = dy; }
                        }
                    /* Equal: inter. */
                    if (best >= 0 && best <= intra_sad) { use_inter = 1; mdx = bdx; mdy = bdy; }
                }
                int length2 = use_inter ? mdx * mdx + mdy * mdy : 0;
                for (int i = 0; i < MB; i++)
                    for (int j = 0; j < MB; j++) {
                        int y = by + i, x = bx + j;
                        if (y >= height || x >= width) continue;
                        int p = use_inter ? previous[(size_t)(y + mdy) * pw + x + mdx] :
                                            intra[i * MB + j];
                        size_t t = (size_t)(y / TOKEN) * tw + x / TOKEN;
                        frame_sum[t] += abs(current[(size_t)y * pw + x] - p);
                    }
                size_t t = (size_t)(by / TOKEN) * tw + bx / TOKEN;
                if (by < height && bx < width && length2 > frame_motion[t])
                    frame_motion[t] = length2;
            }
        for (int ty = 0; ty < th; ty++)
            for (int tx = 0; tx < tw; tx++) {
                int cw = (tx + 1) * TOKEN <= width ? TOKEN : width - tx * TOKEN;
                int ch = (ty + 1) * TOKEN <= height ? TOKEN : height - ty * TOKEN;
                size_t t = (size_t)ty * tw + tx, g = (size_t)group * token_plane + t;
                float mean = (float)(frame_sum[t] / ((double)cw * ch));
                float length = sqrtf((float)frame_motion[t]);
                if (mean > res[g]) res[g] = mean;
                if (length > mot[g]) mot[g] = length;
            }
        uint8_t *swap = previous; previous = current; current = swap;
    }
    if (ok) {
        double motion_threshold = profile->video_motion *
            sqrt((double)height * width / (480.0 * 640.0));
        size_t kept = 0;
        for (size_t t = 0; t < tokens; t++) {
            keep[t] = (uint8_t)(mot[t] >= motion_threshold || res[t] > profile->video_residual);
            kept += keep[t];
        }
        size_t budget = round_half_even((1.0 - (double)profile->video_drop) * (double)tokens);
        if (budget < 1) budget = 1;
        /* select max: the threshold decision stays when it drops at least
         * the share; else exactly the share by priority. */
        if ((double)(tokens - kept) < (double)profile->video_drop * (double)tokens) {
            ok = percentile_ranks(res, tokens, rank_r) && percentile_ranks(mot, tokens, rank_m);
            size_t *order = ok ? malloc(tokens * sizeof(*order)) : NULL;
            double *score = ok ? malloc(tokens * sizeof(*score)) : NULL;
            ok = order && score;
            if (ok) {
                for (size_t t = 0; t < tokens; t++) {
                    order[t] = t;
                    score[t] = rank_r[t] * (1.0 + rank_m[t]);
                }
                /* Stable selection of the budget highest: sort indices by
                 * score descending, earlier first on ties (merge sort). */
                size_t *scratch = malloc(tokens * sizeof(*scratch));
                ok = scratch != NULL;
                for (size_t w = 1; ok && w < tokens; w *= 2)
                    for (size_t lo = 0; lo < tokens; lo += 2 * w) {
                        size_t mid = lo + w < tokens ? lo + w : tokens;
                        size_t hi = lo + 2 * w < tokens ? lo + 2 * w : tokens;
                        size_t a = lo, b = mid, k = lo;
                        while (a < mid && b < hi)
                            scratch[k++] = score[order[b]] > score[order[a]] ? order[b++] : order[a++];
                        while (a < mid) scratch[k++] = order[a++];
                        while (b < hi) scratch[k++] = order[b++];
                        memcpy(order + lo, scratch + lo, (hi - lo) * sizeof(*order));
                    }
                free(scratch);
                if (ok) {
                    memset(keep, 0, tokens);
                    for (size_t k = 0; k < budget; k++) keep[order[k]] = 1;
                }
            }
            free(order);
            free(score);
        }
        if (ok) {
            int any = 0;
            for (size_t t = 0; t < tokens && !any; t++) any = keep[t];
            if (!any) keep[0] = 1;
            if (dit_keep) memcpy(dit_keep, keep, tokens);
            if (vlm_keep) memcpy(vlm_keep, keep, tokens);
            if (residual_out) memcpy(residual_out, res, tokens * sizeof(*res));
            if (motion_out) memcpy(motion_out, mot, tokens * sizeof(*mot));
        }
    }
    free(starts); free(previous); free(current); free(frame_sum); free(frame_motion);
    free(res); free(mot); free(rank_r); free(rank_m); free(keep);
    return ok;
}
