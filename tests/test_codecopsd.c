/* CodecOPSD host pieces: no GPU, no weights (docs/plans/CODECOPSD_SPEC.ja.md
 * §3.2, §5.1, §6; stage 0 of docs/plans/CODECOPSD_PLAN.ja.md). */
#include "h3_codec_layout.h"
#include "h3_codec_mask.h"
#include "h3_host.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int tests_run;

#define CHECK(condition) do { \
    tests_run++; \
    if (!(condition)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
        exit(1); \
    } \
} while (0)

/* §6: the reference grid of the VAE's 17-frame clips against the current
 * reference encoder (ceil(F/4)) and the generated video's grid. */
static void test_clip_grid(void) {
    const int frames[] = {5, 22, 56, 124};
    const int encoder[] = {2, 6, 14, 31};
    const int clip[] = {2, 7, 17, 37};
    for (size_t i = 0; i < 4; i++) {
        CHECK(h3_video_encoder_latent_t(frames[i]) == encoder[i]);
        CHECK(h3_codec_clip_latent_t(frames[i]) == clip[i]);
        CHECK(h3_video_latent_t(frames[i]) == clip[i]);
    }
    int starts[16];
    CHECK(h3_codec_frame_groups(22, starts, 16) == 7);
    const int expected[] = {0, 1, 5, 9, 13, 17, 18};
    CHECK(!memcmp(starts, expected, sizeof(expected)));
    for (int n = 0; n < 30; n++)
        CHECK(h3_codec_clip_latent_t(17 * n + 5) == 5 * n + 2);
    CHECK(h3_codec_clip_latent_t(1) == 1);
    CHECK(h3_codec_clip_latent_t(0) == 0);
}

/* A hand-built layout of the given segments (rows), positions t = dense
 * row index so a kept row's origin can be read back. */
static void make_layout(h3_layout *layout, const h3_segment_kind *kinds,
                        const size_t *rows, size_t count) {
    memset(layout, 0, sizeof(*layout));
    layout->segments = calloc(count, sizeof(*layout->segments));
    size_t total = 0;
    for (size_t s = 0; s < count; s++) {
        layout->segments[s] = (h3_segment){total, total + rows[s], kinds[s]};
        total += rows[s];
        if (kinds[s] == H3_SEG_REF_IMAGE || kinds[s] == H3_SEG_COND)
            layout->img_cond_rows += rows[s];
        if (kinds[s] == H3_SEG_REF_AUDIO) layout->audio_cond_rows += rows[s];
        if (kinds[s] == H3_SEG_AUDIO) layout->audio_target_rows += rows[s];
        if (kinds[s] == H3_SEG_VIDEO) layout->img_target_rows += rows[s];
        if (kinds[s] == H3_SEG_TEXT) layout->signature[0] += (int)rows[s];
    }
    layout->segment_count = count;
    layout->seq_len = total;
    layout->positions = calloc(total, sizeof(*layout->positions));
    for (size_t r = 0; r < total; r++)
        layout->positions[r] = (h3_position){(double)r, 0.5 * (double)r, 2.0 * (double)r};
}

/* §3.2: text(3), ref picture A(4), ref audio(2), ref picture B(3),
 * audio(2), video(4); keep A's rows 1 and 3 and B's row 0. */
static void test_spec_example(void) {
    const h3_segment_kind kinds[] = {H3_SEG_TEXT, H3_SEG_REF_IMAGE, H3_SEG_REF_AUDIO,
                                     H3_SEG_REF_IMAGE, H3_SEG_AUDIO, H3_SEG_VIDEO};
    const size_t rows[] = {3, 4, 2, 3, 2, 4};
    h3_layout dense;
    make_layout(&dense, kinds, rows, 6);
    CHECK(dense.seq_len == 18);
    const uint8_t a[] = {0, 1, 0, 1}, b[] = {1, 0, 0};
    const h3_codec_keep keeps[] = {{a, 4}, {b, 3}};
    h3_codec_compaction c;
    char error[256];
    CHECK(h3_layout_compact(&dense, keeps, 2, NULL, &c, error, sizeof(error)));
    CHECK(c.layout.seq_len == 14);
    const size_t source[] = {0, 1, 2, 4, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17};
    for (size_t r = 0; r < 14; r++) {
        CHECK(c.source_rows[r] == source[r]);
        CHECK(c.layout.positions[r].t == (double)source[r]);
        CHECK(c.layout.positions[r].w == 2.0 * (double)source[r]);
    }
    CHECK(c.reference_range_count == 2);
    CHECK(c.reference_ranges[0].start == 3 && c.reference_ranges[0].stop == 5);
    CHECK(c.reference_ranges[1].start == 7 && c.reference_ranges[1].stop == 8);
    /* Segment bounds: contiguous, same kinds, the audio between the two
     * references untouched. */
    const size_t bounds[][2] = {{0, 3}, {3, 5}, {5, 7}, {7, 8}, {8, 10}, {10, 14}};
    for (size_t s = 0; s < 6; s++) {
        CHECK(c.layout.segments[s].start == bounds[s][0]);
        CHECK(c.layout.segments[s].stop == bounds[s][1]);
        CHECK(c.layout.segments[s].kind == kinds[s]);
    }
    CHECK(c.layout.img_cond_rows == 3 && c.layout.audio_cond_rows == 2);
    CHECK(c.layout.img_target_rows == 4 && c.layout.audio_target_rows == 2);
    CHECK(c.layout.signature[0] == 3);
    /* Video condition rows: A's 1, 3 and B's 0 of the dense A|B buffer. */
    CHECK(c.dense_condition_rows == 7 && c.condition_rows == 3);
    CHECK(c.condition_source_rows[0] == 1 && c.condition_source_rows[1] == 3 &&
          c.condition_source_rows[2] == 4);
    float dense_rows[7 * 2], kept_rows[3 * 2];
    for (int i = 0; i < 14; i++) dense_rows[i] = (float)i;
    CHECK(h3_codec_gather_rows(dense_rows, 7, 2, c.condition_source_rows, 3, kept_rows));
    CHECK(kept_rows[0] == 2 && kept_rows[1] == 3 && kept_rows[2] == 6 &&
          kept_rows[4] == 8 && kept_rows[5] == 9);
    h3_codec_compaction_free(&c);

    /* Every row kept: the layout comes back unchanged. */
    const uint8_t all_a[] = {1, 1, 1, 1}, all_b[] = {1, 1, 1};
    const h3_codec_keep all[] = {{all_a, 4}, {all_b, 3}};
    CHECK(h3_layout_compact(&dense, all, 2, NULL, &c, error, sizeof(error)));
    CHECK(c.layout.seq_len == dense.seq_len);
    CHECK(!memcmp(c.layout.positions, dense.positions,
                  dense.seq_len * sizeof(*dense.positions)));
    CHECK(!memcmp(c.layout.segments, dense.segments,
                  dense.segment_count * sizeof(*dense.segments)));
    h3_codec_compaction_free(&c);
    CHECK(h3_layout_compact(&dense, NULL, 0, NULL, &c, error, sizeof(error)));
    CHECK(c.layout.seq_len == 18 && c.reference_range_count == 2);
    h3_codec_compaction_free(&c);

    /* Refused: a reference with no row, a wrong length, a value other than
     * 0/1, a missing mask, no text. */
    const uint8_t none[] = {0, 0, 0};
    const h3_codec_keep empty[] = {{a, 4}, {none, 3}};
    CHECK(!h3_layout_compact(&dense, empty, 2, NULL, &c, error, sizeof(error)));
    const h3_codec_keep short_mask[] = {{a, 3}, {b, 3}};
    CHECK(!h3_layout_compact(&dense, short_mask, 2, NULL, &c, error, sizeof(error)));
    const uint8_t two[] = {2, 0, 0};
    const h3_codec_keep bad[] = {{a, 4}, {two, 3}};
    CHECK(!h3_layout_compact(&dense, bad, 2, NULL, &c, error, sizeof(error)));
    CHECK(!h3_layout_compact(&dense, keeps, 1, NULL, &c, error, sizeof(error)));
    uint8_t no_text[18] = {0};
    CHECK(!h3_layout_compact(&dense, keeps, 2, no_text, &c, error, sizeof(error)));

    /* Text rows dropped (the text encoder read fewer vision tokens): they
     * keep their positions, signature[0] follows. */
    uint8_t text[18] = {1, 0, 1};
    CHECK(h3_layout_compact(&dense, keeps, 2, text, &c, error, sizeof(error)));
    CHECK(c.layout.seq_len == 13 && c.layout.signature[0] == 2);
    CHECK(c.source_rows[0] == 0 && c.source_rows[1] == 2 && c.source_rows[2] == 4);
    CHECK(c.reference_ranges[0].start == 2 && c.reference_ranges[1].start == 6);
    h3_codec_compaction_free(&c);
    h3_layout_free(&dense);
}

/* A real Ref2VA layout (test_h3.c's test_layout_ref2va): a picture, a
 * video with its sound (the sound rows come before its frames), an audio
 * reference. */
static void test_ref2va_layout(void) {
    h3_layout_ref references[] = {
        {H3_LAYOUT_REF_IMAGE, 0, 16, 24, 0},
        {H3_LAYOUT_REF_VIDEO, 7, 16, 24, 48},
        {H3_LAYOUT_REF_AUDIO, 0, 0, 0, 80}
    };
    h3_layout_spec spec = {192, 17, 30, 54, 93, 56,
                           NULL, 0, references, 3, 0, 0.0};
    h3_layout dense;
    char error[256];
    CHECK(h3_layout_build(&spec, &dense, error, sizeof(error)));
    /* picture 8 x 12 = 96 rows; video 7 x 96 = 672 rows */
    uint8_t *picture = calloc(96, 1), *video = calloc(672, 1);
    size_t picture_kept = 0, video_kept = 0;
    for (size_t r = 0; r < 96; r++) if (r % 3 == 0) { picture[r] = 1; picture_kept++; }
    for (size_t r = 0; r < 672; r++) if (r % 10 < 3) { video[r] = 1; video_kept++; }
    const h3_codec_keep keeps[] = {{picture, 96}, {video, 672}};
    h3_codec_compaction c;
    CHECK(h3_layout_compact(&dense, keeps, 2, NULL, &c, error, sizeof(error)));
    CHECK(c.layout.seq_len == dense.seq_len - (96 - picture_kept) - (672 - video_kept));
    CHECK(c.layout.img_cond_rows == picture_kept + video_kept);
    CHECK(c.layout.audio_cond_rows == dense.audio_cond_rows);
    /* Segment kinds and order unchanged; the video's sound segment sits
     * between the two reference ranges. */
    CHECK(c.layout.segment_count == dense.segment_count);
    for (size_t s = 0; s < dense.segment_count; s++)
        CHECK(c.layout.segments[s].kind == dense.segments[s].kind);
    CHECK(c.reference_ranges[0].stop - c.reference_ranges[0].start == picture_kept);
    CHECK(c.reference_ranges[1].stop - c.reference_ranges[1].start == video_kept);
    CHECK(c.layout.segments[2].kind == H3_SEG_REF_AUDIO &&
          c.layout.segments[2].start == c.reference_ranges[0].stop &&
          c.layout.segments[2].stop == c.reference_ranges[1].start);
    /* Every kept row carries its dense position. */
    for (size_t r = 0; r < c.layout.seq_len; r++)
        CHECK(!memcmp(&c.layout.positions[r], &dense.positions[c.source_rows[r]],
                      sizeof(h3_position)));
    /* The generated rows keep their positions and their physical order. */
    size_t dense_video = dense.segments[dense.segment_count - 1].start;
    size_t kept_video = c.layout.segments[c.layout.segment_count - 1].start;
    CHECK(c.source_rows[kept_video] == dense_video);
    h3_codec_compaction_free(&c);
    free(picture);
    free(video);
    h3_layout_free(&dense);
}

/* §3.2: the augmentation of the kept rows alone equals the dense one,
 * for 5 seeds x 97 rows x 96 values, sparse and full masks. */
static void test_kept_row_augmentation(void) {
    enum { ROWS = 97, WIDTH = 96 };
    const uint64_t seeds[] = {0, 7, 42, 2026, UINT64_MAX};
    float *dense = malloc(sizeof(float) * ROWS * WIDTH);
    float *kept = malloc(sizeof(float) * ROWS * WIDTH);
    size_t source[ROWS];
    for (size_t s = 0; s < 5; s++) {
        for (int pattern = 0; pattern < 4; pattern++) {
            for (size_t i = 0; i < (size_t)ROWS * WIDTH; i++)
                dense[i] = (float)((i * 2654435761u) % 1000) / 500.0f - 1.0f;
            size_t count = 0;
            for (size_t r = 0; r < ROWS; r++) {
                int keep = pattern == 0 ? 1 : pattern == 1 ? r % 3 == 1 :
                           pattern == 2 ? (r / 7) % 2 == 0 : r == ROWS - 1;
                if (keep) source[count++] = r;
            }
            CHECK(h3_codec_gather_rows(dense, ROWS, WIDTH, source, count, kept));
            h3_rng rng;
            h3_rng_seed(&rng, seeds[s]);
            h3_augment_draws(dense, (size_t)ROWS * WIDTH, &rng);
            CHECK(h3_codec_augment_kept_rows(kept, source, count, WIDTH, seeds[s]));
            for (size_t j = 0; j < count; j++)
                CHECK(!memcmp(kept + j * WIDTH, dense + source[j] * WIDTH,
                              WIDTH * sizeof(float)));
        }
    }
    /* The jump-ahead itself, against stepping (odd counts included). */
    for (uint64_t steps = 0; steps < 300; steps += 7) {
        h3_rng a, b;
        h3_rng_seed(&a, 42);
        h3_rng_seed(&b, 42);
        for (uint64_t i = 0; i < steps; i++) (void)h3_rng_u32(&a);
        h3_rng_advance(&b, steps);
        CHECK(a.state == b.state && h3_rng_u32(&a) == h3_rng_u32(&b));
    }
    CHECK(!h3_codec_augment_kept_rows(kept, source, 1, 95, 1));
    size_t unordered[] = {3, 2};
    CHECK(!h3_codec_augment_kept_rows(kept, unordered, 2, WIDTH, 1));
    free(dense);
    free(kept);
}

/* §5.1 T05: text, vision start, a 2 x 3 merged vision grid, vision end,
 * text; keep vision rows 2 and 3. Positions are those h3_multimodal.c's
 * build_positions gives this presentation. */
static void test_qwen_positions(void) {
    enum { S = 10 };
    uint32_t src[3 * S];
    for (size_t i = 0; i < 2; i++) src[i] = src[S + i] = src[2 * S + i] = (uint32_t)i;
    for (size_t k = 0; k < 6; k++) {
        src[2 + k] = 2;
        src[S + 2 + k] = 2 + (uint32_t)(k / 3);
        src[2 * S + 2 + k] = 2 + (uint32_t)(k % 3);
    }
    for (size_t i = 8; i < S; i++)
        src[i] = src[S + i] = src[2 * S + i] = (uint32_t)(5 + i - 8);
    const size_t rows[] = {0, 1, 2, 3, 8, 9};
    uint32_t dst[3 * 6];
    CHECK(h3_codec_gather_positions(src, S, rows, 6, dst));
    const uint32_t t[] = {0, 1, 2, 2, 5, 6}, h[] = {0, 1, 2, 2, 5, 6},
                   w[] = {0, 1, 2, 3, 5, 6};
    CHECK(!memcmp(dst, t, sizeof(t)) && !memcmp(dst + 6, h, sizeof(h)) &&
          !memcmp(dst + 12, w, sizeof(w)));
    const size_t unordered[] = {0, 2, 1};
    CHECK(!h3_codec_gather_positions(src, S, unordered, 3, dst));
    const size_t outside[] = {0, S};
    CHECK(!h3_codec_gather_positions(src, S, outside, 2, dst));
}


/* §4.2: the picture analysers on synthetic pictures. */
static float *picture(int w, int h, float (*f)(int, int, int)) {
    float *p = malloc(sizeof(float) * 3 * (size_t)w * h);
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) p[((size_t)c * h + y) * w + x] = f(c, y, x);
    return p;
}
static float flat(int c, int y, int x) { (void)c; (void)y; (void)x; return 0.4f; }
static float noise(int c, int y, int x) {
    uint32_t v = (uint32_t)(x * 73856093u) ^ (uint32_t)(y * 19349663u) ^ (uint32_t)(c * 83492791u);
    v ^= v >> 13; v *= 0x5bd1e995u; v ^= v >> 15;
    return (float)(v & 255u) / 255.0f;
}
static float stripes(int c, int y, int x) { (void)c; (void)y; return (x / 3) % 2 ? 0.9f : 0.1f; }
static float half_noise(int c, int y, int x) { return x < 64 ? 0.5f : noise(c, y, x); }

static void test_picture_masks(void) {
    CHECK(h3_codec_to_u8(0.5f / 255.0f) == 0 && h3_codec_to_u8(1.5f / 255.0f) == 2);
    CHECK(h3_codec_to_u8(-1.0f) == 0 && h3_codec_to_u8(2.0f) == 255 && h3_codec_to_u8(NAN) == 0);
    for (int method = 1; method <= 2; method++) {
        h3_codec_mask_profile profile = h3_codec_mask_default((h3_codec_mask_method)method);
        enum { W = 128, H = 96, T = (W / 32) * (H / 32) };
        uint8_t dit[T], vlm[T], again[T];
        float sig[T];
        float *p = picture(W, H, flat);
        CHECK(h3_codec_mask_picture(p, W, H, &profile, dit, vlm, sig));
        /* Only the first 4 x 4 block (predicted as 128) has a residual. */
        CHECK(sig[0] > 0.0f && sig[0] < 1.0f);
        for (int t = 0; t < T; t++)
            CHECK((t == 0 || sig[t] == 0.0f) && dit[t] == (t == 0) && vlm[t] == (t == 0));
        free(p);
        p = picture(W, H, noise);
        CHECK(h3_codec_mask_picture(p, W, H, &profile, dit, vlm, sig));
        for (int t = 0; t < T; t++) CHECK(dit[t] && vlm[t] && sig[t] > 10.0f);
        CHECK(h3_codec_mask_picture(p, W, H, &profile, again, NULL, NULL));
        CHECK(!memcmp(dit, again, T));
        free(p);
        /* Vertical stripes: the vertical prediction is exact below the
         * first block row, so only the top tokens carry a signal. */
        p = picture(W, H, stripes);
        CHECK(h3_codec_mask_picture(p, W, H, &profile, dit, vlm, sig));
        for (int t = W / 32; t < T; t++) CHECK(!dit[t] && sig[t] == 0.0f);
        CHECK(sig[0] > 0.0f);
        free(p);
        /* Left half flat, right half noise. */
        p = picture(W, H, half_noise);
        CHECK(h3_codec_mask_picture(p, W, H, &profile, dit, vlm, sig));
        for (int t = 0; t < T; t++) CHECK(dit[t] == ((t % 4) >= 2));
        free(p);
        /* A size that is not a multiple of 32 (or 4): partial tokens. */
        p = picture(70, 45, noise);
        uint8_t small[3 * 2];
        CHECK(h3_codec_mask_picture(p, 70, 45, &profile, small, NULL, NULL));
        for (int t = 0; t < 6; t++) CHECK(small[t]);
        free(p);
    }
    h3_codec_mask_profile bad = h3_codec_mask_default(H3_CODEC_MASK_NATIVE_V2);
    bad.qp = 52;
    float one[3] = {0, 0, 0};
    uint8_t keep;
    CHECK(!h3_codec_mask_picture(one, 1, 1, &bad, &keep, NULL, NULL));
}

/* §4.2 video masks on synthetic clips of 22 frames at 128 x 96: 7 token
 * frames of 3 x 4 tokens. */
static float *synthetic_video(int frames, int width, int height, int kind) {
    size_t area = (size_t)width * height;
    float *pixels = malloc((size_t)3 * frames * area * sizeof(*pixels));
    if (!pixels) return NULL;
    uint32_t state = 12345;
    for (int f = 0; f < frames; f++)
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++) {
                float value;
                state = state * 1664525u + 1013904223u;
                float noise = (float)(state >> 24) / 255.0f;
                if (kind == 0) {          /* still texture */
                    uint32_t h = (uint32_t)(y * 7919 + x * 104729) * 2654435761u;
                    value = (float)(h >> 24) / 255.0f;
                } else if (kind == 1) {   /* fresh noise every frame */
                    value = noise;
                } else {                  /* a textured square moving +4 px */
                    int sx = 20 + 4 * f, sy = 40;
                    int inside = x >= sx && x < sx + 16 && y >= sy && y < sy + 16;
                    uint32_t h = (uint32_t)((y - sy) * 31 + (x - sx) * 17) * 2654435761u;
                    value = inside ? (float)(h >> 24) / 255.0f : (float)y / (float)height;
                }
                for (int c = 0; c < 3; c++)
                    pixels[((size_t)c * frames + f) * area + (size_t)y * width + x] = value;
            }
    return pixels;
}

static void test_video_masks(void) {
    const int frames = 22, width = 128, height = 96;
    const size_t plane = 12, tokens = 7 * plane;
    CHECK(h3_codec_mask_video_tokens(frames, width, height) == tokens);
    h3_codec_mask_profile profile = h3_codec_mask_default(H3_CODEC_MASK_NATIVE_V1);
    uint8_t keep[84], vlm[84], again[84];
    float residual[84], motion[84];

    /* Still: the first frame is a picture (all kept, noise-like texture),
     * every later frame copies the one before. */
    float *pixels = synthetic_video(frames, width, height, 0);
    CHECK(pixels && h3_codec_mask_video(pixels, frames, width, height, &profile,
                                        keep, vlm, residual, motion));
    CHECK(!memcmp(keep, vlm, tokens));
    for (size_t t = 0; t < tokens; t++) {
        CHECK(keep[t] == (t < plane));
        if (t >= plane) CHECK(residual[t] == 0.0f && motion[t] == 0.0f);
    }
    free(pixels);

    /* Fresh noise: the thresholds keep everything, so exactly 30 %
     * (round-half-even(0.3 * 84) = 25) by priority; the same twice. */
    pixels = synthetic_video(frames, width, height, 1);
    CHECK(pixels && h3_codec_mask_video(pixels, frames, width, height, &profile,
                                        keep, NULL, NULL, NULL));
    CHECK(h3_codec_mask_video(pixels, frames, width, height, &profile,
                              again, NULL, NULL, NULL));
    size_t kept = 0;
    for (size_t t = 0; t < tokens; t++) kept += keep[t];
    CHECK(kept == 25);
    CHECK(!memcmp(keep, again, tokens));
    free(pixels);

    /* A square moving 4 px a frame over a vertical ramp: found at exactly
     * 4 px with no residual; only the tokens it crosses (and the first
     * frame) are kept, motion >= 5 * sqrt(128 * 96 / (480 * 640)) = 1. */
    pixels = synthetic_video(frames, width, height, 2);
    CHECK(pixels && h3_codec_mask_video(pixels, frames, width, height, &profile,
                                        keep, NULL, residual, motion));
    /* Token frame 2 (frames 5-8): the square spans x 40-67, y 40-55:
     * token row 1, columns 1-2. */
    CHECK(keep[2 * plane + 1 * 4 + 1] && keep[2 * plane + 1 * 4 + 2]);
    CHECK(motion[2 * plane + 1 * 4 + 1] == 4.0f);
    CHECK(!keep[2 * plane + 0 * 4 + 3] && !keep[2 * plane + 2 * 4 + 0]);
    for (size_t g = 1; g < 7; g++) {
        size_t n = 0;
        for (size_t t = 0; t < plane; t++) n += keep[g * plane + t];
        CHECK(n >= 1 && n <= 4);
    }
    free(pixels);
    CHECK(!h3_codec_mask_video(NULL, frames, width, height, &profile, keep, NULL, NULL, NULL));
}

/* The rows the plan counts once the masks are known: a picture and a
 * video with native masks. The video's text encoder count is Qwen's (in
 * its two-frame blocks), not the DiT mask's. */
static void test_plan_drops(void) {
    uint8_t picture_dit[6] = {1, 0, 1, 0, 1, 0};
    uint8_t picture_vlm[6] = {1, 1, 1, 0, 1, 1};
    uint8_t video_dit[10] = {1, 0, 0, 1, 0, 0, 1, 0, 0, 0};
    uint8_t video_vlm[10] = {1, 0, 0, 1, 0, 0, 1, 0, 0, 0};
    uint8_t *dit[2] = {picture_dit, video_dit};
    uint8_t *vlm[2] = {picture_vlm, video_vlm};
    size_t tokens[2] = {6, 10};
    size_t blocks[2] = {SIZE_MAX, 2};
    h3_codecopsd_config codec;
    memset(&codec, 0, sizeof(codec));
    codec.mask_method = 1;
    codec.prune_text_encoder = 1;
    size_t dit_dropped = 0, text_dropped = 0;
    /* First run: the picture's mask and the video's block count. */
    h3_codec_mask_drops(&codec, 2, dit, vlm, tokens, blocks, SIZE_MAX,
                        &dit_dropped, &text_dropped);
    CHECK(dit_dropped == 3 + 7 && text_dropped == 1 + 2);
    /* Without the block count (as a cache hit used to plan), the video's
     * DiT mask is counted: 8, not the 3 the text encoder left out. */
    h3_codec_mask_drops(&codec, 2, dit, vlm, tokens, NULL, SIZE_MAX,
                        &dit_dropped, &text_dropped);
    CHECK(dit_dropped == 10 && text_dropped == 1 + 7);
    /* A cache hit: the count the cached presentation gives. */
    h3_codec_mask_drops(&codec, 2, dit, vlm, tokens, NULL, 3,
                        &dit_dropped, &text_dropped);
    CHECK(dit_dropped == 10 && text_dropped == 3);
    /* The text encoder reads everything: nothing to drop there. */
    codec.prune_text_encoder = 0;
    h3_codec_mask_drops(&codec, 2, dit, vlm, tokens, blocks, 3,
                        &dit_dropped, &text_dropped);
    CHECK(dit_dropped == 10 && text_dropped == 0);
    /* A given mask replaces the picture's native one for the DiT, counted
     * once. */
    uint8_t given_keep[6] = {1, 0, 0, 0, 0, 1};
    h3_codecopsd_mask given = {0, given_keep, 6};
    codec.masks = &given;
    codec.mask_count = 1;
    h3_codec_mask_drops(&codec, 2, dit, vlm, tokens, blocks, SIZE_MAX,
                        &dit_dropped, &text_dropped);
    CHECK(dit_dropped == 4 + 7 && text_dropped == 0);
    /* Fixed masks only (no native ones). */
    uint8_t *none[2] = {NULL, NULL};
    codec.mask_method = 0;
    h3_codec_mask_drops(&codec, 2, none, none, tokens, NULL, SIZE_MAX,
                        &dit_dropped, &text_dropped);
    CHECK(dit_dropped == 4 && text_dropped == 0);
}

/* The text encoder rows a presentation left out, and the counts that
 * contradict each other. */
static void test_text_dropped(void) {
    size_t dropped = 99;
    CHECK(h3_codec_text_dropped(NULL, 0, 10, &dropped) && dropped == 0);
    dropped = 99;
    CHECK(h3_codec_text_dropped(NULL, 10, 10, &dropped) && dropped == 0);
    uint8_t keep[5] = {1, 0, 1, 0, 1};
    CHECK(h3_codec_text_dropped(keep, 5, 3, &dropped) && dropped == 2);
    uint8_t all[3] = {1, 1, 1};
    CHECK(h3_codec_text_dropped(all, 3, 3, &dropped) && dropped == 0);
    dropped = 99;
    CHECK(!h3_codec_text_dropped(keep, 5, 6, &dropped) && dropped == 99);
    CHECK(!h3_codec_text_dropped(keep, 5, 4, &dropped) && dropped == 99);
    CHECK(!h3_codec_text_dropped(keep, 5, 2, &dropped) && dropped == 99);
    CHECK(!h3_codec_text_dropped(NULL, 10, 9, &dropped) && dropped == 99);
}

/* The check after the masks: the same counts pass, more or fewer rows on
 * either side are reported. */
static void test_rows_differ(void) {
    CHECK(!h3_codec_rows_differ(1333, 4292, 1333, 4292));
    CHECK(h3_codec_rows_differ(1552, 4292, 1333, 4292));
    CHECK(h3_codec_rows_differ(1333, 4292, 1552, 4292));
    CHECK(h3_codec_rows_differ(1333, 4511, 1333, 4292));
    CHECK(h3_codec_rows_differ(1333, 4292, 1333, 6624));
    CHECK(h3_codec_rows_differ(1552, 5007, 1552, 6624));
}

/* The rule planning and generation share (h3_codecopsd_problem): Pika H3
 * Flex with its Ref2VA references may prune, and takes the reference-row
 * LoRA at strength 1 or none. */
static void test_problem(void) {
    char error[256];
    h3_reference refs[3] = {{0}};
    refs[0].kind = H3_REFERENCE_IMAGE;
    refs[1].kind = H3_REFERENCE_VIDEO;
    refs[2].kind = H3_REFERENCE_AUDIO;
    h3_params params = H3_PARAMS_DEFAULT;
    params.references = refs;
    params.reference_count = 3;
    h3_codecopsd_config codec = {0};
    codec.struct_size = sizeof(codec);
    codec.profile_version = H3_CODECOPSD_PROFILE_VERSION;
    codec.mask_method = H3_CODEC_MASK_NATIVE_V1;
    codec.prune_text_encoder = 1;
    CHECK(!h3_codecopsd_problem(&params, NULL, error, sizeof(error)));
    CHECK(!h3_codecopsd_problem(&params, &codec, error, sizeof(error)));
    params.sampler = H3_SAMPLER_PIKA_FLEX;
    CHECK(!h3_codecopsd_problem(&params, &codec, error, sizeof(error)));
    codec.adapter_path = "/nonexistent/codecopsd_ref2va.safetensors";
    codec.strength = 1.0f;
    CHECK(!h3_codecopsd_problem(&params, &codec, error, sizeof(error)));
    codec.strength = 0.5f;
    CHECK(h3_codecopsd_problem(&params, &codec, error, sizeof(error)) == error);
    CHECK(strstr(error, "strength 1 or none"));
    params.sampler = H3_SAMPLER_EULER;
    CHECK(!h3_codecopsd_problem(&params, &codec, error, sizeof(error)));
    params.sampler = H3_SAMPLER_PIKA_FLEX;
    codec.strength = 1.0f;
    params.fast_attention = 1;
    CHECK(h3_codecopsd_problem(&params, &codec, error, sizeof(error)));
    CHECK(strstr(error, "fast attention"));
    codec.strength = 0.0f;
    CHECK(!h3_codecopsd_problem(&params, &codec, error, sizeof(error)));
    params.fast_attention = 0;
    codec.strength = 1.0f;
    codec.adapter_path = NULL;
    CHECK(h3_codecopsd_problem(&params, &codec, error, sizeof(error)));
    codec.adapter_path = "/nonexistent/codecopsd_ref2va.safetensors";
    params.reference_count = 0;
    CHECK(h3_codecopsd_problem(&params, &codec, error, sizeof(error)));
    params.reference_count = 1;
    refs[0].kind = H3_REFERENCE_AUDIO;
    CHECK(h3_codecopsd_problem(&params, &codec, error, sizeof(error)));
    refs[0].kind = H3_REFERENCE_REFMOD;
    CHECK(h3_codecopsd_problem(&params, &codec, error, sizeof(error)));
    codec.struct_size = 8;
    CHECK(h3_codecopsd_problem(&params, &codec, error, sizeof(error)));
    CHECK(strstr(error, "unknown version"));
}

int main(void) {
    test_clip_grid();
    test_spec_example();
    test_ref2va_layout();
    test_kept_row_augmentation();
    test_qwen_positions();
    test_picture_masks();
    test_video_masks();
    test_plan_drops();
    test_text_dropped();
    test_rows_differ();
    test_problem();
    printf("h3_codecopsd_tests: %d checks passed\n", tests_run);
    return 0;
}
