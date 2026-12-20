/* h3_augment_conditions: the noise the engine mixes into its condition rows.
 * Pika H3 Flex with references draws it from one generator across the picture
 * references and leaves reference sound alone; everything else keeps the
 * released behaviour (the generator restarted at each span). No GPU, no
 * weights. */
#include "h3_private.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks, failures;
#define CHECK(condition) do { checks++; if (!(condition)) { failures++; \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); } } while (0)

enum { IMAGE = 4 * 6 / 4 * 96, CLIP = 3 * IMAGE, SOUND = 5 * 2 * 32,
       VIDEO = 2 * IMAGE + CLIP, AUDIO = 2 * SOUND };

/* Two pictures of one shape, a clip with its sound, and a sound. */
static const h3_layout_ref refs[] = {
    {H3_LAYOUT_REF_IMAGE, 1, 4, 6, 0},
    {H3_LAYOUT_REF_VIDEO, 3, 4, 6, 5},
    {H3_LAYOUT_REF_IMAGE, 1, 4, 6, 0},
    {H3_LAYOUT_REF_AUDIO, 0, 0, 0, 5},
};

static float clean_video[VIDEO], clean_audio[AUDIO];

static void expect(float *out, const float *in, size_t count, h3_rng *rng) {
    for (size_t i = 0; i < count; i++)
        out[i] = 0.999f * in[i] + 0.001f * h3_rng_normal(rng);
}

static void restart(float *out, const float *in, size_t count, uint64_t seed) {
    h3_rng rng;
    h3_rng_seed(&rng, seed);
    expect(out, in, count, &rng);
}

static int run(int sampler, uint64_t seed, const h3_layout_ref *list, size_t count,
               float *video, size_t video_count, float *audio, size_t audio_count) {
    h3_params params = H3_PARAMS_DEFAULT;
    params.sampler = sampler;
    params.seed = seed;
    params.reference_count = count;
    memcpy(video, clean_video, sizeof(clean_video));
    memcpy(audio, clean_audio, sizeof(clean_audio));
    return h3_augment_conditions(&params, 1, 96, 64, list, 0, 0, video, video_count,
                                 audio, audio_count);
}

/* How much of a reference sound is used (h3_reference_sound_limit). */
static void check_sound_limit(void) {
    h3_params params = H3_PARAMS_DEFAULT;
    int cut = -1;
    const int others[] = {H3_SAMPLER_EULER, H3_SAMPLER_RENOISE};
    for (int i = 0; i < 2; i++) {
        params.sampler = others[i];
        params.frames = 124;
        CHECK(h3_reference_sound_limit(&params, 0, &cut) == 480000 && !cut);
        CHECK(h3_reference_sound_limit(&params, 56, &cut) == 74667 && cut);
        CHECK(h3_reference_sound_limit(&params, 39, &cut) == 52000 && cut);
    }
    params.sampler = H3_SAMPLER_PIKA_FLEX; /* the output's length for both */
    CHECK(h3_reference_sound_limit(&params, 0, &cut) == 165333 && cut);
    CHECK(h3_reference_sound_limit(&params, 56, &cut) == 165333 && cut);
    params.frames = 120; /* made as 124 */
    CHECK(h3_reference_sound_limit(&params, 0, &cut) == 165333 && cut);
    params.frames = 22; /* the encoder needs 2 seconds */
    CHECK(h3_reference_sound_limit(&params, 22, &cut) == 64000 && cut);
    params.frames = 362;
    CHECK(h3_reference_sound_limit(&params, 0, &cut) == 480000 && cut);
}

int main(void) {
    check_sound_limit();
    static float video[VIDEO], audio[AUDIO], video2[VIDEO], audio2[AUDIO];
    static float want_video[VIDEO], want_audio[AUDIO];
    const uint64_t seeds[] = {0, 7, 42, 2026, UINT64_MAX};
    for (size_t i = 0; i < VIDEO; i++) clean_video[i] = (float)((int)(i % 97) - 48) / 16.0f;
    for (size_t i = 0; i < AUDIO; i++) clean_audio[i] = (float)((int)(i % 53) - 26) / 8.0f;

    for (size_t s = 0; s < sizeof(seeds) / sizeof(*seeds); s++) {
        const uint64_t seed = seeds[s];
        /* Pika: one stream over the pictures in order, sound untouched. */
        CHECK(run(H3_SAMPLER_PIKA_FLEX, seed, refs, 4, video, VIDEO, audio, AUDIO));
        restart(want_video, clean_video, VIDEO, seed + UINT64_C(7919));
        CHECK(!memcmp(video, want_video, sizeof(video)));
        CHECK(!memcmp(audio, clean_audio, sizeof(audio)));
        /* The same request again gives the same rows. */
        CHECK(run(H3_SAMPLER_PIKA_FLEX, seed, refs, 4, video2, VIDEO, audio2, AUDIO));
        CHECK(!memcmp(video, video2, sizeof(video)) && !memcmp(audio, audio2, sizeof(audio)));

        /* H3 (both of its samplers): restarted at each reference. */
        size_t at = 0;
        const size_t spans[] = {IMAGE, CLIP, IMAGE};
        for (int i = 0; i < 3; at += spans[i++])
            restart(want_video + at, clean_video + at, spans[i], seed);
        for (int i = 0; i < 2; i++)
            restart(want_audio + i * SOUND, clean_audio + i * SOUND, SOUND, seed + 1);
        for (int sampler = H3_SAMPLER_EULER; sampler <= H3_SAMPLER_RENOISE; sampler++) {
            CHECK(run(sampler, seed, refs, 4, video, VIDEO, audio, AUDIO));
            CHECK(!memcmp(video, want_video, sizeof(video)));
            CHECK(!memcmp(audio, want_audio, sizeof(audio)));
        }

        /* First and last frame: as before, with Pika too. */
        h3_params params = H3_PARAMS_DEFAULT;
        params.seed = seed;
        for (int i = 0; i < 2; i++)
            restart(want_video + i * IMAGE, clean_video + i * IMAGE, IMAGE, seed);
        for (int sampler = H3_SAMPLER_EULER; sampler <= H3_SAMPLER_PIKA_FLEX; sampler++) {
            params.sampler = sampler;
            memcpy(video, clean_video, sizeof(video));
            CHECK(h3_augment_conditions(&params, 0, 96, 64, NULL, 2, 0, video, 2 * IMAGE,
                                        NULL, 0));
            CHECK(!memcmp(video, want_video, 2 * IMAGE * sizeof(*video)));
            CHECK(!memcmp(video + 2 * IMAGE, clean_video + 2 * IMAGE, CLIP * sizeof(*video)));
        }
    }

    /* Two identical pictures get different noise. */
    const h3_layout_ref pair[] = {refs[0], refs[0]};
    memcpy(clean_video + IMAGE, clean_video, IMAGE * sizeof(*clean_video));
    CHECK(run(H3_SAMPLER_PIKA_FLEX, 42, pair, 2, video, 2 * IMAGE, audio, 0));
    CHECK(memcmp(video, video + IMAGE, IMAGE * sizeof(*video)));
    CHECK(run(H3_SAMPLER_EULER, 42, pair, 2, video, 2 * IMAGE, audio, 0));
    CHECK(!memcmp(video, video + IMAGE, IMAGE * sizeof(*video)));

    /* Nine pictures (Pika's limit) of mixed shapes: one stream in their
     * order, so swapping two changes the noise each of them gets. */
    {
        enum { WIDE = 4 * 4 / 4 * 96, SMALL = 4 * 2 / 4 * 96,
               NINE = 5 * WIDE + 4 * SMALL };
        _Static_assert(NINE <= VIDEO, "fits the buffers");
        h3_layout_ref nine[9];
        for (int i = 0; i < 9; i++)
            nine[i] = (h3_layout_ref){H3_LAYOUT_REF_IMAGE, 1, 4, i % 2 ? 2 : 4, 0};
        restart(want_video, clean_video, NINE, 42 + UINT64_C(7919));
        CHECK(run(H3_SAMPLER_PIKA_FLEX, 42, nine, 9, video, NINE, audio, 0));
        CHECK(!memcmp(video, want_video, NINE * sizeof(*video)));
        CHECK(!memcmp(video + NINE, clean_video + NINE, (VIDEO - NINE) * sizeof(*video)));
        size_t at[9], end = 0;
        for (int i = 0; i < 9; i++) { at[i] = end; end += i % 2 ? SMALL : WIDE; }
        CHECK(end == NINE);
        for (int i = 0; i < 9; i++)
            for (int j = i + 1; j < 9; j++) {
                int same = 1;
                for (int k = 0; k < SMALL && same; k++)
                    same = video[at[i] + k] - 0.999f * clean_video[at[i] + k] ==
                           video[at[j] + k] - 0.999f * clean_video[at[j] + k];
                CHECK(!same);
            }
        CHECK(!run(H3_SAMPLER_PIKA_FLEX, 42, nine, 8, video, NINE, audio, 0));
    }

    /* Rows that do not add up to the references are refused. */
    for (int sampler = H3_SAMPLER_EULER; sampler <= H3_SAMPLER_PIKA_FLEX; sampler++) {
        CHECK(!run(sampler, 42, refs, 4, video, VIDEO - 96, audio, AUDIO));
        CHECK(!run(sampler, 42, refs, 4, video, VIDEO, audio, AUDIO - 64));
        CHECK(!run(sampler, 42, refs, 3, video, VIDEO, audio, AUDIO));
        CHECK(!run(sampler, 42, refs, 1, video, VIDEO, audio, 0));
    }

    printf("h3_reference_noise_tests: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
