/* The model family and sampler tables (h3.h, h3_model_family.h): what each
 * family refuses, in the order h3_generate reports it. No GPU, no weights. */
#include "h3.h"
#include "h3_model_family.h"

#include <stdio.h>
#include <string.h>

static int checks, failures;
#define CHECK(condition) do { checks++; if (!(condition)) { failures++; \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); } } while (0)

static int is(const char *problem, const char *expected) {
    return expected ? problem && !strcmp(problem, expected) : problem == NULL;
}

static void check_flex(void) {
    const h3_model_family_desc *h3 = h3_model_family_of(0);
    h3_params p = H3_PARAMS_DEFAULT;
    p.sampler = H3_SAMPLER_PIKA_FLEX;
    p.steps = 6;
    h3_sigma_schedule grid = {0}, ordinary = {0};
    int rule = -1;
    CHECK(h3_video_sampling_build(h3, &p, 3, &grid, &rule));
    CHECK(grid.steps == 6 && rule == H3_SAMPLER_RENOISE);
    /* Independent rational values, rounded once to float. */
    const float video[] = {1, 36.f/37, 12.f/13, 4.f/5, 4.f/7, 1.f/3, 0};
    const float audio[] = {1, 9.f/10, 3.f/4, 1.f/2, 1.f/4, 1.f/9, 0};
    for (int i = 0; i <= 6; ++i) {
        CHECK(grid.video[i] == video[i]);
        CHECK(grid.audio[i] == audio[i]);
    }
    CHECK(!h3_pika_flex_schedule_build(6, NULL));
    CHECK(!h3_pika_flex_schedule_build(5, &grid));
    CHECK(!h3_pika_flex_schedule_build(7, &grid));
    CHECK(!h3_video_sampling_build(h3_model_family_of(1), &p, 3, &grid, &rule));
    CHECK(!h3_video_sampling_build(h3_model_family_image(), &p, 3, &grid, &rule));
    CHECK(!h3_video_sampling_build(h3, &p, 2, &grid, &rule));
    h3_lora adapter = {.path = "manual.safetensors", .strength = 1};
    p.lora_count = 1;
    p.loras = &adapter;
    p.audio_sigma_shift = 3;
    CHECK(!h3_model_family_problem(&h3->info, &p));
    const h3_params valid = p;
#define REJECT(field, value) do { p = valid; p.field = (value); \
    CHECK(!h3_video_sampling_build(h3, &p, 3, &grid, &rule)); } while (0)
    REJECT(steps, 2); REJECT(steps, 4); REJECT(steps, 7); REJECT(steps, 20);
    REJECT(core_reuse, 2); REJECT(denoise_reuse, 2); REJECT(token_reduction, 1);
    REJECT(dit_layers, 43); REJECT(video_sigmas, video); REJECT(video_sigma_count, 7);
    REJECT(audio_sigma_shift, 12); REJECT(forced_audio_path, "sound.wav");
    REJECT(continue_latent_path, "a.h3lt"); REJECT(initial_latent_path, "b.h3lt");
    REJECT(lora_count, 2); REJECT(loras, NULL); REJECT(reference_count, 1);
#undef REJECT
    p = valid;
    adapter.strength = 0.5f;
    CHECK(h3_model_family_problem(&h3->info, &p));
    adapter.strength = 1;
    h3_reference ref = {.kind = H3_REFERENCE_IMAGE, .path = "picture.png"};
    p.reference_count = 1;
    p.references = &ref;
    CHECK(!h3_model_family_problem(&h3->info, &p));
    ref.kind = H3_REFERENCE_AUDIO; /* a sound alone */
    CHECK(h3_model_family_problem(&h3->info, &p));
    /* Nine pictures at most, and each has to be one. */
    h3_reference refs[10];
    for (int i = 0; i < 10; ++i)
        refs[i] = (h3_reference){.kind = H3_REFERENCE_IMAGE, .path = "picture.png"};
    p.references = refs;
    for (size_t count = 1; count <= 10; ++count) {
        p.reference_count = count;
        CHECK(!h3_model_family_problem(&h3->info, &p) == (count <= 9));
    }
    /* A video counts apart from them, and so does a sound. */
    h3_reference mixed[13];
    for (int i = 0; i < 13; ++i)
        mixed[i] = (h3_reference){
            .kind = i < 4 ? H3_REFERENCE_VIDEO : H3_REFERENCE_IMAGE, .path = "file"};
    p.references = mixed;
    for (size_t count = 1; count <= 4; ++count) {
        p.reference_count = count;
        CHECK(!h3_model_family_problem(&h3->info, &p) == (count <= 3));
    }
    p.references = mixed + 1;
    p.reference_count = 12; /* 3 videos and 9 pictures */
    CHECK(!h3_model_family_problem(&h3->info, &p));
    mixed[2].include_embedded_audio = 1;
    CHECK(!h3_model_family_problem(&h3->info, &p));
    mixed[2].include_embedded_audio = 0;
    p.references = mixed;
    p.reference_count = 13; /* 4 videos */
    CHECK(h3_model_family_problem(&h3->info, &p));
    mixed[0].kind = H3_REFERENCE_AUDIO; /* 1 sound, 3 videos, 9 pictures */
    CHECK(h3_model_family_problem(&h3->info, &p));
    p.reference_count = 12;
    CHECK(!h3_model_family_problem(&h3->info, &p));
    mixed[1].include_embedded_audio = mixed[2].include_embedded_audio = 1;
    CHECK(!h3_model_family_problem(&h3->info, &p));
    mixed[3].include_embedded_audio = 1; /* the fourth sound */
    CHECK(h3_model_family_problem(&h3->info, &p));
    mixed[1].include_embedded_audio = mixed[2].include_embedded_audio =
        mixed[3].include_embedded_audio = 0;
    p.references = mixed + 1;
    h3_reference sounds[5];
    for (int i = 0; i < 5; ++i)
        sounds[i] = (h3_reference){.kind = H3_REFERENCE_AUDIO, .path = "sound.wav"};
    sounds[0] = (h3_reference){.kind = H3_REFERENCE_IMAGE, .path = "picture.png"};
    h3_params q = p;
    q.references = sounds;
    for (size_t count = 1; count <= 5; ++count) {
        q.reference_count = count;
        CHECK(!h3_model_family_problem(&h3->info, &q) == (count <= 4));
    }
    const int others[] = {H3_REFERENCE_VIDEO_AUDIO, H3_REFERENCE_REFMOD};
    for (int i = 0; i < 2; ++i) {
        mixed[2].kind = others[i];
        CHECK(h3_model_family_problem(&h3->info, &p));
    }
    p = valid;
    CHECK(h3_serving_schedule_build(6, &ordinary));
    for (int id = H3_SAMPLER_EULER; id <= H3_SAMPLER_RENOISE; ++id) {
        p.sampler = id;
        CHECK(h3_video_sampling_build(h3, &p, 3, &grid, &rule));
        CHECK(rule == id && !memcmp(&grid, &ordinary, sizeof(grid)));
    }
}

int main(void) {
    check_flex();
    const h3_model_family_info *h3 = h3_model_family(H3_FAMILY_H3);
    const h3_model_family_info *hf = h3_model_family(H3_FAMILY_HYPERFLOW);
    const h3_model_family_info *image = h3_model_family(H3_FAMILY_H3_IMAGE);
    CHECK(h3 && hf && image && h3_model_family_count() == 3 && !h3_model_family(99));
    CHECK(!strcmp(h3->name, "h3") && !strcmp(hf->name, "hyperflow"));
    /* The still-image family: its own six steps, every block, no LoRA. */
    CHECK(!strcmp(image->name, "h3-image") && image->step_choice_count == 1 &&
          image->step_choices[0] == 6 && image->default_steps == 6 &&
          image->capabilities == 0);
    CHECK(h3_model_family_image()->info.id == H3_FAMILY_H3_IMAGE);
    CHECK(h3->step_choice_count == 0 && h3->default_steps == H3_DEFAULT_STEPS);
    CHECK(hf->step_choice_count == 3 && hf->step_choices[0] == 4 &&
          hf->step_choices[1] == 6 && hf->step_choices[2] == 8 && hf->default_steps == 6);
    CHECK(h3_model_family_of(0)->info.id == H3_FAMILY_H3 && !h3_model_family_of(0)->log_name);
    CHECK(h3_model_family_of(1)->info.id == H3_FAMILY_HYPERFLOW);

    h3_params params = H3_PARAMS_DEFAULT;
    /* Plain H3 takes everything. */
    params.steps = 20; params.lora_count = 2; params.sampler = H3_SAMPLER_RENOISE;
    params.dit_layers = 40; params.audio_sigma_shift = 2.0f;
    CHECK(is(h3_model_family_problem(h3, &params), NULL));

    /* HyperFlow, in h3_generate's order. */
    h3_params base = H3_PARAMS_DEFAULT;
    base.steps = 6;
    CHECK(is(h3_model_family_problem(hf, &base), NULL));
    params = base; params.steps = 5; params.lora_count = 1;
    CHECK(is(h3_model_family_problem(hf, &params), "it samples in 4, 6 or 8 steps"));
    params = base; params.lora_count = 1; params.sampler = H3_SAMPLER_RENOISE;
    CHECK(is(h3_model_family_problem(hf, &params), "LoRA adapters do not apply to it"));
    params = base; params.sampler = H3_SAMPLER_RENOISE; params.denoise_reuse = 2;
    CHECK(is(h3_model_family_problem(hf, &params), "it uses its own Euler sampler (no re-noise)"));
    const char *speed = "speed settings that skip blocks or evaluations do not apply to it";
    params = base; params.denoise_reuse = 2; CHECK(is(h3_model_family_problem(hf, &params), speed));
    params = base; params.core_reuse = 2; CHECK(is(h3_model_family_problem(hf, &params), speed));
    params = base; params.token_reduction = 1; CHECK(is(h3_model_family_problem(hf, &params), speed));
    params = base; params.dit_layers = 40; CHECK(is(h3_model_family_problem(hf, &params), speed));
    float sigmas[7] = {1, 0.9f, 0.7f, 0.5f, 0.3f, 0.1f, 0};
    params = base; params.video_sigmas = sigmas; params.audio_sigma_shift = 2.0f;
    CHECK(is(h3_model_family_problem(hf, &params), "it has its own sigma schedule"));
    params = base; params.audio_sigma_shift = 2.0f;
    CHECK(is(h3_model_family_problem(hf, &params), "its audio shift is fixed at 3"));
    params = base; params.audio_sigma_shift = 3.0f;
    CHECK(is(h3_model_family_problem(hf, &params), NULL));
    for (int steps = 4; steps <= 8; steps += 2) {
        params = base; params.steps = steps;
        CHECK(is(h3_model_family_problem(hf, &params), NULL));
    }

    /* Each family's schedule is the builder it replaced. */
    h3_sigma_schedule a, b;
    CHECK(h3_model_family_of(1)->build_schedule(6, 2.0f, &a) && h3_hyperflow_schedule_build(6, &b) &&
          !memcmp(&a, &b, sizeof(a)));
    CHECK(!h3_model_family_of(1)->build_schedule(5, 3.0f, &a));
    CHECK(h3_model_family_of(0)->build_schedule(20, 2.0f, &a) &&
          h3_serving_schedule_build_shifted(20, 2.0f, &b) && !memcmp(&a, &b, sizeof(a)));

    CHECK(h3_sampler_count() == 3 && !h3_sampler(3) && !h3_sampler(-1));
    CHECK(h3_sampler(H3_SAMPLER_PIKA_FLEX) &&
          h3_sampler(H3_SAMPLER_PIKA_FLEX)->evaluates_every_step &&
          !strcmp(h3_sampler(H3_SAMPLER_PIKA_FLEX)->name, "pika-flex"));
    CHECK(h3_sampler(H3_SAMPLER_EULER) && !h3_sampler(H3_SAMPLER_EULER)->evaluates_every_step);
    CHECK(h3_sampler(H3_SAMPLER_RENOISE) && h3_sampler(H3_SAMPLER_RENOISE)->evaluates_every_step);

    CHECK(h3_compute_mode_count() == 3 && !h3_compute_mode(3));
    CHECK(h3_compute_mode(H3_COMPUTE_ATTENTION_CACHE)->needs_tensor_ops &&
          h3_compute_mode(H3_COMPUTE_ATTENTION_CACHE)->needs_cache_file);
    CHECK(!h3_compute_mode(H3_COMPUTE_RESIDENT)->streams_blocks &&
          !h3_compute_mode(H3_COMPUTE_RESIDENT)->needs_tensor_ops);
    CHECK(h3_compute_mode(H3_COMPUTE_SSD_STREAMING)->streams_blocks &&
          !strcmp(h3_compute_mode(H3_COMPUTE_SSD_STREAMING)->name, "ssdStreaming"));

    if (failures) { fprintf(stderr, "%d of %d model family checks failed\n", failures, checks); return 1; }
    printf("h3 model family tests passed (%d checks)\n", checks);
    return 0;
}
