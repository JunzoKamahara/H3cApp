#include "h3_model_family.h"

#include <stddef.h>

static int h3_family_schedule(int steps, float audio_shift, h3_sigma_schedule *schedule) {
    return h3_serving_schedule_build_shifted(steps, audio_shift, schedule);
}

static int hyperflow_family_schedule(int steps, float audio_shift, h3_sigma_schedule *schedule) {
    (void)audio_shift;
    return h3_hyperflow_schedule_build(steps, schedule);
}

static const h3_model_family_desc families[] = {
    {
        .info = {
            .id = H3_FAMILY_H3, .name = "h3", .label = "MiniMax H3",
            .step_choice_count = 0, .default_steps = H3_DEFAULT_STEPS,
            .capabilities = H3_CAN_LORA | H3_CAN_RENOISE | H3_CAN_STEP_REUSE |
                            H3_CAN_LAYER_SKIP | H3_CAN_CUSTOM_SIGMAS |
                            H3_CAN_AUDIO_SHIFT | H3_CAN_ATTENTION_CACHE |
                            H3_CAN_ADALN_CURVE,
        },
        .build_schedule = h3_family_schedule,
    },
    {
        /* Its own distilled 4/6/8-step sampler and none of the H3
         * speed-ups that change blocks or steps (h3_hyperflow.h). */
        .info = {
            .id = H3_FAMILY_HYPERFLOW, .name = "hyperflow", .label = "HyperFlow H3 Flash",
            .step_choices = {4, 6, 8}, .step_choice_count = 3, .default_steps = 6,
            .capabilities = 0,
        },
        .log_name = "HyperFlow",
        .steps_problem = "it samples in 4, 6 or 8 steps",
        .build_schedule = hyperflow_family_schedule,
    },
    {
        /* Still images (h3_image.h): the checkpoint's own six-step grid
         * with one output head per step, all of its blocks, no audio. Its
         * schedule comes from the checkpoint, not from a step count. */
        .info = {
            .id = H3_FAMILY_H3_IMAGE, .name = "h3-image", .label = "MiniMax H3 Image",
            .step_choices = {6}, .step_choice_count = 1, .default_steps = 6,
            /* Its AdaLN curve is in the checkpoint; no file of ours applies. */
            .capabilities = 0,
        },
        .log_name = "H3 Image",
        .steps_problem = "it samples in 6 steps",
    },
};

int h3_model_family_count(void) {
    return (int)(sizeof(families) / sizeof(*families));
}

static const h3_model_family_desc *family_desc(int id) {
    for (size_t i = 0; i < sizeof(families) / sizeof(*families); i++)
        if (families[i].info.id == id) return &families[i];
    return NULL;
}

const h3_model_family_info *h3_model_family(int id) {
    const h3_model_family_desc *desc = family_desc(id);
    return desc ? &desc->info : NULL;
}

const h3_model_family_desc *h3_model_family_of(int two_time) {
    return family_desc(two_time ? H3_FAMILY_HYPERFLOW : H3_FAMILY_H3);
}

const h3_model_family_desc *h3_model_family_image(void) {
    return family_desc(H3_FAMILY_H3_IMAGE);
}

const char *h3_model_family_problem(const h3_model_family_info *family,
                                    const h3_params *params) {
    if (!family || !params) return NULL;
    if (params->sampler == H3_SAMPLER_PIKA_FLEX) {
        if (family->id != H3_FAMILY_H3)
            return "Pika H3 Flex requires the standard H3 video transformer";
        if (params->steps != 6)
            return "Pika H3 Flex requires exactly 6 steps";
        if (params->video_sigmas || params->video_sigma_count ||
            (params->audio_sigma_shift != 0.0f && params->audio_sigma_shift != 3.0f))
            return "Pika H3 Flex fixes both sigma grids and audio shift 3";
        if (params->denoise_reuse != 1 || params->core_reuse != 1 ||
            params->token_reduction || params->dit_layers != H3_DEFAULT_DIT_LAYERS)
            return "Pika H3 Flex P0 requires all 50 layers, no reuse or token reduction";
        if (params->initial_latent_path || params->continue_latent_path ||
            params->forced_audio_path)
            return "Pika H3 Flex P0 requires fresh video and audio latents";
        if (params->lora_count > 1 || (params->lora_count &&
            (!params->loras || !params->loras[0].path || !*params->loras[0].path ||
             params->loras[0].strength != 1.0f)))
            return "Pika H3 Flex P0 takes one matching adapter at strength 1 or none for a control";
        if (params->reference_count && !params->references)
            return "Pika H3 Flex has no reference list";
        size_t images = 0, videos = 0, sounds = 0;
        for (size_t i = 0; i < params->reference_count; i++) {
            const h3_reference *reference = &params->references[i];
            if (reference->kind == H3_REFERENCE_IMAGE) {
                images++;
            } else if (reference->kind == H3_REFERENCE_VIDEO) {
                videos++;
                if (reference->include_embedded_audio) sounds++;
            } else if (reference->kind == H3_REFERENCE_AUDIO) {
                sounds++;
            } else {
                return "Pika H3 Flex takes images, videos and sounds as references";
            }
        }
        /* Pika counts a video's own sound as part of the video; here it
         * takes one of the 3 sounds, as for every other Ref2VA run. */
        if (images > 9 || videos > 3 || sounds > 3 || params->reference_count > 12)
            return "Pika H3 Flex takes up to 9 reference images, 3 videos and 3 sounds, 12 files in all";
        if (sounds && !images && !videos)
            return "Pika H3 Flex needs a picture or a video beside a reference sound";
    }
    unsigned can = family->capabilities;
    if (family->step_choice_count) {
        int found = 0;
        for (int i = 0; i < family->step_choice_count; i++)
            if (family->step_choices[i] == params->steps) found = 1;
        if (!found) {
            const h3_model_family_desc *desc = family_desc(family->id);
            return desc && desc->steps_problem ? desc->steps_problem
                                               : "it does not sample in that many steps";
        }
    }
    if (!(can & H3_CAN_LORA) && params->lora_count)
        return "LoRA adapters do not apply to it";
    if (!(can & H3_CAN_RENOISE) && params->sampler != H3_SAMPLER_EULER)
        return "it uses its own Euler sampler (no re-noise)";
    if ((!(can & H3_CAN_STEP_REUSE) &&
         (params->denoise_reuse != 1 || params->core_reuse != 1 ||
          params->token_reduction)) ||
        (!(can & H3_CAN_LAYER_SKIP) && params->dit_layers != H3_DEFAULT_DIT_LAYERS))
        return "speed settings that skip blocks or evaluations do not "
               "apply to it";
    if (!(can & H3_CAN_CUSTOM_SIGMAS) && params->video_sigmas)
        return "it has its own sigma schedule";
    if (!(can & H3_CAN_AUDIO_SHIFT) && params->audio_sigma_shift > 0.0f &&
        params->audio_sigma_shift != (float)H3_AUDIO_SIGMA_SHIFT)
        return "its audio shift is fixed at 3";
    return NULL;
}

int h3_video_sampling_build(const h3_model_family_desc *family,
                            const h3_params *params, float audio_shift,
                            h3_sigma_schedule *schedule, int *step_rule) {
    if (!family || !family->build_schedule || !params || !schedule || !step_rule)
        return 0;
    if (params->sampler == H3_SAMPLER_PIKA_FLEX) {
        if (h3_model_family_problem(&family->info, params) || audio_shift != 3.0f)
            return 0;
        *step_rule = H3_SAMPLER_RENOISE;
        return h3_pika_flex_schedule_build(params->steps, schedule);
    }
    *step_rule = params->sampler;
    return family->build_schedule(params->steps, audio_shift, schedule);
}

static const h3_sampler_info samplers[] = {
    {H3_SAMPLER_EULER, "euler", 0},
    /* Predicts the clean latent and re-noises it to the next sigma. */
    {H3_SAMPLER_RENOISE, "renoise", 1},
    {H3_SAMPLER_PIKA_FLEX, "pika-flex", 1},
};

int h3_sampler_count(void) {
    return (int)(sizeof(samplers) / sizeof(*samplers));
}

const h3_sampler_info *h3_sampler(int id) {
    for (size_t i = 0; i < sizeof(samplers) / sizeof(*samplers); i++)
        if (samplers[i].id == id) return &samplers[i];
    return NULL;
}

static const h3_compute_mode_info compute_modes[] = {
    {H3_COMPUTE_ATTENTION_CACHE, "attentionCache", 1, 1, 1},
    {H3_COMPUTE_RESIDENT, "resident", 0, 0, 0},
    {H3_COMPUTE_SSD_STREAMING, "ssdStreaming", 0, 0, 1},
};

int h3_compute_mode_count(void) {
    return (int)(sizeof(compute_modes) / sizeof(*compute_modes));
}

const h3_compute_mode_info *h3_compute_mode(int id) {
    for (size_t i = 0; i < sizeof(compute_modes) / sizeof(*compute_modes); i++)
        if (compute_modes[i].id == id) return &compute_modes[i];
    return NULL;
}
