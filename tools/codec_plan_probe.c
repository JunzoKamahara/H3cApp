/* h3_plan_generation_ex for a request (docs/plans/CODECOPSD_SPEC.ja.md T09):
 * the upper-bound plan, the floor, needs_mask and the pictures' share.
 * Reads no weights and decodes no media.
 *
 * usage: h3_codec_plan_probe <model dir> <picture>[;<picture>...]
 *        [width height frames [max]]
 * PROBE_LORA=<adapter> adds the reference-row LoRA (strength 1),
 * PROBE_PRUNE=0 leaves the text encoder whole. */
#include "h3.h"
#include "h3_codecopsd.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void show(const char *name, const h3_plan *plan) {
    static const char *verdicts[] = {"ok", "tight", "TOO LARGE"};
    printf("%-6s %-9s text %6zu (vision %6zu)  DiT %6zu (references %6zu)  "
           "peak %5.1f GiB in the %s\n", name, verdicts[plan->verdict],
           plan->text_tokens, plan->vision_tokens, plan->dit_tokens,
           plan->dit_reference_tokens,
           (double)plan->peak_bytes / (1024.0 * 1024.0 * 1024.0), plan->peak_stage);
    if (plan->message[0]) printf("       %s\n", plan->message);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model dir> <picture>[;<picture>...] "
                "[width height frames [max]]\n", argv[0]);
        return 2;
    }
    h3_reference references[16];
    size_t count = 0;
    char *list = strdup(argv[2]);
    for (char *item = strtok(list, ";"); item && count < 16; item = strtok(NULL, ";"))
        references[count++] = (h3_reference){.kind = H3_REFERENCE_IMAGE, .path = item};
    h3_ctx *ctx = h3_load_dir(argv[1]);
    if (!ctx) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    h3_params params = H3_PARAMS_DEFAULT;
    params.width = argc > 4 ? atoi(argv[3]) : 672;
    params.height = argc > 4 ? atoi(argv[4]) : 384;
    params.frames = argc > 5 ? atoi(argv[5]) : 124;
    params.reference_image_size = argc > 6 && !strcmp(argv[6], "max") ?
        H3_REFERENCE_IMAGE_MAX : H3_REFERENCE_IMAGE_MATCH;
    params.references = references;
    params.reference_count = count;
    h3_codecopsd_config codec = {sizeof(codec), H3_CODECOPSD_PROFILE_VERSION,
                                 0.0f, NULL, 0, NULL, 1, 1};
    const char *prune = getenv("PROBE_PRUNE");
    codec.prune_text_encoder = !(prune && !strcmp(prune, "0"));
    codec.adapter_path = getenv("PROBE_LORA");
    if (codec.adapter_path && *codec.adapter_path) codec.strength = 1.0f;
    char prompt[4096] = "A scene with";
    for (size_t i = 0; i < count; i++)
        snprintf(prompt + strlen(prompt), sizeof(prompt) - strlen(prompt),
                 " the subject of <Picture %zu>,", i + 1);
    strncat(prompt, " in soft light.", sizeof(prompt) - strlen(prompt) - 1);
    h3_plan dense;
    h3_codecopsd_plan plan;
    plan.struct_size = sizeof(plan);
    if (!h3_plan_generation(ctx, prompt, &params, &dense) ||
        !h3_plan_generation_ex(ctx, prompt, &params, &codec, &plan)) {
        fprintf(stderr, "cannot plan: %s\n", dense.message);
        return 1;
    }
    show("off", &dense);
    show("upper", &plan.plan);
    show("floor", &plan.floor);
    printf("needs_mask %u, pictures %.1f%% of the DiT's rows%s\n", plan.needs_mask,
           100.0 * plan.picture_share,
           plan.limited_speedup ? " (little or no speed-up)" : "");
    h3_free(ctx);
    return 0;
}
