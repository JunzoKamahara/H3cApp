/* MiniMax H3 Image (include/h3_image.h) from the command line - text to
 * image, or an edit of reference images: for checking the engine without
 * the app.
 *
 *   h3_image_cli <model dir> <prompt> <out.ppm> [WxH] [seed] [shaders.metal]
 *                [reference image | latent=<file> | short=<pixels> | plan |
 *                 init=<image> | strength=<0.05-1> | codecopsd=<1|2>[d]]...
 *
 * <model dir> holds transformer/, vae/, text_encoder/ and tokenizer/ (see
 * h3_image.h). codecopsd=1 edits with CodecOPSD native-v1 masks and text
 * encoder pruning (2: native-v2; a trailing d prunes the DiT rows only).
 * Reference images are numbered in the order given; the prompt
 * calls them <Picture 1>, <Picture 2>, ... latent=<file> gives the reference
 * before it its own latent (as the app saves one beside a generated image);
 * short=<pixels> is the longest short side a reference is encoded at
 * (default 2048); plan prints what the generation would take
 * (h3_image_plan) and generates nothing. init=<image> redraws that picture
 * (image to image, read at WxH) from the noise level strength= (default
 * 0.6). projection=<file> encoder=<folder> [lora=<file>] use a light text
 * encoder in place of the 32B (h3_image_params.text_projection). Writes an
 * 8-bit PPM and, next to
 * it, <out>.latent.f32:
 * the normalized latent [24, H/16, W/16] as raw little-endian F32. */
#include "h3_codecopsd.h"
#include "h3_image.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void progress(const char *phase, int completed, int total, void *opaque) {
    (void)opaque;
    if (completed == total || !strcmp(phase, "denoise"))
        fprintf(stderr, "%s %d/%d\n", phase, completed, total);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model dir> <prompt> <out.ppm> [WxH] [seed] "
                        "[shaders.metal] [reference image | latent=<file> | "
                        "short=<pixels> | text_encoder=<folder>]...\n", argv[0]);
        return 2;
    }
    int width = 1024, height = 1024;
    if (argc > 4 && sscanf(argv[4], "%dx%d", &width, &height) != 2) {
        fprintf(stderr, "the size is <width>x<height>, e.g. 1024x1024\n");
        return 2;
    }
    unsigned long long seed = argc > 5 ? strtoull(argv[5], NULL, 10) : 0;
    const char *shaders = argc > 6 ? argv[6] : "h3_shaders.metal";
    char error[512] = "";
    /* text_encoder=<folder>: a video model's FL2VA/text_encoder, read in
     * place of the model folder's own. */
    const char *text_encoder = NULL;
    for (int index = 7; index < argc; index++)
        if (!strncmp(argv[index], "text_encoder=", 13))
            text_encoder = argv[index] + 13;
    h3_image_ctx *ctx = h3_image_load_parts(argv[1], text_encoder, shaders,
                                            error, sizeof(error));
    if (!ctx) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    h3_image_reference references[H3_IMAGE_MAX_REFERENCES];
    memset(references, 0, sizeof(references));
    int reference_count = 0, short_edge = 0, plan_only = 0;
    const char *init_path = NULL;
    float init_strength = 0.6f;
    const char *projection = NULL, *encoder = NULL, *lora = NULL;
    h3_codecopsd_config codec = {.struct_size = sizeof(codec),
                                 .profile_version = H3_CODECOPSD_PROFILE_VERSION};
    int use_codec = 0;
    for (int index = 7; index < argc; index++) {
        if (!strcmp(argv[index], "plan")) {
            plan_only = 1;
        } else if (!strncmp(argv[index], "text_encoder=", 13)) {
            continue;
        } else if (!strncmp(argv[index], "short=", 6)) {
            short_edge = atoi(argv[index] + 6);
        } else if (!strncmp(argv[index], "latent=", 7)) {
            if (!reference_count) {
                fprintf(stderr, "latent= follows the reference it belongs to\n");
                return 2;
            }
            references[reference_count - 1].latent_path = argv[index] + 7;
        } else if (!strncmp(argv[index], "init=", 5)) {
            init_path = argv[index] + 5;
        } else if (!strncmp(argv[index], "strength=", 9)) {
            init_strength = (float)atof(argv[index] + 9);
        } else if (!strncmp(argv[index], "projection=", 11)) {
            projection = argv[index] + 11;
        } else if (!strncmp(argv[index], "encoder=", 8)) {
            encoder = argv[index] + 8;
        } else if (!strncmp(argv[index], "codecopsd=", 10)) {
            use_codec = 1;
            codec.mask_method = (uint32_t)atoi(argv[index] + 10);
            codec.prune_text_encoder = !strchr(argv[index] + 10, 'd');
        } else if (!strncmp(argv[index], "lora=", 5)) {
            lora = argv[index] + 5;
        } else if (reference_count == H3_IMAGE_MAX_REFERENCES) {
            fprintf(stderr, "at most %d references\n", H3_IMAGE_MAX_REFERENCES);
            return 2;
        } else {
            references[reference_count++].path = argv[index];
        }
    }
    h3_image_params params = {.prompt = argv[2], .width = width, .height = height,
                              .seed = seed, .progress = progress,
                              .references = references,
                              .reference_count = reference_count,
                              .reference_max_short_edge = short_edge,
                              .init_image_path = init_path,
                              .init_strength = init_strength,
                              .text_projection = projection,
                              .text_projection_encoder = encoder,
                              .text_projection_lora = lora};
    if (plan_only) {
        h3_plan plan;
        int planned = h3_image_plan(ctx, &params, &plan);
        const double gib = 1024.0 * 1024.0 * 1024.0;
        if (planned)
            printf("verdict %d: text %zu tokens (%zu vision), DiT %zu tokens "
                   "(%zu reference, %zu generated, cost x%.2f)\n"
                   "GiB: encoder %.2f, vision %.2f, text %.2f, DiT %.2f; peak "
                   "%.2f in the %s; this Mac %.0f\n%s\n", plan.verdict,
                   plan.text_tokens, plan.vision_tokens, plan.dit_tokens,
                   plan.dit_reference_tokens, plan.dit_generated_tokens,
                   plan.dit_cost_ratio, (double)plan.video_encoder_bytes / gib,
                   (double)plan.vision_encoder_bytes / gib,
                   (double)plan.text_encoder_bytes / gib,
                   (double)plan.dit_bytes / gib, (double)plan.peak_bytes / gib,
                   plan.peak_stage, (double)plan.memory_bytes / gib, plan.message);
        else
            fprintf(stderr, "%s\n", plan.message);
        h3_image_free(ctx);
        return planned ? 0 : 1;
    }
    h3_image_result result;
    h3_codecopsd_stats stats = {.struct_size = sizeof(stats)};
    if (!h3_image_generate_ex(ctx, &params, use_codec ? &codec : NULL, &result,
                              use_codec ? &stats : NULL, error,
                              sizeof(error))) {
        fprintf(stderr, "%s\n", error);
        h3_image_free(ctx);
        return 1;
    }
    printf("%dx%d, seed %llu, %d prompt tokens, %d steps: text %.1f s, "
           "denoise %.1f s, decode %.1f s\n", result.width, result.height,
           (unsigned long long)result.seed, result.prompt_tokens, result.steps,
           result.text_seconds, result.denoise_seconds, result.decode_seconds);
    for (int index = 0; index < result.reference_count; index++)
        printf("reference %d: encoded at %dx%d%s\n", index + 1,
               result.reference_width[index], result.reference_height[index],
               result.reference_from_latent[index] ? " (its own latent)" : "");
    if (result.reference_count)
        printf("%d text rows; references %.1f s\n", result.text_rows,
               result.reference_seconds);
    if (use_codec) {
        for (size_t index = 0; index < stats.reference_count; index++)
            printf("codecopsd reference %zu: DiT %zu of %zu rows\n",
                   stats.references[index].reference_index + 1,
                   stats.references[index].dit_kept,
                   stats.references[index].dit_total);
        printf("codecopsd DiT sequence %zu -> %zu, text rows %zu -> %zu\n",
               stats.dit_sequence_before, stats.dit_sequence_after,
               stats.text_rows_before, stats.text_rows_after);
    }
    FILE *out = fopen(argv[3], "wb");
    size_t values = (size_t)result.width * (size_t)result.height * 3;
    int ok = out && fprintf(out, "P6\n%d %d\n255\n", result.width, result.height) > 0 &&
             fwrite(result.rgb, 1, values, out) == values;
    if (out) ok = fclose(out) == 0 && ok;
    char latent_path[2048];
    snprintf(latent_path, sizeof(latent_path), "%s.latent.f32", argv[3]);
    FILE *latent = fopen(latent_path, "wb");
    size_t count = (size_t)24 * (size_t)result.latent_height * (size_t)result.latent_width;
    ok = latent && fwrite(result.latent, sizeof(float), count, latent) == count && ok;
    if (latent) ok = fclose(latent) == 0 && ok;
    h3_image_result_free(&result);
    h3_image_free(ctx);
    if (!ok) {
        fprintf(stderr, "cannot write %s\n", argv[3]);
        return 1;
    }
    printf("wrote %s\n", argv[3]);
    return 0;
}
