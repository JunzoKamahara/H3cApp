/* CodecOPSD and the generation cache (docs/plans/CODECOPSD_SPEC.ja.md T07): one
 * context with every cache on runs a sequence of requests - off, native
 * masks, the same again, another seed, fixed masks with the same count in
 * other places, off again, native masks without text pruning - and each
 * final latent must equal the one the same request gives with the cache
 * off (a second context), byte for byte. Which runs hit which cache is in
 * the log ("conditioning cache hit", "prepared DiT cache hit").
 *
 * usage: h3_codec_cache_check <model dir> <out dir> <reference>[;...] [prompt]
 * A reference is a picture, or "video:<file>" a video (without its sound).
 * Needs the released weights; not in `make test`. */
#include "h3.h"
#include "h3_codecopsd.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *name;
    int codec;          /* 0: h3_generate */
    int native;         /* mask_method 1 */
    int prune;
    int fixed;          /* 1, 2: fixed masks, kept half first or second */
    uint64_t seed;
} request;

static h3_reference g_refs[8];
static size_t g_ref_count;
static size_t g_tokens[8];      /* DiT tokens per reference, from a native run */
static uint8_t *g_fixed[8];

static int run(h3_ctx *ctx, const char *out, const char *tag, const request *r,
               const char *prompt, char *latent, size_t latent_size) {
    h3_params params = H3_PARAMS_DEFAULT;
    params.width = 672;
    params.height = 384;
    params.frames = 22;
    params.steps = 4;
    params.seed = r->seed;
    params.references = g_refs;
    params.reference_count = g_ref_count;
    char video[1024];
    snprintf(video, sizeof(video), "%s/%s_%s.mp4", out, tag, r->name);
    snprintf(latent, latent_size, "%s/%s_%s.latent", out, tag, r->name);
    params.output_path = video;
    params.save_latent_path = latent;
    h3_codecopsd_config codec = {sizeof(codec), H3_CODECOPSD_PROFILE_VERSION,
                                 0.0f, NULL, 0, NULL, 0, 0};
    h3_codecopsd_mask masks[8];
    if (r->native) codec.mask_method = 1;
    codec.prune_text_encoder = (uint32_t)r->prune;
    if (r->fixed) {
        for (size_t i = 0; i < g_ref_count; i++) {
            size_t n = g_tokens[i];
            free(g_fixed[i]);
            g_fixed[i] = calloc(n ? n : 1, 1);
            for (size_t t = 0; t < n; t++)
                g_fixed[i][t] = r->fixed == 1 ? t < n / 2 : t >= n - n / 2;
            masks[i] = (h3_codecopsd_mask){i, g_fixed[i], n};
        }
        codec.masks = masks;
        codec.mask_count = g_ref_count;
    }
    h3_codecopsd_stats stats;
    memset(&stats, 0, sizeof(stats));
    stats.struct_size = sizeof(stats);
    fprintf(stderr, "\n== %s %s ==\n", tag, r->name);
    h3_result *result = r->codec ? h3_generate_ex(ctx, prompt, &params, &codec, &stats)
                                 : h3_generate(ctx, prompt, &params);
    if (!result) {
        fprintf(stderr, "%s %s failed: %s\n", tag, r->name, h3_last_error(ctx));
        return 0;
    }
    if (r->native && !g_tokens[0])
        for (size_t i = 0; i < stats.reference_count && i < 8; i++)
            g_tokens[stats.references[i].reference_index] = stats.references[i].dit_total;
    if (r->codec)
        printf("%s %-14s DiT %zu -> %zu, text %zu -> %zu\n", tag, r->name,
               stats.dit_sequence_before, stats.dit_sequence_after,
               stats.text_rows_before, stats.text_rows_after);
    h3_result_free(result);
    return 1;
}

static unsigned char *slurp(const char *path, size_t *size) {
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    fseek(file, 0, SEEK_END);
    long n = ftell(file);
    fseek(file, 0, SEEK_SET);
    unsigned char *data = malloc(n > 0 ? (size_t)n : 1);
    *size = data && fread(data, 1, (size_t)n, file) == (size_t)n ? (size_t)n : 0;
    fclose(file);
    return data;
}

static int same(const char *a, const char *b) {
    size_t na = 0, nb = 0;
    unsigned char *x = slurp(a, &na), *y = slurp(b, &nb);
    int equal = x && y && na && na == nb && !memcmp(x, y, na);
    free(x);
    free(y);
    return equal;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model dir> <out dir> <reference>[;...] [prompt]\n", argv[0]);
        return 2;
    }
    char *list = strdup(argv[3]);
    for (char *item = strtok(list, ";"); item && g_ref_count < 8; item = strtok(NULL, ";")) {
        int video = !strncmp(item, "video:", 6);
        g_refs[g_ref_count++] = (h3_reference){
            .kind = video ? H3_REFERENCE_VIDEO : H3_REFERENCE_IMAGE,
            .path = video ? item + 6 : item};
    }
    const char *prompt = argc > 4 ? argv[4] :
        "The old fisherman from <Picture 1> and the elderly woman from "
        "<Picture 2> sit side by side on a wooden bench in a small harbor "
        "town and share a cup of tea.";
    const request runs[] = {
        {"off_s7", 0, 0, 0, 0, 7},
        {"native_s7", 1, 1, 1, 0, 7},
        {"native_s7_again", 1, 1, 1, 0, 7},
        {"native_s42", 1, 1, 1, 0, 42},
        {"fixed1_s7", 1, 0, 0, 1, 7},
        {"fixed2_s7", 1, 0, 0, 2, 7},
        {"off_s7_again", 0, 0, 0, 0, 7},
        {"native_noprune_s7", 1, 1, 0, 0, 7},
    };
    /* What each cached run must equal: a run of the same request, or the
     * uncached one (-1: only that). */
    const int equal_to[] = {-1, -1, 1, -1, -1, -1, 0, -1};
    const int count = (int)(sizeof(runs) / sizeof(runs[0]));
    h3_ctx *cached = h3_load_dir(argv[1]);
    h3_ctx *plain = h3_load_dir(argv[1]);
    if (!cached || !plain) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    h3_cache_set_targets(cached, H3_CACHE_ALL);
    h3_cache_set_targets(plain, 0);
    char latents[16][1024], reference[1024];
    int failures = 0;
    for (int i = 0; i < count; i++) {
        if (!run(cached, argv[2], "cached", &runs[i], prompt, latents[i], sizeof(latents[i])))
            return 1;
        if (equal_to[i] >= 0) {
            int ok = same(latents[i], latents[equal_to[i]]);
            printf("%-18s = cached %-18s %s\n", runs[i].name, runs[equal_to[i]].name,
                   ok ? "same" : "DIFFERENT");
            failures += !ok;
        }
    }
    /* The uncached references, in the second context. */
    for (int i = 0; i < count; i++) {
        if (equal_to[i] >= 0) continue;
        if (!run(plain, argv[2], "plain", &runs[i], prompt, reference, sizeof(reference)))
            return 1;
        int ok = same(latents[i], reference);
        printf("%-18s = uncached              %s\n", runs[i].name, ok ? "same" : "DIFFERENT");
        failures += !ok;
    }
    int distinct = !same(latents[4], latents[5]);
    printf("fixed1 and fixed2 differ: %s\n", distinct ? "yes" : "NO");
    failures += !distinct;
    h3_free(cached);
    h3_free(plain);
    printf("h3_codec_cache_check: %s\n", failures ? "FAILED" : "passed");
    return failures != 0;
}
