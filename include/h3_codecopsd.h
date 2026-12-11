#ifndef H3_CODECOPSD_PUBLIC_H
#define H3_CODECOPSD_PUBLIC_H

/* CodecOPSD: generation with some of the visual references' DiT rows left
 * out (docs/plans/CODECOPSD_SPEC.ja.md §3.1). h3_generate is h3_generate_ex
 * with codec == NULL; its contract and struct sizes are unchanged.
 *
 * Experimental: masks given or computed from the pictures and videos,
 * text-encoder pruning, the reference-row LoRA from a file. With a codec
 * config, reference videos are encoded in 17-frame clips (5n + 2 steps,
 * the grid the masks and the released pipelines use). */

#include "h3.h"
#include "h3_image.h"

#include <stddef.h>
#include <stdint.h>

#define H3_CODECOPSD_PROFILE_VERSION 1u
#define H3_CODECOPSD_MAX_REFERENCES 16

/* One visual reference's DiT keep mask: one byte per DiT row of that
 * reference (0 = dropped, 1 = kept), T x H x W rows with H and W in
 * 32-pixel patches, flattened (t * H + y) * W + x. A visual reference with
 * no mask keeps every row. */
typedef struct {
    size_t reference_index;      /* index into h3_params.references */
    const uint8_t *dit_keep;
    size_t count;
} h3_codecopsd_mask;

typedef struct {
    uint32_t struct_size;        /* sizeof(h3_codecopsd_config) */
    uint32_t profile_version;    /* H3_CODECOPSD_PROFILE_VERSION */
    float strength;              /* reference-row LoRA; 0: none */
    const h3_codecopsd_mask *masks;
    size_t mask_count;
    /* The CodecOPSD adapter (safetensors, gazer=codec) when strength > 0. */
    const char *adapter_path;
    /* Masks of the visual references computed in the process from the
     * pixels the VAE reads: 0 none (only `masks`), 1 native-v1, 2
     * native-v2 (docs/plans/CODECOPSD_VERIFY.ja.md). Videos have native-v1
     * masks only (with 2, they are kept whole). A reference named in
     * `masks` keeps that mask. */
    uint32_t mask_method;
    /* With mask_method: the text encoder reads only the vision tokens the
     * pictures' text encoder masks keep (§5.1). */
    uint32_t prune_text_encoder;
} h3_codecopsd_config;

typedef struct {
    size_t reference_index;
    size_t dit_total;
    size_t dit_kept;
} h3_codecopsd_reference_stats;

/* Cleared when the call starts, filled when it succeeds. */
typedef struct {
    uint32_t struct_size;        /* sizeof(h3_codecopsd_stats) */
    size_t reference_count;      /* visual references, in input order */
    h3_codecopsd_reference_stats references[H3_CODECOPSD_MAX_REFERENCES];
    size_t dit_sequence_before;
    size_t dit_sequence_after;
    size_t text_rows_before;     /* the text encoder's presentation */
    size_t text_rows_after;
} h3_codecopsd_stats;

/* The memory plan of h3_generate_ex before any picture is read
 * (docs/plans/CODECOPSD_SPEC.ja.md §7). The masks are not known yet, so `plan`
 * is h3_plan_generation's with every row (an upper bound) and the
 * reference-row LoRA's factors; `floor` the same with each picture keeping
 * one token (with mask_method; the most its masks can take away; it is
 * `plan` without). needs_mask: `plan` would be refused but `floor` would
 * not, so h3_generate_ex goes on to the masks and decides there, before
 * the text encoder (counts_actual in its log); the floor models pictures
 * only. picture_share: the picture and video references' rows in the
 * DiT's sequence, the most the masks can leave out; limited_speedup when
 * it is under 8%, where the run gains little or nothing (slower with the
 * LoRA, docs/plans/CODECOPSD_VERIFY.ja.md §6). A reference video's VAE encode,
 * which masks do not shorten, is most of such a run (§10).
 * Returns 0 as h3_plan_generation does. */
typedef struct {
    uint32_t struct_size;        /* sizeof(h3_codecopsd_plan) */
    uint32_t needs_mask;
    uint32_t limited_speedup;
    double picture_share;
    h3_plan plan;
    h3_plan floor;
} h3_codecopsd_plan;

int h3_plan_generation_ex(const h3_ctx *ctx, const char *prompt,
                          const h3_params *params,
                          const h3_codecopsd_config *codec,
                          h3_codecopsd_plan *plan);

h3_result *h3_generate_ex(h3_ctx *ctx, const char *prompt,
                          const h3_params *params,
                          const h3_codecopsd_config *codec,
                          h3_codecopsd_stats *stats);

/* MiniMax H3 Image edits with CodecOPSD (unit 6): pruning only. The
 * references' DiT rows the masks drop are left out of the sequence, and
 * with prune_text_encoder the shared Qwen3-VL-32B reads only the vision
 * tokens the text encoder masks keep. Masks are on each reference's
 * 32-pixel grid at the size its latent is encoded at
 * (h3_image_reference_canvas), computed from that picture with
 * mask_method; strength must be 0 and adapter_path NULL; not P-H3-Image;
 * text pruning not with a light text encoder. codec NULL is
 * h3_image_generate. stats (may be NULL) is filled on success. */
int h3_image_generate_ex(h3_image_ctx *ctx, const h3_image_params *params,
                         const h3_codecopsd_config *codec,
                         h3_image_result *result, h3_codecopsd_stats *stats,
                         char *error, size_t error_size);

#endif
