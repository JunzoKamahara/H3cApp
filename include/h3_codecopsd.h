#ifndef H3_CODECOPSD_PUBLIC_H
#define H3_CODECOPSD_PUBLIC_H

/* CodecOPSD: generation with some of the visual references' DiT rows left
 * out (plans/CODECOPSD_SPEC.ja.md §3.1). h3_generate is h3_generate_ex
 * with codec == NULL; its contract and struct sizes are unchanged.
 *
 * Experimental: fixed masks from a development harness, the reference-row
 * LoRA from a file (unit 2), no text-encoder pruning yet. */

#include "h3.h"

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
    /* Masks of the picture references computed in the process from the
     * pixels the VAE reads: 0 none (only `masks`), 1 native-v1, 2
     * native-v2 (plans/CODECOPSD_VERIFY.ja.md). A reference named in
     * `masks` keeps that mask; video references are not masked yet. */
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

h3_result *h3_generate_ex(h3_ctx *ctx, const char *prompt,
                          const h3_params *params,
                          const h3_codecopsd_config *codec,
                          h3_codecopsd_stats *stats);

#endif
