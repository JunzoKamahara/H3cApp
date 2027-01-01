#ifndef H3_SEE_H
#define H3_SEE_H

/* Experimental, environment only (docs/plans/SEE_SOL_ATTENTION_PLAN.ja.md):
 * SEE-Attn's head groups applied to Sol Direct's route decision, no
 * training. Off unless H3_SEE_TAU_TABLE, H3_SEE_POSITION or
 * H3_SEE_FORCE_EXACT is set; an experiment that was asked for and cannot
 * run stops the generation with an error, never falls back.
 *
 *   H3_SEE_TAU_TABLE=file   little-endian f32 [step 2][layer 50][head 56]
 *                           (tools/see_attn/prepare_groups.py); original
 *                           layer numbers, blocks 0 and 1 are not read
 *   H3_SEE_GROUPS=file      u8 [layer 50][head 56], 1 temporal, 0 spatial
 *   H3_SEE_POSITION=T|S|TS  window position bias for those heads (B2);
 *                           needs H3_SEE_GROUPS
 *   H3_SEE_LAMBDA, H3_SEE_C_T, H3_SEE_C_S   lambda and the offsets c
 *                           (default 0), H3_SEE_TAU_MIN / _MAX (0.1 / 1.5)
 *   H3_SEE_NO_SHIFT=1       temporal cells without the per-layer shift
 *   H3_SEE_FORCE_EXACT=L:H  every key block exact for head H of layer L
 *   H3_SEE_COUNTS=file      (diagnostic) route counts per step, layer and
 *                           head appended to file as CSV after the DiT
 *
 * A head's tau is the table's, or the generation's Sol tau when there is
 * no table. */

#include <stddef.h>
#include <stdint.h>

#define H3_SEE_STEPS 2u
#define H3_SEE_LAYERS 50u
#define H3_SEE_HEADS 56u

/* Same layout as ccv's ccv_nnc_mfa_sol_tile_t: one per 64-row key block. */
typedef struct {
    uint8_t cell[9];  /* video tokens per 3x3 spatial cell (temporal heads) */
    uint8_t count;    /* video tokens in the block; 0 when it has none */
    uint8_t n0, n1;   /* tokens in time chunk g0 / g1 (spatial heads) */
    int16_t g0, g1;   /* chunk t / 5, -1 for the first and last frame */
} h3_see_tile;

typedef struct {
    int active;
    int has_table, has_groups;
    float tau[H3_SEE_STEPS * H3_SEE_LAYERS * H3_SEE_HEADS];
    uint8_t temporal[H3_SEE_LAYERS * H3_SEE_HEADS];
    unsigned position;   /* bit 0 temporal heads, bit 1 spatial heads */
    float lambda, c_temporal, c_spatial, tau_min, tau_max;
    int shift;           /* 1 unless H3_SEE_NO_SHIFT */
    int force_layer, force_head; /* -1: none */
    const char *counts_path;
    char table_sha256[65], groups_sha256[65];
} h3_see_config;

/* Reads the environment into `config` (inactive when nothing is set).
 * Returns 0 with a message for a file that is missing, has the wrong size
 * or holds values out of range, or an inconsistent setting. */
int h3_see_configure(h3_see_config *config, char *error, size_t error_size);

/* The per-layer window offset of SEE-Attn's temporal heads. */
uint32_t h3_see_shift(unsigned layer, uint32_t size);

/* Fills `blocks` tiles for a sequence of `rows` rows whose last F*H*W rows,
 * from `video_start`, are the target video in time, y, x order (H, W in
 * tokens). Blocks that hold any row before the video get count 0 (Sol
 * keeps them exact). *cells_valid is 0 when H or W is not a multiple of 3
 * (the temporal cells are then zero). Returns 0 when the shape does not fit
 * (rows - video_start != F*H*W, a block spanning more than two time chunks,
 * a block over 255 tokens). */
int h3_see_build_tiles(h3_see_tile *tiles, uint32_t blocks,
                       uint32_t block_size, uint32_t rows,
                       uint32_t video_start, uint32_t frames,
                       uint32_t height, uint32_t width, unsigned layer,
                       int shift, int *cells_valid,
                       char *error, size_t error_size);

/* Token pairs of tiles a and b that the window prefers: temporal
 * (same cell) or spatial (chunks at most one apart, anchors with all). */
uint32_t h3_see_tile_hits(const h3_see_tile *a, const h3_see_tile *b,
                          int temporal);

#endif
