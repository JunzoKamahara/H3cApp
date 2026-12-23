#ifndef H3_CODEC_LAYOUT_H
#define H3_CODEC_LAYOUT_H

/* CodecOPSD (reference-token pruning) host side: the pieces that need no
 * GPU and no weights. See docs/plans/CODECOPSD_SPEC.ja.md (§3, §6).
 *
 * A visual reference (picture or the frames of a reference video) has a
 * grid of T x H x W DiT rows, H and W counted in 32-pixel patches, flattened
 * as i = (t * H + y) * W + x - the order h3_layout_build emits its
 * H3_SEG_REF_IMAGE segment in and h3_dit_patchify_video writes its rows in.
 * A keep mask holds one byte per row: 0 = dropped, 1 = kept. */

#include "h3_codecopsd.h"
#include "h3_host.h"

#include <stddef.h>
#include <stdint.h>

/* The time grid of the H3 video VAE's 17-frame clips (upstream
 * codec_pruning.frame_groups with MINIMAX_H3): each clip of 17 frames gives
 * one step for its first frame and one for every 4 after it. frames = 17n+5
 * gives 5n+2 steps. Writes the first pixel frame of every step to starts
 * (when capacity allows) and returns the number of steps; 0 for frames < 1. */
size_t h3_codec_frame_groups(int frames, int *starts, size_t capacity);
int h3_codec_clip_latent_t(int frames);

/* One visual reference's keep mask, in the order the references' visual
 * parts appear in the layout (the n-th H3_SEG_REF_IMAGE segment). */
typedef struct {
    const uint8_t *keep;
    size_t count;          /* must equal that segment's rows */
} h3_codec_keep;

typedef struct {
    size_t start;
    size_t stop;           /* half-open */
} h3_row_range;

/* A dense layout with some rows left out. Every kept row keeps its
 * position (RoPE) and segment kind; segments stay in their order and the
 * physical rows are renumbered 0..seq_len-1. */
typedef struct {
    h3_layout layout;
    /* [layout.seq_len]: the dense row each kept row came from. */
    size_t *source_rows;
    /* The kept rows of the visual references, per H3_SEG_REF_IMAGE
     * segment, as ranges of the new sequence: the rows a reference-row
     * LoRA acts on. A segment's kept rows are contiguous in the new
     * sequence, so there is exactly one range per visual reference. */
    h3_row_range *reference_ranges;
    size_t reference_range_count;
    /* [video_condition_rows]: for each kept video condition row (the
     * H3_SEG_COND and H3_SEG_REF_IMAGE rows, in layout order), its row in
     * the dense video condition buffer. Audio condition rows are never
     * dropped. */
    size_t *condition_source_rows;
    size_t condition_rows;
    size_t dense_condition_rows;
} h3_codec_compaction;

/* visual: one keep mask per H3_SEG_REF_IMAGE segment (visual_count of
 * them; NULL / 0 keeps every reference row). text_keep: one byte per text
 * row (NULL keeps all), for a text encoder that read only some vision
 * tokens; at least one text row must stay. Every reference keeps at least
 * one row. layout.signature[0] becomes the kept text rows. */
int h3_layout_compact(const h3_layout *dense,
                      const h3_codec_keep *visual, size_t visual_count,
                      const uint8_t *text_keep,
                      h3_codec_compaction *out,
                      char *error, size_t error_size);
void h3_codec_compaction_free(h3_codec_compaction *compaction);

/* out[j] = rows[source_rows[j]], each row `width` floats. */
int h3_codec_gather_rows(const float *rows, size_t row_count, size_t width,
                         const size_t *source_rows, size_t count,
                         float *out);

/* The seeded augmentation of one visual reference's kept rows, without
 * the dense copy: rows[j] (width floats, width even) is the reference's
 * dense row source_rows[j] (ascending), and gets exactly the draws that
 * h3_augment_conditions gives that dense row (the generator restarted at
 * seed for the reference, jumped ahead over the dropped rows). */
int h3_codec_augment_kept_rows(float *rows, const size_t *source_rows,
                               size_t count, size_t width, uint64_t seed);

/* Qwen's 3-axis mRoPE positions [3][S] -> [3][K]: dst[a*K+j] =
 * src[a*S+rows[j]] (the dense presentation's positions, not recomputed). */
int h3_codec_gather_positions(const uint32_t *src, size_t sequence,
                              const size_t *rows, size_t count,
                              uint32_t *dst);

/* The prepared-DiT cache key of a CodecOPSD request: base plus the
 * profile, the strength and a SHA-256 of every mask (reference index,
 * length, bytes, in the order given). NULL codec: a copy of base. */
char *h3_codec_prepared_key(const char *base, const h3_codecopsd_config *codec);

/* The text encoder rows a pruned presentation left out: the zero bytes of
 * dense_keep, which must also be dense_rows - tokens. NULL dense_keep: the
 * text encoder read every row, 0. Returns 0, leaving *dropped as it was,
 * when the counts contradict each other. */
int h3_codec_text_dropped(const uint8_t *dense_keep, size_t dense_rows,
                          size_t tokens, size_t *dropped);

/* The rows a request leaves out once its masks are known, for the plan.
 * DiT: every mask in codec->masks, and the native mask (dit, per reference
 * index, NULL where none) of each other reference. Text encoder, with
 * codec->prune_text_encoder only: known_text_dropped when it is not
 * SIZE_MAX (the whole count, read from the encoded presentation);
 * otherwise per reference with a native mask, text_dropped[index] when
 * text_dropped is given and that is not SIZE_MAX (a video's count in the
 * blocks Qwen reads), else what its text encoder mask vlm drops. */
void h3_codec_mask_drops(const h3_codecopsd_config *codec,
                         size_t reference_count, uint8_t *const *dit,
                         uint8_t *const *vlm, const size_t *tokens,
                         const size_t *text_dropped,
                         size_t known_text_dropped, size_t *dit_dropped,
                         size_t *text_dropped_total);

/* Whether a generation's rows differ from what its plan counted once the
 * masks were known: the text encoder's tokens, or the DiT's sequence after
 * the masks' rows are left out. */
int h3_codec_rows_differ(size_t planned_text, size_t planned_dit,
                         size_t text, size_t dit);

/* Why the settings cannot run with these parameters, written into error
 * (and returned), or NULL when they can; NULL codec: nothing to refuse.
 * The one rule for planning and generation (h3_plan_generation_ex,
 * h3_generate_ex). With Pika H3 Flex the reference-row LoRA runs at
 * strength 1 or not at all. */
const char *h3_codecopsd_problem(const h3_params *params,
                                 const h3_codecopsd_config *codec,
                                 char *error, size_t size);

#endif
