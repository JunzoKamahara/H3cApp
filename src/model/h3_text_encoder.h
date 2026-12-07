#ifndef H3_TEXT_ENCODER_H
#define H3_TEXT_ENCODER_H

#include "h3_gpu.h"

#include <stddef.h>
#include <stdint.h>

#define H3_TEXT_HIDDEN_SIZE 5120u

typedef struct {
    size_t tokens;
    size_t width;
    uint16_t *values;
    h3_gpu_stats gpu_stats;
    /* Optional DiT modality tag per presentation row: 1 for language and 0
     * for the Qwen vision span including its boundary tokens. */
    uint8_t *tags;
    /* Set when the presentation was read with some vision rows left out
     * (CodecOPSD): which of its dense_rows rows the embedding's rows are,
     * one byte per dense row. NULL: every row. */
    uint8_t *dense_keep;
    size_t dense_rows;
} h3_text_embedding;

typedef void (*h3_text_progress)(int completed_layers, int total_layers,
                                 void *opaque);

typedef struct {
    size_t start;
    size_t tokens;
    const uint16_t *embeddings;
    const uint16_t *deepstack[3];
    /* Values per embedding row; 0 is H3's 5120. Must be the language
     * model's width. */
    size_t width;
} h3_text_vision_span;

/* Run the released first 50 Qwen3-VL language layers. The caller owns the
 * returned BF16 values and releases them with h3_text_embedding_free(). */
int h3_text_encode_bf16(const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size);

/* The same text rows from a small Qwen3-VL and a ClipProj projection
 * (h3_text_projection.h) instead of H3's own text encoder: the layers of
 * `weight_directory` up to the hidden state the projection reads, then the
 * projection. A token ID of H3's own tags is refused unless the projection
 * was fitted with them. */
int h3_text_encode_projected_bf16(const char *weight_directory,
                                  const char *projection_path,
                                  const char *shader_source_path,
                                  const uint32_t *token_ids, size_t token_count,
                                  h3_text_progress progress,
                                  void *progress_opaque,
                                  h3_text_embedding *output,
                                  char *error, size_t error_size);

/* Run the same 50 decoder layers with Qwen3-VL presentation spans. The base
 * token embedding at every span is replaced by vision embeddings; deepstack
 * rows are added after language layers 0, 1, and 2. position_ids is axis-major
 * [3,tokens], and tags carries the DiT modality tag for every text row. */
int h3_text_encode_multimodal_bf16(
                        const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        const h3_text_vision_span *spans, size_t span_count,
                        const uint32_t *position_ids, const uint8_t *tags,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size);

/* The same presentation through a small Qwen3-VL and a projection (as
 * h3_text_encode_projected_bf16): the small model's own vision tower gave
 * the spans; every row, a picture's too, goes through the projection. */
int h3_text_encode_multimodal_projected_bf16(
                        const char *weight_directory,
                        const char *projection_path,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        const h3_text_vision_span *spans, size_t span_count,
                        const uint32_t *position_ids, const uint8_t *tags,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size);

/* Prefix form used by parity tooling to localize a multimodal mismatch. */
int h3_text_encode_multimodal_layers_bf16(
                        const char *weight_directory,
                        const char *shader_source_path,
                        const uint32_t *token_ids, size_t token_count,
                        const h3_text_vision_span *spans, size_t span_count,
                        const uint32_t *position_ids, const uint8_t *tags,
                        int layer_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size);
void h3_text_embedding_free(h3_text_embedding *embedding);

#endif
