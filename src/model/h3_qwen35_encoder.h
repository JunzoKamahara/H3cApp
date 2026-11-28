#ifndef H3_QWEN35_ENCODER_H
#define H3_QWEN35_ENCODER_H

#include "h3_text_encoder.h"

#include <stddef.h>
#include <stdint.h>

/* Qwen3.5 (Gated DeltaNet layers with full attention every few layers) as
 * H3's text encoder: the model's first layers, an optional LoRA added to
 * their weights as they are read, and a projection (h3_text_projection.h)
 * to H3's 5120-wide text rows. plans/QWEN35_ENCODER_PLAN.ja.md, Q1: text
 * only.
 *
 * The folder is the release as published: config.json, tokenizer.json and
 * the weights, BF16 safetensors (Qwen/Qwen3.5-9B) or MLX's affine
 * quantization (mlx-community's -MLX-4bit). The sizes come from config.json
 * and are checked against the weights; the layer kinds from the weights'
 * names. */

/* 1 when the folder's weights are a Qwen3.5 language model. */
int h3_qwen35_is_model(const char *weight_directory);

/* The prompt is cut by the model's own tokenizer (H3's tags are plain text
 * to it); the rows are one per token, all tagged as language. lora_path
 * may be NULL; lora_strength scales it (1 as trained). token_ids, when not
 * NULL, receives the token IDs (the caller frees them with free()). */
int h3_qwen35_encode_projected_bf16(const char *weight_directory,
                                    const char *projection_path,
                                    const char *lora_path,
                                    float lora_strength,
                                    const char *shader_source_path,
                                    const char *prompt,
                                    h3_text_progress progress,
                                    void *progress_opaque,
                                    h3_text_embedding *output,
                                    uint32_t **token_ids, size_t *token_count,
                                    char *error, size_t error_size);

#endif
