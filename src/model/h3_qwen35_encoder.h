#ifndef H3_QWEN35_ENCODER_H
#define H3_QWEN35_ENCODER_H

#include "h3_text_encoder.h"
#include "h3_tokenizer.h"

#include <stddef.h>
#include <stdint.h>

/* Qwen3.5 (Gated DeltaNet layers with full attention every few layers) as
 * H3's text encoder: the model's first layers, an optional LoRA added to
 * their weights as they are read, and a projection (h3_text_projection.h)
 * to H3's 5120-wide text rows. docs/plans/QWEN35_ENCODER_PLAN.ja.md: Q1, text;
 * Q2, pictures.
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

/* A picture for the encoder: F32 [3, height, width] in [0, 1], height and
 * width multiples of 32, at the size the generation gives it. */
typedef struct {
    const float *pixels;
    int height;
    int width;
} h3_qwen35_picture;

/* The same with pictures (plan Q2), presented as the H3 projection of
 * Qwen3.5 was trained: for each picture its label (label, a format with
 * one %zu for n; NULL is "<Picture %zu>: ", H3's video models'), then
 * <|vision_start|>, the picture's rows from Qwen3.5's vision tower (the
 * LoRA added to it too) and <|vision_end|>; then the prompt. Positions are
 * Qwen3.5's multimodal ones (a picture's rows on its grid). The output's
 * tags are 0 for a picture's rows and its two boundary rows, 1 elsewhere.
 * With no picture it is h3_qwen35_encode_projected_bf16. */
int h3_qwen35_encode_pictures_bf16(const char *weight_directory,
                                   const char *projection_path,
                                   const char *lora_path,
                                   float lora_strength,
                                   const char *shader_source_path,
                                   const char *prompt,
                                   const h3_qwen35_picture *pictures,
                                   size_t picture_count,
                                   const char *label,
                                   h3_text_progress progress,
                                   void *progress_opaque,
                                   h3_text_embedding *output,
                                   uint32_t **token_ids, size_t *token_count,
                                   char *error, size_t error_size);

/* The number of rows h3_qwen35_encode_pictures_bf16 gives for the prompt
 * and pictures of these sizes (the pictures' pixels are not read), cut by
 * the Qwen3.5 tokenizer given (the model folder's tokenizer.json). */
int h3_qwen35_row_count(const h3_tokenizer *tokenizer, const char *prompt,
                        const h3_qwen35_picture *pictures,
                        size_t picture_count, const char *label,
                        size_t *rows,
                        char *error, size_t error_size);

#endif
