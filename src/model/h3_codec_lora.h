#ifndef H3_CODEC_LORA_H
#define H3_CODEC_LORA_H

/* The CodecOPSD reference-row LoRA (docs/plans/CODECOPSD_SPEC.ja.md §5.2): a
 * rank-128 adapter on Q, K, V, the attention output, FC1 and FC2 of every
 * block (K and V only in the last one) that acts only on the visual
 * reference rows: y += strength * (alpha / rank) * B (A x). It is never
 * merged into the weights. Factors live on the GPU in BF16, A as
 * [rank, in] and B as [out, rank] (the h3_gpu_linear_bf16 weight layout),
 * the scale folded into B and FC1's B in the engine's [gate; value] order. */

#include "h3_gpu.h"

#include <stddef.h>
#include <stdint.h>

enum {
    H3_CODEC_LORA_Q,
    H3_CODEC_LORA_K,
    H3_CODEC_LORA_V,
    H3_CODEC_LORA_OUT,
    H3_CODEC_LORA_FC1,
    H3_CODEC_LORA_FC2,
    H3_CODEC_LORA_TARGETS,
    H3_CODEC_LORA_BLOCKS = 50,
    H3_CODEC_LORA_RANK = 128
};

typedef struct {
    h3_gpu_tensor *a[H3_CODEC_LORA_TARGETS];   /* NULL where absent */
    h3_gpu_tensor *b[H3_CODEC_LORA_TARGETS];
} h3_codec_lora_block;

typedef struct h3_codec_lora {
    h3_codec_lora_block blocks[H3_CODEC_LORA_BLOCKS];
    float strength;
    float alpha;
    size_t bytes;              /* GPU bytes of the factors */
    double load_seconds;
} h3_codec_lora;

/* Reads a CodecOPSD adapter (safetensors, F32/BF16/F16 factors,
 * metadata gazer=codec) and uploads it. strength > 0. */
h3_codec_lora *h3_codec_lora_load(h3_gpu *gpu, const char *path,
                                  float strength, char *error,
                                  size_t error_size);
void h3_codec_lora_free(h3_codec_lora *lora);

/* What h3_codec_lora_load would hold on the GPU for this file (BF16
 * factors), from its header alone; 0 when it cannot be read. */
uint64_t h3_codec_lora_bytes(const char *path);

/* Input and output widths of a target. */
uint32_t h3_codec_lora_in(int target);
uint32_t h3_codec_lora_out(int target);

#endif
