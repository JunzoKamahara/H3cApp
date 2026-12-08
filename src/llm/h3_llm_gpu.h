#ifndef H3_LLM_GPU_H
#define H3_LLM_GPU_H

/* The one GPU kernel text generation needs that the engine does not have:
 * causal grouped-query attention of new query rows over a key/value cache.
 * It is compiled from its own source (h3_llm_gpu.m) into its own library,
 * so the engine's shader file and libh3.a are untouched. */

#include "h3_gpu.h"

#include <stddef.h>
#include <stdint.h>

typedef struct h3_llm_kernels h3_llm_kernels;

h3_llm_kernels *h3_llm_kernels_create(h3_gpu *gpu, char *error,
                                      size_t error_size);
void h3_llm_kernels_free(h3_llm_kernels *kernels);

/* output, query: BF16 [rows, query_heads, head_dim], the rows at positions
 * past .. past + rows - 1. key_cache, value_cache: BF16 [capacity, kv_heads,
 * head_dim] holding positions 0 .. past + rows - 1. Row r attends to
 * positions 0 .. past + r. With past 0 the arithmetic and its order are
 * h3_gpu_gqa_causal_bf16's (the kernel the text encoder uses). Encoded into
 * the GPU's open command stream (h3_gpu_begin). */
int h3_llm_gqa_cached_bf16(h3_llm_kernels *kernels, h3_gpu *gpu,
                           h3_gpu_tensor *output, const h3_gpu_tensor *query,
                           const h3_gpu_tensor *key_cache,
                           const h3_gpu_tensor *value_cache,
                           uint32_t rows, uint32_t past,
                           uint32_t query_heads, uint32_t kv_heads,
                           uint32_t head_dim, float scale);

/* output BF16 [rows, output_dim] = input BF16 [rows, input_dim] x weight^T,
 * weight BF16 [output_dim, input_dim], for 1 .. H3_LLM_ROWS_MAX rows (the
 * decode step): one SIMD group per output column reading the weight row in
 * order, which the engine's general tiled linear does not do for one row.
 * input_dim a multiple of 4. */
#define H3_LLM_ROWS_MAX 8
int h3_llm_linear_rows_bf16(h3_llm_kernels *kernels, h3_gpu *gpu,
                            h3_gpu_tensor *output, const h3_gpu_tensor *input,
                            const h3_gpu_tensor *weight, uint32_t rows,
                            uint32_t input_dim, uint32_t output_dim);

/* Attention of one query row (the decode step, head_dim 128) over `keys`
 * cached positions, split into blocks of H3_LLM_DECODE_BLOCK keys and
 * combined. scratch: F32, at least query_heads x blocks x 130 values. */
#define H3_LLM_DECODE_BLOCK 256
int h3_llm_decode_attention_bf16(h3_llm_kernels *kernels, h3_gpu *gpu,
                                 h3_gpu_tensor *output, const h3_gpu_tensor *query,
                                 const h3_gpu_tensor *key_cache,
                                 const h3_gpu_tensor *value_cache,
                                 h3_gpu_tensor *scratch, uint32_t keys,
                                 uint32_t query_heads, uint32_t kv_heads,
                                 float scale);

/* The longest context the kernel holds a score row for on this GPU. */
uint32_t h3_llm_max_context(const h3_llm_kernels *kernels);

#endif
