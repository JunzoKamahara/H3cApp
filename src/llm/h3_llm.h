#ifndef H3_LLM_H
#define H3_LLM_H

/* Text generation with a stock Qwen3-VL language model (the 4B and 2B that
 * the app's light text encoders keep as published): every layer, the final
 * norm and the vocabulary projection, with the weights resident on the GPU
 * and a key/value cache, so each new token costs one pass of one row.
 *
 * It reads the model folder only. It never loads an H3 key, projection or
 * LoRA: those map hidden states to H3's text rows and have nothing to do
 * with writing text. Text only for now (no picture input).
 * docs/plans/PROMPT_PLAN.ja.md 9.6 and L1. */

#include "h3_gpu.h"

#include <stddef.h>
#include <stdint.h>

typedef struct h3_llm h3_llm;

typedef struct {
    uint32_t layers, hidden, intermediate, query_heads, kv_heads, head_dim;
    uint32_t vocab;
    int tied;             /* the vocabulary projection is the input embedding */
    uint32_t capacity;    /* the longest context the cache holds */
    uint32_t batch;       /* rows one pass computes at most (longer inputs go
                             in pieces) */
    double load_seconds;
    size_t weight_bytes, cache_bytes;
} h3_llm_info;

/* capacity: the context to allocate the cache for (prompt and answer).
 * batch: the most rows one pass takes (a longer input goes in pieces); 0
 * for the whole capacity, so a prompt goes in one pass. */
h3_llm *h3_llm_open(const char *model_directory, const char *shader_source_path,
                    uint32_t capacity, uint32_t batch,
                    char *error, size_t error_size);
void h3_llm_free(h3_llm *llm);
const h3_llm_info *h3_llm_info_of(const h3_llm *llm);

/* The GPU's counters (time encoding, waiting, on the GPU) so far. */
int h3_llm_gpu_stats(const h3_llm *llm, h3_gpu_stats *stats);

/* Tokens in the cache. Rewinding to an earlier position forgets the rest. */
uint32_t h3_llm_position(const h3_llm *llm);
int h3_llm_rewind(h3_llm *llm, uint32_t position);

/* Appends tokens at the current position (a prompt, or one sampled token)
 * and, when logits is not NULL, writes the vocabulary logits (F32 [vocab],
 * from BF16) of the last of them. */
int h3_llm_append(h3_llm *llm, const uint32_t *ids, size_t count,
                  float *logits, char *error, size_t error_size);

#endif
