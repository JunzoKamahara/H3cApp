#ifndef H3_LLM_TEXT_H
#define H3_LLM_TEXT_H

/* What text generation needs around h3_llm: Qwen's chat form, picking the
 * next token, and JSON strings for the worker's lines. */

#include "h3_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

enum {
    H3_LLM_IM_START = 151644,
    H3_LLM_IM_END = 151645,      /* the end of an answer */
    H3_LLM_END_OF_TEXT = 151643  /* also ends one (generation_config.json) */
};

/* <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n
 * <|im_start|>assistant\n (system may be NULL). Special tokens split the
 * text the way transformers' apply_chat_template does. The caller frees the
 * result. NULL on failure, with the reason in error. */
uint32_t *h3_llm_chat_ids(const h3_tokenizer *tokenizer, const char *system,
                          const char *user, size_t *count,
                          char *error, size_t error_size);

uint32_t h3_llm_argmax(const float *logits, uint32_t vocab);

/* Temperature, then top-k, then top-p, as transformers' warpers; xorshift
 * seeded by seed. temperature 0 is greedy. */
typedef struct h3_llm_sampler h3_llm_sampler;
h3_llm_sampler *h3_llm_sampler_new(uint32_t vocab);
void h3_llm_sampler_free(h3_llm_sampler *sampler);
void h3_llm_sampler_seed(h3_llm_sampler *sampler, uint64_t seed);
uint32_t h3_llm_sample(h3_llm_sampler *sampler, const float *logits,
                       double temperature, uint32_t top_k, double top_p);

void h3_llm_print_json_string(FILE *out, const char *text);

#endif
