#include "h3_llm_text.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int push(uint32_t **ids, size_t *count, size_t *capacity,
                const uint32_t *piece, size_t length) {
    if (*count + length > *capacity) {
        size_t wanted = (*count + length) * 2;
        uint32_t *grown = realloc(*ids, wanted * sizeof(**ids));
        if (!grown) return 0;
        *ids = grown;
        *capacity = wanted;
    }
    memcpy(*ids + *count, piece, length * sizeof(*piece));
    *count += length;
    return 1;
}

static int push_text(const h3_tokenizer *tokenizer, uint32_t **ids, size_t *count,
                     size_t *capacity, const char *text,
                     char *error, size_t error_size) {
    uint32_t *piece = NULL;
    size_t length = 0;
    if (!*text) return 1;
    if (!h3_tokenizer_encode(tokenizer, text, 0, &piece, &length, error, error_size))
        return 0;
    int ok = push(ids, count, capacity, piece, length);
    h3_tokenizer_ids_free(piece);
    return ok;
}

uint32_t *h3_llm_chat_ids(const h3_tokenizer *tokenizer, const char *system,
                          const char *user, size_t *count,
                          char *error, size_t error_size) {
    size_t capacity = 4096;
    uint32_t *ids = malloc(capacity * sizeof(*ids));
    *count = 0;
    if (!ids) return NULL;
    const uint32_t start = H3_LLM_IM_START, end = H3_LLM_IM_END;
    const char *roles[2] = {"system\n", "user\n"};
    const char *bodies[2] = {system, user};
    for (int message = 0; message < 2; message++) {
        if (!bodies[message]) continue;
        size_t length = strlen(roles[message]) + strlen(bodies[message]) + 1;
        char *text = malloc(length);
        if (!text) { free(ids); return NULL; }
        snprintf(text, length, "%s%s", roles[message], bodies[message]);
        int ok = push(&ids, count, &capacity, &start, 1) &&
                 push_text(tokenizer, &ids, count, &capacity, text, error, error_size) &&
                 push(&ids, count, &capacity, &end, 1) &&
                 push_text(tokenizer, &ids, count, &capacity, "\n", error, error_size);
        free(text);
        if (!ok) { free(ids); return NULL; }
    }
    if (!(push(&ids, count, &capacity, &start, 1) &&
          push_text(tokenizer, &ids, count, &capacity, "assistant\n", error, error_size))) {
        free(ids);
        return NULL;
    }
    return ids;
}

uint32_t h3_llm_argmax(const float *logits, uint32_t vocab) {
    uint32_t best = 0;
    for (uint32_t index = 1; index < vocab; index++)
        if (logits[index] > logits[best]) best = index;
    return best;
}

typedef struct { uint32_t id; float logit; } candidate;

struct h3_llm_sampler {
    uint32_t vocab;
    uint64_t state;
    candidate *scratch;
};

h3_llm_sampler *h3_llm_sampler_new(uint32_t vocab) {
    h3_llm_sampler *sampler = calloc(1, sizeof(*sampler));
    if (!sampler) return NULL;
    sampler->vocab = vocab;
    sampler->state = 1;
    sampler->scratch = malloc((size_t)vocab * sizeof(*sampler->scratch));
    if (!sampler->scratch) { free(sampler); return NULL; }
    return sampler;
}

void h3_llm_sampler_free(h3_llm_sampler *sampler) {
    if (!sampler) return;
    free(sampler->scratch);
    free(sampler);
}

void h3_llm_sampler_seed(h3_llm_sampler *sampler, uint64_t seed) {
    sampler->state = seed ? seed : 1;
}

static double uniform(h3_llm_sampler *sampler) {
    sampler->state ^= sampler->state << 13;
    sampler->state ^= sampler->state >> 7;
    sampler->state ^= sampler->state << 17;
    return (double)(sampler->state >> 11) / 9007199254740992.0;
}

static int by_logit(const void *a, const void *b) {
    float x = ((const candidate *)a)->logit, y = ((const candidate *)b)->logit;
    return x < y ? 1 : x > y ? -1 : 0;
}

uint32_t h3_llm_sample(h3_llm_sampler *sampler, const float *logits,
                       double temperature, uint32_t top_k, double top_p) {
    uint32_t vocab = sampler->vocab;
    if (temperature <= 0.0) return h3_llm_argmax(logits, vocab);
    candidate *scratch = sampler->scratch;
    for (uint32_t index = 0; index < vocab; index++) {
        scratch[index].id = index;
        scratch[index].logit = (float)(logits[index] / temperature);
    }
    qsort(scratch, vocab, sizeof(*scratch), by_logit);
    uint32_t kept = top_k && top_k < vocab ? top_k : vocab;
    double maximum = scratch[0].logit, total = 0.0;
    for (uint32_t index = 0; index < kept; index++)
        total += exp(scratch[index].logit - maximum);
    double running = 0.0;
    uint32_t cut = kept;
    for (uint32_t index = 0; index < kept; index++) {
        running += exp(scratch[index].logit - maximum) / total;
        if (running >= top_p) { cut = index + 1; break; }
    }
    double mass = 0.0;
    for (uint32_t index = 0; index < cut; index++)
        mass += exp(scratch[index].logit - maximum);
    double pick = uniform(sampler) * mass;
    for (uint32_t index = 0; index < cut; index++) {
        pick -= exp(scratch[index].logit - maximum);
        if (pick <= 0.0) return scratch[index].id;
    }
    return scratch[cut - 1].id;
}

void h3_llm_print_json_string(FILE *out, const char *text) {
    fputc('"', out);
    for (const unsigned char *c = (const unsigned char *)text; c && *c; c++) {
        if (*c == '"' || *c == '\\') fprintf(out, "\\%c", *c);
        else if (*c == '\n') fputs("\\n", out);
        else if (*c == '\r') fputs("\\r", out);
        else if (*c == '\t') fputs("\\t", out);
        else if (*c < 0x20) fprintf(out, "\\u%04x", *c);
        else fputc(*c, out);
    }
    fputc('"', out);
}
