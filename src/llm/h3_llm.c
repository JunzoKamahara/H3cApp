#include "h3_llm.h"
#include "h3_llm_gpu.h"

#include "h3_gpu.h"
#include "h3_weights.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* The language model's fixed parts, as Qwen3-VL's text config has them for
 * the 2B and 4B (rope_theta 5,000,000, rms_norm_eps 1e-6, head_dim 128; for
 * text the three mRoPE axes carry the same position, so it is plain RoPE). */
enum { LLM_HEAD_DIM = 128, LLM_ROPE_HALF = LLM_HEAD_DIM / 2, LLM_MAX_LAYERS = 128 };
static const float LLM_RMS_EPSILON = 1e-6f;
static const double LLM_ROPE_THETA = 5000000.0;

typedef struct {
    h3_gpu_tensor *input_norm, *query, *key, *value, *query_norm, *key_norm;
    h3_gpu_tensor *attention_output, *post_norm, *gate, *up, *down;
    h3_gpu_tensor *key_cache, *value_cache;
} llm_layer;

struct h3_llm {
    h3_llm_info info;
    h3_weight_store *store;
    h3_gpu *gpu;
    h3_llm_kernels *kernels;
    llm_layer layers[LLM_MAX_LAYERS];
    h3_gpu_tensor *embedding, *final_norm, *head;
    /* activations for up to info.batch rows */
    h3_gpu_tensor *hidden, *norm, *query, *key, *value, *heads, *attention,
                  *gate, *up, *mlp, *rope_cos, *rope_sin, *last, *last_norm,
                  *logits, *decode_scratch;
    float *cos_host, *sin_host;
    uint16_t *logits_host;
    float inverse_frequency[LLM_ROPE_HALF];
    uint32_t position;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static float round_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    bits &= UINT32_C(0xffff0000);
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static float bf16_value(uint16_t bits) {
    uint32_t wide = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &wide, sizeof(value));
    return value;
}

static h3_gpu_tensor *load(h3_llm *llm, const char *name, uint64_t rows,
                           uint64_t columns, char *error, size_t error_size) {
    uint64_t shape[2] = {rows, columns};
    h3_gpu_tensor *tensor = h3_weight_load_bf16(llm->store, llm->gpu, name,
                                                columns ? 2 : 1, shape,
                                                error, error_size);
    if (tensor) llm->info.weight_bytes += (size_t)(rows * (columns ? columns : 1)) * 2;
    return tensor;
}

static int read_shape(h3_llm *llm, char *error, size_t error_size) {
    const h3_st_tensor *embed = h3_weight_find(
        llm->store, "model.language_model.embed_tokens.weight", NULL);
    const h3_st_tensor *query = h3_weight_find(
        llm->store, "model.language_model.layers.0.self_attn.q_proj.weight", NULL);
    const h3_st_tensor *key = h3_weight_find(
        llm->store, "model.language_model.layers.0.self_attn.k_proj.weight", NULL);
    const h3_st_tensor *gate = h3_weight_find(
        llm->store, "model.language_model.layers.0.mlp.gate_proj.weight", NULL);
    if (!embed || !query || !key || !gate || embed->ndim != 2 ||
        query->ndim != 2 || key->ndim != 2 || gate->ndim != 2) {
        fail(error, error_size, "not a Qwen3-VL language model (weights missing)");
        return 0;
    }
    h3_llm_info *S = &llm->info;
    S->vocab = (uint32_t)embed->shape[0];
    S->hidden = (uint32_t)embed->shape[1];
    S->head_dim = LLM_HEAD_DIM;
    S->query_heads = (uint32_t)(query->shape[0] / LLM_HEAD_DIM);
    S->kv_heads = (uint32_t)(key->shape[0] / LLM_HEAD_DIM);
    S->intermediate = (uint32_t)gate->shape[0];
    if (query->shape[1] != S->hidden || key->shape[1] != S->hidden ||
        query->shape[0] % LLM_HEAD_DIM || key->shape[0] % LLM_HEAD_DIM ||
        !S->kv_heads || S->query_heads % S->kv_heads) {
        fail(error, error_size, "unsupported Qwen3-VL shape");
        return 0;
    }
    uint32_t layers = 0;
    for (; layers < LLM_MAX_LAYERS; layers++) {
        char name[96];
        snprintf(name, sizeof(name),
                 "model.language_model.layers.%u.input_layernorm.weight", layers);
        if (!h3_weight_find(llm->store, name, NULL)) break;
    }
    if (!layers || !h3_weight_find(llm->store, "model.language_model.norm.weight", NULL)) {
        fail(error, error_size, "the model lacks layers or its final norm: "
             "it cannot write text (H3's own text encoder is cut to 50 layers)");
        return 0;
    }
    S->layers = layers;
    S->tied = h3_weight_find(llm->store, "lm_head.weight", NULL) == NULL;
    return 1;
}

h3_llm *h3_llm_open(const char *model_directory, const char *shader_source_path,
                    uint32_t capacity, uint32_t batch,
                    char *error, size_t error_size) {
    if (!model_directory || !shader_source_path || !capacity) {
        fail(error, error_size, "invalid LLM arguments");
        return NULL;
    }
    struct timespec began;
    clock_gettime(CLOCK_MONOTONIC, &began);
    h3_llm *llm = calloc(1, sizeof(*llm));
    if (!llm) return NULL;
    llm->store = h3_weight_store_open(model_directory, error, error_size);
    if (!llm->store || !read_shape(llm, error, error_size)) goto failed;
    h3_llm_info *S = &llm->info;
    S->batch = batch ? batch : capacity;
    if (S->batch > capacity) S->batch = capacity;
    llm->gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!llm->gpu) goto failed;
    h3_gpu_profile_set_label(llm->gpu, "LLM");
    llm->kernels = h3_llm_kernels_create(llm->gpu, error, error_size);
    if (!llm->kernels) goto failed;
    if (capacity > h3_llm_max_context(llm->kernels)) {
        fail(error, error_size, "a context of %u tokens is longer than the "
             "%u this GPU's attention kernel holds", capacity,
             h3_llm_max_context(llm->kernels));
        goto failed;
    }
    S->capacity = capacity;

    uint32_t qd = S->query_heads * LLM_HEAD_DIM, kd = S->kv_heads * LLM_HEAD_DIM;
    llm->embedding = load(llm, "model.language_model.embed_tokens.weight",
                          S->vocab, S->hidden, error, error_size);
    llm->final_norm = llm->embedding ?
        load(llm, "model.language_model.norm.weight", S->hidden, 0, error, error_size) : NULL;
    llm->head = S->tied ? llm->embedding : (llm->final_norm ?
        load(llm, "lm_head.weight", S->vocab, S->hidden, error, error_size) : NULL);
    if (!llm->head) goto failed;
    for (uint32_t index = 0; index < S->layers; index++) {
        llm_layer *L = &llm->layers[index];
        char name[192];
#define LOAD(field, suffix, rows, columns) do {                                  \
    snprintf(name, sizeof(name), "model.language_model.layers.%u.%s", index, suffix); \
    L->field = load(llm, name, rows, columns, error, error_size);                \
    if (!L->field) goto failed;                                                  \
} while (0)
        LOAD(input_norm, "input_layernorm.weight", S->hidden, 0);
        LOAD(query, "self_attn.q_proj.weight", qd, S->hidden);
        LOAD(key, "self_attn.k_proj.weight", kd, S->hidden);
        LOAD(value, "self_attn.v_proj.weight", kd, S->hidden);
        LOAD(query_norm, "self_attn.q_norm.weight", LLM_HEAD_DIM, 0);
        LOAD(key_norm, "self_attn.k_norm.weight", LLM_HEAD_DIM, 0);
        LOAD(attention_output, "self_attn.o_proj.weight", S->hidden, qd);
        LOAD(post_norm, "post_attention_layernorm.weight", S->hidden, 0);
        LOAD(gate, "mlp.gate_proj.weight", S->intermediate, S->hidden);
        LOAD(up, "mlp.up_proj.weight", S->intermediate, S->hidden);
        LOAD(down, "mlp.down_proj.weight", S->hidden, S->intermediate);
#undef LOAD
        L->key_cache = h3_gpu_tensor_new_bf16(llm->gpu, (size_t)capacity * kd);
        L->value_cache = h3_gpu_tensor_new_bf16(llm->gpu, (size_t)capacity * kd);
        if (!L->key_cache || !L->value_cache) {
            fail(error, error_size, "cannot allocate the key/value cache: %s",
                 h3_gpu_error(llm->gpu));
            goto failed;
        }
        S->cache_bytes += (size_t)capacity * kd * 2 * 2;
    }
    size_t rows = S->batch;
    h3_gpu *gpu = llm->gpu;
    llm->hidden = h3_gpu_tensor_new_bf16(gpu, rows * S->hidden);
    llm->norm = h3_gpu_tensor_new_bf16(gpu, rows * S->hidden);
    llm->query = h3_gpu_tensor_new_bf16(gpu, rows * qd);
    llm->key = h3_gpu_tensor_new_bf16(gpu, rows * kd);
    llm->value = h3_gpu_tensor_new_bf16(gpu, rows * kd);
    llm->heads = h3_gpu_tensor_new_bf16(gpu, rows * qd);
    llm->attention = h3_gpu_tensor_new_bf16(gpu, rows * S->hidden);
    llm->gate = h3_gpu_tensor_new_bf16(gpu, rows * S->intermediate);
    llm->up = h3_gpu_tensor_new_bf16(gpu, rows * S->intermediate);
    llm->mlp = h3_gpu_tensor_new_bf16(gpu, rows * S->hidden);
    llm->rope_cos = h3_gpu_tensor_new_f32(gpu, rows * LLM_ROPE_HALF);
    llm->rope_sin = h3_gpu_tensor_new_f32(gpu, rows * LLM_ROPE_HALF);
    llm->last = h3_gpu_tensor_new_bf16(gpu, S->hidden);
    llm->last_norm = h3_gpu_tensor_new_bf16(gpu, S->hidden);
    llm->logits = h3_gpu_tensor_new_bf16(gpu, S->vocab);
    llm->decode_scratch = h3_gpu_tensor_new_f32(gpu, (size_t)S->query_heads *
        ((capacity + H3_LLM_DECODE_BLOCK - 1) / H3_LLM_DECODE_BLOCK) * 130);
    llm->cos_host = malloc(rows * LLM_ROPE_HALF * sizeof(float));
    llm->sin_host = malloc(rows * LLM_ROPE_HALF * sizeof(float));
    llm->logits_host = malloc((size_t)S->vocab * sizeof(uint16_t));
    if (!llm->hidden || !llm->norm || !llm->query || !llm->key || !llm->value ||
        !llm->heads || !llm->attention || !llm->gate || !llm->up || !llm->mlp ||
        !llm->rope_cos || !llm->rope_sin || !llm->last || !llm->last_norm ||
        !llm->logits || !llm->decode_scratch || !llm->cos_host || !llm->sin_host || !llm->logits_host) {
        fail(error, error_size, "cannot allocate the LLM activations: %s",
             h3_gpu_error(gpu));
        goto failed;
    }
    for (int index = 0; index < LLM_ROPE_HALF; index++)
        llm->inverse_frequency[index] = (float)(1.0 /
            pow(LLM_ROPE_THETA, (double)(index * 2) / (double)LLM_HEAD_DIM));
    struct timespec ended;
    clock_gettime(CLOCK_MONOTONIC, &ended);
    S->load_seconds = (double)(ended.tv_sec - began.tv_sec) +
                      (double)(ended.tv_nsec - began.tv_nsec) / 1e9;
    return llm;
failed:
    h3_llm_free(llm);
    return NULL;
}

void h3_llm_free(h3_llm *llm) {
    if (!llm) return;
    h3_gpu_tensor *tensors[] = {
        llm->hidden, llm->norm, llm->query, llm->key, llm->value, llm->heads,
        llm->attention, llm->gate, llm->up, llm->mlp, llm->rope_cos,
        llm->rope_sin, llm->last, llm->last_norm, llm->logits, llm->decode_scratch,
        llm->final_norm, llm->head == llm->embedding ? NULL : llm->head,
        llm->embedding};
    for (size_t index = 0; index < sizeof(tensors) / sizeof(*tensors); index++)
        h3_gpu_tensor_free(tensors[index]);
    for (uint32_t index = 0; index < LLM_MAX_LAYERS; index++) {
        llm_layer *L = &llm->layers[index];
        h3_gpu_tensor *parts[] = {L->input_norm, L->query, L->key, L->value,
            L->query_norm, L->key_norm, L->attention_output, L->post_norm,
            L->gate, L->up, L->down, L->key_cache, L->value_cache};
        for (size_t part = 0; part < sizeof(parts) / sizeof(*parts); part++)
            h3_gpu_tensor_free(parts[part]);
    }
    h3_llm_kernels_free(llm->kernels);
    if (llm->gpu) h3_gpu_free(llm->gpu);
    if (llm->store) h3_weight_store_free(llm->store);
    free(llm->cos_host);
    free(llm->sin_host);
    free(llm->logits_host);
    free(llm);
}

int h3_llm_gpu_stats(const h3_llm *llm, h3_gpu_stats *stats) {
    return llm && h3_gpu_get_stats(llm->gpu, stats);
}

const h3_llm_info *h3_llm_info_of(const h3_llm *llm) {
    return llm ? &llm->info : NULL;
}

uint32_t h3_llm_position(const h3_llm *llm) { return llm ? llm->position : 0; }

int h3_llm_rewind(h3_llm *llm, uint32_t position) {
    if (!llm || position > llm->position) return 0;
    llm->position = position;
    return 1;
}

/* A linear for this pass: the few-row kernel for a decode step, the
 * engine's general one for a prompt. */
static int llm_linear(h3_llm *llm, h3_gpu_tensor *output,
                      const h3_gpu_tensor *input, const h3_gpu_tensor *weight,
                      uint32_t rows, uint32_t input_dim, uint32_t output_dim) {
    if (rows <= H3_LLM_ROWS_MAX)
        return h3_llm_linear_rows_bf16(llm->kernels, llm->gpu, output, input,
                                       weight, rows, input_dim, output_dim);
    return h3_gpu_linear_bf16(llm->gpu, output, input, weight, NULL, rows,
                              input_dim, output_dim);
}

/* One piece of at most info.batch rows, at llm->position. */
static int append_piece(h3_llm *llm, const uint32_t *ids, uint32_t rows,
                        int want_logits, char *error, size_t error_size) {
    const h3_llm_info *S = &llm->info;
    h3_gpu *gpu = llm->gpu;
    uint32_t past = llm->position;
    uint32_t qd = S->query_heads * LLM_HEAD_DIM, kd = S->kv_heads * LLM_HEAD_DIM;
    /* The tables rounded to BF16, as transformers casts them to the
     * activations' dtype; F32 storage for the engine's RoPE kernel. */
    for (uint32_t row = 0; row < rows; row++) {
        for (int index = 0; index < LLM_ROPE_HALF; index++) {
            float angle = (float)(past + row) * llm->inverse_frequency[index];
            float c = cosf(angle), s = sinf(angle);
            llm->cos_host[row * LLM_ROPE_HALF + index] = round_bf16(c);
            llm->sin_host[row * LLM_ROPE_HALF + index] = round_bf16(s);
        }
    }
    h3_gpu_tensor *id_tensor = h3_gpu_tensor_from_u32(gpu, ids, rows);
    if (!id_tensor ||
        !h3_gpu_tensor_write_f32(llm->rope_cos, llm->cos_host, (size_t)rows * LLM_ROPE_HALF) ||
        !h3_gpu_tensor_write_f32(llm->rope_sin, llm->sin_host, (size_t)rows * LLM_ROPE_HALF)) {
        h3_gpu_tensor_free(id_tensor);
        fail(error, error_size, "cannot stage the LLM inputs: %s", h3_gpu_error(gpu));
        return 0;
    }
    const char *step = "command stream";
    int ok = h3_gpu_begin(gpu);
#define OP(call, label) do { if (ok) { step = label; ok = (call); } } while (0)
    OP(h3_gpu_embedding_bf16(gpu, llm->hidden, llm->embedding, id_tensor, rows,
                             S->vocab, S->hidden), "embedding lookup");
    for (uint32_t index = 0; ok && index < S->layers; index++) {
        llm_layer *L = &llm->layers[index];
        OP(h3_gpu_rms_norm_bf16(gpu, llm->norm, llm->hidden, L->input_norm, rows,
                                S->hidden, LLM_RMS_EPSILON), "input RMSNorm");
        OP(llm_linear(llm, llm->query, llm->norm, L->query, rows,
                              S->hidden, qd), "query projection");
        OP(llm_linear(llm, llm->key, llm->norm, L->key, rows,
                              S->hidden, kd), "key projection");
        OP(llm_linear(llm, llm->value, llm->norm, L->value, rows,
                              S->hidden, kd), "value projection");
        OP(h3_gpu_head_rms_norm_bf16(gpu, llm->query, L->query_norm, rows,
                                     S->query_heads, LLM_HEAD_DIM, LLM_RMS_EPSILON),
           "query RMSNorm");
        OP(h3_gpu_head_rms_norm_bf16(gpu, llm->key, L->key_norm, rows,
                                     S->kv_heads, LLM_HEAD_DIM, LLM_RMS_EPSILON),
           "key RMSNorm");
        OP(h3_gpu_rope_text_bf16(gpu, llm->query, llm->key, llm->rope_cos,
                                 llm->rope_sin, rows, S->query_heads, S->kv_heads,
                                 LLM_HEAD_DIM), "RoPE");
        OP(h3_gpu_copy_bf16(gpu, L->key_cache, (size_t)past * kd, llm->key, 0,
                            (size_t)rows * kd), "key cache");
        OP(h3_gpu_copy_bf16(gpu, L->value_cache, (size_t)past * kd, llm->value, 0,
                            (size_t)rows * kd), "value cache");
        /* With no past the keys are this piece's own: a prompt goes
         * through MPSGraph's attention (the engine's graph route), several
         * times faster than a kernel that gives each query row its own
         * threadgroup (4B, 4,377 tokens: 3.7 s against 23 s). MPSGraph
         * keeps a graph and causal mask per length for the GPU's life
         * (about 38 MB at 4,400 tokens), so a worker that has seen many
         * lengths should be restarted. After that the cache kernel. */
        if (past == 0)
            OP(h3_gpu_gqa_causal_graph_bf16(gpu, llm->heads, llm->query, llm->key,
                                      llm->value, rows, S->query_heads,
                                      S->kv_heads, LLM_HEAD_DIM,
                                      1.0f / sqrtf((float)LLM_HEAD_DIM)), "attention");
        else if (rows == 1)
            OP(h3_llm_decode_attention_bf16(llm->kernels, gpu, llm->heads, llm->query,
                                            L->key_cache, L->value_cache,
                                            llm->decode_scratch, past + 1,
                                            S->query_heads, S->kv_heads,
                                            1.0f / sqrtf((float)LLM_HEAD_DIM)), "attention");
        else
            OP(h3_llm_gqa_cached_bf16(llm->kernels, gpu, llm->heads, llm->query,
                                      L->key_cache, L->value_cache, rows, past,
                                      S->query_heads, S->kv_heads, LLM_HEAD_DIM,
                                      1.0f / sqrtf((float)LLM_HEAD_DIM)), "attention");
        OP(llm_linear(llm, llm->attention, llm->heads, L->attention_output,
                      rows, qd, S->hidden), "attention output");
        OP(h3_gpu_add_bf16(gpu, llm->hidden, llm->hidden, llm->attention,
                           rows * S->hidden), "attention residual");
        OP(h3_gpu_rms_norm_bf16(gpu, llm->norm, llm->hidden, L->post_norm, rows,
                                S->hidden, LLM_RMS_EPSILON), "post-attention RMSNorm");
        OP(llm_linear(llm, llm->gate, llm->norm, L->gate, rows,
                              S->hidden, S->intermediate), "MLP gate");
        OP(llm_linear(llm, llm->up, llm->norm, L->up, rows,
                              S->hidden, S->intermediate), "MLP up");
        OP(h3_gpu_silu_mul_bf16(gpu, llm->gate, llm->gate, llm->up,
                                rows * S->intermediate), "SwiGLU");
        OP(llm_linear(llm, llm->mlp, llm->gate, L->down, rows,
                              S->intermediate, S->hidden), "MLP down");
        OP(h3_gpu_add_bf16(gpu, llm->hidden, llm->hidden, llm->mlp,
                           rows * S->hidden), "MLP residual");
    }
    if (want_logits) {
        OP(h3_gpu_copy_bf16(gpu, llm->last, 0, llm->hidden,
                            (size_t)(rows - 1) * S->hidden, S->hidden), "last row");
        OP(h3_gpu_rms_norm_bf16(gpu, llm->last_norm, llm->last, llm->final_norm, 1,
                                S->hidden, LLM_RMS_EPSILON), "final RMSNorm");
        OP(llm_linear(llm, llm->logits, llm->last_norm, llm->head, 1,
                              S->hidden, S->vocab), "vocabulary projection");
    }
#undef OP
    if (ok) { step = "command stream"; ok = h3_gpu_submit(gpu); }
    else h3_gpu_submit(gpu);
    h3_gpu_tensor_free(id_tensor);
    if (!ok) {
        fail(error, error_size, "LLM %s failed: %s", step, h3_gpu_error(gpu));
        return 0;
    }
    llm->position += rows;
    return 1;
}

int h3_llm_append(h3_llm *llm, const uint32_t *ids, size_t count,
                  float *logits, char *error, size_t error_size) {
    if (!llm || !ids || !count) {
        fail(error, error_size, "nothing to append");
        return 0;
    }
    if (count > llm->info.capacity - llm->position) {
        fail(error, error_size, "the context is full (%u of %u tokens; %zu more)",
             llm->position, llm->info.capacity, count);
        return 0;
    }
    for (size_t index = 0; index < count; index++) {
        if (ids[index] >= llm->info.vocab) {
            fail(error, error_size, "token ID %u is outside the vocabulary", ids[index]);
            return 0;
        }
    }
    size_t done = 0;
    while (done < count) {
        uint32_t rows = (uint32_t)(count - done < llm->info.batch ?
                                   count - done : llm->info.batch);
        int last = done + rows == count;
        if (!append_piece(llm, ids + done, rows, last && logits != NULL,
                          error, error_size))
            return 0;
        done += rows;
    }
    if (logits) {
        if (!h3_gpu_tensor_read_bf16(llm->logits, llm->logits_host, llm->info.vocab)) {
            fail(error, error_size, "cannot read the logits");
            return 0;
        }
        for (uint32_t index = 0; index < llm->info.vocab; index++)
            logits[index] = bf16_value(llm->logits_host[index]);
    }
    return 1;
}
