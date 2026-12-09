#include "h3_codec_lora.h"

#include "h3_safetensors.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { HIDDEN = 5376, INNER = 7168, FFN = 14336 };

static const char *const target_names[H3_CODEC_LORA_TARGETS] = {
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
    "ff.net.0.proj", "ff.net.2"
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

uint32_t h3_codec_lora_in(int target) {
    switch (target) {
    case H3_CODEC_LORA_OUT: return INNER;
    case H3_CODEC_LORA_FC2: return FFN;
    default: return HIDDEN;
    }
}

uint32_t h3_codec_lora_out(int target) {
    switch (target) {
    case H3_CODEC_LORA_Q: case H3_CODEC_LORA_K: case H3_CODEC_LORA_V:
        return INNER;
    case H3_CODEC_LORA_FC1: return 2u * FFN;
    default: return HIDDEN;
    }
}

static uint16_t to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((bits >> 16) | 0x40u);
    bits += 0x7fffu + ((bits >> 16) & 1u);   /* round to nearest even */
    return (uint16_t)(bits >> 16);
}

/* The tensor as F32 [rows * columns], with its shape checked. */
static float *read_factor(const h3_st_header *header, const char *name,
                          uint64_t rows, uint64_t columns,
                          char *error, size_t error_size) {
    const h3_st_tensor *tensor = h3_st_find(header, name);
    if (!tensor) {
        fail(error, error_size, "CodecOPSD adapter lacks %s", name);
        return NULL;
    }
    if (tensor->ndim != 2 || tensor->shape[0] != rows || tensor->shape[1] != columns ||
        (tensor->dtype != H3_DTYPE_F32 && tensor->dtype != H3_DTYPE_BF16 &&
         tensor->dtype != H3_DTYPE_F16)) {
        fail(error, error_size, "CodecOPSD adapter tensor %s is not %llu x %llu "
             "F32/BF16/F16", name, (unsigned long long)rows,
             (unsigned long long)columns);
        return NULL;
    }
    size_t count = (size_t)(rows * columns);
    size_t bytes = count * h3_dtype_size(tensor->dtype);
    void *raw = malloc(bytes);
    float *values = tensor->dtype == H3_DTYPE_F32 ? raw : malloc(count * sizeof(float));
    if (!raw || !values) {
        free(raw);
        if (values != raw) free(values);
        fail(error, error_size, "out of memory reading %s", name);
        return NULL;
    }
    if (!h3_st_read_data(header, tensor, raw, bytes, error, error_size)) {
        free(raw);
        if (values != raw) free(values);
        return NULL;
    }
    if (tensor->dtype != H3_DTYPE_F32) {
        const uint16_t *half = raw;
        for (size_t i = 0; i < count; i++) {
            if (tensor->dtype == H3_DTYPE_BF16) {
                uint32_t bits = (uint32_t)half[i] << 16;
                memcpy(&values[i], &bits, sizeof(float));
            } else {
                __fp16 h;
                memcpy(&h, &half[i], sizeof(h));
                values[i] = (float)h;
            }
        }
        free(raw);
    }
    for (size_t i = 0; i < count; i++)
        if (!isfinite(values[i])) {
            free(values);
            fail(error, error_size, "CodecOPSD adapter tensor %s is not finite", name);
            return NULL;
        }
    return values;
}

static h3_gpu_tensor *upload(h3_gpu *gpu, const float *values, size_t count,
                             const uint32_t *row_order, uint32_t columns,
                             float scale) {
    uint16_t *bf16 = malloc(count * sizeof(*bf16));
    if (!bf16) return NULL;
    size_t rows = count / columns;
    for (size_t r = 0; r < rows; r++) {
        size_t source = row_order ? row_order[r] : r;
        for (uint32_t c = 0; c < columns; c++)
            bf16[r * columns + c] = to_bf16(values[source * columns + c] * scale);
    }
    h3_gpu_tensor *tensor = h3_gpu_tensor_from_bf16(gpu, bf16, count);
    free(bf16);
    return tensor;
}

void h3_codec_lora_free(h3_codec_lora *lora) {
    if (!lora) return;
    for (int b = 0; b < H3_CODEC_LORA_BLOCKS; b++)
        for (int t = 0; t < H3_CODEC_LORA_TARGETS; t++) {
            h3_gpu_tensor_free(lora->blocks[b].a[t]);
            h3_gpu_tensor_free(lora->blocks[b].b[t]);
        }
    free(lora);
}

uint64_t h3_codec_lora_bytes(const char *path) {
    h3_st_header header;
    char error[256];
    if (!path || !h3_st_read_header(path, &header, error, sizeof(error))) return 0;
    uint64_t bytes = 0;
    for (size_t i = 0; i < header.tensor_count; i++)
        bytes += 2 * h3_st_tensor_elements(&header.tensors[i]);
    h3_st_free_header(&header);
    return bytes;
}

h3_codec_lora *h3_codec_lora_load(h3_gpu *gpu, const char *path,
                                  float strength, char *error,
                                  size_t error_size) {
    if (!gpu || !path || !(strength > 0.0f) || !isfinite(strength)) {
        fail(error, error_size, "CodecOPSD adapter needs a file and a strength > 0");
        return NULL;
    }
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    h3_st_header header;
    if (!h3_st_read_header(path, &header, error, error_size)) return NULL;
    const char *gazer = h3_st_metadata(&header, "gazer");
    const char *alpha_text = h3_st_metadata(&header, "lora_alpha");
    if (!gazer || strcmp(gazer, "codec")) {
        h3_st_free_header(&header);
        fail(error, error_size, "%s is not a CodecOPSD adapter (no gazer=codec)", path);
        return NULL;
    }
    float alpha = alpha_text ? strtof(alpha_text, NULL) : (float)H3_CODEC_LORA_RANK;
    if (!(alpha > 0.0f)) {
        h3_st_free_header(&header);
        fail(error, error_size, "CodecOPSD adapter has an invalid lora_alpha");
        return NULL;
    }
    h3_codec_lora *lora = calloc(1, sizeof(*lora));
    uint32_t *fc1_order = malloc(2u * FFN * sizeof(*fc1_order));
    if (!lora || !fc1_order) {
        free(lora); free(fc1_order);
        h3_st_free_header(&header);
        fail(error, error_size, "out of memory for the CodecOPSD adapter");
        return NULL;
    }
    /* diffusers' ff.net.0.proj is [value; gate], the engine's FC1 [gate;
     * value] (h3_lora.c): engine row r is diffusers row (r + FFN) mod 2 FFN. */
    for (uint32_t r = 0; r < 2u * FFN; r++) fc1_order[r] = (r + FFN) % (2u * FFN);
    lora->strength = strength;
    lora->alpha = alpha;
    float scale = strength * alpha / (float)H3_CODEC_LORA_RANK;
    size_t expected = 0, found = 0;
    for (int block = 0; block < H3_CODEC_LORA_BLOCKS; block++) {
        int last = block == H3_CODEC_LORA_BLOCKS - 1;
        for (int target = 0; target < H3_CODEC_LORA_TARGETS; target++) {
            if (last && target != H3_CODEC_LORA_K && target != H3_CODEC_LORA_V) continue;
            expected++;
            char name_a[128], name_b[128];
            snprintf(name_a, sizeof(name_a), "transformer_blocks.%d.%s.lora_A.weight",
                     block, target_names[target]);
            snprintf(name_b, sizeof(name_b), "transformer_blocks.%d.%s.lora_B.weight",
                     block, target_names[target]);
            uint32_t in = h3_codec_lora_in(target), out = h3_codec_lora_out(target);
            float *a = read_factor(&header, name_a, H3_CODEC_LORA_RANK, in, error, error_size);
            float *b = a ? read_factor(&header, name_b, out, H3_CODEC_LORA_RANK,
                                       error, error_size) : NULL;
            if (!a || !b) {
                free(a); free(b);
                goto fail_all;
            }
            lora->blocks[block].a[target] =
                upload(gpu, a, (size_t)H3_CODEC_LORA_RANK * in, NULL, in, 1.0f);
            lora->blocks[block].b[target] =
                upload(gpu, b, (size_t)out * H3_CODEC_LORA_RANK,
                       target == H3_CODEC_LORA_FC1 ? fc1_order : NULL,
                       H3_CODEC_LORA_RANK, scale);
            free(a); free(b);
            if (!lora->blocks[block].a[target] || !lora->blocks[block].b[target]) {
                fail(error, error_size, "cannot upload the CodecOPSD adapter: %s",
                     h3_gpu_error(gpu));
                goto fail_all;
            }
            lora->bytes += ((size_t)in + out) * H3_CODEC_LORA_RANK * 2u;
            found += 2;
        }
    }
    if (header.tensor_count != found) {
        fail(error, error_size, "CodecOPSD adapter has %zu tensors, %zu expected",
             header.tensor_count, found);
        goto fail_all;
    }
    (void)expected;
    free(fc1_order);
    h3_st_free_header(&header);
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    lora->load_seconds = (double)(end.tv_sec - start.tv_sec) +
                         (double)(end.tv_nsec - start.tv_nsec) * 1e-9;
    return lora;
fail_all:
    free(fc1_order);
    h3_st_free_header(&header);
    h3_codec_lora_free(lora);
    return NULL;
}
