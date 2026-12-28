/* Block-quantized weights: the reference dequantizers on hand-built
 * blocks, a synthetic GGUF file read through the weight store, and the GPU
 * expansion (h3_gpu_dequantize) against the reference for every format on
 * random blocks. */
#include "h3.h"
#include "h3_adaln_curve.h"
#include "h3_gpu.h"
#include "h3_quant.h"
#include "h3_safetensors.h"
#include "h3_weights.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int checks = 0;

#define CHECK(condition) do { \
    checks++; \
    if (!(condition)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
        exit(1); \
    } \
} while (0)

static uint16_t float_to_half(float value) {
    /* Exact for the small values the tests use. */
    _Float16 half = (_Float16)value;
    uint16_t bits;
    memcpy(&bits, &half, sizeof(bits));
    return bits;
}

static void put_u16(uint8_t *at, uint16_t value) {
    at[0] = (uint8_t)value;
    at[1] = (uint8_t)(value >> 8);
}

static void test_reference(void) {
    CHECK(h3_quant_block_bytes(H3_QUANT_Q8_0) == 34);
    CHECK(h3_quant_block_bytes(H3_QUANT_Q4_K) == 144);
    CHECK(h3_quant_block_bytes(H3_QUANT_Q6_K) == 210);
    CHECK(h3_quant_block_bytes(H3_QUANT_Q3_K) == 110);
    CHECK(h3_quant_block_bytes(H3_QUANT_Q2_K) == 84);
    CHECK(h3_quant_block_bytes(H3_QUANT_Q5_K) == 176);
    CHECK(h3_quant_bytes(H3_QUANT_Q8_0, 64) == 68);
    CHECK(h3_quant_bytes(H3_QUANT_Q8_0, 33) == 0);
    CHECK(h3_quant_from_ggml(8) == H3_QUANT_Q8_0);
    CHECK(h3_quant_from_ggml(12) == H3_QUANT_Q4_K);
    CHECK(h3_quant_from_ggml(30) == H3_QUANT_BF16);
    CHECK(h3_quant_from_ggml(16) == H3_QUANT_NONE); /* IQ2_XXS */

    /* Q8_0: d = 0.5, q = j - 16. */
    uint8_t q8[34];
    put_u16(q8, float_to_half(0.5f));
    for (int j = 0; j < 32; j++) q8[2 + j] = (uint8_t)(int8_t)(j - 16);
    float out[256];
    CHECK(h3_quant_dequantize(H3_QUANT_Q8_0, q8, 32, out));
    for (int j = 0; j < 32; j++) CHECK(out[j] == 0.5f * (float)(j - 16));

    /* Q4_0: d = 2, low nibbles j, high nibbles 15 - j. */
    uint8_t q4[18];
    put_u16(q4, float_to_half(2.0f));
    for (int j = 0; j < 16; j++) q4[2 + j] = (uint8_t)(j | ((15 - j) << 4));
    CHECK(h3_quant_dequantize(H3_QUANT_Q4_0, q4, 32, out));
    for (int j = 0; j < 16; j++) {
        CHECK(out[j] == 2.0f * (float)(j - 8));
        CHECK(out[j + 16] == 2.0f * (float)(15 - j - 8));
    }

    /* Q4_K: d = 1, dmin = 0.5, sub-block j scale j + 1, min j; nibbles
     * low 3 / high 5 everywhere. */
    uint8_t q4k[144];
    memset(q4k, 0, sizeof(q4k));
    put_u16(q4k, float_to_half(1.0f));
    put_u16(q4k + 2, float_to_half(0.5f));
    uint8_t *scales = q4k + 4;
    for (int j = 0; j < 8; j++) {
        uint8_t sc = (uint8_t)(j + 1), mn = (uint8_t)j;
        if (j < 4) {
            scales[j] = sc;
            scales[j + 4] = mn;
        } else {
            scales[j + 4] = (uint8_t)((sc & 0xF) | ((mn & 0xF) << 4));
            scales[j - 4] |= (uint8_t)((sc >> 4) << 6);
            scales[j] |= (uint8_t)((mn >> 4) << 6);
        }
    }
    memset(q4k + 16, 0x53, 128);
    CHECK(h3_quant_dequantize(H3_QUANT_Q4_K, q4k, 256, out));
    for (int sub = 0; sub < 8; sub++) {
        float expected = (float)(sub + 1) * ((sub % 2) ? 5.0f : 3.0f) - 0.5f * (float)sub;
        for (int l = 0; l < 32; l++) CHECK(out[sub * 32 + l] == expected);
    }

    /* Q6_K: d = 0.25, scale 2 everywhere, every 6-bit value 33 (q = 1). */
    uint8_t q6k[210];
    memset(q6k, 0, sizeof(q6k));
    memset(q6k, 0x11, 128);        /* low nibbles 1 */
    memset(q6k + 128, 0xAA, 64);   /* high bits 2 -> +32 */
    memset(q6k + 192, 2, 16);
    put_u16(q6k + 208, float_to_half(0.25f));
    CHECK(h3_quant_dequantize(H3_QUANT_Q6_K, q6k, 256, out));
    for (int j = 0; j < 256; j++) CHECK(out[j] == 0.25f * 2.0f * 1.0f);

    /* F16 and MLX affine 4-bit. */
    uint16_t halves[2] = {float_to_half(1.5f), float_to_half(-0.25f)};
    CHECK(h3_quant_dequantize(H3_QUANT_F16, halves, 2, out));
    CHECK(out[0] == 1.5f && out[1] == -0.25f);
    /* MLX affine: 4-bit words 0x76543210 hold 0..7; scale 0.5, bias -1. */
    uint32_t packed[8];
    for (int w = 0; w < 8; w++) packed[w] = 0x76543210u;
    uint16_t scale = 0x3f00, bias = 0xbf80; /* BF16 0.5 and -1 */
    CHECK(h3_mlx_dequantize_row(packed, &scale, &bias, 64, 4, 64, out));
    for (int c = 0; c < 64; c++) CHECK(out[c] == 0.5f * (float)(c % 8) - 1.0f);
    /* 8-bit: the same words hold 0x10, 0x32, 0x54, 0x76. */
    CHECK(h3_mlx_dequantize_row(packed, &scale, &bias, 32, 8, 32, out));
    for (int c = 0; c < 32; c++) {
        static const float bytes[4] = {16, 50, 84, 118};
        CHECK(out[c] == 0.5f * bytes[c % 4] - 1.0f);
    }
    CHECK(!h3_mlx_dequantize_row(packed, &scale, &bias, 64, 3, 64, out));
}

static void write_bytes(FILE *file, const void *data, size_t size) {
    CHECK(fwrite(data, 1, size, file) == size);
}

static void write_u32(FILE *file, uint32_t value) { write_bytes(file, &value, 4); }
static void write_u64(FILE *file, uint64_t value) { write_bytes(file, &value, 8); }
static void write_str(FILE *file, const char *text) {
    write_u64(file, strlen(text));
    write_bytes(file, text, strlen(text));
}

/* A two-tensor GGUF (Q8_0 [2, 64] and F32 [3]) with a string KV, a u32
 * alignment of 64, and a skipped string array, read via the store. */
static void test_gguf(h3_gpu *gpu) {
    char root[] = "/tmp/h3_gguf_XXXXXX";
    CHECK(mkdtemp(root) != NULL);
    char path[256];
    snprintf(path, sizeof(path), "%s/model.gguf", root);
    FILE *file = fopen(path, "wb");
    CHECK(file != NULL);
    write_bytes(file, "GGUF", 4);
    write_u32(file, 3);
    write_u64(file, 2);  /* tensors */
    write_u64(file, 3);  /* key/values */
    write_str(file, "general.architecture");
    write_u32(file, 8);
    write_str(file, "minimax_h3");
    write_str(file, "general.alignment");
    write_u32(file, 4);
    write_u32(file, 64);
    write_str(file, "tokenizer.tokens");
    write_u32(file, 9);
    write_u32(file, 8);
    write_u64(file, 2);
    write_str(file, "a");
    write_str(file, "bc");
    /* tensor infos: dims fastest-first */
    write_str(file, "w");
    write_u32(file, 2);
    write_u64(file, 64);
    write_u64(file, 2);
    write_u32(file, 8);  /* Q8_0 */
    write_u64(file, 0);
    write_str(file, "b");
    write_u32(file, 1);
    write_u64(file, 3);
    write_u32(file, 0);  /* F32 */
    write_u64(file, 192);
    long position = ftell(file);
    long data_start = (position + 63) / 64 * 64;
    for (long pad = position; pad < data_start; pad++) fputc(0, file);
    uint8_t blocks[4][34];
    for (int block = 0; block < 4; block++) {
        put_u16(blocks[block], float_to_half(0.125f * (float)(block + 1)));
        for (int j = 0; j < 32; j++) blocks[block][2 + j] = (uint8_t)(int8_t)(j - block * 8);
    }
    write_bytes(file, blocks, sizeof(blocks));
    for (long pad = (long)sizeof(blocks); pad < 192; pad++) fputc(0, file);
    float bias[3] = {1.0f, -2.0f, 0.5f};
    write_bytes(file, bias, sizeof(bias));
    CHECK(fclose(file) == 0);

    h3_st_header header;
    char error[256];
    CHECK(h3_gguf_read_header(path, &header, error, sizeof(error)));
    CHECK(header.tensor_count == 2);
    const h3_st_tensor *w = h3_st_find(&header, "w");
    CHECK(w && w->ndim == 2 && w->shape[0] == 2 && w->shape[1] == 64);
    CHECK(w->quant == H3_QUANT_Q8_0 && w->dtype == H3_DTYPE_UNKNOWN);
    CHECK(w->file_offset == (uint64_t)data_start);
    CHECK(w->data_end - w->data_begin == 136);
    const h3_st_tensor *b = h3_st_find(&header, "b");
    CHECK(b && b->dtype == H3_DTYPE_F32 && b->file_offset == (uint64_t)data_start + 192);
    CHECK(h3_st_metadata(&header, "general.architecture") &&
          !strcmp(h3_st_metadata(&header, "general.architecture"), "minimax_h3"));
    h3_st_free_header(&header);

    if (gpu) {
        h3_weight_store *store = h3_weight_store_open(root, error, sizeof(error));
        CHECK(store != NULL);
        uint64_t shape[2] = {2, 64};
        h3_gpu_tensor *bf16 = h3_weight_load_bf16(store, gpu, "w", 2, shape,
                                                  error, sizeof(error));
        h3_gpu_tensor *f32 = h3_weight_load_f32(store, gpu, "w", 2, shape,
                                                error, sizeof(error));
        if (!bf16 || !f32) fprintf(stderr, "load: %s\n", error);
        CHECK(bf16 && f32);
        float values[128];
        uint16_t bits[128];
        CHECK(h3_gpu_tensor_read_f32(f32, values, 128));
        CHECK(h3_gpu_tensor_read_bf16(bf16, bits, 128));
        for (int index = 0; index < 128; index++) {
            int block = index / 32, j = index % 32;
            float expected = 0.125f * (float)(block + 1) * (float)(j - block * 8);
            CHECK(values[index] == expected);
            uint32_t widened = (uint32_t)bits[index] << 16;
            float rounded;
            memcpy(&rounded, &widened, sizeof(rounded));
            CHECK(rounded == expected); /* all exactly representable */
        }
        uint64_t bias_shape[1] = {3};
        h3_gpu_tensor *bias_tensor = h3_weight_load_f32(store, gpu, "b", 1,
                                                        bias_shape, error,
                                                        sizeof(error));
        CHECK(bias_tensor && h3_gpu_tensor_read_f32(bias_tensor, values, 3));
        CHECK(values[0] == 1.0f && values[1] == -2.0f && values[2] == 0.5f);
        h3_gpu_tensor_free(bf16);
        h3_gpu_tensor_free(f32);
        h3_gpu_tensor_free(bias_tensor);
        h3_weight_store_free(store);
    }
    CHECK(unlink(path) == 0);
    CHECK(rmdir(root) == 0);
}

/* Random blocks (their float16 scale fields replaced by sane values) of
 * every format, expanded on the GPU to F32 and BF16 and compared with the
 * reference. */
static void test_gpu_matches_reference(h3_gpu *gpu) {
    static const struct { h3_quant_type type; int halves[2]; } formats[] = {
        {H3_QUANT_F16, {-2, -1}}, {H3_QUANT_Q4_0, {0, -1}}, {H3_QUANT_Q4_1, {0, 2}},
        {H3_QUANT_Q5_0, {0, -1}}, {H3_QUANT_Q5_1, {0, 2}}, {H3_QUANT_Q8_0, {0, -1}},
        {H3_QUANT_Q2_K, {80, 82}}, {H3_QUANT_Q3_K, {108, -1}},
        {H3_QUANT_Q4_K, {0, 2}}, {H3_QUANT_Q5_K, {0, 2}}, {H3_QUANT_Q6_K, {208, -1}},
    };
    uint64_t state = 0x1234567887654321ull;
    for (size_t f = 0; f < sizeof(formats) / sizeof(*formats); f++) {
        h3_quant_type type = formats[f].type;
        uint32_t per_block = h3_quant_block_elements(type);
        uint32_t block_bytes = h3_quant_block_bytes(type);
        uint32_t blocks = type == H3_QUANT_F16 ? 4096 : 97;
        size_t bytes = (size_t)blocks * block_bytes;
        size_t count = (size_t)blocks * per_block;
        uint8_t *raw = malloc(bytes);
        float *expected = malloc(count * sizeof(float));
        float *got = malloc(count * sizeof(float));
        uint16_t *got16 = malloc(count * sizeof(uint16_t));
        CHECK(raw && expected && got && got16);
        for (size_t index = 0; index < bytes; index++) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            raw[index] = (uint8_t)(state >> 56);
        }
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *b = raw + (size_t)block * block_bytes;
            for (int h = 0; h < 2; h++) {
                int at = formats[f].halves[h];
                if (at == -1) continue;
                if (at == -2) at = 0;
                state = state * 6364136223846793005ull + 1442695040888963407ull;
                float value = ((float)((state >> 40) % 2001) - 1000.0f) / 4096.0f;
                put_u16(b + at, float_to_half(value));
            }
        }
        CHECK(h3_quant_dequantize(type, raw, count, expected));
        h3_gpu_tensor *raw_gpu = h3_gpu_tensor_from_i8(gpu, (const int8_t *)raw, bytes);
        h3_gpu_tensor *f32 = h3_gpu_tensor_new_f32(gpu, count);
        h3_gpu_tensor *bf16 = h3_gpu_tensor_new_bf16(gpu, count);
        CHECK(raw_gpu && f32 && bf16);
        CHECK(h3_gpu_begin(gpu));
        CHECK(h3_gpu_dequantize(gpu, f32, raw_gpu, (uint32_t)type, blocks,
                                per_block, block_bytes, 0, 0, 0));
        CHECK(h3_gpu_dequantize(gpu, bf16, raw_gpu, (uint32_t)type, blocks,
                                per_block, block_bytes, 0, 0, 0));
        CHECK(h3_gpu_submit(gpu));
        CHECK(h3_gpu_tensor_read_f32(f32, got, count));
        CHECK(h3_gpu_tensor_read_bf16(bf16, got16, count));
        double worst = 0.0;
        for (size_t index = 0; index < count; index++) {
            double scale = fabs(expected[index]) > 1.0 ? fabs(expected[index]) : 1.0;
            double diff = fabs((double)got[index] - expected[index]) / scale;
            if (diff > worst) worst = diff;
            uint32_t widened = (uint32_t)got16[index] << 16;
            float rounded;
            memcpy(&rounded, &widened, sizeof(rounded));
            CHECK(fabs((double)rounded - got[index]) <= fabs(got[index]) / 128.0 + 1e-30);
        }
        printf("quant %-5s GPU vs reference: worst rel diff %.2e over %zu values\n",
               h3_quant_name(type), worst, count);
        CHECK(worst < 1e-6);
        h3_gpu_tensor_free(raw_gpu);
        h3_gpu_tensor_free(f32);
        h3_gpu_tensor_free(bf16);
        free(raw);
        free(expected);
        free(got);
        free(got16);
    }
}

/* --- ComfyUI int8 + ConvRot ------------------------------------------- */

static uint32_t lcg_state = 12345u;
static float lcg_float(void) { /* about [-1, 1) */
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) / 8388608.0f - 1.0f;
}

/* H_group built the slow way: the Kronecker power of H4 as a dense matrix. */
static void dense_hadamard(double *h, uint32_t group) {
    static const double h4[4][4] = {{.5, .5, .5, -.5}, {.5, .5, -.5, .5},
                                    {.5, -.5, .5, .5}, {-.5, .5, .5, .5}};
    for (uint32_t row = 0; row < group; row++) {
        for (uint32_t column = 0; column < group; column++) {
            double value = 1.0;
            for (uint32_t r = row, c = column, size = group; size > 1; size /= 4) {
                value *= h4[r % 4][c % 4];
                r /= 4;
                c /= 4;
            }
            h[row * group + column] = value;
        }
    }
}

static void test_convrot_reference(void) {
    enum { GROUP = 256, COUNT = 512 };
    double *h = malloc(sizeof(double) * GROUP * GROUP);
    CHECK(h != NULL);
    dense_hadamard(h, GROUP);
    /* H is symmetric and its own inverse. */
    for (uint32_t row = 0; row < GROUP; row += 37) {
        for (uint32_t column = 0; column < GROUP; column += 29) {
            double sum = 0.0;
            for (uint32_t k = 0; k < GROUP; k++)
                sum += h[row * GROUP + k] * h[k * GROUP + column];
            CHECK(fabs(sum - (row == column ? 1.0 : 0.0)) < 1e-12);
            CHECK(h[row * GROUP + column] == h[column * GROUP + row]);
        }
    }
    float values[COUNT], rotated[COUNT];
    for (int i = 0; i < COUNT; i++) rotated[i] = values[i] = lcg_float();
    CHECK(h3_convrot_rotate(rotated, COUNT, GROUP));
    double worst = 0.0;
    for (uint32_t i = 0; i < COUNT; i++) {
        /* (w H)[i] within the group i belongs to */
        uint32_t base = i / GROUP * GROUP;
        double sum = 0.0;
        for (uint32_t k = 0; k < GROUP; k++)
            sum += (double)values[base + k] * h[k * GROUP + (i - base)];
        worst = fmax(worst, fabs(sum - rotated[i]));
    }
    CHECK(worst < 1e-5);
    CHECK(h3_convrot_rotate(rotated, COUNT, GROUP)); /* and back */
    for (int i = 0; i < COUNT; i++) CHECK(fabsf(rotated[i] - values[i]) < 1e-5f);
    CHECK(!h3_convrot_rotate(rotated, COUNT, 128)); /* not a power of 4 */
    CHECK(!h3_convrot_rotate(rotated, 300, GROUP)); /* partial group */
    float four[4] = {1.0f, 0.0f, 0.0f, 0.0f}; /* first column of H4 */
    CHECK(h3_convrot_rotate(four, 4, 4));
    CHECK(four[0] == 0.5f && four[1] == 0.5f && four[2] == 0.5f && four[3] == -0.5f);
    int8_t q[8] = {1, -2, 3, -4, 5, -6, 7, -8};
    float row[8];
    CHECK(h3_comfy_int8_dequantize_row(q, 0.5f, 8, 0, row));
    CHECK(row[0] == 0.5f && row[7] == -4.0f);
    CHECK(h3_comfy_int8_dequantize_row(q, 0.5f, 8, 4, row));
    /* (0.5, -1, 1.5, -2): t = -0.5 -> (1.5, -2, 0.5, -1) */
    CHECK(row[0] == 1.5f && row[1] == -2.0f && row[2] == 0.5f && row[3] == -1.0f);
    free(h);
}

typedef struct {
    const char *name, *dtype;
    uint64_t shape[2];
    int ndim;
    const void *data;
    size_t bytes;
} st_entry;

static void write_safetensors(const char *path, const st_entry *entries,
                              size_t count) {
    char json[4096];
    size_t used = (size_t)snprintf(json, sizeof(json),
        "{\"__metadata__\":{\"format\":\"pt\","
        "\"merge_strategy\":\"FL2VA_Ref2VA_Hybrid_test\"}");
    uint64_t offset = 0;
    for (size_t i = 0; i < count; i++) {
        char shape[64];
        if (entries[i].ndim == 2)
            snprintf(shape, sizeof(shape), "%llu,%llu",
                     (unsigned long long)entries[i].shape[0],
                     (unsigned long long)entries[i].shape[1]);
        else
            snprintf(shape, sizeof(shape), "%llu",
                     (unsigned long long)entries[i].shape[0]);
        used += (size_t)snprintf(json + used, sizeof(json) - used,
            ",\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}",
            entries[i].name, entries[i].dtype, shape, (unsigned long long)offset,
            (unsigned long long)(offset + entries[i].bytes));
        offset += entries[i].bytes;
        CHECK(used < sizeof(json) - 16);
    }
    json[used++] = '}';
    while (used % 8) json[used++] = ' ';
    FILE *file = fopen(path, "wb");
    CHECK(file != NULL);
    write_u64(file, used);
    write_bytes(file, json, used);
    for (size_t i = 0; i < count; i++)
        write_bytes(file, entries[i].data, entries[i].bytes);
    CHECK(fclose(file) == 0);
}

static float bf16_value(uint16_t bits) {
    uint32_t widened = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &widened, sizeof(value));
    return value;
}

/* A ComfyUI-layout checkpoint (curve AdaLN table, so fused QKV rows are
 * [Q; K; V]) with a ConvRot QKV weight, a ConvRot FC2 weight and a plain
 * int8 weight with one scale, read through the weight store: the loads
 * must return the weights that were rotated and quantized, QKV reordered
 * per head. */
static void test_comfy_int8(h3_gpu *gpu) {
    enum { QKV_ROWS = 768, QKV_COLUMNS = 256, FC_ROWS = 6, FC_COLUMNS = 512,
           PLAIN_ROWS = 3, PLAIN_COLUMNS = 8 };
    static const char convrot[] =
        "{\"format\": \"int8_tensorwise\", \"convrot\": true, \"convrot_groupsize\": 256}";
    static const char plain[] = "{\"format\": \"int8_tensorwise\"}";
    static const struct { const char *weight, *scale, *quant; uint32_t rows, columns, group; int one_scale; } layers[3] = {
        {"blocks.0.attn.qkv_proj.weight", "blocks.0.attn.qkv_proj.weight_scale",
         "blocks.0.attn.qkv_proj.comfy_quant", QKV_ROWS, QKV_COLUMNS, 256, 0},
        {"blocks.0.mlp.fc2.weight", "blocks.0.mlp.fc2.weight_scale",
         "blocks.0.mlp.fc2.comfy_quant", FC_ROWS, FC_COLUMNS, 256, 0},
        {"condition_proj.weight", "condition_proj.weight_scale",
         "condition_proj.comfy_quant", PLAIN_ROWS, PLAIN_COLUMNS, 0, 1},
    };
    float *original[3];
    int8_t *quantized[3];
    float *scales[3];
    float table[8] = {0};
    st_entry entries[11];
    size_t count = 0;
    entries[count++] = (st_entry){"adaln_t_table", "F32", {1, 8}, 2, table, sizeof(table)};
    entries[count++] = (st_entry){"video_patch_proj.weight", "F32", {1, 8}, 2, table, sizeof(table)};
    for (int l = 0; l < 3; l++) {
        uint32_t rows = layers[l].rows, columns = layers[l].columns;
        original[l] = malloc(sizeof(float) * rows * columns);
        quantized[l] = malloc((size_t)rows * columns);
        scales[l] = malloc(sizeof(float) * rows);
        float *rotated = malloc(sizeof(float) * columns);
        CHECK(original[l] && quantized[l] && scales[l] && rotated);
        float tensor_peak = 0.0f;
        for (uint32_t i = 0; i < rows * columns; i++) {
            original[l][i] = lcg_float() * (1.0f + (float)(i / columns % 5));
            tensor_peak = fmaxf(tensor_peak, fabsf(original[l][i]));
        }
        for (uint32_t row = 0; row < rows; row++) {
            memcpy(rotated, original[l] + (size_t)row * columns, sizeof(float) * columns);
            if (layers[l].group) CHECK(h3_convrot_rotate(rotated, columns, layers[l].group));
            float peak = 0.0f;
            for (uint32_t c = 0; c < columns; c++) peak = fmaxf(peak, fabsf(rotated[c]));
            float scale = (layers[l].one_scale ? tensor_peak : peak) / 127.0f;
            scales[l][row] = scale;
            for (uint32_t c = 0; c < columns; c++)
                quantized[l][(size_t)row * columns + c] = (int8_t)lrintf(rotated[c] / scale);
        }
        free(rotated);
        entries[count++] = (st_entry){layers[l].weight, "I8", {rows, columns}, 2,
                                      quantized[l], (size_t)rows * columns};
        entries[count++] = layers[l].one_scale ?
            (st_entry){layers[l].scale, "F32", {1, 0}, 1, scales[l], sizeof(float)} :
            (st_entry){layers[l].scale, "F32", {rows, 1}, 2, scales[l], sizeof(float) * rows};
        const char *json = layers[l].group ? convrot : plain;
        entries[count++] = (st_entry){layers[l].quant, "U8", {strlen(json), 0}, 1,
                                      json, strlen(json)};
    }
    char root[] = "/tmp/h3_comfy_int8_XXXXXX";
    CHECK(mkdtemp(root) != NULL);
    char path[256];
    snprintf(path, sizeof(path), "%s/model.safetensors", root);
    write_safetensors(path, entries, count);
    char error[512] = "";
    h3_weight_store *store = h3_weight_store_open(root, error, sizeof(error));
    CHECK(store != NULL);
    const h3_st_tensor *qkv = h3_weight_find(store, layers[0].weight, NULL);
    CHECK(qkv && h3_weight_is_comfy_int8(store, qkv));
    CHECK(!h3_weight_is_comfy_int8(store, h3_weight_find(store, "adaln_t_table", NULL)));
    /* What the importer sees in the same file. */
    h3_gguf_info info;
    CHECK(h3_gguf_inspect(path, &info, error, sizeof(error)));
    CHECK(info.role == H3_GGUF_DIT && info.comfy_int8 == 2 && info.curve_adaln &&
          info.both_transformers && info.dit_blocks == 1 &&
          !strcmp(info.main_type, "INT8 ConvRot"));
    for (int l = 0; gpu && l < 3; l++) {
        uint32_t rows = layers[l].rows, columns = layers[l].columns;
        size_t elements = (size_t)rows * columns;
        uint64_t shape[2] = {rows, columns};
        h3_gpu_tensor *bf16 = h3_weight_load_bf16(store, gpu, layers[l].weight, 2,
                                                  shape, error, sizeof(error));
        h3_gpu_tensor *f32 = h3_weight_load_f32(store, gpu, layers[l].weight, 2,
                                                shape, error, sizeof(error));
        if (!bf16 || !f32) fprintf(stderr, "%s\n", error);
        CHECK(bf16 && f32);
        uint16_t *got16 = malloc(elements * sizeof(*got16));
        float *got = malloc(elements * sizeof(*got));
        CHECK(got16 && got && h3_gpu_tensor_read_bf16(bf16, got16, elements) &&
              h3_gpu_tensor_read_f32(f32, got, elements));
        double worst = 0.0, peak = 0.0;
        for (uint32_t row = 0; row < rows; row++) {
            uint32_t destination = row;
            if (l == 0) { /* [Q; K; V] with 128 rows a head -> per-head [q; k; v] */
                uint32_t inner = rows / 3, part = row / inner, within = row % inner;
                destination = within / 128 * 384 + part * 128 + within % 128;
            }
            /* quantization error of one row is at most its scale / 2 a value
             * before the rotation; the rotation keeps the row's L2 norm */
            double square = 0.0;
            for (uint32_t c = 0; c < columns; c++) {
                float want = original[l][(size_t)row * columns + c];
                float have = got[(size_t)destination * columns + c];
                square += ((double)want - have) * ((double)want - have);
                peak = fmax(peak, fabs((double)want));
                float rounded = bf16_value(got16[(size_t)destination * columns + c]);
                CHECK(fabsf(rounded - have) <= fabsf(have) / 128.0f + 1e-30f);
            }
            double bound = 0.5 * scales[l][row] * sqrt((double)columns);
            CHECK(sqrt(square) <= bound * 1.001 + 1e-6);
            worst = fmax(worst, sqrt(square / columns));
        }
        /* The SSD-streaming route - the int8 payload as it is in the file,
         * restored on the GPU - gives the same bits as the load. */
        const h3_st_tensor *tensor = h3_weight_find(store, layers[l].weight, NULL);
        h3_gpu_tensor *scale_tensor = NULL;
        uint32_t group = 99;
        CHECK(h3_weight_comfy_int8_scales(store, gpu, tensor, 0, rows, &group,
                                          &scale_tensor, error, sizeof(error)));
        CHECK(group == layers[l].group);
        h3_gpu_tensor *raw = h3_gpu_tensor_from_i8(gpu, quantized[l], elements);
        h3_gpu_tensor *expanded = h3_gpu_tensor_new_bf16(gpu, elements);
        CHECK(raw && expanded);
        CHECK(h3_gpu_begin(gpu));
        CHECK(h3_gpu_comfy_int8_expand(gpu, expanded, raw, scale_tensor, rows, columns,
                                       group, l == 0 ? rows / 3 : 0, l == 0 ? 128 : 0));
        CHECK(h3_gpu_submit(gpu));
        uint16_t *streamed = malloc(elements * sizeof(*streamed));
        CHECK(streamed && h3_gpu_tensor_read_bf16(expanded, streamed, elements));
        CHECK(memcmp(streamed, got16, elements * sizeof(*streamed)) == 0);
        /* A run of rows read on its own (SSD streaming reads the SwiGLU
         * halves of an FC1 weight apart) equals those rows of the whole. */
        if (l != 0) {
            uint32_t begin = rows / 2, part_rows = rows - begin;
            size_t part = (size_t)part_rows * columns;
            h3_gpu_tensor *part_scales = NULL;
            uint32_t part_group = 99;
            CHECK(h3_weight_comfy_int8_scales(store, gpu, tensor, begin, part_rows, &part_group,
                                              &part_scales, error, sizeof(error)));
            CHECK(part_group == group);
            CHECK(!h3_weight_comfy_int8_scales(store, gpu, tensor, begin, part_rows + 1,
                                               &part_group, &part_scales, error, sizeof(error)));
            h3_gpu_tensor *part_raw = h3_gpu_tensor_from_i8(
                gpu, quantized[l] + (size_t)begin * columns, part);
            h3_gpu_tensor *part_out = h3_gpu_tensor_new_bf16(gpu, part);
            CHECK(part_raw && part_out && h3_gpu_begin(gpu));
            CHECK(h3_gpu_comfy_int8_expand(gpu, part_out, part_raw, part_scales, part_rows,
                                           columns, group, 0, 0));
            CHECK(h3_gpu_submit(gpu));
            CHECK(h3_gpu_tensor_read_bf16(part_out, streamed, part));
            CHECK(memcmp(streamed, got16 + (size_t)begin * columns,
                         part * sizeof(*streamed)) == 0);
            h3_gpu_tensor_free(part_raw);
            h3_gpu_tensor_free(part_out);
            h3_gpu_tensor_free(part_scales);
        }
        /* The int8 values taken as stored: rotating a linear's input the
         * same way (h3_gpu_hadamard_rows_bf16) gives what the restored
         * weight gives on the input as it is. */
        if (l != 0 && group) {
            enum { INPUT_ROWS = 3 };
            size_t input_count = (size_t)INPUT_ROWS * columns;
            uint16_t *input16 = malloc(input_count * sizeof(*input16));
            uint16_t *rotated16 = malloc(input_count * sizeof(*rotated16));
            float *reference = malloc(columns * sizeof(*reference));
            CHECK(input16 && rotated16 && reference);
            for (size_t i = 0; i < input_count; i++) {
                float value = lcg_float() * 3.0f;
                uint32_t bits;
                memcpy(&bits, &value, sizeof(bits));
                input16[i] = (uint16_t)(bits >> 16);
            }
            h3_gpu_tensor *input = h3_gpu_tensor_from_bf16(gpu, input16, input_count);
            CHECK(input && h3_gpu_begin(gpu));
            CHECK(!h3_gpu_hadamard_rows_bf16(gpu, input, INPUT_ROWS, columns, 8));
            CHECK(h3_gpu_hadamard_rows_bf16(gpu, input, INPUT_ROWS, columns, group));
            CHECK(h3_gpu_submit(gpu));
            CHECK(h3_gpu_tensor_read_bf16(input, rotated16, input_count));
            double worst_rotation = 0.0, worst_product = 0.0;
            for (uint32_t r = 0; r < INPUT_ROWS; r++) {
                double norm = 0.0;
                for (uint32_t c = 0; c < columns; c++) {
                    reference[c] = bf16_value(input16[(size_t)r * columns + c]);
                    norm += (double)reference[c] * reference[c];
                }
                CHECK(h3_convrot_rotate(reference, columns, group));
                for (uint32_t c = 0; c < columns; c++)
                    worst_rotation = fmax(worst_rotation, fabs(
                        (double)bf16_value(rotated16[(size_t)r * columns + c]) -
                        reference[c]) / (fabs((double)reference[c]) + 1e-3));
                /* Against the first rows of the restored weight. */
                for (uint32_t w = 0; w < 4 && w < rows; w++) {
                    double want = 0.0, have = 0.0, weight_norm = 0.0;
                    for (uint32_t c = 0; c < columns; c++) {
                        double restored = got[(size_t)w * columns + c];
                        want += restored * bf16_value(input16[(size_t)r * columns + c]);
                        have += (double)quantized[l][(size_t)w * columns + c] *
                                scales[l][w] *
                                bf16_value(rotated16[(size_t)r * columns + c]);
                        weight_norm += restored * restored;
                    }
                    worst_product = fmax(worst_product,
                        fabs(have - want) / sqrt(norm * weight_norm));
                }
            }
            printf("comfy int8 %-30s rotated input: values %.2e, product %.2e\n",
                   layers[l].weight, worst_rotation, worst_product);
            CHECK(worst_rotation <= 1.0 / 128.0);
            CHECK(worst_product <= 1e-3);
            /* Its own inverse, up to the BF16 rounding of each pass. */
            CHECK(h3_gpu_begin(gpu));
            CHECK(h3_gpu_hadamard_rows_bf16(gpu, input, INPUT_ROWS, columns, group));
            CHECK(h3_gpu_submit(gpu));
            CHECK(h3_gpu_tensor_read_bf16(input, rotated16, input_count));
            double scale_of_values = 0.0, back = 0.0;
            for (size_t i = 0; i < input_count; i++) {
                double value = bf16_value(input16[i]);
                scale_of_values = fmax(scale_of_values, fabs(value));
                back = fmax(back, fabs((double)bf16_value(rotated16[i]) - value));
            }
            CHECK(back <= scale_of_values / 32.0);
            h3_gpu_tensor_free(input);
            free(input16);
            free(rotated16);
            free(reference);
        }
        free(streamed);
        h3_gpu_tensor_free(raw);
        h3_gpu_tensor_free(expanded);
        h3_gpu_tensor_free(scale_tensor);
        printf("comfy int8 %-30s rms error %.3e (peak value %.2f)\n",
               layers[l].weight, worst, peak);
        CHECK(worst < peak / 100.0);
        free(got16);
        free(got);
        h3_gpu_tensor_free(bf16);
        h3_gpu_tensor_free(f32);
    }
    h3_weight_store_free(store);
    for (int l = 0; l < 3; l++) {
        free(original[l]);
        free(quantized[l]);
        free(scales[l]);
    }
    CHECK(unlink(path) == 0);
    CHECK(rmdir(root) == 0);
}

/* Writes a safetensors file with the given metadata object body (without
 * braces; may be empty) and tensors. */
static void write_safetensors_meta(const char *path, const char *metadata,
                                   const st_entry *entries, size_t count) {
    size_t capacity = 65536 + strlen(metadata);
    char *json = malloc(capacity);
    CHECK(json != NULL);
    size_t used = (size_t)snprintf(json, capacity, "{\"__metadata__\":{%s}",
                                   metadata);
    uint64_t offset = 0;
    for (size_t i = 0; i < count; i++) {
        char shape[64];
        if (entries[i].ndim == 2)
            snprintf(shape, sizeof(shape), "%llu,%llu",
                     (unsigned long long)entries[i].shape[0],
                     (unsigned long long)entries[i].shape[1]);
        else
            snprintf(shape, sizeof(shape), "%llu",
                     (unsigned long long)entries[i].shape[0]);
        used += (size_t)snprintf(json + used, capacity - used,
            ",\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}",
            entries[i].name, entries[i].dtype, shape, (unsigned long long)offset,
            (unsigned long long)(offset + entries[i].bytes));
        offset += entries[i].bytes;
        CHECK(used < capacity - 16);
    }
    json[used++] = '}';
    while (used % 8) json[used++] = ' ';
    FILE *file = fopen(path, "wb");
    CHECK(file != NULL);
    write_u64(file, used);
    write_bytes(file, json, used);
    for (size_t i = 0; i < count; i++)
        write_bytes(file, entries[i].data, entries[i].bytes);
    CHECK(fclose(file) == 0);
    free(json);
}

/* h3_gpu_rotate_quantize_bf16_int8 gives the bits of the rotation kernel
 * followed by the int8 quantizers, for each rotation group, per-row and
 * 1,024-column scales, and the attention heads' layout. */
static void test_rotate_quantize(h3_gpu *gpu) {
    if (!gpu) return;
    enum { ROWS = 130, PADDED = 256 };
    static const struct { uint32_t columns, scale_group; int head_major; } shapes[] = {
        {5376, 0, 0}, {7168, 0, 1}, {7168, 0, 0}, {14336, 1024, 0}, {14336, 0, 0},
    };
    static const uint32_t groups[] = {4, 16, 64, 256};
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        uint32_t columns = shapes[s].columns, scale_group = shapes[s].scale_group;
        uint32_t scale_groups = scale_group ? columns / scale_group : 1;
        size_t count = (size_t)ROWS * columns, padded = (size_t)PADDED * columns;
        uint16_t *rows16 = malloc(count * sizeof(*rows16));
        uint16_t *source16 = malloc(count * sizeof(*source16));
        uint16_t *rotated16 = malloc(count * sizeof(*rotated16));
        int8_t *got = malloc(padded);
        float *got_scales = malloc((size_t)PADDED * scale_groups * sizeof(float));
        CHECK(rows16 && source16 && rotated16 && got && got_scales);
        for (size_t i = 0; i < count; i++) {
            /* Rows of quite different sizes, a few large values. */
            float value = lcg_float() * (float)(1 + (i / columns) % 7) *
                          ((i % 977) == 0 ? 40.0f : 1.0f);
            uint32_t bits;
            memcpy(&bits, &value, sizeof(bits));
            rows16[i] = (uint16_t)(bits >> 16);
        }
        for (uint32_t r = 0; r < ROWS; r++)
            for (uint32_t c = 0; c < columns; c++)
                source16[shapes[s].head_major ?
                    ((size_t)(c / 128) * ROWS + r) * 128 + c % 128 :
                    (size_t)r * columns + c] = rows16[(size_t)r * columns + c];
        for (size_t g = 0; g < sizeof(groups) / sizeof(groups[0]); g++) {
            uint32_t group = groups[g];
            h3_gpu_tensor *reference = h3_gpu_tensor_from_bf16(gpu, rows16, count);
            h3_gpu_tensor *source = h3_gpu_tensor_from_bf16(gpu, source16, count);
            h3_gpu_tensor *output = h3_gpu_tensor_new_i8(gpu, padded);
            h3_gpu_tensor *scales = h3_gpu_tensor_new_f32(gpu, (size_t)PADDED * scale_groups);
            CHECK(reference && source && output && scales && h3_gpu_begin(gpu));
            CHECK(h3_gpu_hadamard_rows_bf16(gpu, reference, ROWS, columns, group));
            CHECK(h3_gpu_rotate_quantize_bf16_int8(gpu, output, scales, source, ROWS, PADDED,
                                                   columns, group, scale_group,
                                                   shapes[s].head_major, 1.0f));
            CHECK(h3_gpu_submit(gpu));
            CHECK(h3_gpu_tensor_read_bf16(reference, rotated16, count));
            CHECK(h3_gpu_tensor_read_i8(output, got, padded));
            CHECK(h3_gpu_tensor_read_f32(scales, got_scales, (size_t)PADDED * scale_groups));
            /* The quantizers' arithmetic on the rotated BF16 values. */
            size_t wrong = 0;
            uint32_t span = scale_group ? scale_group : columns;
            for (uint32_t r = 0; r < PADDED; r++)
                for (uint32_t q = 0; q < scale_groups; q++) {
                    float largest = 0.0f;
                    for (uint32_t c = q * span; r < ROWS && c < (q + 1) * span; c++)
                        largest = fmaxf(largest, fabsf(bf16_value(rotated16[(size_t)r * columns + c])));
                    float scale = r >= ROWS ? 1.0f :
                        largest > 0.0f ? largest / 127.0f : 1.0f / 127.0f;
                    float inverse = largest > 0.0f ? 127.0f / largest : 127.0f;
                    if (got_scales[(size_t)r * scale_groups + q] != scale) wrong++;
                    for (uint32_t c = q * span; c < (q + 1) * span; c++) {
                        int want = 0;
                        if (r < ROWS) {
                            want = (int)rintf(bf16_value(rotated16[(size_t)r * columns + c]) * inverse);
                            want = want < -127 ? -127 : want > 127 ? 127 : want;
                        }
                        if (got[(size_t)r * columns + c] != want) wrong++;
                    }
                }
            if (wrong)
                printf("rotate+quantize columns %u group %u scales %u head-major %d: %zu wrong\n",
                       columns, group, scale_group, shapes[s].head_major, wrong);
            CHECK(wrong == 0);
            /* The input is left as it was. */
            CHECK(h3_gpu_tensor_read_bf16(source, rotated16, count));
            CHECK(memcmp(rotated16, source16, count * sizeof(*rotated16)) == 0);
            h3_gpu_tensor_free(reference);
            h3_gpu_tensor_free(source);
            h3_gpu_tensor_free(output);
            h3_gpu_tensor_free(scales);
        }
        free(rows16);
        free(source16);
        free(rotated16);
        free(got);
        free(got_scales);
    }
    /* The rotating fused AdaLN quantizer against the AdaLN, then the above. */
    {
        enum { WIDTH = 5376, SLOTS = 6, MAPS = 3 };
        size_t count = (size_t)ROWS * WIDTH, padded = (size_t)PADDED * WIDTH;
        size_t modulation_count = (size_t)MAPS * SLOTS * WIDTH;
        uint16_t *residual16 = malloc(count * 2), *branch16 = malloc(count * 2);
        uint16_t *norm16 = malloc(WIDTH * 2), *modulation16 = malloc(modulation_count * 2);
        uint16_t *gated_a = malloc(count * 2), *gated_b = malloc(count * 2);
        int8_t *want = malloc(padded), *have = malloc(padded);
        float *want_scales = malloc(PADDED * sizeof(float)), *have_scales = malloc(PADDED * sizeof(float));
        uint32_t map[ROWS];
        CHECK(residual16 && branch16 && norm16 && modulation16 && gated_a && gated_b &&
              want && have && want_scales && have_scales);
        uint16_t *arrays[] = {residual16, branch16, norm16, modulation16};
        size_t counts[] = {count, count, WIDTH, modulation_count};
        for (int a = 0; a < 4; a++)
            for (size_t i = 0; i < counts[a]; i++) {
                float value = lcg_float() * (a == 2 ? 1.5f : a == 3 ? 0.4f : 2.0f);
                uint32_t bits;
                memcpy(&bits, &value, sizeof(bits));
                arrays[a][i] = (uint16_t)(bits >> 16);
            }
        for (uint32_t r = 0; r < ROWS; r++) map[r] = r % MAPS;
        for (size_t g = 0; g < sizeof(groups) / sizeof(groups[0]); g++) {
            h3_gpu_tensor *residual = h3_gpu_tensor_from_bf16(gpu, residual16, count);
            h3_gpu_tensor *branch = h3_gpu_tensor_from_bf16(gpu, branch16, count);
            h3_gpu_tensor *norm = h3_gpu_tensor_from_bf16(gpu, norm16, WIDTH);
            h3_gpu_tensor *modulation = h3_gpu_tensor_from_bf16(gpu, modulation16, modulation_count);
            h3_gpu_tensor *row_map = h3_gpu_tensor_from_u32(gpu, map, ROWS);
            h3_gpu_tensor *gated_ref = h3_gpu_tensor_new_bf16(gpu, count);
            h3_gpu_tensor *adaln = h3_gpu_tensor_new_bf16(gpu, count);
            h3_gpu_tensor *gated = h3_gpu_tensor_new_bf16(gpu, count);
            h3_gpu_tensor *q_ref = h3_gpu_tensor_new_i8(gpu, padded);
            h3_gpu_tensor *q = h3_gpu_tensor_new_i8(gpu, padded);
            h3_gpu_tensor *s_ref = h3_gpu_tensor_new_f32(gpu, PADDED);
            h3_gpu_tensor *s_got = h3_gpu_tensor_new_f32(gpu, PADDED);
            CHECK(residual && branch && norm && modulation && row_map && gated_ref && adaln &&
                  gated && q_ref && q && s_ref && s_got && h3_gpu_begin(gpu));
            CHECK(h3_gpu_gate_adaln_bf16(gpu, gated_ref, adaln, residual, branch, norm,
                                         modulation, modulation, row_map, ROWS, WIDTH, SLOTS,
                                         2, 3, 4, 1e-5f));
            CHECK(h3_gpu_rotate_quantize_bf16_int8(gpu, q_ref, s_ref, adaln, ROWS, PADDED,
                                                   WIDTH, groups[g], 0, 0, 1.0f));
            CHECK(h3_gpu_gate_adaln_rotate_quantize_int8(gpu, gated, q, s_got, residual, branch,
                                                         norm, modulation, modulation, row_map,
                                                         ROWS, PADDED, WIDTH, SLOTS, 2, 3, 4,
                                                         1e-5f, groups[g]));
            CHECK(h3_gpu_submit(gpu));
            CHECK(h3_gpu_tensor_read_bf16(gated_ref, gated_a, count));
            CHECK(h3_gpu_tensor_read_bf16(gated, gated_b, count));
            CHECK(h3_gpu_tensor_read_i8(q_ref, want, padded));
            CHECK(h3_gpu_tensor_read_i8(q, have, padded));
            CHECK(h3_gpu_tensor_read_f32(s_ref, want_scales, PADDED));
            CHECK(h3_gpu_tensor_read_f32(s_got, have_scales, PADDED));
            int same = memcmp(gated_a, gated_b, count * 2) == 0 &&
                       memcmp(want, have, padded) == 0 &&
                       memcmp(want_scales, have_scales, PADDED * sizeof(float)) == 0;
            if (!same) printf("fused AdaLN rotate+quantize group %u differs\n", groups[g]);
            CHECK(same);
            h3_gpu_tensor *all[] = {residual, branch, norm, modulation, row_map, gated_ref,
                                    adaln, gated, q_ref, q, s_ref, s_got};
            for (size_t t = 0; t < sizeof(all) / sizeof(all[0]); t++) h3_gpu_tensor_free(all[t]);
        }
        free(residual16); free(branch16); free(norm16); free(modulation16);
        free(gated_a); free(gated_b); free(want); free(have);
        free(want_scales); free(have_scales);
    }
    /* What it cannot do it refuses. */
    h3_gpu_tensor *small = h3_gpu_tensor_new_bf16(gpu, 256 * 384);
    h3_gpu_tensor *small_out = h3_gpu_tensor_new_i8(gpu, 256 * 384);
    h3_gpu_tensor *small_scales = h3_gpu_tensor_new_f32(gpu, 256 * 2);
    CHECK(small && small_out && small_scales && h3_gpu_begin(gpu));
    CHECK(!h3_gpu_rotate_quantize_bf16_int8(gpu, small_out, small_scales, small, 128, 128,
                                            384, 64, 0, 0, 1.0f));
    CHECK(!h3_gpu_rotate_quantize_bf16_int8(gpu, small_out, small_scales, small, 128, 128,
                                            256, 8, 0, 0, 1.0f));
    CHECK(!h3_gpu_rotate_quantize_bf16_int8(gpu, small_out, small_scales, small, 128, 64,
                                            256, 64, 0, 0, 1.0f));
    CHECK(h3_gpu_submit(gpu));
    h3_gpu_tensor_free(small);
    h3_gpu_tensor_free(small_out);
    h3_gpu_tensor_free(small_scales);
    printf("rotate+quantize: matches the rotation and the int8 quantizers bit for bit\n");
}

static void test_comfy_quant_metadata(void) {
    static const char metadata[] =
        "{\"format_version\": \"1.0\", \"layers\": {"
        "\"blocks.11.mlp.fc1\": {\"format\": \"int8_tensorwise\"}, "
        "\"blocks.1.mlp.fc1\": {\"format\": \"int8_tensorwise\", \"convrot\": true, "
        "\"convrot_groupsize\": 256, \"note\": \"a } in a string\"}}}";
    char json[256];
    uint32_t group = 0;
    CHECK(h3_comfy_quant_from_metadata(metadata, "blocks.1.mlp.fc1", json,
                                       sizeof(json)));
    CHECK(h3_comfy_quant_parse(json, &group) && group == 256);
    CHECK(json[strlen(json) - 1] == '}' && strstr(json, "a } in a string"));
    CHECK(h3_comfy_quant_from_metadata(metadata, "blocks.11.mlp.fc1", json,
                                       sizeof(json)));
    CHECK(h3_comfy_quant_parse(json, &group) && group == 0);
    CHECK(!h3_comfy_quant_from_metadata(metadata, "blocks.1.mlp", json, sizeof(json)));
    CHECK(!h3_comfy_quant_from_metadata(metadata, "mlp.fc1", json, sizeof(json)));
    CHECK(!h3_comfy_quant_from_metadata(metadata, "blocks.1.mlp.fc1", json, 16));
    CHECK(!h3_comfy_quant_from_metadata("{\"format\": \"pt\"}", "blocks.1.mlp.fc1",
                                        json, sizeof(json)));
}

/* Third-party H3 merges in the layouts the importer and the engine take
 * for published third-party files:
 *  - every name under ComfyUI's "model.diffusion_model.";
 *  - the AdaLN table in BF16;
 *  - the int8 records in the file's _quantization_metadata instead of
 *    comfy_quant tensors;
 *  - block 0 left in BF16, block 1 int8 ConvRot.
 * Also a whole BF16 file, and a shard of one, which is not a DiT. */
static void test_third_party_dit(h3_gpu *gpu) {
    enum { ROWS = 768, COLUMNS = 256, GRID = 3, RANK = 8 };
    static const char *linears[4] = {"attn.qkv_proj", "attn.out_proj",
                                      "mlp.fc1", "mlp.fc2"};
    const char *prefix = "model.diffusion_model.";
    /* Values: block 1's int8 weights rotated with ConvRot 256. */
    float *original = malloc(sizeof(float) * ROWS * COLUMNS);
    int8_t *quantized = malloc((size_t)ROWS * COLUMNS);
    float *scales = malloc(sizeof(float) * ROWS);
    uint16_t *bf16 = malloc(sizeof(uint16_t) * ROWS * COLUMNS);
    float row[COLUMNS];
    CHECK(original && quantized && scales && bf16);
    for (uint32_t i = 0; i < ROWS * COLUMNS; i++) {
        original[i] = lcg_float() * (1.0f + (float)(i / COLUMNS % 3));
        uint32_t bits;
        memcpy(&bits, &original[i], sizeof(bits));
        bf16[i] = (uint16_t)(bits >> 16);
    }
    for (uint32_t r = 0; r < ROWS; r++) {
        memcpy(row, original + (size_t)r * COLUMNS, sizeof(row));
        CHECK(h3_convrot_rotate(row, COLUMNS, 256));
        float peak = 0.0f;
        for (uint32_t c = 0; c < COLUMNS; c++) peak = fmaxf(peak, fabsf(row[c]));
        scales[r] = peak / 127.0f;
        for (uint32_t c = 0; c < COLUMNS; c++)
            quantized[(size_t)r * COLUMNS + c] = (int8_t)lrintf(row[c] / scales[r]);
    }
    uint16_t table[GRID * RANK];
    for (unsigned i = 0; i < GRID * RANK; i++)
        table[i] = (uint16_t)(0x3f80 + i); /* 1.0 and the next BF16 values */
    float small[8] = {0};
    char names[16][96];
    st_entry entries[16];
    size_t count = 0;
#define NAME(...) (snprintf(names[count], sizeof(names[count]), __VA_ARGS__), names[count])
    entries[count] = (st_entry){NAME("%sadaln_t_table", prefix), "BF16", {GRID, RANK}, 2,
                                table, sizeof(table)}; count++;
    entries[count] = (st_entry){NAME("%svideo_patch_proj.weight", prefix), "F32", {1, 8}, 2,
                                small, sizeof(small)}; count++;
    entries[count] = (st_entry){NAME("%saudio_patch_proj.weight", prefix), "F32", {1, 8}, 2,
                                small, sizeof(small)}; count++;
    entries[count] = (st_entry){NAME("%sfinal_layer.video_out.weight", prefix), "F32", {1, 8}, 2,
                                small, sizeof(small)}; count++;
    for (unsigned l = 0; l < 4; l++) {
        entries[count] = (st_entry){NAME("%sblocks.0.%s.weight", prefix, linears[l]), "BF16",
                                    {ROWS, COLUMNS}, 2, bf16, sizeof(uint16_t) * ROWS * COLUMNS};
        count++;
    }
    for (unsigned l = 0; l < 4; l++) {
        entries[count] = (st_entry){NAME("%sblocks.1.%s.weight", prefix, linears[l]), "I8",
                                    {ROWS, COLUMNS}, 2, quantized, (size_t)ROWS * COLUMNS};
        count++;
        entries[count] = (st_entry){NAME("%sblocks.1.%s.weight_scale", prefix, linears[l]), "F32",
                                    {ROWS, 1}, 2, scales, sizeof(float) * ROWS};
        count++;
    }
#undef NAME
    /* The records are keyed with ComfyUI's prefix, as the converter saw
     * the names. */
    char metadata[2048];
    size_t used = (size_t)snprintf(metadata, sizeof(metadata),
        "\"format\":\"pt\",\"_quantization_metadata\":\"{\\\"format_version\\\": \\\"1.0\\\", \\\"layers\\\": {");
    for (unsigned l = 0; l < 4; l++)
        used += (size_t)snprintf(metadata + used, sizeof(metadata) - used,
            "%s\\\"%sblocks.1.%s\\\": {\\\"format\\\": \\\"int8_tensorwise\\\", "
            "\\\"convrot\\\": true, \\\"convrot_groupsize\\\": 256}",
            l ? ", " : "", prefix, linears[l]);
    snprintf(metadata + used, sizeof(metadata) - used, "}}\"");

    char root[] = "/tmp/h3_third_party_XXXXXX";
    CHECK(mkdtemp(root) != NULL);
    char path[256], error[512] = "";
    snprintf(path, sizeof(path), "%s/model.safetensors", root);
    write_safetensors_meta(path, metadata, entries, count);

    h3_st_header header;
    CHECK(h3_st_read_header(path, &header, error, sizeof(error)));
    CHECK(header.name_prefix && !strcmp(header.name_prefix, prefix));
    CHECK(h3_st_find(&header, "blocks.1.mlp.fc2.weight") != NULL);
    char json[256];
    CHECK(h3_st_comfy_quant(&header, "blocks.1.mlp.fc2.weight", json, sizeof(json)));
    CHECK(!h3_st_comfy_quant(&header, "blocks.0.mlp.fc2.weight", json, sizeof(json)));
    h3_st_free_header(&header);

    h3_gguf_info info;
    CHECK(h3_gguf_inspect(path, &info, error, sizeof(error)));
    if (!info.role) fprintf(stderr, "inspect: %s\n", error);
    CHECK(info.role == H3_GGUF_DIT && info.comfy_int8 == 2 && info.curve_adaln &&
          info.dit_blocks == 2 && info.int8_blocks == 1 && !info.still_image &&
          !strcmp(info.main_type, "INT8 ConvRot"));

    h3_weight_store *store = h3_weight_store_open(root, error, sizeof(error));
    CHECK(store != NULL);
    h3_adaln_curve *curve = h3_adaln_curve_from_store(store, error, sizeof(error));
    if (!curve) fprintf(stderr, "curve: %s\n", error);
    CHECK(curve && h3_adaln_curve_grid(curve) == GRID &&
          h3_adaln_curve_rank(curve) == RANK);
    /* The grid points (t = 0, 1/2, 1) are the BF16 values, widened. */
    float times[GRID] = {0.0f, 0.5f, 1.0f}, rows[GRID * RANK];
    h3_adaln_curve_coordinates(curve, times, GRID, rows);
    for (unsigned i = 0; i < GRID * RANK; i++)
        CHECK(rows[i] == bf16_value(table[i]));
    h3_adaln_curve_free(curve);
    const h3_st_tensor *qkv = h3_weight_find(store, "blocks.1.attn.qkv_proj.weight", NULL);
    CHECK(qkv && h3_weight_is_comfy_int8(store, qkv));
    uint32_t inner = 0, head_dim = 0;
    /* The prefix marks ComfyUI's [Q; K; V] rows, for BF16 blocks too. */
    CHECK(h3_weight_qkv_reorder(store, "blocks.0.attn.qkv_proj.weight",
                                h3_weight_find(store, "blocks.0.attn.qkv_proj.weight", NULL),
                                &inner, &head_dim) && inner == ROWS / 3);
    for (unsigned l = 0; gpu && l < 4; l++) {
        char name[64];
        snprintf(name, sizeof(name), "blocks.1.%s.weight", linears[l]);
        uint64_t shape[2] = {ROWS, COLUMNS};
        h3_gpu_tensor *f32 = h3_weight_load_f32(store, gpu, name, 2, shape,
                                                error, sizeof(error));
        if (!f32) fprintf(stderr, "%s\n", error);
        CHECK(f32 != NULL);
        float *got = malloc(sizeof(float) * ROWS * COLUMNS);
        CHECK(got && h3_gpu_tensor_read_f32(f32, got, (size_t)ROWS * COLUMNS));
        for (uint32_t r = 0; r < ROWS; r++) {
            uint32_t destination = r;
            if (l == 0) {
                uint32_t part = r / (ROWS / 3), within = r % (ROWS / 3);
                destination = within / 128 * 384 + part * 128 + within % 128;
            }
            double square = 0.0;
            for (uint32_t c = 0; c < COLUMNS; c++) {
                double d = (double)original[(size_t)r * COLUMNS + c] -
                           got[(size_t)destination * COLUMNS + c];
                square += d * d;
            }
            CHECK(sqrt(square) <= 0.5 * scales[r] * sqrt((double)COLUMNS) * 1.001 + 1e-6);
        }
        free(got);
        h3_gpu_tensor_free(f32);
    }
    h3_weight_store_free(store);
    CHECK(unlink(path) == 0);

    /* A whole BF16 checkpoint in one file: both blocks BF16. */
    for (unsigned i = 0; i < count; i++)
        if (!strcmp(entries[i].dtype, "I8")) {
            entries[i].dtype = "BF16";
            entries[i].data = bf16;
            entries[i].bytes = sizeof(uint16_t) * ROWS * COLUMNS;
        }
    st_entry whole[16];
    size_t kept = 0;
    for (unsigned i = 0; i < count; i++)
        if (!strstr(entries[i].name, "weight_scale")) whole[kept++] = entries[i];
    write_safetensors_meta(path, "\"format\":\"pt\"", whole, kept);
    CHECK(h3_gguf_inspect(path, &info, error, sizeof(error)));
    CHECK(info.role == H3_GGUF_DIT && !info.comfy_int8 && info.int8_blocks == 0 &&
          info.dit_blocks == 2 && !strcmp(info.main_type, "BF16"));
    CHECK(unlink(path) == 0);
    /* A shard of it (block 1's MLP elsewhere) is not a DiT on its own. */
    st_entry shard[16];
    size_t shard_count = 0;
    for (unsigned i = 0; i < kept; i++)
        if (!strstr(whole[i].name, "blocks.1.mlp")) shard[shard_count++] = whole[i];
    write_safetensors_meta(path, "\"format\":\"pt\"", shard, shard_count);
    CHECK(!h3_gguf_inspect(path, &info, error, sizeof(error)));
    CHECK(unlink(path) == 0);
    CHECK(rmdir(root) == 0);
    free(original);
    free(quantized);
    free(scales);
    free(bf16);
}

int main(void) {
    test_reference();
    test_convrot_reference();
    char error[512];
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) fprintf(stderr, "skip: no Metal device (%s)\n", error);
    test_gguf(gpu);
    test_comfy_int8(gpu);
    test_rotate_quantize(gpu);
    test_comfy_quant_metadata();
    test_third_party_dit(gpu);
    if (gpu) {
        test_gpu_matches_reference(gpu);
        h3_gpu_free(gpu);
    }
    printf("ok: %d quant checks\n", checks);
    return 0;
}
