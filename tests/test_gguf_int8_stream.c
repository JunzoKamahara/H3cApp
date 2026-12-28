/* int8 DiT weights made from a GGUF checkpoint on the GPU (h3_gguf_int8.h)
 * against the attention cache's conversion of the same tensors.
 *
 *   h3_gguf_int8_stream_tests
 *       made-up Q4_K and Q8_0 matrices: zero rows, extreme and tied values,
 *       the packed high bits of Q4_K's scales, QKV rows in both orders
 *   h3_gguf_int8_stream_tests <transformer dir> [--layers all|0,25,49]
 *                             [--cache FILE.h3ac] [--csv FILE] [--bench RUNS]
 *       the model's own matrices, every int8 value and scale compared
 *
 * Three conversions are compared:
 *   trial      the block's four matrices in one command through one shared
 *              BF16 work area (h3_gguf_int8_encode); and, given the row
 *              maxima that h3_gguf_int8_encode_maxima keeps, the fused
 *              pass (h3_gguf_int8_encode_fused), which must give the same
 *              values
 *   reference  h3_build_attention_cache's steps: h3_weight_load_bf16, then
 *              h3_gpu_quantize_weight_int8 in a command of its own; or the
 *              cache file itself with --cache
 *   CPU        plain C, so a GPU that rounds differently shows up too
 * Checking and timing are separate passes: --bench reads nothing back. */
#include "h3_dit_private.h"
#include "h3_gguf_int8.h"
#include "h3_gpu.h"
#include "h3_quant.h"
#include "h3_weights.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MATRICES = H3_GGUF_INT8_MATRICES, LAYERS = 50, WARMUP = 2, MAX_RUNS = 64 };

static int checks = 0;

/* The Objective-C runtime's pool, from C: without one around each block the
 * Metal buffers the weight loader frees stay referenced until exit. */
void *objc_autoreleasePoolPush(void);
void objc_autoreleasePoolPop(void *pool);

#define CHECK(condition) do { \
    checks++; \
    if (!(condition)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
        exit(1); \
    } \
} while (0)

static double now(void) {
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return (double)value.tv_sec + (double)value.tv_nsec * 1e-9;
}

static void *need(size_t bytes) {
    void *memory = malloc(bytes);
    if (!memory) {
        fprintf(stderr, "FAIL: out of memory (%zu bytes)\n", bytes);
        exit(1);
    }
    return memory;
}

/* --- the CPU's conversion ---------------------------------------------- */

static float bf16_value(uint16_t bits16) {
    uint32_t bits = (uint32_t)bits16 << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint16_t bf16_round(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

/* One Q4_K block with every product and difference rounded on its own.
 * h3_quant.c states the same formula, but the compiler may fuse its
 * d * q - m into one rounding, which the shader (safe math) does not. */
static void q4_k_block(const uint8_t *b, uint16_t *out) {
#pragma STDC FP_CONTRACT OFF
    float d = h3_half_to_float((uint16_t)(b[0] | (b[1] << 8)));
    float dmin = h3_half_to_float((uint16_t)(b[2] | (b[3] << 8)));
    const uint8_t *packed = b + 4, *q = b + 16;
    for (int sub = 0; sub < 8; sub++) {
        uint32_t scale, min;
        if (sub < 4) {
            scale = packed[sub] & 63u;
            min = packed[sub + 4] & 63u;
        } else {
            scale = (packed[sub + 4] & 15u) | ((uint32_t)(packed[sub - 4] >> 6) << 4);
            min = (uint32_t)(packed[sub + 4] >> 4) | ((uint32_t)(packed[sub] >> 6) << 4);
        }
        float step = d * (float)scale, base = dmin * (float)min;
        const uint8_t *half = q + (sub / 2) * 32;
        for (int l = 0; l < 32; l++) {
            uint32_t value = sub & 1 ? half[l] >> 4 : half[l] & 15u;
            float product = step * (float)value;
            out[sub * 32 + l] = bf16_round(product - base);
        }
    }
}

typedef struct {
    const h3_gguf_int8_matrix *matrix;
    const uint8_t *raw;
    uint16_t *bf16;     /* engine row order */
    int8_t *int8;
    float *scales;
    int ok;
} cpu_job;

static uint32_t engine_row(const h3_gguf_int8_matrix *m, uint32_t row) {
    if (!m->qkv_inner) return row;
    uint32_t part = row / m->qkv_inner, within = row % m->qkv_inner;
    uint32_t head = within / m->qkv_head_dim, d = within % m->qkv_head_dim;
    return (head * 3 + part) * m->qkv_head_dim + d;
}

static void cpu_row(void *opaque, size_t row) {
    cpu_job *job = opaque;
    const h3_gguf_int8_matrix *m = job->matrix;
    size_t columns = m->columns;
    uint32_t per_block = h3_quant_block_elements(m->quant);
    uint32_t block_bytes = h3_quant_block_bytes(m->quant);
    size_t destination = engine_row(m, (uint32_t)row);
    const uint8_t *source = job->raw + row * (columns / per_block) * block_bytes;
    uint16_t *values = job->bf16 + destination * columns;
    if (m->quant == H3_QUANT_Q4_K) {
        for (size_t block = 0; block < columns / per_block; block++)
            q4_k_block(source + block * block_bytes, values + block * per_block);
    } else if (!h3_quant_dequantize_bf16(m->quant, source, columns, values)) {
        job->ok = 0;
        return;
    }
    float largest = 0.0f;
    for (size_t c = 0; c < columns; c++)
        largest = fmaxf(largest, fabsf(bf16_value(values[c])));
    float inverse = largest > 0.0f ? 127.0f / largest : 127.0f;
    job->scales[destination] = largest > 0.0f ? largest / 127.0f : 1.0f / 127.0f;
    int8_t *out = job->int8 + destination * columns;
    for (size_t c = 0; c < columns; c++) {
        float rounded = rintf(bf16_value(values[c]) * inverse);
        out[c] = (int8_t)(rounded < -127.0f ? -127.0f :
                          rounded > 127.0f ? 127.0f : rounded);
    }
}

static int cpu_convert(cpu_job *job) {
    job->ok = 1;
    dispatch_apply_f(job->matrix->rows,
                     dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                     job, cpu_row);
    return job->ok;
}

/* --- comparing --------------------------------------------------------- */

typedef struct {
    size_t count;
    size_t first;       /* element index of the first difference */
    uint32_t a, b;      /* its bits in both */
} difference;

static difference compare(const void *left, const void *right, size_t elements,
                          size_t size) {
    difference result = {0};
    if (!memcmp(left, right, elements * size)) return result;
    const uint8_t *a = left, *b = right;
    for (size_t i = 0; i < elements; i++) {
        if (!memcmp(a + i * size, b + i * size, size)) continue;
        if (!result.count++) {
            result.first = i;
            memcpy(&result.a, a + i * size, size);
            memcpy(&result.b, b + i * size, size);
        }
    }
    return result;
}

static void report(const char *what, unsigned block, const char *name,
                   difference d, size_t columns) {
    if (!d.count) return;
    printf("  DIFF block %u %s %s: %zu values, first at row %zu column %zu "
           "(0x%x, expected 0x%x)\n", block, name, what, d.count,
           d.first / columns, d.first % columns, d.a, d.b);
}

/* --- made-up matrices --------------------------------------------------- */

static uint64_t random_state = 0x9e3779b97f4a7c15ull;
static uint32_t random_bits(void) {
    random_state = random_state * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(random_state >> 32);
}

static void put_half(uint8_t *at, float value) {
    uint16_t bits = h3_float_to_half(value);
    at[0] = (uint8_t)bits;
    at[1] = (uint8_t)(bits >> 8);
}

/* Rows cycle through the cases; the rest of a row stays random. */
static void fill_row(h3_quant_type quant, uint8_t *row, uint32_t blocks,
                     uint32_t index) {
    uint32_t bytes = h3_quant_block_bytes(quant);
    for (uint32_t i = 0; i < blocks * bytes; i++) row[i] = (uint8_t)random_bits();
    for (uint32_t block = 0; block < blocks; block++) {
        uint8_t *b = row + block * bytes;
        put_half(b, ((float)(random_bits() % 2001) - 1000.0f) / 65536.0f);
        if (quant == H3_QUANT_Q4_K)
            put_half(b + 2, ((float)(random_bits() % 2001) - 1000.0f) / 65536.0f);
    }
    uint32_t kind = index % 8;
    if (kind == 0) {                       /* all zero */
        memset(row, 0, (size_t)blocks * bytes);
    } else if (kind == 1) {                /* zero values, negative step */
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *b = row + block * bytes;
            memset(b, 0, bytes);
            put_half(b, -0.5f);
        }
    } else if (quant == H3_QUANT_Q8_0 && kind <= 5) {
        /* 2: the largest value is +127 steps; 3: -128 steps, past the int8
         * range; 4: ties - the largest is 254 units, the others odd units,
         * so every quotient ends in .5; 5: steps whose products tie when
         * rounded to BF16 */
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *b = row + block * bytes;
            put_half(b, kind == 5 ? 1.0f + (float)(4 + 8 * (block % 100)) / 1024.0f :
                        kind == 4 && !block ? 2.0f : 1.0f);
            for (uint32_t j = 0; j < 32; j++)
                b[2 + j] = kind == 4 ? (uint8_t)(int8_t)((int)(2 * (random_bits() % 63)) - 61) :
                           kind == 5 ? (uint8_t)(j % 2 ? 1 : -1) :
                                       (uint8_t)(int8_t)((int)(random_bits() % 200) - 100);
        }
        if (kind != 5) row[2] = (uint8_t)(int8_t)(kind == 3 ? -128 : 127);
    } else if (quant == H3_QUANT_Q4_K && kind <= 5) {
        /* 2: scales and mins past 15, so sub-blocks 4-7 need their packed
         * high bits; 3: the largest value is negative (mins only); 4: ties
         * at .5 - the largest is 17 x 15 - 1 = 254 units, the others whole
         * units; 5: products that tie when rounded to BF16 */
        for (uint32_t block = 0; block < blocks; block++) {
            uint8_t *b = row + block * bytes;
            put_half(b, kind == 3 ? 0.0f : kind == 5 ?
                     1.0f + (float)(4 + 8 * (block % 100)) / 1024.0f : 1.0f);
            put_half(b + 2, kind == 2 ? 0.25f : kind == 5 ? 0.0f : 1.0f);
            for (uint32_t sub = 0; sub < 8; sub++) {
                uint32_t scale = kind == 2 ? 16 + random_bits() % 48 :
                                 kind == 4 && !sub && !block ? 17 : 1;
                uint32_t min = kind == 2 ? 16 + random_bits() % 48 :
                               kind == 3 ? random_bits() % 64 :
                               kind == 4 && !sub && !block ? 1 : 0;
                uint8_t *packed = b + 4;
                if (!sub) memset(packed, 0, 12);
                if (sub < 4) {
                    packed[sub] |= (uint8_t)scale;
                    packed[sub + 4] |= (uint8_t)min;
                } else {
                    packed[sub + 4] = (uint8_t)((scale & 15) | ((min & 15) << 4));
                    packed[sub - 4] |= (uint8_t)((scale >> 4) << 6);
                    packed[sub] |= (uint8_t)((min >> 4) << 6);
                }
            }
            if (kind == 4 && !block) b[16] |= 0x0f;
        }
    }
}

static void test_synthetic(h3_gpu *gpu, h3_quant_type quant) {
    /* Four shapes of different sizes, the largest neither first nor last,
     * so a matrix that read the work area late would see another's rows. */
    static const uint32_t shapes[MATRICES][2] = {
        {768, 1024}, {512, 768}, {1536, 1024}, {256, 2048}};
    uint32_t per_block = h3_quant_block_elements(quant);
    uint32_t block_bytes = h3_quant_block_bytes(quant);
    size_t largest = 0;
    for (int m = 0; m < MATRICES; m++) {
        size_t elements = (size_t)shapes[m][0] * shapes[m][1];
        if (elements > largest) largest = elements;
    }
    h3_gpu_tensor *work = h3_gpu_tensor_new_bf16(gpu, largest);
    CHECK(work != NULL);
    for (int reorder = 0; reorder < 2; reorder++) {
        h3_gguf_int8_matrix matrix[MATRICES];
        uint8_t *raw[MATRICES];
        h3_gpu_tensor *raw_gpu[MATRICES], *int8[MATRICES], *scales[MATRICES];
        for (int m = 0; m < MATRICES; m++) {
            uint32_t rows = shapes[m][0], columns = shapes[m][1];
            uint32_t blocks = columns / per_block;
            size_t elements = (size_t)rows * columns;
            matrix[m] = (h3_gguf_int8_matrix){
                .quant = quant, .rows = rows, .columns = columns,
                .bytes = h3_quant_bytes(quant, elements),
                .qkv_inner = reorder && m == H3_GGUF_INT8_QKV ? rows / 3 : 0,
                .qkv_head_dim = reorder && m == H3_GGUF_INT8_QKV ? 128 : 0,
            };
            raw[m] = need(matrix[m].bytes);
            for (uint32_t row = 0; row < rows; row++)
                fill_row(quant, raw[m] + (size_t)row * blocks * block_bytes,
                         blocks, row);
            raw_gpu[m] = h3_gpu_tensor_from_i8(gpu, (const int8_t *)raw[m],
                                               matrix[m].bytes);
            int8[m] = h3_gpu_tensor_new_i8(gpu, elements);
            scales[m] = h3_gpu_tensor_new_f32(gpu, rows);
            CHECK(raw_gpu[m] && int8[m] && scales[m]);
        }
        CHECK(h3_gpu_begin(gpu));
        for (int m = 0; m < MATRICES; m++)
            CHECK(h3_gguf_int8_encode(gpu, &matrix[m], raw_gpu[m], work,
                                      int8[m], scales[m]));
        CHECK(h3_gpu_submit(gpu));
        for (int m = 0; m < MATRICES; m++) {
            size_t rows = matrix[m].rows, columns = matrix[m].columns;
            size_t elements = rows * columns;
            uint16_t *bf16 = need(elements * 2), *bf16_cpu = need(elements * 2);
            int8_t *got = need(elements), *alone = need(elements), *cpu = need(elements);
            float *got_s = need(rows * 4), *alone_s = need(rows * 4), *cpu_s = need(rows * 4);
            CHECK(h3_gpu_tensor_read_i8(int8[m], got, elements));
            CHECK(h3_gpu_tensor_read_f32(scales[m], got_s, rows));
            /* the same matrix by itself, one command per pass */
            h3_gpu_tensor *own = h3_gpu_tensor_new_bf16(gpu, elements);
            CHECK(own && h3_gpu_begin(gpu) &&
                  h3_gguf_int8_encode_decode(gpu, &matrix[m], raw_gpu[m], own) &&
                  h3_gpu_submit(gpu));
            CHECK(h3_gpu_begin(gpu) &&
                  h3_gpu_quantize_weight_int8(gpu, int8[m], scales[m], own,
                                              matrix[m].rows, matrix[m].columns) &&
                  h3_gpu_submit(gpu));
            CHECK(h3_gpu_tensor_read_bf16(own, bf16, elements));
            CHECK(h3_gpu_tensor_read_i8(int8[m], alone, elements));
            CHECK(h3_gpu_tensor_read_f32(scales[m], alone_s, rows));
            cpu_job job = {&matrix[m], raw[m], bf16_cpu, cpu, cpu_s, 0};
            CHECK(cpu_convert(&job));
            static const char *const names[MATRICES] = {"QKV", "OUT", "FC1", "FC2"};
            struct { const char *what; difference d; size_t columns; } found[] = {
                {"int8 vs separate", compare(got, alone, elements, 1), columns},
                {"scale vs separate", compare(got_s, alone_s, rows, 4), 1},
                {"BF16 vs CPU", compare(bf16, bf16_cpu, elements, 2), columns},
                {"int8 vs CPU", compare(got, cpu, elements, 1), columns},
                {"scale vs CPU", compare(got_s, cpu_s, rows, 4), 1},
            };
            size_t total = 0;
            for (size_t i = 0; i < sizeof(found) / sizeof(*found); i++) {
                report(found[i].what, 0, names[m], found[i].d, found[i].columns);
                total += found[i].d.count;
            }
            CHECK(total == 0);
            /* the maxima pass, then the fused pass from its maxima */
            h3_gpu_tensor *maxima = h3_gpu_tensor_new_f32(gpu, rows);
            int8_t *fused = need(elements);
            float *fused_s = need(rows * 4);
            CHECK(maxima && h3_gpu_begin(gpu) &&
                  h3_gguf_int8_encode_maxima(gpu, &matrix[m], raw_gpu[m], work,
                                             int8[m], scales[m], maxima) &&
                  h3_gpu_submit(gpu));
            CHECK(h3_gpu_tensor_read_i8(int8[m], fused, elements));
            CHECK(h3_gpu_tensor_read_f32(scales[m], fused_s, rows));
            difference maxima_d = compare(got, fused, elements, 1);
            difference maxima_s = compare(got_s, fused_s, rows, 4);
            CHECK(h3_gpu_begin(gpu) &&
                  h3_gguf_int8_encode_fused(gpu, &matrix[m], raw_gpu[m], maxima,
                                            int8[m], scales[m]) &&
                  h3_gpu_submit(gpu));
            CHECK(h3_gpu_tensor_read_i8(int8[m], fused, elements));
            CHECK(h3_gpu_tensor_read_f32(scales[m], fused_s, rows));
            difference fused_d = compare(got, fused, elements, 1);
            difference fused_s_d = compare(got_s, fused_s, rows, 4);
            report("int8 maxima pass", 0, names[m], maxima_d, columns);
            report("scale maxima pass", 0, names[m], maxima_s, 1);
            report("int8 fused", 0, names[m], fused_d, columns);
            report("scale fused", 0, names[m], fused_s_d, 1);
            CHECK(maxima_d.count + maxima_s.count + fused_d.count +
                  fused_s_d.count == 0);
            h3_gpu_tensor_free(maxima);
            free(fused); free(fused_s);
            /* zero rows quantize to zeros with the scale of a unit range */
            for (uint32_t row = 0; row < rows; row += 8) {
                size_t at = engine_row(&matrix[m], row);
                CHECK(got_s[at] == 1.0f / 127.0f);
                for (size_t c = 0; c < columns; c += 97)
                    CHECK(got[at * columns + c] == 0);
            }
            h3_gpu_tensor_free(own);
            free(bf16); free(bf16_cpu); free(got); free(alone); free(cpu);
            free(got_s); free(alone_s); free(cpu_s);
        }
        for (int m = 0; m < MATRICES; m++) {
            free(raw[m]);
            h3_gpu_tensor_free(raw_gpu[m]);
            h3_gpu_tensor_free(int8[m]);
            h3_gpu_tensor_free(scales[m]);
        }
    }
    h3_gpu_tensor_free(work);
    printf("synthetic %-5s: shared work area, separate commands, the fused "
           "pass and CPU agree\n",
           h3_quant_name(quant));
}

/* --- the model ----------------------------------------------------------- */

typedef struct {
    h3_gpu *gpu;
    h3_weight_store *store;
    h3_gpu_tensor *raw[MATRICES], *work, *int8[MATRICES], *scales[MATRICES];
    h3_gpu_tensor *maxima[MATRICES];
    h3_gguf_int8_matrix matrix[LAYERS][MATRICES];
    char problem[LAYERS][MATRICES][192];
    FILE *cache, *csv;
    /* Host copies for the comparisons, sized for the largest matrix and
     * kept for the whole run: 24 GB Macs run this too. */
    h3_gpu_tensor *own;
    int8_t *got, *want, *cpu, *raw_host;
    float *got_s, *want_s, *cpu_s;
    uint16_t *bf16, *want_bf16, *cpu_bf16;
} model;

/* A cache of this very checkpoint, or a refusal. */
static FILE *open_cache(const char *path, const h3_weight_store *store) {
    FILE *file = fopen(path, "rb");
    h3_attention_cache_header header;
    if (!file || fread(&header, sizeof(header), 1, file) != 1) {
        fprintf(stderr, "FAIL: cannot read %s\n", path);
        exit(1);
    }
    uint8_t id[32], legacy[32];
    h3_weight_store_fingerprint(store, id);
    h3_weight_store_fingerprint_legacy(store, legacy);
    if (memcmp(header.magic, H3_ATTENTION_CACHE_MAGIC, 4) ||
        header.version != H3_ATTENTION_CACHE_VERSION ||
        header.block_count != LAYERS ||
        (memcmp(header.model_id, id, 32) && memcmp(header.model_id, legacy, 32))) {
        fprintf(stderr, "FAIL: %s is not a v3 cache of this checkpoint\n", path);
        exit(1);
    }
    return file;
}

static int read_cache(FILE *file, unsigned block, unsigned projection,
                      int8_t *int8, float *scales) {
    uint64_t offset = sizeof(h3_attention_cache_header), whole = 0, before = 0;
    uint32_t rows = 0, columns = 0;
    for (unsigned p = 0; p < MATRICES; p++) {
        h3_gguf_int8_shape(p, &rows, &columns);
        uint64_t bytes = (uint64_t)rows * columns + (uint64_t)rows * sizeof(float);
        if (p < projection) before += bytes;
        whole += bytes;
    }
    h3_gguf_int8_shape(projection, &rows, &columns);
    offset += whole * block + before;
    return !fseeko(file, (off_t)offset, SEEK_SET) &&
        fread(int8, columns, rows, file) == rows &&
        fread(scales, sizeof(float), rows, file) == rows;
}

/* Types, sizes and row order of all 200 matrices, and what the buffers of
 * this path take. Returns how many it can convert. */
static unsigned inventory(model *m) {
    unsigned usable = 0, reordered = 0, by_type[H3_QUANT_Q6_K + 1] = {0};
    uint64_t type_bytes[H3_QUANT_Q6_K + 1] = {0}, total = 0, slot = 0;
    size_t page = h3_gpu_page_bytes();
    for (unsigned block = 0; block < LAYERS; block++) {
        uint64_t raw = 0;
        for (unsigned p = 0; p < MATRICES; p++) {
            h3_gguf_int8_matrix *matrix = &m->matrix[block][p];
            if (!h3_gguf_int8_describe(m->store, block, p, matrix,
                                       m->problem[block][p],
                                       sizeof(m->problem[block][p]))) {
                printf("unsupported: block %u: %s\n", block, m->problem[block][p]);
                matrix->path = NULL;
                continue;
            }
            usable++;
            reordered += matrix->qkv_inner != 0;
            by_type[matrix->quant]++;
            type_bytes[matrix->quant] += matrix->bytes;
            total += matrix->bytes;
            raw += (matrix->bytes + page - 1) / page * page;
        }
        if (raw > slot) slot = raw;
    }
    uint64_t int8 = 0, work = 0;
    for (unsigned p = 0; p < MATRICES; p++) {
        uint32_t rows, columns;
        h3_gguf_int8_shape(p, &rows, &columns);
        uint64_t elements = (uint64_t)rows * columns;
        int8 += elements + rows * sizeof(float);
        if (elements * 2 > work) work = elements * 2;
    }
    printf("inventory: %u of %u matrices convertible, %u QKV in [Q; K; V] order\n",
           usable, LAYERS * MATRICES, reordered);
    for (unsigned type = 0; type <= H3_QUANT_Q6_K; type++)
        if (by_type[type])
            printf("  %-5s %3u matrices %14llu bytes\n",
                   h3_quant_name((h3_quant_type)type), by_type[type],
                   (unsigned long long)type_bytes[type]);
    printf("  raw bytes read per full pass: %.2f GB\n", (double)total / 1e9);
    printf("  buffers: raw slot %.2f MiB (x2 = %.2f), work %.2f MiB, int8 + "
           "scales %.2f MiB per slot\n", (double)slot / 1048576.0,
           (double)slot / 524288.0, (double)work / 1048576.0,
           (double)int8 / 1048576.0);
    return usable;
}

static void allocate(model *m, int checking) {
    size_t work = 0;
    for (unsigned p = 0; p < MATRICES; p++) {
        uint32_t rows, columns;
        h3_gguf_int8_shape(p, &rows, &columns);
        uint64_t raw = 0;
        for (unsigned block = 0; block < LAYERS; block++)
            if (m->matrix[block][p].path && m->matrix[block][p].bytes > raw)
                raw = m->matrix[block][p].bytes;
        size_t elements = (size_t)rows * columns;
        if (elements > work) work = elements;
        m->raw[p] = h3_gpu_tensor_new_i8(m->gpu, raw ? (size_t)raw : 1);
        m->int8[p] = h3_gpu_tensor_new_i8(m->gpu, elements);
        m->scales[p] = h3_gpu_tensor_new_f32(m->gpu, rows);
        m->maxima[p] = h3_gpu_tensor_new_f32(m->gpu, rows);
        CHECK(m->raw[p] && m->int8[p] && m->scales[p] && m->maxima[p]);
    }
    m->work = h3_gpu_tensor_new_bf16(m->gpu, work);
    CHECK(m->work != NULL);
    if (!checking) return;
    size_t raw = 0;
    for (unsigned p = 0; p < MATRICES; p++)
        if (h3_gpu_tensor_elements(m->raw[p]) > raw)
            raw = h3_gpu_tensor_elements(m->raw[p]);
    m->own = h3_gpu_tensor_new_bf16(m->gpu, work);
    CHECK(m->own != NULL);
    m->got = need(work); m->want = need(work); m->cpu = need(work);
    m->raw_host = need(raw);
    m->bf16 = need(work * 2); m->want_bf16 = need(work * 2);
    m->cpu_bf16 = need(work * 2);
    enum { MOST_ROWS = 28672 };
    m->got_s = need(MOST_ROWS * sizeof(float));
    m->want_s = need(MOST_ROWS * sizeof(float));
    m->cpu_s = need(MOST_ROWS * sizeof(float));
}

static double gpu_seconds(const h3_gpu *gpu) {
    h3_gpu_stats stats;
    return h3_gpu_get_stats(gpu, &stats) ? stats.gpu_seconds : 0.0;
}

/* Every value of one block. Returns the number of differing values, SIZE_MAX
 * when a matrix could not be checked. */
static size_t check_block(model *m, unsigned block) {
    char error[512] = "";
    size_t total = 0;
    for (unsigned p = 0; p < MATRICES; p++) {
        const h3_gguf_int8_matrix *matrix = &m->matrix[block][p];
        if (!matrix->path) return SIZE_MAX;
        if (!h3_gguf_int8_read(matrix, m->raw[p], error, sizeof(error))) {
            fprintf(stderr, "FAIL block %u: %s\n", block, error);
            return SIZE_MAX;
        }
    }
    h3_gpu_stats before, after;
    h3_gpu_get_stats(m->gpu, &before);
    int ok = h3_gpu_begin(m->gpu);
    for (unsigned p = 0; ok && p < MATRICES; p++)
        ok = h3_gguf_int8_encode(m->gpu, &m->matrix[block][p], m->raw[p],
                                 m->work, m->int8[p], m->scales[p]);
    ok = ok && h3_gpu_submit(m->gpu);
    h3_gpu_get_stats(m->gpu, &after);
    if (!ok) {
        fprintf(stderr, "FAIL block %u: %s\n", block, h3_gpu_error(m->gpu));
        return SIZE_MAX;
    }
    /* Two GPU dispatches per matrix in one command: nothing fell back to
     * the CPU expansion the weight loader takes inside an open command. */
    CHECK(after.direct_dispatches - before.direct_dispatches == 2 * MATRICES);
    CHECK(after.submissions - before.submissions == 1);

    for (unsigned p = 0; p < MATRICES; p++) {
        const h3_gguf_int8_matrix *matrix = &m->matrix[block][p];
        size_t rows = matrix->rows, columns = matrix->columns;
        size_t elements = rows * columns;
        char name[96];
        snprintf(name, sizeof(name), "blocks.%u.%s", block, h3_gguf_int8_name(p));
        int8_t *got = m->got, *want = m->want, *cpu = m->cpu, *raw = m->raw_host;
        float *got_s = m->got_s, *want_s = m->want_s, *cpu_s = m->cpu_s;
        uint16_t *bf16 = m->bf16, *want_bf16 = m->want_bf16, *cpu_bf16 = m->cpu_bf16;
        CHECK(h3_gpu_tensor_read_i8(m->int8[p], got, elements));
        CHECK(h3_gpu_tensor_read_f32(m->scales[p], got_s, rows));
        CHECK(h3_gpu_tensor_read_i8(m->raw[p], raw, h3_gpu_tensor_elements(m->raw[p])));
        /* the maxima pass (in want, want_s) and the fused pass from its
         * maxima (in cpu, cpu_s), each against the trial */
        difference maxima_d = {0}, maxima_s_d = {0}, fused_d = {0}, fused_s_d = {0};
        int fusable = h3_gguf_int8_fusable(matrix);
        CHECK(h3_gpu_begin(m->gpu) &&
              h3_gguf_int8_encode_maxima(m->gpu, matrix, m->raw[p], m->own,
                                         m->int8[p], m->scales[p],
                                         m->maxima[p]) &&
              h3_gpu_submit(m->gpu));
        CHECK(h3_gpu_tensor_read_i8(m->int8[p], want, elements));
        CHECK(h3_gpu_tensor_read_f32(m->scales[p], want_s, rows));
        maxima_d = compare(got, want, elements, 1);
        maxima_s_d = compare(got_s, want_s, rows, 4);
        if (fusable) {
            CHECK(h3_gpu_begin(m->gpu) &&
                  h3_gguf_int8_encode_fused(m->gpu, matrix, m->raw[p],
                                            m->maxima[p], m->int8[p],
                                            m->scales[p]) &&
                  h3_gpu_submit(m->gpu));
            CHECK(h3_gpu_tensor_read_i8(m->int8[p], cpu, elements));
            CHECK(h3_gpu_tensor_read_f32(m->scales[p], cpu_s, rows));
            fused_d = compare(got, cpu, elements, 1);
            fused_s_d = compare(got_s, cpu_s, rows, 4);
        }
        /* this path's BF16 values: the work area holds only the last
         * matrix by now, so the decode runs again by itself */
        CHECK(h3_gpu_begin(m->gpu) &&
              h3_gguf_int8_encode_decode(m->gpu, matrix, m->raw[p], m->own) &&
              h3_gpu_submit(m->gpu) &&
              h3_gpu_tensor_read_bf16(m->own, bf16, elements));
        /* the cache builder's steps */
        uint64_t shape[2] = {rows, columns};
        h3_gpu_tensor *loaded = h3_weight_load_bf16(m->store, m->gpu, name, 2, shape,
                                                    error, sizeof(error));
        if (!loaded) fprintf(stderr, "%s\n", error);
        CHECK(loaded && h3_gpu_tensor_read_bf16(loaded, want_bf16, elements));
        CHECK(h3_gpu_begin(m->gpu) &&
              h3_gpu_quantize_weight_int8(m->gpu, m->int8[p], m->scales[p], loaded,
                                          matrix->rows, matrix->columns) &&
              h3_gpu_submit(m->gpu));
        h3_gpu_tensor_free(loaded);
        CHECK(h3_gpu_tensor_read_i8(m->int8[p], want, elements));
        CHECK(h3_gpu_tensor_read_f32(m->scales[p], want_s, rows));
        cpu_job job = {matrix, (const uint8_t *)raw, cpu_bf16, cpu, cpu_s, 0};
        CHECK(cpu_convert(&job));

        difference bf16_d = compare(bf16, want_bf16, elements, 2);
        difference int8_d = compare(got, want, elements, 1);
        difference scale_d = compare(got_s, want_s, rows, 4);
        difference cpu_bf16_d = compare(bf16, cpu_bf16, elements, 2);
        difference cpu_int8_d = compare(got, cpu, elements, 1);
        difference cpu_scale_d = compare(got_s, cpu_s, rows, 4);
        difference file_int8_d = {0}, file_scale_d = {0};
        if (m->cache) {
            CHECK(read_cache(m->cache, block, p, want, want_s));
            file_int8_d = compare(got, want, elements, 1);
            file_scale_d = compare(got_s, want_s, rows, 4);
        }
        size_t subnormal = 0, zero_rows = 0;
        for (size_t i = 0; i < elements; i++)
            subnormal += !(cpu_bf16[i] & 0x7f80u) && (cpu_bf16[i] & 0x7fu);
        for (size_t row = 0; row < rows; row++) zero_rows += got_s[row] == 1.0f / 127.0f;
        report("BF16 vs builder", block, h3_gguf_int8_name(p), bf16_d, columns);
        report("int8 vs builder", block, h3_gguf_int8_name(p), int8_d, columns);
        report("scale vs builder", block, h3_gguf_int8_name(p), scale_d, 1);
        report("BF16 vs CPU", block, h3_gguf_int8_name(p), cpu_bf16_d, columns);
        report("int8 vs CPU", block, h3_gguf_int8_name(p), cpu_int8_d, columns);
        report("scale vs CPU", block, h3_gguf_int8_name(p), cpu_scale_d, 1);
        report("int8 vs file", block, h3_gguf_int8_name(p), file_int8_d, columns);
        report("scale vs file", block, h3_gguf_int8_name(p), file_scale_d, 1);
        report("int8 maxima pass", block, h3_gguf_int8_name(p), maxima_d, columns);
        report("scale maxima pass", block, h3_gguf_int8_name(p), maxima_s_d, 1);
        report("int8 fused", block, h3_gguf_int8_name(p), fused_d, columns);
        report("scale fused", block, h3_gguf_int8_name(p), fused_s_d, 1);
        total += maxima_d.count + maxima_s_d.count + fused_d.count +
                 fused_s_d.count;
        total += bf16_d.count + int8_d.count + scale_d.count + cpu_bf16_d.count +
                 cpu_int8_d.count + cpu_scale_d.count + file_int8_d.count +
                 file_scale_d.count;
        if (m->csv) {
            fprintf(m->csv, "%u,%s,%s,%zu,%zu,%llu,%s,gpu_two_stage,%zu,%zu,%zu,"
                    "%zu,%zu,%zu,", block, h3_gguf_int8_name(p),
                    h3_quant_name(matrix->quant), rows, columns,
                    (unsigned long long)matrix->bytes,
                    matrix->qkv_inner ? "qkv" : "as_is", bf16_d.count,
                    int8_d.count, scale_d.count, cpu_bf16_d.count,
                    cpu_int8_d.count, cpu_scale_d.count);
            if (m->cache) fprintf(m->csv, "%zu,%zu,", file_int8_d.count, file_scale_d.count);
            else fprintf(m->csv, ",,");
            fprintf(m->csv, "%zu,%zu,", subnormal, zero_rows);
            if (fusable)
                fprintf(m->csv, "%zu,%zu\n", fused_d.count, fused_s_d.count);
            else
                fprintf(m->csv, ",\n");
        }
    }
    return total;
}

static int ascending(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

typedef struct { double gpu[MAX_RUNS], wall[MAX_RUNS]; } samples;

static void print_samples(const char *what, const char *name, samples *s, int runs) {
    qsort(s->gpu, (size_t)runs, sizeof(double), ascending);
    qsort(s->wall, (size_t)runs, sizeof(double), ascending);
    double gpu = (s->gpu[(runs - 1) / 2] + s->gpu[runs / 2]) / 2;
    double wall = (s->wall[(runs - 1) / 2] + s->wall[runs / 2]) / 2;
    printf("  %-4s %-9s GPU %7.3f ms [%7.3f, %7.3f]  CPU sees %7.3f ms [%7.3f, %7.3f]\n",
           name, what, gpu * 1e3, s->gpu[0] * 1e3, s->gpu[runs - 1] * 1e3,
           wall * 1e3, s->wall[0] * 1e3, s->wall[runs - 1] * 1e3);
}

/* Raw bytes already in memory; WARMUP runs dropped; medians and ranges. */
static void bench_block(model *m, unsigned block, int runs) {
    static const char *const names[MATRICES + 1] = {"QKV", "OUT", "FC1", "FC2", "all4"};
    enum { DECODE, QUANTIZE, BOTH, FUSED, READ, KINDS };
    static const char *const kinds[KINDS] = {"decode", "quantize", "two-stage",
                                             "fused", "read"};
    static samples s[MATRICES + 1][KINDS];
    char error[512] = "";
    printf("block %u, %d runs after %d warm-up: median [min, max]\n", block, runs, WARMUP);
    for (int run = -WARMUP; run < runs; run++) {
        for (unsigned p = 0; p < MATRICES; p++) {
            double start = now();
            CHECK(h3_gguf_int8_read(&m->matrix[block][p], m->raw[p], error, sizeof(error)));
            if (run >= 0) {
                s[p][READ].wall[run] = now() - start;
                s[p][READ].gpu[run] = 0.0;
            }
        }
        if (run == -WARMUP) {
            /* the maxima the fused pass reads, once */
            int ok = h3_gpu_begin(m->gpu);
            for (unsigned p = 0; ok && p < MATRICES; p++)
                ok = h3_gguf_int8_encode_maxima(
                    m->gpu, &m->matrix[block][p], m->raw[p], m->work,
                    m->int8[p], m->scales[p], m->maxima[p]);
            CHECK(ok && h3_gpu_submit(m->gpu));
        }
        for (unsigned p = 0; p <= MATRICES; p++) {
            for (int kind = DECODE; kind <= FUSED; kind++) {
                if (p == MATRICES && kind < BOTH) continue;
                double gpu = gpu_seconds(m->gpu), start = now();
                int ok = h3_gpu_begin(m->gpu);
                for (unsigned q = p < MATRICES ? p : 0;
                     ok && q < (p < MATRICES ? p + 1 : MATRICES); q++) {
                    const h3_gguf_int8_matrix *matrix = &m->matrix[block][q];
                    ok = kind == DECODE ? h3_gguf_int8_encode_decode(
                                              m->gpu, matrix, m->raw[q], m->work) :
                         kind == QUANTIZE ? h3_gpu_quantize_weight_int8(
                                                m->gpu, m->int8[q], m->scales[q],
                                                m->work, matrix->rows,
                                                matrix->columns) :
                         kind == FUSED ? h3_gguf_int8_encode_fused(
                                             m->gpu, matrix, m->raw[q],
                                             m->maxima[q], m->int8[q],
                                             m->scales[q]) :
                         h3_gguf_int8_encode(m->gpu, matrix, m->raw[q], m->work,
                                             m->int8[q], m->scales[q]);
                }
                CHECK(ok && h3_gpu_submit(m->gpu));
                if (run >= 0) {
                    s[p][kind].wall[run] = now() - start;
                    s[p][kind].gpu[run] = gpu_seconds(m->gpu) - gpu;
                }
            }
        }
    }
    for (unsigned p = 0; p <= MATRICES; p++)
        for (int kind = 0; kind < KINDS; kind++)
            if (p < MATRICES || kind == BOTH || kind == FUSED)
                print_samples(kinds[kind], names[p], &s[p][kind], runs);
}

static void usage(void) {
    fprintf(stderr, "usage: h3_gguf_int8_stream_tests [<transformer dir> "
            "[--layers all|N,N,...] [--cache FILE.h3ac] [--csv FILE] "
            "[--bench RUNS]]\n");
    exit(2);
}

int main(int argc, char **argv) {
    const char *directory = NULL, *layers = "0,25,49", *cache = NULL, *csv = NULL;
    int runs = 0;
    for (int i = 1; i < argc; i++) {
        const char *value = i + 1 < argc ? argv[i + 1] : NULL;
        if (argv[i][0] != '-' && !directory) { directory = argv[i]; continue; }
        if (!value) usage();
        if (!strcmp(argv[i], "--layers")) layers = value;
        else if (!strcmp(argv[i], "--cache")) cache = value;
        else if (!strcmp(argv[i], "--csv")) csv = value;
        else if (!strcmp(argv[i], "--bench")) runs = atoi(value);
        else usage();
        i++;
    }
    if (runs < 0 || runs > MAX_RUNS || (!directory && argc > 1)) usage();
    int wanted[LAYERS] = {0};
    if (!strcmp(layers, "all")) {
        for (int i = 0; i < LAYERS; i++) wanted[i] = 1;
    } else {
        for (const char *at = layers; *at;) {
            char *end;
            long layer = strtol(at, &end, 10);
            if (end == at || layer < 0 || layer >= LAYERS || (*end && *end != ',')) usage();
            wanted[layer] = 1;
            at = *end ? end + 1 : end;
        }
    }
    char error[1024] = "";
    model m = {0};
    m.gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!m.gpu) {
        fprintf(stderr, "FAIL: %s\n", error);
        return 1;
    }
    if (!h3_gpu_has_int8_mlp(m.gpu)) {
        printf("skip: no TensorOps on this GPU (M5, or make TENSOR_OPS_ANY=1)\n");
        h3_gpu_free(m.gpu);
        return 0;
    }
#ifdef H3_TENSOR_OPS_ANY_METAL4
    printf("TENSOR_OPS_ANY build: the numbers count, the times are not an M5's\n");
#endif
    if (!directory) {
        test_synthetic(m.gpu, H3_QUANT_Q4_K);
        test_synthetic(m.gpu, H3_QUANT_Q8_0);
        h3_gpu_free(m.gpu);
        printf("ok: %d checks (GGUF to int8, made-up matrices)\n", checks);
        return 0;
    }
    m.store = h3_weight_store_open(directory, error, sizeof(error));
    if (!m.store) {
        fprintf(stderr, "FAIL: %s\n", error);
        return 1;
    }
    unsigned usable = inventory(&m);
    allocate(&m, !runs);
    if (cache) m.cache = open_cache(cache, m.store);
    int failed = 0;
    if (runs) {
        for (unsigned block = 0; block < LAYERS; block++) {
            if (!wanted[block]) continue;
            int complete = 1;
            for (unsigned p = 0; p < MATRICES; p++)
                complete = complete && m.matrix[block][p].path;
            if (complete) bench_block(&m, block, runs);
        }
    } else {
        if (csv) {
            m.csv = fopen(csv, "w");
            CHECK(m.csv != NULL);
            fprintf(m.csv, "layer,projection,format,rows,columns,raw_bytes,row_order,"
                    "path,bf16_diff,int8_diff,scale_diff,cpu_bf16_diff,cpu_int8_diff,"
                    "cpu_scale_diff,file_int8_diff,file_scale_diff,bf16_subnormals,"
                    "zero_rows,fused_int8_diff,fused_scale_diff\n");
        }
        unsigned compared = 0;
        size_t differing = 0;
        double start = now();
        for (unsigned block = 0; block < LAYERS; block++) {
            if (!wanted[block]) continue;
            void *pool = objc_autoreleasePoolPush();
            size_t found = check_block(&m, block);
            objc_autoreleasePoolPop(pool);
            if (found == SIZE_MAX) {
                failed = 1;
                continue;
            }
            compared += MATRICES;
            differing += found;
            fprintf(stderr, "block %u: %zu differing values (%.0f s)\n", block,
                    found, now() - start);
        }
        printf("compared %u matrices with the cache builder's steps%s and the CPU: "
               "%zu differing values\n", compared,
               m.cache ? ", the cache file" : " (no cache file given)", differing);
        failed |= differing != 0;
        if (m.csv && fclose(m.csv)) failed = 1;
    }
    if (usable != LAYERS * MATRICES) failed = 1;
    if (m.cache) fclose(m.cache);
    for (unsigned p = 0; p < MATRICES; p++) {
        h3_gpu_tensor_free(m.raw[p]);
        h3_gpu_tensor_free(m.int8[p]);
        h3_gpu_tensor_free(m.scales[p]);
        h3_gpu_tensor_free(m.maxima[p]);
    }
    h3_gpu_tensor_free(m.work);
    h3_gpu_tensor_free(m.own);
    free(m.got); free(m.want); free(m.cpu); free(m.raw_host);
    free(m.got_s); free(m.want_s); free(m.cpu_s);
    free(m.bf16); free(m.want_bf16); free(m.cpu_bf16);
    h3_weight_store_free(m.store);
    h3_gpu_free(m.gpu);
    printf(failed ? "FAILED\n" : "ok: %d checks\n", checks);
    return failed;
}
