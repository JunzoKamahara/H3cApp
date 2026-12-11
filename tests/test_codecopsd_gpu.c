/* CodecOPSD on the GPU (docs/plans/CODECOPSD_SPEC.ja.md T04, part): the
 * reference-row copy/add kernel in its three layouts, and, with
 * H3_CODECOPSD_TEST_LORA=<adapter>, the uploaded factors against the
 * file's F32 values: B(A x) on the GPU (BF16) against the same product in
 * F32 on the CPU, for blocks 0, 24 and 49 and every target they have
 * (FC1 in the engine's [gate; value] order). */
#include "h3_codec_lora.h"
#include "h3_gpu.h"
#include "h3_safetensors.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks;
#define CHECK(c) do { checks++; if (!(c)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

static uint16_t bf16(float v) {
    uint32_t b; memcpy(&b, &v, 4);
    b += 0x7fffu + ((b >> 16) & 1u);
    return (uint16_t)(b >> 16);
}
static float f32(uint16_t h) { uint32_t b = (uint32_t)h << 16; float v; memcpy(&v, &b, 4); return v; }

static void run(h3_gpu *gpu) {
    char error[512];
    CHECK(h3_gpu_submit(gpu) || (fprintf(stderr, "%s\n", h3_gpu_error(gpu)), 0));
    (void)error;
}

static void test_rows(h3_gpu *gpu) {
    enum { SEQ = 7, R = 3, HEADS = 2, HD = 4, W = HEADS * HD };
    uint32_t index[R] = {1, 4, 6};
    uint16_t src[R * W];
    for (int i = 0; i < R * W; i++) src[i] = bf16((float)(i + 1) * 0.25f);
    h3_gpu_tensor *idx = h3_gpu_tensor_from_u32(gpu, index, R);
    h3_gpu_tensor *in = h3_gpu_tensor_from_bf16(gpu, src, R * W);
    for (uint32_t layout = 0; layout < 3; layout++)
        for (int add = 0; add < 2; add++)
            for (uint32_t part = 0; part < (layout == 1 ? 3u : 1u); part++) {
                size_t n = layout == 1 ? (size_t)SEQ * 3 * W : (size_t)SEQ * W;
                uint16_t *dst = malloc(n * 2), *expect = malloc(n * 2);
                for (size_t i = 0; i < n; i++) dst[i] = expect[i] = bf16((float)i);
                for (int r = 0; r < R; r++)
                    for (int c = 0; c < W; c++) {
                        int h = c / HD, d = c % HD;
                        size_t t = layout == 0 ? (size_t)index[r] * W + c :
                                   layout == 1 ? (size_t)index[r] * 3 * W + h * 3 * HD + part * HD + d :
                                   ((size_t)h * SEQ + index[r]) * HD + d;
                        float v = f32(src[r * W + c]);
                        expect[t] = add ? bf16(f32(expect[t]) + v) : src[r * W + c];
                    }
                h3_gpu_tensor *out = h3_gpu_tensor_from_bf16(gpu, dst, n);
                CHECK(h3_gpu_begin(gpu));
                int ok = h3_gpu_codec_rows_bf16(gpu, out, in, idx, R, W, layout, add,
                                                HEADS, HD, part, SEQ);
                if (!ok) fprintf(stderr, "layout %u: %s\n", layout, h3_gpu_error(gpu));
                CHECK(ok);
                run(gpu);
                CHECK(h3_gpu_tensor_read_bf16(out, dst, n));
                CHECK(!memcmp(dst, expect, n * 2));
                h3_gpu_tensor_free(out);
                free(dst); free(expect);
            }
    h3_gpu_tensor_free(idx);
    h3_gpu_tensor_free(in);
}

static float *read_f32(const h3_st_header *header, const char *name, size_t count) {
    const h3_st_tensor *t = h3_st_find(header, name);
    CHECK(t && t->dtype == H3_DTYPE_F32 && h3_st_tensor_elements(t) == count);
    float *v = malloc(count * 4);
    char error[256];
    CHECK(h3_st_read_data(header, t, v, count * 4, error, sizeof(error)));
    return v;
}

static void test_lora(h3_gpu *gpu, const char *path) {
    static const char *names[] = {"attn.to_q", "attn.to_k", "attn.to_v",
                                  "attn.to_out.0", "ff.net.0.proj", "ff.net.2"};
    char error[512];
    const float strength = 0.75f;
    h3_codec_lora *lora = h3_codec_lora_load(gpu, path, strength, error, sizeof(error));
    if (!lora) fprintf(stderr, "%s\n", error);
    CHECK(lora);
    printf("adapter: %.2f GiB on the GPU, read in %.1f s\n",
           (double)lora->bytes / (1u << 30), lora->load_seconds);
    h3_st_header header;
    CHECK(h3_st_read_header(path, &header, error, sizeof(error)));
    enum { R = 37 };
    const int blocks[] = {0, 24, 49};
    for (int bi = 0; bi < 3; bi++) {
        int b = blocks[bi];
        for (int t = 0; t < H3_CODEC_LORA_TARGETS; t++) {
            int present = b < 49 || t == H3_CODEC_LORA_K || t == H3_CODEC_LORA_V;
            CHECK(!!lora->blocks[b].a[t] == present);
            if (!present) continue;
            uint32_t in = h3_codec_lora_in(t), out = h3_codec_lora_out(t);
            char na[128], nb[128];
            snprintf(na, sizeof(na), "transformer_blocks.%d.%s.lora_A.weight", b, names[t]);
            snprintf(nb, sizeof(nb), "transformer_blocks.%d.%s.lora_B.weight", b, names[t]);
            float *A = read_f32(&header, na, (size_t)128 * in);
            float *B = read_f32(&header, nb, (size_t)out * 128);
            uint16_t *x = malloc((size_t)R * in * 2);
            float *xf = malloc((size_t)R * in * 4);
            for (size_t i = 0; i < (size_t)R * in; i++) {
                float v = sinf((float)i * 0.37f + (float)b) * 2.0f;
                x[i] = bf16(v);
                xf[i] = f32(x[i]);
            }
            /* CPU: u = x A^T (F32), d = u B^T, FC1 rows in engine order. */
            double *u = calloc((size_t)R * 128, sizeof(double));
            for (int r = 0; r < R; r++)
                for (int k = 0; k < 128; k++) {
                    double s = 0;
                    for (uint32_t c = 0; c < in; c++) s += (double)xf[(size_t)r * in + c] * A[(size_t)k * in + c];
                    u[r * 128 + k] = s;
                }
            h3_gpu_tensor *gx = h3_gpu_tensor_from_bf16(gpu, x, (size_t)R * in);
            h3_gpu_tensor *gu = h3_gpu_tensor_new_bf16(gpu, (size_t)R * 128);
            h3_gpu_tensor *gd = h3_gpu_tensor_new_bf16(gpu, (size_t)R * out);
            CHECK(h3_gpu_begin(gpu));
            CHECK(h3_gpu_linear_bf16(gpu, gu, gx, lora->blocks[b].a[t], NULL, R, in, 128));
            CHECK(h3_gpu_linear_bf16(gpu, gd, gu, lora->blocks[b].b[t], NULL, R, 128, out));
            run(gpu);
            uint16_t *d = malloc((size_t)R * out * 2);
            CHECK(h3_gpu_tensor_read_bf16(gd, d, (size_t)R * out));
            double err = 0, norm = 0, swapped_err = 0;
            for (int r = 0; r < R; r++)
                for (uint32_t o = 0; o < out; o++) {
                    uint32_t src = t == H3_CODEC_LORA_FC1 ? (o + out / 2) % out : o;
                    double e = 0, s = 0;
                    for (int k = 0; k < 128; k++) {
                        e += u[r * 128 + k] * B[(size_t)src * 128 + k];
                        s += u[r * 128 + k] * B[(size_t)o * 128 + k];
                    }
                    e *= strength; s *= strength;
                    double g = f32(d[(size_t)r * out + o]);
                    err += (g - e) * (g - e);
                    swapped_err += (g - s) * (g - s);
                    norm += e * e;
                }
            double rel = sqrt(err / (norm > 0 ? norm : 1));
            printf("block %2d %-14s rel L2 %.2e%s\n", b, names[t], rel,
                   t == H3_CODEC_LORA_FC1 ? "" : "");
            CHECK(rel < 2e-2);
            if (t == H3_CODEC_LORA_FC1) {
                double wrong = sqrt(swapped_err / (norm > 0 ? norm : 1));
                printf("   (diffusers' own FC1 order would give %.2e)\n", wrong);
                CHECK(wrong > 0.5);
            }
            h3_gpu_tensor_free(gx); h3_gpu_tensor_free(gu); h3_gpu_tensor_free(gd);
            free(A); free(B); free(x); free(xf); free(u); free(d);
        }
    }
    h3_st_free_header(&header);
    h3_codec_lora_free(lora);
}

int main(void) {
    char error[512];
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    if (!gpu) { fprintf(stderr, "%s\n", error); return 1; }
    test_rows(gpu);
    const char *path = getenv("H3_CODECOPSD_TEST_LORA");
    if (path && *path) test_lora(gpu, path);
    else printf("H3_CODECOPSD_TEST_LORA not set: factors not checked\n");
    h3_gpu_free(gpu);
    printf("h3_codecopsd_gpu_tests: %d checks passed\n", checks);
    return 0;
}
