/* SEE x Sol P0: which cached QKV row holds head h's Q/K/V, and which
 * out_proj column takes head h (docs/plans/SEE_SOL_ATTENTION_PLAN.ja.md,
 * "元のヘッド番号と格納順の対応"). Compares an H3AC int8 cache block with
 * the checkpoint it was built from, row by row, on the CPU:
 *   head_order_check <transformer dir> <dit_int8_v2.cache> <block> [heads...]
 * For a [Q; K; V] checkpoint (GGUF, ComfyUI) the expected map is cached
 * row (3h+s)*128+d <- source row s*7168+h*128+d; for the released layout
 * (per head [q_h; k_h; v_h]) it is the identity. Prints the correlation of
 * the expected source row and of the best other candidates. */
#include "h3_quant.h"
#include "h3_safetensors.h"
#include "h3_weights.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { HIDDEN = 5376, INNER = 7168, FFN = 14336, HD = 128 };

static int read_at(const char *path, uint64_t offset, void *out, size_t bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    int ok = !fseeko(f, (off_t)offset, SEEK_SET) && fread(out, 1, bytes, f) == bytes;
    fclose(f);
    return ok;
}
static double corr(const float *a, const float *b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
    return ab / sqrt(aa * bb + 1e-30);
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <transformer dir> <cache> <block> [heads...]\n", argv[0]); return 2; }
    char error[512] = {0};
    h3_weight_store *store = h3_weight_store_open(argv[1], error, sizeof(error));
    if (!store) { fprintf(stderr, "%s\n", error); return 1; }
    unsigned block = (unsigned)atoi(argv[3]);
    char name[128];
    const h3_st_header *header = NULL;
    snprintf(name, sizeof(name), "blocks.%u.attn.qkv_proj.weight", block);
    const h3_st_tensor *qkv = h3_weight_find(store, name, &header);
    snprintf(name, sizeof(name), "blocks.%u.attn.out_proj.weight", block);
    const h3_st_header *out_header = NULL;
    const h3_st_tensor *out = h3_weight_find(store, name, &out_header);
    if (!qkv || !out) { fprintf(stderr, "tensors not found\n"); return 1; }
    uint32_t inner = 0, head_dim = 0;
    int split = h3_weight_qkv_reorder(store, "blocks.0.attn.qkv_proj.weight", qkv, &inner, &head_dim);
    printf("block %u: qkv %s %llux%llu quant %s, out %llux%llu; loader reads it as %s\n", block,
           h3_quant_name((h3_quant_type)qkv->quant), (unsigned long long)qkv->shape[0],
           (unsigned long long)qkv->shape[1], h3_quant_name((h3_quant_type)qkv->quant),
           (unsigned long long)out->shape[0], (unsigned long long)out->shape[1],
           split ? "[Q; K; V] (reordered per head on load)" : "per head [q_h; k_h; v_h]");
    h3_quant_type qt = (h3_quant_type)qkv->quant;
    uint64_t row_bytes = h3_quant_bytes(qt, HIDDEN);
    /* H3AC: 64-byte header, then per block qkv, out, fc1, fc2 as int8 rows + f32 scales. */
    uint64_t per_block = 0;
    uint64_t shapes[4][2] = { { 3 * INNER, HIDDEN }, { HIDDEN, INNER }, { 2 * FFN, HIDDEN }, { HIDDEN, FFN } };
    for (int p = 0; p < 4; p++) per_block += shapes[p][0] * shapes[p][1] + shapes[p][0] * 4;
    uint64_t base = 64 + per_block * block;
    float *src = malloc(HIDDEN * 4), *cached = malloc(HIDDEN * 4);
    void *raw = malloc(row_bytes);
    int8_t *i8 = malloc(INNER > HIDDEN ? INNER : HIDDEN);
    int heads[64], nheads = 0;
    for (int i = 4; i < argc && nheads < 64; i++) heads[nheads++] = atoi(argv[i]);
    if (!nheads) { heads[0] = 0; heads[1] = 27; heads[2] = 55; nheads = 3; }
    int bad = 0;
    printf("QKV rows (d = 0, 64, 127 of each head):\n");
    for (int hi = 0; hi < nheads; hi++)
        for (int s = 0; s < 3; s++)
            for (int di = 0; di < 3; di++) {
                int h = heads[hi], d = di == 0 ? 0 : di == 1 ? 64 : 127;
                uint64_t crow = (uint64_t)(3 * h + s) * HD + d;
                float scale;
                if (!read_at(argv[2], base + crow * HIDDEN, i8, HIDDEN) ||
                    !read_at(argv[2], base + (uint64_t)3 * INNER * HIDDEN + crow * 4, &scale, 4)) {
                    fprintf(stderr, "cache read failed\n"); return 1;
                }
                for (int c = 0; c < HIDDEN; c++) cached[c] = i8[c] * scale;
                /* candidates: expected (split) row, identity row, and the same
                 * slot of the neighbouring heads */
                uint64_t cand[4] = { split ? (uint64_t)s * INNER + h * HD + d : crow, crow,
                                     split ? (uint64_t)s * INNER + ((h + 1) % 56) * HD + d : (uint64_t)(3 * ((h + 1) % 56) + s) * HD + d,
                                     split ? (uint64_t)((s + 1) % 3) * INNER + h * HD + d : (uint64_t)(3 * h + (s + 1) % 3) * HD + d };
                double c4[4];
                for (int k = 0; k < 4; k++) {
                    if (!read_at(header->path, qkv->file_offset + cand[k] * row_bytes, raw, row_bytes) ||
                        !h3_quant_dequantize(qt, raw, HIDDEN, src)) { fprintf(stderr, "source read failed\n"); return 1; }
                    c4[k] = corr(cached, src, HIDDEN);
                }
                bad += c4[0] < 0.99;
                printf("  head %2d %c d%3d: cached row %5llu <- source row %5llu corr %.5f | identity %.3f, head+1 %.3f, next of QKV %.3f\n",
                       h, "QKV"[s], d, (unsigned long long)crow, (unsigned long long)cand[0], c4[0], c4[1], c4[2], c4[3]);
            }
    /* out_proj: cached column h*128+d against source column h*128+d. */
    uint64_t out_base = base + (uint64_t)3 * INNER * HIDDEN + (uint64_t)3 * INNER * 4;
    uint64_t out_row_bytes = h3_quant_bytes((h3_quant_type)out->quant, INNER);
    float *out_src = malloc(INNER * 4);
    void *out_raw = malloc(out_row_bytes);
    printf("out_proj columns (32 output rows):\n");
    for (int hi = 0; hi < nheads; hi++) {
        int h = heads[hi];
        float a[32], b[32], bn[32];
        for (int r = 0; r < 32; r++) {
            uint64_t row = (uint64_t)r * 167;
            float scale;
            read_at(argv[2], out_base + row * INNER, i8, INNER);
            read_at(argv[2], out_base + (uint64_t)HIDDEN * INNER + row * 4, &scale, 4);
            read_at(out_header->path, out->file_offset + row * out_row_bytes, out_raw, out_row_bytes);
            h3_quant_dequantize((h3_quant_type)out->quant, out_raw, INNER, out_src);
            a[r] = i8[h * HD + 5] * scale; b[r] = out_src[h * HD + 5]; bn[r] = out_src[((h + 1) % 56) * HD + 5];
        }
        double c = corr(a, b, 32), cn = corr(a, bn, 32);
        bad += c < 0.99;
        printf("  head %2d: cached column %d <- source column %d corr %.5f | head+1 %.3f\n", h, h * HD + 5, h * HD + 5, c, cn);
    }
    printf("%s\n", bad ? "MISMATCH" : "head order: cached = original");
    h3_weight_store_free(store);
    return bad != 0;
}
