/* The CodecOPSD reference-row LoRA in the DiT (docs/plans/CODECOPSD_SPEC.ja.md
 * §5.2): every block runs as it does without it, then only the visual
 * reference rows are recomputed and written back.
 *
 *   QKV:  the fused projection/norm/RoPE runs on every row. For the R
 *         reference rows, Y = W x (the block's own weight: BF16 or int8,
 *         ConvRot-rotated input where the weight is) plus B(A x) for Q, K,
 *         V, then the same per-head RMSNorm and RoPE; the rows of query,
 *         key and value are overwritten in whichever layout the fused
 *         kernel left them (row-major or head-major).
 *   out:  the attention output is linear: B(A o) of the reference rows
 *         of the attention is added to theirs.
 *   MLP:  the fused MLP runs on every row; the reference rows are
 *         recomputed as FC2(SwiGLU(FC1 x + B(A x))) + B(A a) and
 *         overwritten.
 *
 * x is always the linear's own input before any rotation or quantization
 * (taken from mod_attention / attention_heads / mod_mlp). */
#include "h3_dit_private.h"

static size_t padded(uint32_t rows) {
    return ((size_t)rows + 127u) & ~(size_t)127u;
}

void h3_dit_codec_free(h3_dit *dit) {
    if (!dit) return;
    h3_codec_lora_free(dit->codec_lora);
    dit->codec_lora = NULL;
    h3_gpu_tensor **all[] = {
        &dit->codec_index, &dit->codec_iota, &dit->codec_x, &dit->codec_rot,
        &dit->codec_y, &dit->codec_u, &dit->codec_d, &dit->codec_q,
        &dit->codec_k, &dit->codec_v, &dit->codec_f, &dit->codec_act,
        &dit->codec_o, &dit->codec_attention_delta, &dit->codec_rope_cos,
        &dit->codec_rope_sin, &dit->codec_i8, &dit->codec_i8_scales};
    for (size_t i = 0; i < sizeof(all) / sizeof(*all); i++)
        h3_dit_free_tensor(all[i]);
    dit->codec_rows = 0;
}

h3_gpu *h3_dit_gpu(h3_dit *dit) {
    return dit ? dit->gpu : NULL;
}

int h3_dit_set_codec_lora(h3_dit *dit, h3_codec_lora *lora,
                          const uint32_t *rows, uint32_t count,
                          char *error, size_t error_size) {
    if (!dit || !lora || !rows || !count) {
        h3_codec_lora_free(lora);
        h3_dit_fail(error, error_size, "CodecOPSD LoRA needs reference rows");
        return 0;
    }
    if (dit->token_reduction || dit->hyperflow || dit->image_model ||
        dit->attention_mode != H3_DIT_ATTENTION_MPS) {
        h3_codec_lora_free(lora);
        h3_dit_fail(error, error_size, "CodecOPSD LoRA runs without token "
                    "reduction, HyperFlow or ccv attention, on the video model");
        return 0;
    }
    if (dit->gguf_int8) {
        h3_codec_lora_free(lora);
        h3_dit_fail(error, error_size, "CodecOPSD LoRA does not run with "
                    "H3_GGUF_INT8_STREAM yet");
        return 0;
    }
    for (uint32_t i = 0; i < count; i++)
        if (rows[i] >= dit->sequence || (i && rows[i] <= rows[i - 1])) {
            h3_codec_lora_free(lora);
            h3_dit_fail(error, error_size, "CodecOPSD LoRA rows are not "
                        "increasing rows of the sequence");
            return 0;
        }
    h3_dit_codec_free(dit);
    uint32_t *iota = malloc(count * sizeof(*iota));
    if (!iota) {
        h3_codec_lora_free(lora);
        h3_dit_fail(error, error_size, "out of memory for CodecOPSD rows");
        return 0;
    }
    for (uint32_t i = 0; i < count; i++) iota[i] = i;
    size_t r = count;
    dit->codec_rope_width = (uint32_t)(h3_gpu_tensor_elements(dit->rope_cos) /
                                       dit->sequence);
    dit->codec_index = h3_gpu_tensor_from_u32(dit->gpu, rows, count);
    dit->codec_iota = h3_gpu_tensor_from_u32(dit->gpu, iota, count);
    free(iota);
    dit->codec_x = h3_gpu_tensor_new_bf16(dit->gpu, r * FFN);
    dit->codec_rot = h3_gpu_tensor_new_bf16(dit->gpu, r * FFN);
    dit->codec_y = h3_gpu_tensor_new_bf16(dit->gpu, r * 3 * INNER);
    dit->codec_u = h3_gpu_tensor_new_bf16(dit->gpu, r * H3_CODEC_LORA_RANK);
    dit->codec_d = h3_gpu_tensor_new_bf16(dit->gpu, r * 2 * FFN);
    dit->codec_q = h3_gpu_tensor_new_bf16(dit->gpu, r * INNER);
    dit->codec_k = h3_gpu_tensor_new_bf16(dit->gpu, r * INNER);
    dit->codec_v = h3_gpu_tensor_new_bf16(dit->gpu, r * INNER);
    dit->codec_f = h3_gpu_tensor_new_bf16(dit->gpu, r * 2 * FFN);
    dit->codec_act = h3_gpu_tensor_new_bf16(dit->gpu, r * FFN);
    dit->codec_o = h3_gpu_tensor_new_bf16(dit->gpu, r * HIDDEN);
    dit->codec_attention_delta = h3_gpu_tensor_new_bf16(dit->gpu, r * HIDDEN);
    dit->codec_rope_cos = h3_gpu_tensor_new_bf16(dit->gpu, r * dit->codec_rope_width);
    dit->codec_rope_sin = h3_gpu_tensor_new_bf16(dit->gpu, r * dit->codec_rope_width);
    dit->codec_i8 = h3_gpu_tensor_new_i8(dit->gpu, padded(count) * FFN);
    dit->codec_i8_scales = h3_gpu_tensor_new_f32(dit->gpu, padded(count) * 64);
    dit->codec_lora = lora;
    dit->codec_rows = count;
    if (!dit->codec_index || !dit->codec_iota || !dit->codec_x ||
        !dit->codec_rot || !dit->codec_y || !dit->codec_u || !dit->codec_d ||
        !dit->codec_q || !dit->codec_k || !dit->codec_v || !dit->codec_f ||
        !dit->codec_act || !dit->codec_o || !dit->codec_attention_delta ||
        !dit->codec_rope_cos || !dit->codec_rope_sin || !dit->codec_i8 ||
        !dit->codec_i8_scales || !dit->codec_rope_width) {
        h3_dit_codec_free(dit);
        h3_dit_fail(error, error_size, "cannot allocate CodecOPSD scratch: %s",
                    h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

int h3_dit_codec_on(const h3_dit *dit, unsigned index) {
    if (!dit->codec_lora || index >= H3_CODEC_LORA_BLOCKS) return 0;
    const h3_codec_lora_block *block = &dit->codec_lora->blocks[index];
    for (int t = 0; t < H3_CODEC_LORA_TARGETS; t++)
        if (block->a[t]) return 1;
    return 0;
}

int h3_dit_codec_take(h3_dit *dit, const h3_gpu_tensor *source,
                      uint32_t width) {
    return h3_gpu_gather_rows_bf16(dit->gpu, dit->codec_x, source,
                                   dit->codec_index, dit->codec_rows, width);
}

/* H3_CODECOPSD_ZERO_DELTA: the write-back without the deltas. */
static int zero_delta(void) {
    static int value = -1;
    if (value < 0) value = h3_option("H3_CODECOPSD_ZERO_DELTA") != NULL;
    return value;
}

/* H3_CODECOPSD_PATCH: the parts written back (q, k, v, mlp). */
static int patched(const char *part) {
    const char *list = h3_option("H3_CODECOPSD_PATCH");
    return !list || strstr(list, part) != NULL;
}

/* delta = B (A x) for one target, into dit->codec_d [R, out]. */
static int lora_delta(h3_dit *dit, unsigned index, int target,
                      const h3_gpu_tensor *x) {
    const h3_codec_lora_block *block = &dit->codec_lora->blocks[index];
    return h3_gpu_linear_bf16(dit->gpu, dit->codec_u, x, block->a[target],
                              NULL, dit->codec_rows, h3_codec_lora_in(target),
                              H3_CODEC_LORA_RANK) &&
           h3_gpu_linear_bf16(dit->gpu, dit->codec_d, dit->codec_u,
                              block->b[target], NULL, dit->codec_rows,
                              H3_CODEC_LORA_RANK, h3_codec_lora_out(target));
}

/* out = W x for the R rows, as the block computes it: int8 with the
 * activation quantized per row (x rotated first when the weight is a
 * ConvRot one), or BF16. */
static int base_linear(h3_dit *dit, h3_gpu_tensor *out,
                       const h3_gpu_tensor *x, uint32_t in, uint32_t out_dim,
                       const h3_gpu_tensor *bf16, const h3_gpu_tensor *int8,
                       const h3_gpu_tensor *scales, uint32_t group, int use_int8) {
    uint32_t rows = dit->codec_rows;
    if (use_int8 && int8 && scales) {
        if (group) {
            if (!h3_gpu_copy_bf16(dit->gpu, dit->codec_rot, 0, x, 0,
                                  (size_t)rows * in) ||
                !h3_gpu_hadamard_rows_bf16(dit->gpu, dit->codec_rot, rows, in,
                                           group)) return 0;
            x = dit->codec_rot;
        }
        return h3_gpu_linear_int8_bf16(dit->gpu, out, dit->codec_i8,
                                       dit->codec_i8_scales, x, int8, scales,
                                       rows, in, out_dim,
                                       dit->use_slower_uncached_int8_scales);
    }
    if (!bf16) return 0;
    return h3_gpu_linear_bf16(dit->gpu, out, x, bf16, NULL, rows, in, out_dim);
}

static uint32_t comfy_group(const h3_dit *dit, unsigned index, int linear) {
    return dit->comfy_direct ?
        dit->comfy_blocks[index].group[linear] & 0x7fffffffu : 0;
}

int h3_dit_codec_patch_qkv(h3_dit *dit, unsigned index,
                           const h3_dit_block *weight, int int8,
                           const h3_gpu_tensor *rope_cos,
                           const h3_gpu_tensor *rope_sin, uint32_t rows) {
    const h3_codec_lora_block *block = &dit->codec_lora->blocks[index];
    uint32_t r = dit->codec_rows;
    int head_major = h3_gpu_head_major_sdpa_inputs(dit->gpu);
    if (!base_linear(dit, dit->codec_y, dit->codec_x, HIDDEN, 3 * INNER,
                     weight->qkv, weight->qkv_int8, weight->qkv_scales,
                     comfy_group(dit, index, H3_COMFY_QKV), int8)) return 0;
    static const int parts[3] = {H3_CODEC_LORA_Q, H3_CODEC_LORA_K, H3_CODEC_LORA_V};
    for (uint32_t part = 0; part < 3; part++) {
        if (!block->a[parts[part]] || zero_delta()) continue;
        if (!lora_delta(dit, index, parts[part], dit->codec_x) ||
            !h3_gpu_codec_rows_bf16(dit->gpu, dit->codec_y, dit->codec_d,
                                    dit->codec_iota, r, INNER, 1, 1, HEADS,
                                    HEAD_DIM, part, r)) return 0;
    }
    if (!h3_gpu_gather_rows_bf16(dit->gpu, dit->codec_rope_cos, rope_cos,
                                 dit->codec_index, r, dit->codec_rope_width) ||
        !h3_gpu_gather_rows_bf16(dit->gpu, dit->codec_rope_sin, rope_sin,
                                 dit->codec_index, r, dit->codec_rope_width) ||
        !h3_gpu_grouped_qkv_rope_bf16(dit->gpu, dit->codec_q, dit->codec_k,
                                      dit->codec_v, dit->codec_y,
                                      weight->q_norm, weight->k_norm,
                                      dit->codec_rope_cos, dit->codec_rope_sin,
                                      r, HEADS, HEAD_DIM, ROPE_HALF, 1e-5f))
        return 0;
    /* The attention reads the layout the fused kernel announced. */
    h3_gpu_set_head_major_sdpa_inputs(dit->gpu, head_major);
    uint32_t layout = head_major ? 2u : 0u;
    h3_gpu_tensor *targets[3] = {dit->query, dit->key, dit->value};
    h3_gpu_tensor *sources[3] = {dit->codec_q, dit->codec_k, dit->codec_v};
    static const char *const part_names[3] = {"q", "k", "v"};
    for (uint32_t part = 0; part < 3; part++) {
        if (!block->a[parts[part]] || !patched(part_names[part])) continue;
        if (!h3_gpu_codec_rows_bf16(dit->gpu, targets[part], sources[part],
                                    dit->codec_index, r, INNER, layout, 0,
                                    HEADS, HEAD_DIM, 0, rows)) return 0;
    }
    return 1;
}

int h3_dit_codec_attention_delta(h3_dit *dit, unsigned index) {
    const h3_codec_lora_block *block = &dit->codec_lora->blocks[index];
    if (!block->a[H3_CODEC_LORA_OUT]) return 1;
    if (zero_delta()) return 1;
    return lora_delta(dit, index, H3_CODEC_LORA_OUT, dit->codec_x) &&
           h3_gpu_copy_bf16(dit->gpu, dit->codec_attention_delta, 0,
                            dit->codec_d, 0, (size_t)dit->codec_rows * HIDDEN);
}

int h3_dit_codec_add_attention(h3_dit *dit, uint32_t rows) {
    if (zero_delta()) return 1;
    return h3_gpu_codec_rows_bf16(dit->gpu, dit->attention_output,
                                  dit->codec_attention_delta, dit->codec_index,
                                  dit->codec_rows, HIDDEN, 0, 1, 0, 0, 0, rows);
}

/* H3_CODECOPSD_CHECK: relative L2 of the recomputed a0 against the fused
 * MLP's activation of the same rows (dit->activated, intact after it). */
static int check_activation(h3_dit *dit, unsigned index) {
    if (!h3_option("H3_CODECOPSD_CHECK") || !dit->activated) return 1;
    uint32_t r = dit->codec_rows;
    size_t n = (size_t)r * FFN;
    if (!h3_gpu_gather_rows_bf16(dit->gpu, dit->codec_rot, dit->activated,
                                 dit->codec_index, r, FFN) ||
        !h3_gpu_submit(dit->gpu)) return 0;
    uint16_t *mine = malloc(n * 2), *fused = malloc(n * 2);
    int ok = mine && fused && h3_gpu_tensor_read_bf16(dit->codec_act, mine, n) &&
             h3_gpu_tensor_read_bf16(dit->codec_rot, fused, n);
    if (ok) {
        double err = 0, norm = 0;
        for (size_t i = 0; i < n; i++) {
            uint32_t a = (uint32_t)mine[i] << 16, b = (uint32_t)fused[i] << 16;
            float x, y;
            memcpy(&x, &a, 4); memcpy(&y, &b, 4);
            err += ((double)x - y) * ((double)x - y);
            norm += (double)y * y;
        }
        fprintf(stderr, "h3: CodecOPSD check block %u: recomputed SwiGLU "
                "rel L2 %.3e\n", index, sqrt(err / (norm > 0 ? norm : 1)));
    }
    free(mine); free(fused);
    return ok && h3_gpu_begin(dit->gpu);
}

/* FC2 is linear, so its base output is not recomputed (an int8 FC2 on the
 * reference rows alone would quantize the SwiGLU activation per row, where
 * the fused MLP quantizes it per 1024 columns): out = fused + W2 (a1 - a0)
 * + B2 (A2 a1), a0 = SwiGLU(W1 x) and a1 = SwiGLU(W1 x + B1 (A1 x)). FC1
 * is recomputed with the per-row input quantization the fused MLP uses. */
int h3_dit_codec_patch_mlp(h3_dit *dit, unsigned index,
                           const h3_dit_block *weight, int int8,
                           h3_gpu_tensor *mlp_output, uint32_t rows) {
    const h3_codec_lora_block *block = &dit->codec_lora->blocks[index];
    if (!block->a[H3_CODEC_LORA_FC1] && !block->a[H3_CODEC_LORA_FC2]) return 1;
    if (!patched("mlp")) return 1;
    uint32_t r = dit->codec_rows;
    size_t activation = (size_t)r * FFN;
    if (!h3_gpu_gather_rows_bf16(dit->gpu, dit->codec_o, mlp_output,
                                 dit->codec_index, r, HIDDEN)) return 0;
    if (block->a[H3_CODEC_LORA_FC1] && !zero_delta()) {
        if (!base_linear(dit, dit->codec_f, dit->codec_x, HIDDEN, 2 * FFN,
                         weight->fc1, weight->fc1_int8, weight->fc1_scales,
                         comfy_group(dit, index, H3_COMFY_FC1), int8) ||
            !h3_gpu_swiglu_bf16(dit->gpu, dit->codec_act, dit->codec_f, r, FFN) ||
            !check_activation(dit, index) ||
            !lora_delta(dit, index, H3_CODEC_LORA_FC1, dit->codec_x) ||
            !h3_gpu_codec_rows_bf16(dit->gpu, dit->codec_f, dit->codec_d,
                                    dit->codec_iota, r, 2 * FFN, 0, 1, 0, 0, 0, r) ||
            /* codec_x <- a1, codec_act <- a1 - a0 */
            !h3_gpu_swiglu_bf16(dit->gpu, dit->codec_x, dit->codec_f, r, FFN) ||
            !h3_gpu_sub_bf16(dit->gpu, dit->codec_act, dit->codec_x,
                             dit->codec_act, (uint32_t)activation) ||
            !base_linear(dit, dit->codec_d, dit->codec_act, FFN, HIDDEN,
                         weight->fc2, weight->fc2_int8, weight->fc2_scales,
                         comfy_group(dit, index, H3_COMFY_FC2), int8) ||
            !h3_gpu_codec_rows_bf16(dit->gpu, dit->codec_o, dit->codec_d,
                                    dit->codec_iota, r, HIDDEN, 0, 1, 0, 0, 0, r))
            return 0;
    } else if (block->a[H3_CODEC_LORA_FC2] && !zero_delta()) {
        /* a1 = a0: SwiGLU of the recomputed FC1. */
        if (!base_linear(dit, dit->codec_f, dit->codec_x, HIDDEN, 2 * FFN,
                         weight->fc1, weight->fc1_int8, weight->fc1_scales,
                         comfy_group(dit, index, H3_COMFY_FC1), int8) ||
            !h3_gpu_swiglu_bf16(dit->gpu, dit->codec_x, dit->codec_f, r, FFN))
            return 0;
    }
    if (block->a[H3_CODEC_LORA_FC2] && !zero_delta() &&
        (!lora_delta(dit, index, H3_CODEC_LORA_FC2, dit->codec_x) ||
         !h3_gpu_codec_rows_bf16(dit->gpu, dit->codec_o, dit->codec_d,
                                 dit->codec_iota, r, HIDDEN, 0, 1, 0, 0, 0, r)))
        return 0;
    return h3_gpu_codec_rows_bf16(dit->gpu, mlp_output, dit->codec_o,
                                  dit->codec_index, r, HIDDEN, 0, 0, 0, 0, 0,
                                  rows);
}
