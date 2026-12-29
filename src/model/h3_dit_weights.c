/* The DiT's block weights: loading them resident (plain and HyperFlow's factored blocks), streaming them from the SSD or from the int8 attention cache, and quantizing them. Split out of h3_dit.c. */
#include "h3_dit_private.h"
#include "h3_metal.h"
/* refiner/index identify the block for LoRA lookup (token-refiner blocks
 * are separate targets from the 50 DiT blocks). */
int h3_dit_load_block(h3_dit *dit, h3_dit_block *block, const char *prefix,
                      int refiner, unsigned index, char *error,
                      size_t error_size) {
    char name[160];
#define LOAD1(field, suffix, width) do {                                       \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = h3_dit_bf1(dit, name, width, error, error_size);                    \
    if (!block->field) return 0;                                                \
} while (0)
#define LOAD2_LORA(field, projection, suffix, rows, columns) do {             \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = h3_dit_bf2_patched(dit, name, rows, columns, refiner, index,       \
                               projection, error, error_size);                 \
    if (!block->field) return 0;                                                \
} while (0)
    LOAD1(norm1, "norm1.weight", HIDDEN);
    LOAD1(norm2, "norm2.weight", HIDDEN);
    LOAD2_LORA(qkv, H3_LORA_QKV, "attn.qkv_proj.weight", INNER * 3, HIDDEN);
    LOAD1(q_norm, "attn.q_norm.weight", HEAD_DIM);
    LOAD1(k_norm, "attn.k_norm.weight", HEAD_DIM);
    LOAD2_LORA(out, H3_LORA_OUT, "attn.out_proj.weight", HIDDEN, INNER);
    LOAD2_LORA(fc1, H3_LORA_FC1, "mlp.fc1.weight", FFN * 2, HIDDEN);
    LOAD2_LORA(fc2, H3_LORA_FC2, "mlp.fc2.weight", HIDDEN, FFN);
#undef LOAD1
#undef LOAD2_LORA
    return 1;
}

int h3_dit_load_block_norms(h3_dit *dit, h3_dit_block *block,
                            const char *prefix,
                            char *error, size_t error_size) {
    char name[160];
#define LOAD1(field, suffix, width) do {                                       \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = h3_dit_bf1(dit, name, width, error, error_size);                    \
    if (!block->field) return 0;                                                \
} while (0)
    LOAD1(norm1, "norm1.weight", HIDDEN);
    LOAD1(norm2, "norm2.weight", HIDDEN);
    LOAD1(q_norm, "attn.q_norm.weight", HEAD_DIM);
    LOAD1(k_norm, "attn.k_norm.weight", HEAD_DIM);
#undef LOAD1
    return 1;
}

/* Like h3_dit_load_block(), but for H3_ATTENTION_CACHE: QKV/attention-output come
 * from the streamed int8 cache instead (and get their LoRA delta as they
 * stream in), so only the norms and the resident MLP are loaded here. */
int h3_dit_load_block_norms_and_mlp(h3_dit *dit, h3_dit_block *block,
                                    const char *prefix, unsigned index,
                                    char *error, size_t error_size) {
    char name[160];
    const int refiner = 0;
#define LOAD1(field, suffix, width) do {                                       \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = h3_dit_bf1(dit, name, width, error, error_size);                    \
    if (!block->field) return 0;                                                \
} while (0)
#define LOAD2_LORA(field, projection, suffix, rows, columns) do {             \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = h3_dit_bf2_patched(dit, name, rows, columns, refiner, index,       \
                               projection, error, error_size);                 \
    if (!block->field) return 0;                                                \
} while (0)
    LOAD1(norm1, "norm1.weight", HIDDEN);
    LOAD1(norm2, "norm2.weight", HIDDEN);
    LOAD1(q_norm, "attn.q_norm.weight", HEAD_DIM);
    LOAD1(k_norm, "attn.k_norm.weight", HEAD_DIM);
    LOAD2_LORA(fc1, H3_LORA_FC1, "mlp.fc1.weight", FFN * 2, HIDDEN);
    LOAD2_LORA(fc2, H3_LORA_FC2, "mlp.fc2.weight", HIDDEN, FFN);
#undef LOAD1
#undef LOAD2_LORA
    return 1;
}

void h3_dit_free_block(h3_dit_block *block) {
    h3_dit_free_tensor(&block->norm1);
    h3_dit_free_tensor(&block->norm2);
    h3_dit_free_tensor(&block->qkv);
    h3_dit_free_tensor(&block->qkv_int8);
    h3_dit_free_tensor(&block->qkv_scales);
    h3_dit_free_tensor(&block->q_norm);
    h3_dit_free_tensor(&block->k_norm);
    h3_dit_free_tensor(&block->out);
    h3_dit_free_tensor(&block->out_int8);
    h3_dit_free_tensor(&block->out_scales);
    h3_dit_free_tensor(&block->fc1);
    h3_dit_free_tensor(&block->fc2);
    h3_dit_free_tensor(&block->fc1_int8);
    h3_dit_free_tensor(&block->fc1_scales);
    h3_dit_free_tensor(&block->fc2_int8);
    h3_dit_free_tensor(&block->fc2_scales);
    h3_dit_free_tensor(&block->q_down);
    h3_dit_free_tensor(&block->q_up);
    h3_dit_free_tensor(&block->k_down);
    h3_dit_free_tensor(&block->k_up);
    h3_dit_free_tensor(&block->v_down);
    h3_dit_free_tensor(&block->v_up);
    h3_dit_free_tensor(&block->out_down);
    h3_dit_free_tensor(&block->out_up);
    h3_dit_free_tensor(&block->fc1_down);
    h3_dit_free_tensor(&block->fc1_gate_up);
    h3_dit_free_tensor(&block->fc1_value_up);
    h3_dit_free_tensor(&block->fc1_gate);
    h3_dit_free_tensor(&block->fc1_value);
    h3_dit_free_tensor(&block->fc2_down);
    h3_dit_free_tensor(&block->fc2_up);
}

/* Splits a BF16 [2 * half_rows, columns] tensor into its two row halves
 * (FC1's SwiGLU gate rows first, then its up rows). */
static int split_rows_bf16(h3_dit *dit, h3_gpu_tensor *source,
                           uint64_t half_rows, uint64_t columns,
                           h3_gpu_tensor **first, h3_gpu_tensor **second,
                           const char *name, char *error,
                           size_t error_size) {
    size_t half = (size_t)half_rows * columns;
    *first = h3_gpu_tensor_new_bf16(dit->gpu, half);
    *second = h3_gpu_tensor_new_bf16(dit->gpu, half);
    if (!*first || !*second ||
        !h3_gpu_begin(dit->gpu) ||
        !h3_gpu_copy_bf16(dit->gpu, *first, 0, source, 0, half) ||
        !h3_gpu_copy_bf16(dit->gpu, *second, 0, source, half, half) ||
        !h3_gpu_submit(dit->gpu)) {
        h3_dit_fail(error, error_size, "cannot split %s: %s", name,
             h3_gpu_error(dit->gpu));
        h3_dit_free_tensor(first);
        h3_dit_free_tensor(second);
        return 0;
    }
    return 1;
}

/* A HyperFlow block (h3_hyperflow.h): the norms, then each linear dense or
 * as its down/up factors. No LoRA (load_dit refuses it for HyperFlow). */
int h3_dit_load_hyperflow_block(h3_dit *dit, unsigned index,
                                char *error, size_t error_size) {
    h3_dit_block *block = &dit->blocks[index];
    const uint32_t *rank = dit->hyperflow_info.rank[index];
    char prefix[64], name[160];
    snprintf(prefix, sizeof(prefix), "blocks.%u.", index);
    if (!h3_dit_load_block_norms(dit, block, prefix, error, error_size)) return 0;
    memcpy(block->rank, rank, sizeof(block->rank));
#define LOAD(field, suffix, rows, columns) do {                                \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = h3_dit_bf2(dit, name, rows, columns, error, error_size);           \
    if (!block->field) return 0;                                                \
} while (0)
    if (rank[H3_HF_Q]) {
        LOAD(q_down, "attn.q_proj.down.weight", rank[H3_HF_Q], HIDDEN);
        LOAD(q_up, "attn.q_proj.up.weight", INNER, rank[H3_HF_Q]);
        LOAD(k_down, "attn.k_proj.down.weight", rank[H3_HF_K], HIDDEN);
        LOAD(k_up, "attn.k_proj.up.weight", INNER, rank[H3_HF_K]);
        LOAD(v_down, "attn.v_proj.down.weight", rank[H3_HF_V], HIDDEN);
        LOAD(v_up, "attn.v_proj.up.weight", INNER, rank[H3_HF_V]);
    } else {
        LOAD(qkv, "attn.qkv_proj.weight", INNER * 3, HIDDEN);
    }
    if (rank[H3_HF_OUT]) {
        LOAD(out_down, "attn.out_proj.down.weight", rank[H3_HF_OUT], INNER);
        LOAD(out_up, "attn.out_proj.up.weight", HIDDEN, rank[H3_HF_OUT]);
    } else {
        LOAD(out, "attn.out_proj.weight", HIDDEN, INNER);
    }
    int factored_mlp = rank[H3_HF_FC1] || rank[H3_HF_FC2];
    h3_gpu_tensor *whole = NULL;
    if (rank[H3_HF_FC1]) {
        LOAD(fc1_down, "mlp.fc1.down.weight", rank[H3_HF_FC1], HIDDEN);
        snprintf(name, sizeof(name), "%smlp.fc1.up.weight", prefix);
        whole = h3_dit_bf2(dit, name, FFN * 2, rank[H3_HF_FC1], error, error_size);
        int ok = whole && split_rows_bf16(dit, whole, FFN, rank[H3_HF_FC1],
                                          &block->fc1_gate_up,
                                          &block->fc1_value_up, name,
                                          error, error_size);
        h3_dit_free_tensor(&whole);
        if (!ok) return 0;
    } else if (factored_mlp) {
        snprintf(name, sizeof(name), "%smlp.fc1.weight", prefix);
        whole = h3_dit_bf2(dit, name, FFN * 2, HIDDEN, error, error_size);
        int ok = whole && split_rows_bf16(dit, whole, FFN, HIDDEN,
                                          &block->fc1_gate, &block->fc1_value,
                                          name, error, error_size);
        h3_dit_free_tensor(&whole);
        if (!ok) return 0;
    } else {
        LOAD(fc1, "mlp.fc1.weight", FFN * 2, HIDDEN);
    }
    if (rank[H3_HF_FC2]) {
        LOAD(fc2_down, "mlp.fc2.down.weight", rank[H3_HF_FC2], FFN);
        LOAD(fc2_up, "mlp.fc2.up.weight", HIDDEN, rank[H3_HF_FC2]);
    } else {
        LOAD(fc2, "mlp.fc2.weight", HIDDEN, FFN);
    }
#undef LOAD
    return 1;
}

double h3_dit_stream_now(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return 0.0;
    return (double)value.tv_sec + (double)value.tv_nsec * 1e-9;
}

static int compare_stream_sources(const void *left, const void *right) {
    const h3_dit_stream_source *a = left;
    const h3_dit_stream_source *b = right;
    int path = strcmp(a->path, b->path);
    if (path) return path;
    if (a->file_offset < b->file_offset) return -1;
    return a->file_offset > b->file_offset;
}

/* rows x columns is the tensor's full shape; [row_begin, row_begin +
 * row_count) the rows this source streams (all of them, or one SwiGLU half
 * of an FC1 weight). */
static int prepare_stream_rows(h3_dit *dit, h3_dit_stream_source *source,
                               const char *name, uint64_t rows,
                               uint64_t columns, uint64_t row_begin,
                               uint64_t row_count, unsigned field,
                               char *error, size_t error_size) {
    /* A projection a pi-H3 adapter replaces streams from the adapter's file
     * (its ComfyUI int8 form), the others from the checkpoint. */
    const h3_weight_store *store = h3_dit_store_of(dit, name);
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor) {
        h3_dit_fail(error, error_size, "required streaming weight is absent: %s",
             name);
        return 0;
    }
    if (h3_weight_is_comfy_int8(store, tensor)) {
        /* The int8 payload streams as it is - half a BF16 weight's bytes -
         * and expand_streamed restores it on the GPU. Each row carries its
         * own scale and rotation, so a row range (one SwiGLU half of FC1)
         * streams and restores like a whole weight. */
        uint32_t inner = 0, head_dim = 0, group = 0;
        if (!header || !row_count || row_begin > rows ||
            row_count > rows - row_begin ||
            tensor->shape[0] != rows || tensor->shape[1] != columns ||
            rows > UINT32_MAX || columns > UINT32_MAX ||
            tensor->data_end - tensor->data_begin != rows * columns) {
            h3_dit_fail(error, error_size,
                 "streaming weight has the wrong schema: %s", name);
            return 0;
        }
        h3_dit_free_tensor(&source->comfy_scales);
        if (!h3_weight_comfy_int8_scales(store, dit->gpu, tensor,
                                         row_begin, row_count, &group,
                                         &source->comfy_scales,
                                         error, error_size))
            return 0;
        if (group > 256) {
            h3_dit_fail(error, error_size,
                 "SSD streaming reads ConvRot groups up to 256 columns "
                 "(%s has %u)", name, group);
            return 0;
        }
        if (row_count == rows)
            h3_weight_qkv_reorder(store, name, tensor, &inner,
                                  &head_dim);
        source->path = header->path;
        source->file_offset = tensor->file_offset + row_begin * columns;
        source->elements = (size_t)(row_count * columns);
        source->field = field;
        source->quant = STREAM_COMFY_INT8;
        source->bytes = row_count * columns;
        source->qkv_inner = inner;
        source->qkv_head_dim = head_dim;
        source->comfy_group = group;
        source->comfy_rows = (uint32_t)row_count;
        source->swap_halves = 0;
        dit->stream_quantized = 1;
        return 1;
    }
    h3_dit_free_tensor(&source->comfy_scales);
    h3_quant_type quant = (h3_quant_type)tensor->quant;
    /* An F16 safetensors tensor (a pi-H3 adapter in the diffusers layout)
     * expands as a GGUF F16 one does. */
    if (quant == H3_QUANT_NONE && tensor->dtype == H3_DTYPE_F16)
        quant = H3_QUANT_F16;
    int quantized = tensor->dtype != H3_DTYPE_BF16 && quant != H3_QUANT_NONE &&
                    quant != H3_QUANT_F32 && quant != H3_QUANT_BF16;
    uint32_t qkv_inner = 0, qkv_head_dim = 0;
    int whole = row_begin == 0 && row_count == rows;
    /* diffusers' ff.net.0.proj for mlp.fc1: through the staging buffer, read
     * second half first. */
    int swap_halves = h3_weight_halves_swapped(name, tensor);
    if (swap_halves && (!whole || (rows & 1))) {
        h3_dit_fail(error, error_size, "streaming weight %s cannot be read "
             "in halves", name);
        return 0;
    }
    if (swap_halves && !quantized && tensor->dtype == H3_DTYPE_BF16) {
        quant = H3_QUANT_BF16;
        quantized = 1;
    }
    if (whole && h3_weight_qkv_reorder(store, name, tensor,
                                       &qkv_inner, &qkv_head_dim) &&
        !quantized && tensor->dtype == H3_DTYPE_BF16) {
        /* A BF16 [Q; K; V] weight streams through the staging buffer too,
         * so the expansion can reorder its rows. */
        quant = H3_QUANT_BF16;
        quantized = 1;
    }
    uint64_t bytes = quantized ? h3_quant_bytes(quant, rows * columns) :
                                 rows * columns * sizeof(uint16_t);
    uint64_t row_bytes = quantized ? h3_quant_bytes(quant, columns) :
                                     columns * sizeof(uint16_t);
    if (!header || (tensor->dtype != H3_DTYPE_BF16 && !quantized) ||
        tensor->ndim != 2 ||
        tensor->shape[0] != rows || tensor->shape[1] != columns ||
        rows > SIZE_MAX / columns || !bytes || !row_count ||
        row_begin + row_count > rows || row_bytes * rows != bytes ||
        bytes != tensor->data_end - tensor->data_begin) {
        h3_dit_fail(error, error_size, "streaming weight has the wrong schema: %s",
             name);
        return 0;
    }
    source->path = header->path;
    source->file_offset = tensor->file_offset + row_begin * row_bytes;
    source->elements = (size_t)(row_count * columns);
    bytes = row_count * row_bytes;
    source->field = field;
    source->quant = quantized ? (uint32_t)quant : 0;
    source->bytes = bytes;
    source->qkv_inner = qkv_inner;
    source->qkv_head_dim = qkv_head_dim;
    source->swap_halves = swap_halves;
    if (swap_halves && (!quantized || (bytes & 1))) {
        h3_dit_fail(error, error_size, "streaming weight %s cannot be read "
             "in halves", name);
        return 0;
    }
    if (quantized) dit->stream_quantized = 1;
    return 1;
}

int h3_dit_prepare_stream_layer(h3_dit *dit, unsigned layer,
                                char *error, size_t error_size) {
    char name[160];
    h3_dit_stream_layer *stream = &dit->stream_layers[layer];
    static const uint32_t no_rank[H3_HF_LINEARS] = {0};
    const uint32_t *rank = dit->hyperflow ?
        dit->hyperflow_info.rank[layer] : no_rank;
    stream->count = 0;
#define ROWS(suffix_, rows_, columns_, begin_, count_, field_) do {          \
    snprintf(name, sizeof(name), "blocks.%u.%s", layer, suffix_);             \
    if (stream->count >= STREAM_MAX_SOURCES ||                                 \
        !prepare_stream_rows(dit, &stream->sources[stream->count], name,       \
                             rows_, columns_, begin_, count_, field_, error,   \
                             error_size))                                      \
        return 0;                                                               \
    stream->count++;                                                            \
} while (0)
#define SOURCE(suffix_, rows_, columns_, field_)                               \
    ROWS(suffix_, rows_, columns_, 0, rows_, field_)
    if (rank[H3_HF_Q]) {
        SOURCE("attn.q_proj.down.weight", rank[H3_HF_Q], HIDDEN, STREAM_Q_DOWN);
        SOURCE("attn.q_proj.up.weight", INNER, rank[H3_HF_Q], STREAM_Q_UP);
        SOURCE("attn.k_proj.down.weight", rank[H3_HF_K], HIDDEN, STREAM_K_DOWN);
        SOURCE("attn.k_proj.up.weight", INNER, rank[H3_HF_K], STREAM_K_UP);
        SOURCE("attn.v_proj.down.weight", rank[H3_HF_V], HIDDEN, STREAM_V_DOWN);
        SOURCE("attn.v_proj.up.weight", INNER, rank[H3_HF_V], STREAM_V_UP);
    } else {
        SOURCE("attn.qkv_proj.weight", INNER * 3, HIDDEN, STREAM_QKV);
    }
    if (rank[H3_HF_OUT]) {
        SOURCE("attn.out_proj.down.weight", rank[H3_HF_OUT], INNER,
               STREAM_OUT_DOWN);
        SOURCE("attn.out_proj.up.weight", HIDDEN, rank[H3_HF_OUT],
               STREAM_OUT_UP);
    } else {
        SOURCE("attn.out_proj.weight", HIDDEN, INNER, STREAM_OUT);
    }
    /* A factored MLP keeps FC1's SwiGLU halves apart (gate rows first);
     * each half is a contiguous row range of the checkpoint tensor. */
    if (rank[H3_HF_FC1]) {
        SOURCE("mlp.fc1.down.weight", rank[H3_HF_FC1], HIDDEN,
               STREAM_FC1_DOWN);
        ROWS("mlp.fc1.up.weight", FFN * 2, rank[H3_HF_FC1], 0, FFN,
             STREAM_FC1_GATE_UP);
        ROWS("mlp.fc1.up.weight", FFN * 2, rank[H3_HF_FC1], FFN, FFN,
             STREAM_FC1_VALUE_UP);
    } else if (rank[H3_HF_FC2]) {
        ROWS("mlp.fc1.weight", FFN * 2, HIDDEN, 0, FFN, STREAM_FC1_GATE);
        ROWS("mlp.fc1.weight", FFN * 2, HIDDEN, FFN, FFN, STREAM_FC1_VALUE);
    } else {
        SOURCE("mlp.fc1.weight", FFN * 2, HIDDEN, STREAM_FC1);
    }
    if (rank[H3_HF_FC2]) {
        SOURCE("mlp.fc2.down.weight", rank[H3_HF_FC2], FFN, STREAM_FC2_DOWN);
        SOURCE("mlp.fc2.up.weight", HIDDEN, rank[H3_HF_FC2], STREAM_FC2_UP);
    } else {
        SOURCE("mlp.fc2.weight", HIDDEN, FFN, STREAM_FC2);
    }
#undef SOURCE
#undef ROWS
    qsort(stream->sources, stream->count, sizeof(stream->sources[0]),
          compare_stream_sources);
    return 1;
}

/* The slot member a streamed field lands in. */
h3_gpu_tensor **h3_dit_stream_slot_field(h3_dit_block *slot, unsigned field) {
    switch (field) {
    case STREAM_QKV: return &slot->qkv;
    case STREAM_OUT: return &slot->out;
    case STREAM_FC1: return &slot->fc1;
    case STREAM_FC2: return &slot->fc2;
    case STREAM_Q_DOWN: return &slot->q_down;
    case STREAM_Q_UP: return &slot->q_up;
    case STREAM_K_DOWN: return &slot->k_down;
    case STREAM_K_UP: return &slot->k_up;
    case STREAM_V_DOWN: return &slot->v_down;
    case STREAM_V_UP: return &slot->v_up;
    case STREAM_OUT_DOWN: return &slot->out_down;
    case STREAM_OUT_UP: return &slot->out_up;
    case STREAM_FC1_DOWN: return &slot->fc1_down;
    case STREAM_FC1_GATE_UP: return &slot->fc1_gate_up;
    case STREAM_FC1_VALUE_UP: return &slot->fc1_value_up;
    case STREAM_FC1_GATE: return &slot->fc1_gate;
    case STREAM_FC1_VALUE: return &slot->fc1_value;
    case STREAM_FC2_DOWN: return &slot->fc2_down;
    case STREAM_FC2_UP: return &slot->fc2_up;
    default: return NULL;
    }
}

static size_t page_round(uint64_t bytes) {
    size_t page = h3_gpu_page_bytes();
    return (size_t)((bytes + page - 1) / page * page);
}

/* Two slots alternate between the block being computed and the one being
 * read. A block's matrices sit back to back (page-aligned) in its slot's
 * arenas, so each arena only has to hold the largest single block: HyperFlow
 * blocks mix dense and factored linears of different ranks, and separate
 * per-kind buffers would hold both kinds at once. Plain H3 blocks all have
 * the same four matrices. */
int h3_dit_allocate_stream_slots(h3_dit *dit, char *error,
                                 size_t error_size) {
    size_t arena = 0, raw_arena = 0;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        if (!dit->block_active[block]) continue;
        const h3_dit_stream_layer *layer = &dit->stream_layers[block];
        size_t total = 0, raw_total = 0;
        for (unsigned index = 0; index < layer->count; index++) {
            const h3_dit_stream_source *source = &layer->sources[index];
            total += page_round((uint64_t)source->elements * sizeof(uint16_t));
            if (source->quant) raw_total += page_round(source->bytes);
        }
        if (total > arena) arena = total;
        if (raw_total > raw_arena) raw_arena = raw_total;
    }
    for (unsigned slot = 0; slot < 2; slot++) {
        dit->stream_arena[slot] =
            h3_gpu_tensor_new_bf16(dit->gpu, arena / sizeof(uint16_t));
        if (raw_arena)
            dit->stream_raw_arena[slot] = h3_gpu_tensor_new_i8(dit->gpu,
                                                               raw_arena);
        if (!dit->stream_arena[slot] ||
            (raw_arena && !dit->stream_raw_arena[slot])) {
            h3_dit_fail(error, error_size, "cannot allocate the SSD layer slots: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
        for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
            if (!dit->block_active[block]) continue;
            h3_dit_stream_layer *layer = &dit->stream_layers[block];
            const h3_dit_stream_layer *same = NULL;
            for (unsigned earlier = 0; earlier < block && !same; earlier++) {
                const h3_dit_stream_layer *other = &dit->stream_layers[earlier];
                if (!dit->block_active[earlier] || other->borrowed ||
                    other->count != layer->count) continue;
                int equal = 1;
                for (unsigned index = 0; index < layer->count; index++) {
                    const h3_dit_stream_source *a = &layer->sources[index];
                    const h3_dit_stream_source *b = &other->sources[index];
                    if (a->field != b->field || a->elements != b->elements ||
                        a->quant != b->quant || a->bytes != b->bytes)
                        equal = 0;
                }
                if (equal) same = other;
            }
            if (same) {
                memcpy(layer->target[slot], same->target[slot],
                       sizeof(layer->target[slot]));
                memcpy(layer->raw[slot], same->raw[slot],
                       sizeof(layer->raw[slot]));
                layer->borrowed = 1;
                continue;
            }
            size_t offset = 0, raw_offset = 0;
            for (unsigned index = 0; index < layer->count; index++) {
                const h3_dit_stream_source *source = &layer->sources[index];
                layer->target[slot][index] = h3_gpu_tensor_alias_bf16(
                    dit->stream_arena[slot], offset, source->elements);
                offset += page_round(
                    (uint64_t)source->elements * sizeof(uint16_t));
                if (source->quant) {
                    layer->raw[slot][index] = h3_gpu_tensor_alias_i8(
                        dit->stream_raw_arena[slot], raw_offset,
                        (size_t)source->bytes);
                    raw_offset += page_round(source->bytes);
                }
                if (!layer->target[slot][index] ||
                    (source->quant && !layer->raw[slot][index])) {
                    h3_dit_fail(error, error_size,
                         "cannot place block %u in the SSD slot", block);
                    return 0;
                }
            }
        }
    }
    fprintf(stderr, "h3: SSD stream slots 2 x (%.0f MiB BF16 + %.0f MiB raw)\n",
            (double)arena / 1048576.0, (double)raw_arena / 1048576.0);
    return 1;
}

void h3_dit_free_stream_slots(h3_dit *dit) {
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        h3_dit_stream_layer *layer = &dit->stream_layers[block];
        for (unsigned index = 0; index < STREAM_MAX_SOURCES; index++)
            h3_dit_free_tensor(&layer->sources[index].comfy_scales);
        for (unsigned slot = 0; slot < 2; slot++)
            for (unsigned index = 0; index < STREAM_MAX_SOURCES; index++) {
                if (layer->borrowed) {
                    layer->target[slot][index] = NULL;
                    layer->raw[slot][index] = NULL;
                } else {
                    h3_dit_free_tensor(&layer->target[slot][index]);
                    h3_dit_free_tensor(&layer->raw[slot][index]);
                }
            }
        layer->borrowed = 0;
    }
    for (unsigned slot = 0; slot < 2; slot++) {
        h3_dit_free_tensor(&dit->stream_arena[slot]);
        h3_dit_free_tensor(&dit->stream_raw_arena[slot]);
    }
}

typedef struct {
    const h3_dit_stream_source *source;
    h3_gpu_tensor *target;
    int ok;
    uint64_t bytes;
    char error[512];
} h3_dit_matrix_job;

static void *read_stream_matrix_thread(void *opaque) {
    h3_dit_matrix_job *job = opaque;
    job->error[0] = '\0';
    if (job->source->quant) {
        size_t half = (size_t)job->source->bytes / 2;
        const size_t places[2] = {0, half}, counts[2] = {half, half};
        const uint64_t offsets[2] = {job->source->file_offset + half,
                                     job->source->file_offset};
        if (!job->target || !(job->source->swap_halves ?
                h3_gpu_tensor_stream_file_runs_i8(
                    job->target, job->source->path, 2, places, offsets,
                    counts, job->error, sizeof(job->error)) :
                h3_gpu_tensor_stream_file_prefix_i8(
                    job->target, job->source->path, job->source->file_offset,
                    (size_t)job->source->bytes, job->error,
                    sizeof(job->error)))) {
            if (!job->error[0])
                snprintf(job->error, sizeof(job->error),
                         "invalid quantized streaming destination");
            job->ok = 0;
            return NULL;
        }
        job->ok = 1;
        job->bytes = job->source->bytes;
        return NULL;
    }
    if (!job->target || !h3_gpu_tensor_stream_file_prefix_bf16(
            job->target, job->source->path, job->source->file_offset,
            job->source->elements, job->error, sizeof(job->error))) {
        if (!job->error[0])
            snprintf(job->error, sizeof(job->error),
                     "invalid BF16 streaming destination");
        job->ok = 0;
        return NULL;
    }
    job->ok = 1;
    job->bytes = (uint64_t)job->source->elements * sizeof(uint16_t);
    return NULL;
}

/* The four matrices (QKV/OUT/FC1/FC2) target independent buffers and each
   open their own file descriptor, so they can be read concurrently. A
   single pread() per matrix only reaches queue depth 1, well under what
   Apple Silicon's NVMe controller can sustain - reading all four at once
   raises the outstanding request count instead. */
int h3_dit_read_stream_layer(h3_dit_stream_job *job) {
    h3_dit_stream_layer *layer = &job->dit->stream_layers[job->layer];
    double started = h3_dit_stream_now();

    h3_dit_matrix_job matrix_jobs[STREAM_MAX_SOURCES];
    pthread_t matrix_threads[STREAM_MAX_SOURCES];
    int started_thread[STREAM_MAX_SOURCES] = {0};

    for (unsigned index = 0; index < layer->count; index++) {
        matrix_jobs[index].source = &layer->sources[index];
        matrix_jobs[index].target = layer->sources[index].quant ?
            layer->raw[job->slot][index] : layer->target[job->slot][index];
        matrix_jobs[index].ok = 0;
        matrix_jobs[index].bytes = 0;
        if (pthread_create(&matrix_threads[index], NULL,
                            read_stream_matrix_thread,
                            &matrix_jobs[index]) == 0) {
            started_thread[index] = 1;
        } else {
            read_stream_matrix_thread(&matrix_jobs[index]);
        }
    }

    job->ok = 1;
    job->bytes = 0;
    job->error[0] = '\0';
    for (unsigned index = 0; index < layer->count; index++) {
        if (started_thread[index])
            pthread_join(matrix_threads[index], NULL);
        if (!matrix_jobs[index].ok) {
            job->ok = 0;
            if (!job->error[0])
                snprintf(job->error, sizeof(job->error), "%s",
                         matrix_jobs[index].error);
        }
        job->bytes += matrix_jobs[index].bytes;
    }
    job->seconds = h3_dit_stream_now() - started;
    return job->ok;
}

void *h3_dit_read_stream_layer_thread(void *opaque) {
    h3_dit_read_stream_layer(opaque);
    return NULL;
}

/* --- H3_ATTENTION_CACHE: streamed int8 QKV/OUT (+ optionally FC1/FC2) -- */

/* Every record holds all four matrices so the same cache file serves both
 * modes; attention-only mode simply never touches the FC1/FC2 portion. */
static uint64_t attention_cache_record_bytes(void) {
    return (uint64_t)INNER * 3 * HIDDEN            /* qkv_int8 */
         + (uint64_t)INNER * 3 * sizeof(float)      /* qkv_scales */
         + (uint64_t)HIDDEN * INNER                 /* out_int8 */
         + (uint64_t)HIDDEN * sizeof(float)          /* out_scales */
         + (uint64_t)FFN * 2 * HIDDEN                /* fc1_int8 */
         + (uint64_t)FFN * 2 * sizeof(float)          /* fc1_scales */
         + (uint64_t)HIDDEN * FFN                    /* fc2_int8 */
         + (uint64_t)HIDDEN * sizeof(float);          /* fc2_scales */
}

typedef struct {
    uint64_t qkv_int8, qkv_scales, out_int8, out_scales;
    uint64_t fc1_int8, fc1_scales, fc2_int8, fc2_scales;
} h3_attention_cache_offsets;

static void attention_cache_offsets(unsigned block,
                                    h3_attention_cache_offsets *off) {
    uint64_t base = (uint64_t)sizeof(h3_attention_cache_header) +
        (uint64_t)block * attention_cache_record_bytes();
    off->qkv_int8 = base;
    off->qkv_scales = off->qkv_int8 + (uint64_t)INNER * 3 * HIDDEN;
    off->out_int8 = off->qkv_scales + (uint64_t)INNER * 3 * sizeof(float);
    off->out_scales = off->out_int8 + (uint64_t)HIDDEN * INNER;
    off->fc1_int8 = off->out_scales + (uint64_t)HIDDEN * sizeof(float);
    off->fc1_scales = off->fc1_int8 + (uint64_t)FFN * 2 * HIDDEN;
    off->fc2_int8 = off->fc1_scales + (uint64_t)FFN * 2 * sizeof(float);
    off->fc2_scales = off->fc2_int8 + (uint64_t)HIDDEN * FFN;
}

/* Infers FL2VA vs Ref2VA from weight_directory's own last two path
 * components - h3.c's dit_path selection (h3.c: h3_path(ctx->model_dir,
 * ref2va ? "Ref2VA/transformer" : "FL2VA/transformer")) always ends the
 * directory this way, so this is reading back a convention h3.c's own
 * caller wrote, not guessing at one. Any other layout (test fixtures, a
 * directory pointed at directly with a different name) reports UNKNOWN,
 * which disables the model_kind check entirely rather than risk a false
 * mismatch. */
h3_cache_model_kind h3_dit_detect_model_kind(const char *weight_directory) {
    if (!weight_directory) return H3_CACHE_MODEL_UNKNOWN;
    size_t length = strlen(weight_directory);
    static const char fl2va_suffix[] = "FL2VA/transformer";
    static const char ref2va_suffix[] = "Ref2VA/transformer";
    if (length >= sizeof(ref2va_suffix) - 1 &&
        !strcmp(weight_directory + length - (sizeof(ref2va_suffix) - 1),
                ref2va_suffix))
        return H3_CACHE_MODEL_REF2VA;
    if (length >= sizeof(fl2va_suffix) - 1 &&
        !strcmp(weight_directory + length - (sizeof(fl2va_suffix) - 1),
                fl2va_suffix))
        return H3_CACHE_MODEL_FL2VA;
    return H3_CACHE_MODEL_UNKNOWN;
}

static const char *cache_model_kind_name(h3_cache_model_kind kind) {
    switch (kind) {
        case H3_CACHE_MODEL_FL2VA: return "FL2VA";
        case H3_CACHE_MODEL_REF2VA: return "Ref2VA";
        default: return "an unrecognized model layout";
    }
}

/* expected_kind is H3_CACHE_MODEL_UNKNOWN when the checkpoint directory
 * about to be loaded does not match the standard FL2VA/Ref2VA layout (see
 * h3_dit_detect_model_kind()) - the model_kind check is then skipped entirely,
 * same as a cache whose own model_kind is UNKNOWN (written by a tool that
 * predates this field, or given a non-standard transformer directory
 * itself). expected_model_id may be NULL to skip the fingerprint check;
 * legacy_model_id (may be NULL) is the path-based fingerprint caches were
 * written with before 2026-10-05 (h3_weight_store_fingerprint_legacy()),
 * also accepted so those caches keep validating without a rebuild while
 * the model stays at the path they were built from. */
int h3_dit_attention_cache_validate(const char *path, int need_mlp,
                                    h3_cache_model_kind expected_kind,
                                    const uint8_t *expected_model_id,
                                    const uint8_t *legacy_model_id,
                                    char *error, size_t error_size) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        h3_dit_fail(error, error_size, "cannot open attention cache %s: %s", path,
             strerror(errno));
        return 0;
    }
    h3_attention_cache_header header;
    int ok = fread(&header, sizeof(header), 1, file) == 1;
    if (ok) {
        ok = memcmp(header.magic, H3_ATTENTION_CACHE_MAGIC, 4) == 0 &&
             header.version == H3_ATTENTION_CACHE_VERSION &&
             header.block_count == H3_DIT_BLOCKS &&
             header.hidden == HIDDEN && header.inner == INNER &&
             header.ffn == FFN;
    }
    if (ok) {
        if (fseeko(file, 0, SEEK_END) != 0) {
            ok = 0;
        } else {
            off_t size = ftello(file);
            uint64_t wanted = (uint64_t)sizeof(header) +
                (uint64_t)H3_DIT_BLOCKS * attention_cache_record_bytes();
            ok = size >= 0 && (uint64_t)size >= wanted;
        }
    }
    fclose(file);
    (void)need_mlp; /* every v3 cache carries FC1/FC2 too; kept for clarity */
    if (!ok) {
        h3_dit_fail(error, error_size,
             "attention cache %s does not match this build (wrong model, "
             "quantization version, or a truncated file) - rebuild it with "
             "build_attention_cache", path);
        return 0;
    }
    if (expected_kind != H3_CACHE_MODEL_UNKNOWN &&
        header.model_kind != H3_CACHE_MODEL_UNKNOWN &&
        header.model_kind != (uint32_t)expected_kind) {
        h3_dit_fail(error, error_size,
             "%s generation cannot use a %s attention cache (%s) - rebuild "
             "it against the matching transformer directory",
             cache_model_kind_name(expected_kind),
             cache_model_kind_name((h3_cache_model_kind)header.model_kind),
             path);
        return 0;
    }
    if (expected_model_id &&
        memcmp(header.model_id, (const uint8_t[32]){0}, 32) != 0 &&
        memcmp(header.model_id, expected_model_id, 32) != 0 &&
        !(legacy_model_id &&
          memcmp(header.model_id, legacy_model_id, 32) == 0)) {
        /* A validation/benchmark run comparing against real captured
         * activations must not silently proceed on a stale cache - set
         * H3_ATTENTION_CACHE_STRICT=1 to turn this into a hard failure
         * instead of a warning (found the hard way: a stale cache here
         * once produced a garbage-looking kernel comparison that was
         * actually just wrong quantized weights, not a real bug). */
        if (h3_option("H3_ATTENTION_CACHE_STRICT")) {
            h3_dit_fail(error, error_size,
                 "attention cache %s's model fingerprint does not match "
                 "the loaded checkpoint (different weights, or weights "
                 "rewritten since) - rebuild it with build_attention_cache "
                 "(H3_ATTENTION_CACHE_STRICT is set, refusing to proceed)",
                 path);
            return 0;
        }
        fprintf(stderr,
                "h3: warning: attention cache %s's model fingerprint does "
                "not match the loaded checkpoint (different weights, or "
                "weights rewritten since) - results may be wrong; "
                "rebuild the cache if unsure\n", path);
    }
    return 1;
}

int h3_dit_allocate_attention_slot(h3_dit *dit, h3_dit_attention_slot *slot,
                                   char *error, size_t error_size) {
    slot->qkv_int8 = h3_gpu_tensor_new_i8(dit->gpu, (size_t)INNER * 3 * HIDDEN);
    slot->qkv_scales = h3_gpu_tensor_new_f32(dit->gpu, INNER * 3);
    slot->out_int8 = h3_gpu_tensor_new_i8(dit->gpu, (size_t)HIDDEN * INNER);
    slot->out_scales = h3_gpu_tensor_new_f32(dit->gpu, HIDDEN);
    int ok = slot->qkv_int8 && slot->qkv_scales && slot->out_int8 &&
             slot->out_scales;
    if (ok && dit->mlp_stream) {
        slot->fc1_int8 = h3_gpu_tensor_new_i8(dit->gpu, (size_t)FFN * 2 * HIDDEN);
        slot->fc1_scales = h3_gpu_tensor_new_f32(dit->gpu, FFN * 2);
        slot->fc2_int8 = h3_gpu_tensor_new_i8(dit->gpu, (size_t)HIDDEN * FFN);
        slot->fc2_scales = h3_gpu_tensor_new_f32(dit->gpu, HIDDEN);
        ok = slot->fc1_int8 && slot->fc1_scales && slot->fc2_int8 &&
             slot->fc2_scales;
    }
    if (!ok) {
        h3_dit_fail(error, error_size, "cannot allocate int8 attention slot: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

void h3_dit_free_attention_slot(h3_dit_attention_slot *slot) {
    h3_dit_free_tensor(&slot->qkv_int8);
    h3_dit_free_tensor(&slot->qkv_scales);
    h3_dit_free_tensor(&slot->out_int8);
    h3_dit_free_tensor(&slot->out_scales);
    h3_dit_free_tensor(&slot->fc1_int8);
    h3_dit_free_tensor(&slot->fc1_scales);
    h3_dit_free_tensor(&slot->fc2_int8);
    h3_dit_free_tensor(&slot->fc2_scales);
}

/* --- comfy_direct: ComfyUI int8 (ConvRot) blocks as stored ------------- */

static const struct {
    const char *name;
    uint32_t rows, columns;
} comfy_linears[H3_COMFY_LINEARS] = {
    {"attn.qkv_proj.weight", INNER * 3, HIDDEN},
    {"attn.out_proj.weight", HIDDEN, INNER},
    {"mlp.fc1.weight", FFN * 2, HIDDEN},
    {"mlp.fc2.weight", HIDDEN, FFN},
};

static const h3_st_tensor *comfy_linear(h3_dit *dit, unsigned layer,
                                        unsigned linear,
                                        const h3_st_header **header) {
    char name[96];
    snprintf(name, sizeof(name), "blocks.%u.%s", layer,
             comfy_linears[linear].name);
    const h3_st_tensor *tensor = h3_weight_find(dit->weights, name, header);
    if (!tensor || !h3_weight_is_comfy_int8(dit->weights, tensor) ||
        tensor->shape[0] != comfy_linears[linear].rows ||
        tensor->shape[1] != comfy_linears[linear].columns ||
        tensor->data_end - tensor->data_begin !=
            (uint64_t)comfy_linears[linear].rows * comfy_linears[linear].columns)
        return NULL;
    return tensor;
}

int h3_dit_comfy_direct_available(h3_dit *dit) {
    for (unsigned layer = 0; layer < H3_DIT_BLOCKS; layer++) {
        if (!dit->block_active[layer]) continue;
        for (unsigned linear = 0; linear < H3_COMFY_LINEARS; linear++)
            if (!comfy_linear(dit, layer, linear, NULL)) return 0;
    }
    return 1;
}

void h3_dit_free_comfy_blocks(h3_dit *dit) {
    if (!dit->comfy_blocks) return;
    for (unsigned layer = 0; layer < H3_DIT_BLOCKS; layer++)
        for (unsigned linear = 0; linear < H3_COMFY_LINEARS; linear++)
            h3_dit_free_tensor(&dit->comfy_blocks[layer].scales[linear]);
    free(dit->comfy_blocks);
    dit->comfy_blocks = NULL;
}

int h3_dit_prepare_comfy_block(h3_dit *dit, unsigned layer, char *error,
                               size_t error_size) {
    if (!dit->comfy_blocks) {
        dit->comfy_blocks = calloc(H3_DIT_BLOCKS, sizeof(*dit->comfy_blocks));
        if (!dit->comfy_blocks) {
            h3_dit_fail(error, error_size, "out of memory for the int8 blocks");
            return 0;
        }
    }
    h3_dit_comfy_block *block = &dit->comfy_blocks[layer];
    for (unsigned linear = 0; linear < H3_COMFY_LINEARS; linear++) {
        const h3_st_header *header = NULL;
        const h3_st_tensor *tensor = comfy_linear(dit, layer, linear, &header);
        uint32_t rows = comfy_linears[linear].rows;
        uint32_t columns = comfy_linears[linear].columns;
        uint32_t group = 0;
        if (!tensor || !header ||
            !h3_weight_comfy_int8_scales(dit->weights, dit->gpu, tensor, 0,
                                         rows, &group, &block->scales[linear],
                                         error, error_size)) {
            if (error && error_size && !error[0])
                h3_dit_fail(error, error_size,
                     "block %u is not a ComfyUI int8 block", layer);
            return 0;
        }
        uint32_t power = 4;
        while (power < group) power *= 4;
        if (group && (group > 256 || power != group || columns % group)) {
            h3_dit_fail(error, error_size, "block %u: the int8 path rotates "
                 "inputs by ConvRot groups up to 256 columns (%s has %u)",
                 layer, comfy_linears[linear].name, group);
            return 0;
        }
        block->path[linear] = header->path;
        block->file_offset[linear] = tensor->file_offset;
        block->group[linear] = group;
        uint32_t inner = 0, head_dim = 0;
        char name[96];
        snprintf(name, sizeof(name), "blocks.%u.%s", layer,
                 comfy_linears[linear].name);
        if (linear == H3_COMFY_QKV &&
            h3_weight_qkv_reorder(dit->weights, name, tensor, &inner,
                                  &head_dim)) {
            /* [all Q; all K; all V] to the engine's per-head [q; k; v], as
             * the int8 values are placed when they are read. */
            if (inner != INNER || head_dim != HEAD_DIM) {
                h3_dit_fail(error, error_size,
                     "block %u: unexpected QKV layout", layer);
                return 0;
            }
            float *file_order = malloc(rows * sizeof(*file_order));
            float *engine_order = malloc(rows * sizeof(*engine_order));
            int ok = file_order && engine_order &&
                     h3_gpu_tensor_read_f32(block->scales[linear], file_order,
                                            rows);
            for (uint32_t row = 0; ok && row < rows; row++) {
                uint32_t part = row / INNER, within = row % INNER;
                engine_order[(within / HEAD_DIM) * 3 * HEAD_DIM +
                             part * HEAD_DIM + within % HEAD_DIM] =
                    file_order[row];
            }
            ok = ok && h3_gpu_tensor_write_f32_range(block->scales[linear], 0,
                                                     engine_order, rows);
            free(file_order);
            free(engine_order);
            if (!ok) {
                h3_dit_fail(error, error_size,
                     "block %u: cannot reorder the QKV scales", layer);
                return 0;
            }
            block->group[linear] |= 0x80000000u; /* rows are reordered */
        }
    }
    return 1;
}

/* --- pi-H3: replaced projections for the int8 slots ---------------------- */

void h3_dit_free_overlay(h3_dit *dit) {
    for (unsigned block = 0; dit->overlay_int8 && block < H3_DIT_BLOCKS; block++)
        for (unsigned linear = 0; linear < H3_COMFY_LINEARS; linear++) {
            h3_dit_free_tensor(&dit->overlay_int8[block][linear]);
            h3_dit_free_tensor(&dit->overlay_scales[block][linear]);
        }
    free(dit->overlay_int8);
    free(dit->overlay_scales);
    dit->overlay_int8 = dit->overlay_scales = NULL;
    free(dit->pixel_modulation);
    dit->pixel_modulation = NULL;
    h3_weight_store_free(dit->overlay);
    dit->overlay = NULL;
}

/* A resident block loads its projections by name, which already takes the
 * adapter's (h3_dit_store_of), and so does an SSD-streamed one
 * (prepare_stream_rows). The int8 slots are filled from the attention
 * cache instead, so each projection the adapter replaces is restored to
 * BF16 here (its ComfyUI int8 form included) and quantized the way the
 * cache's are, once, and stays resident: 0.27 GiB per replaced block. */
int h3_dit_prepare_overlay_blocks(h3_dit *dit, char *error, size_t error_size) {
    unsigned replaced = 0;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        for (unsigned linear = H3_COMFY_OUT; linear < H3_COMFY_LINEARS; linear++) {
            char name[96];
            snprintf(name, sizeof(name), "blocks.%u.%s", block,
                     comfy_linears[linear].name);
            if (!h3_weight_find(dit->overlay, name, NULL)) continue;
            if (dit->comfy_direct) {
                h3_dit_fail(error, error_size, "a pi-H3 adapter that "
                     "replaces block projections (%s) does not run with int8 "
                     "blocks streamed as stored", name);
                return 0;
            }
            if (!(linear == H3_COMFY_OUT ? dit->attention_stream
                                         : dit->mlp_stream)) continue;
            if (!dit->overlay_int8) {
                dit->overlay_int8 = calloc(H3_DIT_BLOCKS, sizeof(*dit->overlay_int8));
                dit->overlay_scales = calloc(H3_DIT_BLOCKS, sizeof(*dit->overlay_scales));
                if (!dit->overlay_int8 || !dit->overlay_scales) {
                    h3_dit_fail(error, error_size, "out of memory for the "
                         "pi-H3 adapter's projections");
                    return 0;
                }
            }
            uint32_t rows = comfy_linears[linear].rows;
            uint32_t columns = comfy_linears[linear].columns;
            /* A pool for each matrix: without it the BF16 copies made on
             * the way (2.2 GiB for the twelve) stay until the generation
             * ends, beside the DiT. */
            void *pool = h3_autorelease_push();
            h3_gpu_tensor *plain = h3_dit_bf2(dit, name, rows, columns, error,
                                              error_size);
            if (!plain) {
                h3_autorelease_pop(pool);
                return 0;
            }
            h3_gpu_tensor *values = h3_gpu_tensor_new_i8(
                dit->gpu, (size_t)rows * columns);
            h3_gpu_tensor *scales = h3_gpu_tensor_new_f32(dit->gpu, rows);
            dit->overlay_int8[block][linear] = values;
            dit->overlay_scales[block][linear] = scales;
            int ok = values && scales && h3_gpu_begin(dit->gpu) &&
                     h3_gpu_quantize_weight_int8(dit->gpu, values, scales,
                                                 plain, rows, columns) &&
                     h3_gpu_submit(dit->gpu);
            h3_gpu_tensor_free(plain);
            h3_autorelease_pop(pool);
            if (!ok) {
                h3_dit_fail(error, error_size, "cannot quantize %s: %s", name,
                     h3_gpu_error(dit->gpu));
                return 0;
            }
            replaced++;
        }
    if (replaced)
        fprintf(stderr, "h3: pi-H3 adapter: %u replaced projections kept "
                "resident in int8\n", replaced);
    return 1;
}

/* One reader thread's share of a block: a piece of one matrix. A single
 * pread per matrix only reaches queue depth 1 (see h3_dit_read_stream_
 * layer); pieces of about 38 MiB each keep ten requests outstanding. */
typedef struct {
    h3_dit_attention_job *job;
    unsigned linear;
    unsigned piece;
    unsigned pieces;
    int ok;
    char error[512];
} comfy_read;

static const unsigned comfy_pieces[H3_COMFY_LINEARS] = {3, 1, 4, 2};
enum { COMFY_READERS = 3 + 1 + 4 + 2 };

static void *read_comfy_piece_thread(void *opaque) {
    comfy_read *read = opaque;
    h3_dit *dit = read->job->dit;
    h3_dit_attention_slot *slot = &dit->attention_slots[read->job->slot];
    const h3_dit_comfy_block *block = &dit->comfy_blocks[read->job->layer];
    h3_gpu_tensor *targets[H3_COMFY_LINEARS] = {
        slot->qkv_int8, slot->out_int8, slot->fc1_int8, slot->fc2_int8};
    unsigned linear = read->linear;
    if (!(block->group[linear] & 0x80000000u)) {
        /* Rows in the engine's own order: a run of whole rows. */
        uint32_t rows = comfy_linears[linear].rows;
        uint32_t first = (uint32_t)((uint64_t)rows * read->piece / read->pieces);
        uint32_t last = (uint32_t)((uint64_t)rows * (read->piece + 1) /
                                   read->pieces);
        size_t offset = (size_t)first * comfy_linears[linear].columns;
        size_t count = (size_t)(last - first) * comfy_linears[linear].columns;
        uint64_t file_offset = block->file_offset[linear] + offset;
        read->ok = h3_gpu_tensor_stream_file_runs_i8(
            targets[linear], block->path[linear], 1, &offset, &file_offset,
            &count, read->error, sizeof(read->error));
        return NULL;
    }
    /* QKV stored [all Q; all K; all V]: this piece is one of the three
     * parts, a run per head into the engine's per-head [q; k; v]. */
    enum { HEAD_COUNT = INNER / HEAD_DIM };
    size_t tensor_offsets[HEAD_COUNT], counts[HEAD_COUNT];
    uint64_t file_offsets[HEAD_COUNT];
    size_t run_values = (size_t)HEAD_DIM * HIDDEN;
    unsigned part = read->piece;
    for (unsigned head = 0; head < HEAD_COUNT; head++) {
        file_offsets[head] = block->file_offset[linear] +
            ((uint64_t)part * INNER + (uint64_t)head * HEAD_DIM) * HIDDEN;
        tensor_offsets[head] = ((size_t)head * 3 + part) * run_values;
        counts[head] = run_values;
    }
    read->ok = h3_gpu_tensor_stream_file_runs_i8(
        targets[linear], block->path[linear], HEAD_COUNT, tensor_offsets,
        file_offsets, counts, read->error, sizeof(read->error));
    return NULL;
}

static int read_comfy_layer(h3_dit_attention_job *job) {
    double started = h3_dit_stream_now();
    comfy_read reads[COMFY_READERS];
    pthread_t threads[COMFY_READERS];
    int started_thread[COMFY_READERS] = {0};
    unsigned count = 0;
    for (unsigned linear = 0; linear < H3_COMFY_LINEARS; linear++)
        for (unsigned piece = 0; piece < comfy_pieces[linear]; piece++) {
            reads[count] = (comfy_read){.job = job, .linear = linear,
                                        .piece = piece,
                                        .pieces = comfy_pieces[linear]};
            if (pthread_create(&threads[count], NULL, read_comfy_piece_thread,
                               &reads[count]) == 0)
                started_thread[count] = 1;
            else
                read_comfy_piece_thread(&reads[count]);
            count++;
        }
    job->ok = 1;
    job->bytes = 0;
    job->error[0] = '\0';
    for (unsigned index = 0; index < count; index++) {
        if (started_thread[index]) pthread_join(threads[index], NULL);
        if (!reads[index].ok) {
            job->ok = 0;
            if (!job->error[0])
                snprintf(job->error, sizeof(job->error), "%s",
                         reads[index].error);
        }
    }
    for (unsigned linear = 0; linear < H3_COMFY_LINEARS; linear++)
        job->bytes += (uint64_t)comfy_linears[linear].rows *
                      comfy_linears[linear].columns;
    if (!job->ok) job->bytes = 0;
    job->seconds = h3_dit_stream_now() - started;
    return job->ok;
}

/* --- H3_GGUF_INT8_STREAM: the int8 slot from a GGUF's own blocks -------- */

/* Every active block's four projections, described once: where each raw
 * payload is and how it decodes. Refuses (saying why) a block this path
 * cannot convert, and any format but the two it was checked on. */
int h3_dit_gguf_int8_available(h3_dit *dit, char *error, size_t error_size) {
    h3_gguf_int8_matrix (*matrices)[H3_GGUF_INT8_MATRICES] =
        calloc(H3_DIT_BLOCKS, sizeof(*matrices));
    if (!matrices) {
        h3_dit_fail(error, error_size, "out of memory describing GGUF blocks");
        return 0;
    }
    unsigned counts[2] = {0, 0};
    for (unsigned layer = 0; layer < H3_DIT_BLOCKS; layer++) {
        if (!dit->block_active[layer]) continue;
        for (unsigned linear = 0; linear < H3_GGUF_INT8_MATRICES; linear++) {
            h3_gguf_int8_matrix *matrix = &matrices[layer][linear];
            if (!h3_gguf_int8_describe(dit->weights, layer, linear, matrix,
                                       error, error_size)) {
                free(matrices);
                return 0;
            }
            if (matrix->quant != H3_QUANT_Q4_K &&
                matrix->quant != H3_QUANT_Q8_0) {
                h3_dit_fail(error, error_size, "blocks.%u.%s is %s: "
                     "H3_GGUF_INT8_STREAM takes Q4_K and Q8_0 blocks only",
                     layer, h3_gguf_int8_name(linear),
                     h3_quant_name(matrix->quant));
                free(matrices);
                return 0;
            }
            if (linear == H3_GGUF_INT8_QKV && matrix->qkv_inner &&
                (matrix->qkv_inner != INNER ||
                 matrix->qkv_head_dim != HEAD_DIM)) {
                h3_dit_fail(error, error_size,
                     "blocks.%u: unexpected QKV layout", layer);
                free(matrices);
                return 0;
            }
            counts[matrix->quant == H3_QUANT_Q8_0]++;
        }
    }
    free(dit->gguf_int8_matrices);
    dit->gguf_int8_matrices = matrices;
    fprintf(stderr, "h3: GGUF int8 stream: %u matrices (Q4_K %u, Q8_0 %u)\n",
            counts[0] + counts[1], counts[0], counts[1]);
    return 1;
}

/* Two raw slots (each matrix as large as its largest payload), the shared
 * BF16 work area and one int8 slot. */
int h3_dit_allocate_gguf_int8(h3_dit *dit, char *error, size_t error_size) {
    uint64_t largest[H3_GGUF_INT8_MATRICES] = {0};
    size_t work = 0;
    for (unsigned layer = 0; layer < H3_DIT_BLOCKS; layer++) {
        if (!dit->block_active[layer]) continue;
        for (unsigned linear = 0; linear < H3_GGUF_INT8_MATRICES; linear++) {
            const h3_gguf_int8_matrix *matrix =
                &dit->gguf_int8_matrices[layer][linear];
            if (matrix->bytes > largest[linear]) largest[linear] = matrix->bytes;
            size_t values = (size_t)matrix->rows * matrix->columns;
            if (values > work) work = values;
        }
    }
    int ok = work > 0;
    uint64_t raw_bytes = 0;
    for (unsigned slot = 0; ok && slot < 2; slot++)
        for (unsigned linear = 0; ok && linear < H3_GGUF_INT8_MATRICES;
             linear++) {
            dit->gguf_int8_raw[slot][linear] = h3_gpu_tensor_new_i8(
                dit->gpu, (size_t)largest[linear]);
            ok = dit->gguf_int8_raw[slot][linear] != NULL;
            raw_bytes += largest[linear];
        }
    if (ok) {
        dit->gguf_int8_work = h3_gpu_tensor_new_bf16(dit->gpu, work);
        ok = dit->gguf_int8_work != NULL;
    }
    if (!ok) {
        h3_dit_fail(error, error_size, "cannot allocate the GGUF int8 "
             "buffers: %s", h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!h3_dit_allocate_attention_slot(dit, &dit->attention_slots[0], error,
                                        error_size)) return 0;
    /* =fused: one F32 per row of every converted matrix (11.62 MiB for 50
     * blocks), kept with the DiT. */
    uint64_t maxima_bytes = 0;
    for (unsigned layer = 0; dit->gguf_int8_fused && layer < H3_DIT_BLOCKS;
         layer++) {
        if (!dit->block_active[layer]) continue;
        for (unsigned linear = 0; linear < H3_GGUF_INT8_MATRICES; linear++) {
            const h3_gguf_int8_matrix *matrix =
                &dit->gguf_int8_matrices[layer][linear];
            dit->gguf_int8_maxima_state[layer][linear] =
                H3_GGUF_INT8_MAXIMA_NONE;
            if (!h3_gguf_int8_fusable(matrix)) continue;
            dit->gguf_int8_maxima[layer][linear] =
                h3_gpu_tensor_new_f32(dit->gpu, matrix->rows);
            if (!dit->gguf_int8_maxima[layer][linear]) {
                h3_dit_fail(error, error_size, "cannot allocate the GGUF "
                     "int8 row maxima: %s", h3_gpu_error(dit->gpu));
                return 0;
            }
            maxima_bytes += (uint64_t)matrix->rows * sizeof(float);
        }
    }
    double mib = 1024.0 * 1024.0;
    uint64_t int8_bytes =
        (uint64_t)INNER * 3 * HIDDEN + (uint64_t)HIDDEN * INNER +
        (uint64_t)FFN * 2 * HIDDEN + (uint64_t)HIDDEN * FFN +
        ((uint64_t)INNER * 3 + HIDDEN + (uint64_t)FFN * 2 + HIDDEN) *
            sizeof(float);
    fprintf(stderr, "h3: weight_source=gguf_int8_%s: raw 2 x %.2f MiB, "
            "BF16 work %.2f MiB, int8 + scales 1 x %.2f MiB, row maxima "
            "%.2f MiB, no attention cache\n",
            dit->gguf_int8_fused ? "fused" : "two_stage",
            (double)raw_bytes / 2.0 / mib, (double)work * 2.0 / mib,
            (double)int8_bytes / mib, (double)maxima_bytes / mib);
    return 1;
}

void h3_dit_free_gguf_int8(h3_dit *dit) {
    for (unsigned slot = 0; slot < 2; slot++)
        for (unsigned linear = 0; linear < H3_GGUF_INT8_MATRICES; linear++)
            h3_dit_free_tensor(&dit->gguf_int8_raw[slot][linear]);
    h3_dit_free_tensor(&dit->gguf_int8_work);
    for (unsigned layer = 0; layer < H3_DIT_BLOCKS; layer++)
        for (unsigned linear = 0; linear < H3_GGUF_INT8_MATRICES; linear++) {
            h3_dit_free_tensor(&dit->gguf_int8_maxima[layer][linear]);
            dit->gguf_int8_maxima_state[layer][linear] =
                H3_GGUF_INT8_MAXIMA_NONE;
        }
    free(dit->gguf_int8_matrices);
    dit->gguf_int8_matrices = NULL;
}

/* As the block's command puts the adapter's projections in the slot's
 * place (h3_dit_block.c): OUT always, FC1 and FC2 with the MLP streamed.
 * H3_GGUF_INT8_* and H3_COMFY_* name the four projections in one order. */
int h3_dit_gguf_int8_replaced(const h3_dit *dit, unsigned layer,
                              unsigned linear) {
    _Static_assert((int)H3_GGUF_INT8_OUT == (int)H3_COMFY_OUT &&
                   (int)H3_GGUF_INT8_FC1 == (int)H3_COMFY_FC1 &&
                   (int)H3_GGUF_INT8_FC2 == (int)H3_COMFY_FC2,
                   "one order for the four projections");
    if (!dit->overlay_int8 || layer >= H3_DIT_BLOCKS ||
        linear == H3_GGUF_INT8_QKV || linear >= H3_GGUF_INT8_MATRICES)
        return 0;
    if (linear != H3_GGUF_INT8_OUT && !dit->mlp_stream) return 0;
    return dit->overlay_int8[layer][linear] != NULL;
}

/* One reader thread's share of a block's raw payloads: a byte range of one
 * matrix, so that several requests are outstanding (as read_comfy_layer). */
typedef struct {
    h3_dit_attention_job *job;
    unsigned linear;
    unsigned piece;
    unsigned pieces;
    int ok;
    char error[512];
} gguf_int8_read;

static void *read_gguf_int8_piece_thread(void *opaque) {
    gguf_int8_read *read = opaque;
    h3_dit *dit = read->job->dit;
    const h3_gguf_int8_matrix *matrix =
        &dit->gguf_int8_matrices[read->job->layer][read->linear];
    uint64_t first = matrix->bytes * read->piece / read->pieces;
    uint64_t last = matrix->bytes * (read->piece + 1) / read->pieces;
    size_t offset = (size_t)first;
    size_t count = (size_t)(last - first);
    uint64_t file_offset = matrix->file_offset + first;
    read->ok = h3_gpu_tensor_stream_file_runs_i8(
        dit->gguf_int8_raw[read->job->slot][read->linear], matrix->path, 1,
        &offset, &file_offset, &count, read->error, sizeof(read->error));
    return NULL;
}

static int read_gguf_int8_layer(h3_dit_attention_job *job) {
    double started = h3_dit_stream_now();
    gguf_int8_read reads[COMFY_READERS];
    pthread_t threads[COMFY_READERS];
    int started_thread[COMFY_READERS] = {0};
    unsigned count = 0;
    job->ok = job->layer < H3_DIT_BLOCKS && job->slot < 2 &&
              job->dit->block_active[job->layer];
    job->bytes = 0;
    job->error[0] = '\0';
    if (!job->ok) {
        snprintf(job->error, sizeof(job->error), "invalid GGUF block read");
        return 0;
    }
    unsigned char *skipped = job->dit->gguf_int8_raw_skipped[job->slot];
    for (unsigned linear = 0; linear < H3_GGUF_INT8_MATRICES; linear++) {
        skipped[linear] = (unsigned char)h3_dit_gguf_int8_replaced(
            job->dit, job->layer, linear);
        if (skipped[linear]) continue;
        for (unsigned piece = 0; piece < comfy_pieces[linear]; piece++) {
            reads[count] = (gguf_int8_read){.job = job, .linear = linear,
                                            .piece = piece,
                                            .pieces = comfy_pieces[linear]};
            if (pthread_create(&threads[count], NULL,
                               read_gguf_int8_piece_thread,
                               &reads[count]) == 0)
                started_thread[count] = 1;
            else
                read_gguf_int8_piece_thread(&reads[count]);
            count++;
        }
    }
    for (unsigned index = 0; index < count; index++) {
        if (started_thread[index]) pthread_join(threads[index], NULL);
        if (!reads[index].ok) {
            job->ok = 0;
            if (!job->error[0])
                snprintf(job->error, sizeof(job->error), "%s",
                         reads[index].error);
        }
    }
    for (unsigned linear = 0; job->ok && linear < H3_GGUF_INT8_MATRICES;
         linear++)
        if (!skipped[linear])
            job->bytes +=
                job->dit->gguf_int8_matrices[job->layer][linear].bytes;
    job->seconds = h3_dit_stream_now() - started;
    return job->ok;
}

int h3_dit_read_attention_layer(h3_dit_attention_job *job) {
    if (job->dit->comfy_direct) return read_comfy_layer(job);
    if (job->dit->gguf_int8) return read_gguf_int8_layer(job);
    h3_dit_attention_slot *slot = &job->dit->attention_slots[job->slot];
    const char *path = job->dit->attention_cache_path;
    h3_attention_cache_offsets off;
    attention_cache_offsets(job->layer, &off);
    double started = h3_dit_stream_now();
    job->ok =
        h3_gpu_tensor_stream_file_i8(slot->qkv_int8, path, off.qkv_int8,
                                     (size_t)INNER * 3 * HIDDEN,
                                     job->error, sizeof(job->error)) &&
        h3_gpu_tensor_stream_file_f32(slot->qkv_scales, path, off.qkv_scales,
                                      INNER * 3,
                                      job->error, sizeof(job->error)) &&
        h3_gpu_tensor_stream_file_i8(slot->out_int8, path, off.out_int8,
                                     (size_t)HIDDEN * INNER,
                                     job->error, sizeof(job->error)) &&
        h3_gpu_tensor_stream_file_f32(slot->out_scales, path, off.out_scales,
                                      HIDDEN,
                                      job->error, sizeof(job->error));
    uint64_t bytes = job->ok ?
        (uint64_t)INNER * 3 * HIDDEN + (uint64_t)INNER * 3 * sizeof(float) +
        (uint64_t)HIDDEN * INNER + (uint64_t)HIDDEN * sizeof(float) : 0;
    if (job->ok && job->dit->mlp_stream) {
        job->ok =
            h3_gpu_tensor_stream_file_i8(slot->fc1_int8, path, off.fc1_int8,
                                         (size_t)FFN * 2 * HIDDEN,
                                         job->error, sizeof(job->error)) &&
            h3_gpu_tensor_stream_file_f32(slot->fc1_scales, path,
                                          off.fc1_scales, FFN * 2,
                                          job->error, sizeof(job->error)) &&
            h3_gpu_tensor_stream_file_i8(slot->fc2_int8, path, off.fc2_int8,
                                         (size_t)HIDDEN * FFN,
                                         job->error, sizeof(job->error)) &&
            h3_gpu_tensor_stream_file_f32(slot->fc2_scales, path,
                                          off.fc2_scales, HIDDEN,
                                          job->error, sizeof(job->error));
        if (job->ok)
            bytes += (uint64_t)FFN * 2 * HIDDEN +
                (uint64_t)FFN * 2 * sizeof(float) +
                (uint64_t)HIDDEN * FFN + (uint64_t)HIDDEN * sizeof(float);
    }
    job->bytes = job->ok ? bytes : 0;
    job->seconds = h3_dit_stream_now() - started;
    return job->ok;
}

void *h3_dit_read_attention_layer_thread(void *opaque) {
    h3_dit_read_attention_layer(opaque);
    return NULL;
}

int h3_dit_quantize_block_mlp(h3_dit *dit, h3_dit_block *block,
                              char *error, size_t error_size) {
    block->fc1_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)FFN * 2 * HIDDEN);
    block->fc1_scales = h3_gpu_tensor_new_f32(dit->gpu, FFN * 2);
    block->fc2_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)HIDDEN * FFN);
    block->fc2_scales = h3_gpu_tensor_new_f32(dit->gpu, HIDDEN);
    int ok = block->fc1_int8 && block->fc1_scales &&
             block->fc2_int8 && block->fc2_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->fc1_int8, block->fc1_scales, block->fc1,
                 FFN * 2, HIDDEN) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->fc2_int8, block->fc2_scales, block->fc2,
                 HIDDEN, FFN) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        h3_dit_fail(error, error_size, "cannot quantize DiT MLP weights: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_mlp) {
        h3_dit_free_tensor(&block->fc1);
        h3_dit_free_tensor(&block->fc2);
    }
    return 1;
}

int h3_dit_quantize_block_qkv(h3_dit *dit, h3_dit_block *block,
                              char *error, size_t error_size) {
    block->qkv_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)INNER * 3 * HIDDEN);
    block->qkv_scales = h3_gpu_tensor_new_f32(dit->gpu, INNER * 3);
    int ok = block->qkv_int8 && block->qkv_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->qkv_int8, block->qkv_scales, block->qkv,
                 INNER * 3, HIDDEN) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        h3_dit_fail(error, error_size, "cannot quantize DiT QKV weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_qkv) h3_dit_free_tensor(&block->qkv);
    return 1;
}

int h3_dit_quantize_block_attention_out(h3_dit *dit, h3_dit_block *block,
                                        char *error, size_t error_size) {
    block->out_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)HIDDEN * INNER);
    block->out_scales = h3_gpu_tensor_new_f32(dit->gpu, HIDDEN);
    int ok = block->out_int8 && block->out_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->out_int8, block->out_scales, block->out,
                 HIDDEN, INNER) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        h3_dit_fail(error, error_size,
             "cannot quantize DiT attention-output weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_attention_out) h3_dit_free_tensor(&block->out);
    return 1;
}
