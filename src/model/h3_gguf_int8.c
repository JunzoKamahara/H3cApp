/* int8 DiT weights straight from a GGUF checkpoint - see h3_gguf_int8.h. */
#include "h3_gguf_int8.h"

#include <stdarg.h>
#include <stdio.h>

enum { HIDDEN = 5376, INNER = 56 * 128, FFN = 14336 };

static const struct {
    const char *name;
    uint32_t rows, columns;
} projections[H3_GGUF_INT8_MATRICES] = {
    [H3_GGUF_INT8_QKV] = {"attn.qkv_proj.weight", INNER * 3, HIDDEN},
    [H3_GGUF_INT8_OUT] = {"attn.out_proj.weight", HIDDEN, INNER},
    [H3_GGUF_INT8_FC1] = {"mlp.fc1.weight", FFN * 2, HIDDEN},
    [H3_GGUF_INT8_FC2] = {"mlp.fc2.weight", HIDDEN, FFN},
};

static int fail(char *error, size_t error_size, const char *format, ...) {
    if (error && error_size) {
        va_list arguments;
        va_start(arguments, format);
        vsnprintf(error, error_size, format, arguments);
        va_end(arguments);
    }
    return 0;
}

const char *h3_gguf_int8_name(unsigned projection) {
    return projection < H3_GGUF_INT8_MATRICES ? projections[projection].name : "?";
}

void h3_gguf_int8_shape(unsigned projection, uint32_t *rows, uint32_t *columns) {
    int known = projection < H3_GGUF_INT8_MATRICES;
    if (rows) *rows = known ? projections[projection].rows : 0;
    if (columns) *columns = known ? projections[projection].columns : 0;
}

int h3_gguf_int8_describe(const h3_weight_store *store, unsigned block,
                          unsigned projection, h3_gguf_int8_matrix *matrix,
                          char *error, size_t error_size) {
    if (!store || !matrix || projection >= H3_GGUF_INT8_MATRICES)
        return fail(error, error_size, "invalid GGUF int8 weight request");
    char name[96];
    snprintf(name, sizeof(name), "blocks.%u.%s", block,
             projections[projection].name);
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor || !header)
        return fail(error, error_size, "weight is absent: %s", name);
    uint32_t rows = projections[projection].rows;
    uint32_t columns = projections[projection].columns;
    if (tensor->ndim != 2 || tensor->shape[0] != rows ||
        tensor->shape[1] != columns)
        return fail(error, error_size, "%s is not %u x %u", name, rows, columns);
    h3_quant_type quant = (h3_quant_type)tensor->quant;
    uint32_t per_block = h3_quant_block_elements(quant);
    if (per_block <= 1)
        return fail(error, error_size,
                    "%s is not in a block-quantized GGUF format (%s)", name,
                    h3_quant_name(quant));
    uint64_t bytes = h3_quant_bytes(quant, (uint64_t)rows * columns);
    if (columns % per_block || !bytes ||
        bytes != tensor->data_end - tensor->data_begin)
        return fail(error, error_size, "%s: its %s payload does not match its shape",
                    name, h3_quant_name(quant));
    if (h3_weight_halves_swapped(name, tensor))
        return fail(error, error_size, "%s keeps its halves in diffusers' order",
                    name);
    *matrix = (h3_gguf_int8_matrix){
        .path = header->path, .file_offset = tensor->file_offset,
        .bytes = bytes, .quant = quant, .rows = rows, .columns = columns,
    };
    if (projection == H3_GGUF_INT8_QKV)
        h3_weight_qkv_reorder(store, name, tensor, &matrix->qkv_inner,
                              &matrix->qkv_head_dim);
    return 1;
}

int h3_gguf_int8_read(const h3_gguf_int8_matrix *matrix, h3_gpu_tensor *raw,
                      char *error, size_t error_size) {
    if (!matrix || !matrix->path || matrix->bytes > SIZE_MAX)
        return fail(error, error_size, "invalid GGUF int8 weight read");
    return h3_gpu_tensor_stream_file_prefix_i8(
        raw, matrix->path, matrix->file_offset, (size_t)matrix->bytes, error,
        error_size);
}

int h3_gguf_int8_encode_decode(h3_gpu *gpu, const h3_gguf_int8_matrix *matrix,
                               const h3_gpu_tensor *raw, h3_gpu_tensor *work) {
    if (!gpu || !matrix) return 0;
    uint32_t per_block = h3_quant_block_elements(matrix->quant);
    if (!per_block) return 0;
    uint64_t blocks = (uint64_t)matrix->rows * matrix->columns / per_block;
    if (blocks > UINT32_MAX) return 0;
    return h3_gpu_dequantize(gpu, work, raw, (uint32_t)matrix->quant,
                             (uint32_t)blocks, per_block,
                             h3_quant_block_bytes(matrix->quant),
                             matrix->columns, matrix->qkv_inner,
                             matrix->qkv_head_dim);
}

int h3_gguf_int8_encode(h3_gpu *gpu, const h3_gguf_int8_matrix *matrix,
                        const h3_gpu_tensor *raw, h3_gpu_tensor *work,
                        h3_gpu_tensor *int8, h3_gpu_tensor *scales) {
    return h3_gguf_int8_encode_decode(gpu, matrix, raw, work) &&
           h3_gpu_quantize_weight_int8(gpu, int8, scales, work, matrix->rows,
                                       matrix->columns);
}

int h3_gguf_int8_encode_maxima(h3_gpu *gpu, const h3_gguf_int8_matrix *matrix,
                               const h3_gpu_tensor *raw, h3_gpu_tensor *work,
                               h3_gpu_tensor *int8, h3_gpu_tensor *scales,
                               h3_gpu_tensor *maxima) {
    return h3_gguf_int8_encode_decode(gpu, matrix, raw, work) &&
           h3_gpu_quantize_weight_int8_maxima(gpu, int8, scales, maxima, work,
                                              matrix->rows, matrix->columns);
}

int h3_gguf_int8_fusable(const h3_gguf_int8_matrix *matrix) {
    return matrix && (matrix->quant == H3_QUANT_Q4_K ||
                      matrix->quant == H3_QUANT_Q8_0);
}

int h3_gguf_int8_encode_fused(h3_gpu *gpu, const h3_gguf_int8_matrix *matrix,
                              const h3_gpu_tensor *raw,
                              const h3_gpu_tensor *maxima,
                              h3_gpu_tensor *int8, h3_gpu_tensor *scales) {
    if (!gpu || !h3_gguf_int8_fusable(matrix)) return 0;
    uint32_t per_block = h3_quant_block_elements(matrix->quant);
    uint64_t blocks = (uint64_t)matrix->rows * matrix->columns / per_block;
    if (blocks > UINT32_MAX) return 0;
    return h3_gpu_gguf_int8_fused(gpu, int8, scales, raw, maxima,
                                  (uint32_t)matrix->quant, (uint32_t)blocks,
                                  per_block,
                                  h3_quant_block_bytes(matrix->quant),
                                  matrix->columns, matrix->qkv_inner,
                                  matrix->qkv_head_dim);
}
