#ifndef H3_GGUF_INT8_H
#define H3_GGUF_INT8_H

/* Per-row int8 weights made from a GGUF checkpoint's own bytes on the GPU,
 * without an attention cache file: raw blocks -> BF16 work area -> int8
 * values and one F32 scale per row. The two passes are the ones the cache
 * is built with (h3_gpu_dequantize, then h3_gpu_quantize_weight_int8), so
 * the values are the cache's, bit for bit.
 *
 * Covers the four dense projections of a plain 50-block video checkpoint
 * stored in a block-quantized ggml format. Not connected to generation. */

#include "h3_gpu.h"
#include "h3_quant.h"
#include "h3_weights.h"

#include <stddef.h>
#include <stdint.h>

/* In the attention cache's order. */
typedef enum {
    H3_GGUF_INT8_QKV,
    H3_GGUF_INT8_OUT,
    H3_GGUF_INT8_FC1,
    H3_GGUF_INT8_FC2,
    H3_GGUF_INT8_MATRICES
} h3_gguf_int8_projection;

typedef struct {
    const char *path;        /* the weight store's */
    uint64_t file_offset;
    uint64_t bytes;          /* raw payload */
    h3_quant_type quant;
    uint32_t rows, columns;
    uint32_t qkv_inner, qkv_head_dim;   /* 0: rows already in engine order */
} h3_gguf_int8_matrix;

const char *h3_gguf_int8_name(unsigned projection);
void h3_gguf_int8_shape(unsigned projection, uint32_t *rows, uint32_t *columns);

/* Finds blocks.<block>'s projection and checks that this path can convert
 * it: a 2-D tensor of the expected shape in a block-quantized format whose
 * rows are whole blocks. Refuses anything else, saying why. */
int h3_gguf_int8_describe(const h3_weight_store *store, unsigned block,
                          unsigned projection, h3_gguf_int8_matrix *matrix,
                          char *error, size_t error_size);

/* Reads the raw payload into the start of `raw` (I8, at least
 * matrix->bytes), past the file cache as SSD streaming does. */
int h3_gguf_int8_read(const h3_gguf_int8_matrix *matrix, h3_gpu_tensor *raw,
                      char *error, size_t error_size);

/* Encodes both passes into the open command. `work` is a BF16 tensor of at
 * least rows x columns values and may be the same for every matrix of a
 * command: Metal orders one matrix's decode after the previous matrix's
 * quantization because both name the same buffer. Pass that one tensor
 * itself, never per-matrix aliases of it - an alias is a buffer of its own
 * and is not ordered against the others (h3_gpu_tensor_alias_bf16). */
int h3_gguf_int8_encode(h3_gpu *gpu, const h3_gguf_int8_matrix *matrix,
                        const h3_gpu_tensor *raw, h3_gpu_tensor *work,
                        h3_gpu_tensor *int8, h3_gpu_tensor *scales);
/* h3_gguf_int8_encode that also keeps each row's clipped largest |value|
 * (F32, matrix->rows of them) for h3_gguf_int8_encode_fused. */
int h3_gguf_int8_encode_maxima(h3_gpu *gpu, const h3_gguf_int8_matrix *matrix,
                               const h3_gpu_tensor *raw, h3_gpu_tensor *work,
                               h3_gpu_tensor *int8, h3_gpu_tensor *scales,
                               h3_gpu_tensor *maxima);
/* The same int8 values and scales in one pass from the raw blocks and the
 * maxima an h3_gguf_int8_encode_maxima of this matrix kept: no work area.
 * Q4_K and Q8_0 only (h3_gguf_int8_fusable). */
int h3_gguf_int8_fusable(const h3_gguf_int8_matrix *matrix);
int h3_gguf_int8_encode_fused(h3_gpu *gpu, const h3_gguf_int8_matrix *matrix,
                              const h3_gpu_tensor *raw,
                              const h3_gpu_tensor *maxima,
                              h3_gpu_tensor *int8, h3_gpu_tensor *scales);
/* The first pass alone (measuring, and checking the BF16 values). */
int h3_gguf_int8_encode_decode(h3_gpu *gpu, const h3_gguf_int8_matrix *matrix,
                               const h3_gpu_tensor *raw, h3_gpu_tensor *work);

#endif
