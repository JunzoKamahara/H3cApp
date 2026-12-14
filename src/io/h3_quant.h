#ifndef H3_QUANT_H
#define H3_QUANT_H

/* Block-quantized weight formats from GGUF files (ggml's layouts) and
 * MLX's affine group quantization, with plain-C reference dequantizers.
 * The engine never computes on these formats directly: it expands a tensor
 * (or a streamed block) to BF16/F32 on the GPU and runs its usual kernels,
 * so these references are what the GPU kernels are tested against.
 *
 * Every ggml type stores consecutive blocks of block_elements values along
 * a row; a row of n values (n a multiple of block_elements) takes
 * n / block_elements * block_bytes bytes. */

#include <stddef.h>
#include <stdint.h>

typedef enum {
    H3_QUANT_NONE = 0,
    H3_QUANT_F32,
    H3_QUANT_F16,
    H3_QUANT_BF16,
    H3_QUANT_Q4_0,
    H3_QUANT_Q4_1,
    H3_QUANT_Q5_0,
    H3_QUANT_Q5_1,
    H3_QUANT_Q8_0,
    H3_QUANT_Q2_K,
    H3_QUANT_Q3_K,
    H3_QUANT_Q4_K,
    H3_QUANT_Q5_K,
    H3_QUANT_Q6_K,
} h3_quant_type;

/* ggml's type id (GGUF tensor info) to h3_quant_type; H3_QUANT_NONE for
 * types the engine does not read (IQ*, TQ*, MXFP4, ...). */
h3_quant_type h3_quant_from_ggml(uint32_t ggml_type);
const char *h3_quant_name(h3_quant_type type);
/* Values per block and bytes per block (1 and the element size for the
 * float types); 0 for H3_QUANT_NONE. */
uint32_t h3_quant_block_elements(h3_quant_type type);
uint32_t h3_quant_block_bytes(h3_quant_type type);
/* Bytes for count values, or 0 when count is not a whole number of blocks. */
uint64_t h3_quant_bytes(h3_quant_type type, uint64_t count);

/* Expands count values (a whole number of blocks) to F32. Returns 0 for an
 * unsupported type or a partial block. */
int h3_quant_dequantize(h3_quant_type type, const void *source, uint64_t count,
                        float *out);

/* Same, straight to BF16 (round to nearest even), block by block - no
 * F32 copy of the whole tensor. */
int h3_quant_dequantize_bf16(h3_quant_type type, const void *source,
                             uint64_t count, uint16_t *out);

/* MLX affine quantization: `bits` (2, 3, 4, 5, 6 or 8) packed
 * little-endian into uint32 words along each row, and per group of
 * group_size values a BF16 scale and bias: value = q * scale + bias. Expands
 * one row of `columns` values. */
int h3_mlx_dequantize_row(const uint32_t *packed, const uint16_t *scales,
                          const uint16_t *biases, uint32_t columns,
                          uint32_t bits, uint32_t group_size, float *out);

/* ComfyUI's quantized linear weights ("comfy_quant" format int8_*): int8
 * values times an F32 scale (one per row, or one for the tensor). With
 * ConvRot ("convrot": true) every run of `group` columns of the weight was
 * multiplied by the regular Hadamard matrix H_group before quantizing, and
 * ComfyUI rotates the layer's input the same way at run time. H_group is
 * the Kronecker power of
 *   H4 = 1/2 [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],
 * symmetric and its own inverse, so the same transform undoes it: the
 * engine restores the plain weight once at load and runs its usual
 * kernels.
 *
 * Rotates `count` values in place, group by group. Returns 0 unless group
 * is a power of 4 (4..4096) that divides count. */
int h3_convrot_rotate(float *values, uint32_t count, uint32_t group);
/* Reads a layer's "comfy_quant" JSON, e.g.
 *   {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}
 * Sets *group to the ConvRot group size (0 without ConvRot); returns 0 for
 * JSON that is not an int8 format this reads. */
int h3_comfy_quant_parse(const char *json, uint32_t *group);
/* Some converters write no <layer>.comfy_quant tensors and keep the same
 * records in the file's "_quantization_metadata" (a JSON string):
 *   {"format_version": ..., "layers": {"blocks.0.attn.qkv_proj":
 *    {"format": "int8_tensorwise", "convrot": true, ...}, ...}}
 * Copies the object of `layer` (its weight's name without ".weight") into
 * out, NUL-terminated; returns 0 when there is none or it does not fit. */
int h3_comfy_quant_from_metadata(const char *metadata, const char *layer,
                                 char *out, size_t out_size);
/* One row: the int8 values un-rotated (when group != 0), then times the
 * scale - in that order, so the multiply is the only rounding. */
int h3_comfy_int8_dequantize_row(const int8_t *source, float scale,
                                 uint32_t columns, uint32_t group, float *out);

float h3_half_to_float(uint16_t half);
/* IEEE half from float, round to nearest even; out-of-range values become
 * infinities, NaN stays NaN. */
uint16_t h3_float_to_half(float value);

#endif
