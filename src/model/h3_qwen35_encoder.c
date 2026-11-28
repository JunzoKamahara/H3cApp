#define ACCELERATE_NEW_LAPACK
#include "h3_qwen35_encoder.h"

#include "h3_gpu.h"
#include "h3_json.h"
#include "h3_quant.h"
#include "h3_safetensors.h"
#include "h3_text_projection.h"
#include "h3_tokenizer.h"
#include "h3_vision_encoder.h"
#include "h3_weights.h"

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* The mixers spread their loops over the cores with dispatch_apply. */
#pragma clang diagnostic ignored "-Wnullability-extension"

/* Written from the published model (config.json, the weights' names and
 * shapes) and transformers' Qwen3.5 (Apache-2.0) as the reference for the
 * arithmetic: Qwen3_5GatedDeltaNet, Qwen3_5Attention, Qwen3_5RMSNorm(Gated).
 * The operation boundaries where the reference rounds to BF16 are kept.
 *
 * Per layer the large products run on the GPU (h3_gpu_linear_bf16); the
 * token mixers - the gated delta rule with its short convolution, and the
 * gated attention - run on the host in F32 with Accelerate. A prompt is a
 * few hundred tokens, so they are small next to the products. */

enum {
    Q35_MAX_LAYERS = 128,
    Q35_MAX_WIDTH = 16384,
    Q35_MAX_TOKENS = 8192
};

static const char *const PREFIX = "model.language_model.";

typedef struct {
    uint32_t vocab, hidden, layers, intermediate;
    uint32_t heads, kv_heads, head_dim, rope_dims;
    uint32_t linear_key_heads, linear_value_heads;
    uint32_t linear_key_dim, linear_value_dim, conv_kernel;
    float rope_theta, epsilon;
    /* An MLX conversion (mlx-lm's sanitize) stores the RMSNorm scales as
     * 1 + w and the short convolution channels-last, [C, K, 1]; the
     * release stores w and [C, 1, K]. The layout tells them apart. */
    int norms_hold_one;
    /* The tokens around a picture's rows, and the one its rows replace. */
    uint32_t vision_start, vision_end, image_pad;
    /* Rotary frequencies per axis of a multimodal position (T, H, W). */
    uint32_t mrope[3];
    uint8_t linear[Q35_MAX_LAYERS]; /* 1: Gated DeltaNet, 0: attention */
} q35_shape;

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static float bf16_value(uint16_t bits) {
    uint32_t wide = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &wide, sizeof(value));
    return value;
}

static uint16_t bf16_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x7fffffu))
        return (uint16_t)((bits >> 16) | 0x40u);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

static float round_bf16(float value) { return bf16_value(bf16_bits(value)); }

/* ---- config.json ---------------------------------------------------- */

typedef struct {
    double hidden_size, num_hidden_layers, intermediate_size, vocab_size;
    double num_attention_heads, num_key_value_heads, head_dim;
    double linear_num_key_heads, linear_num_value_heads;
    double linear_key_head_dim, linear_value_head_dim, linear_conv_kernel_dim;
    double rms_norm_eps, rope_theta, partial_rotary_factor;
    double vision_start_token_id, vision_end_token_id, image_token_id;
    int mrope_section[3];
    int mrope_count;
    int attn_output_gate;
    int layer_types[Q35_MAX_LAYERS];
    int layer_type_count;
} q35_config;

static int json_number(h3_json_cursor *cursor, double *value) {
    h3_json_ws(cursor);
    char *end = NULL;
    errno = 0;
    double parsed = strtod(cursor->at, &end);
    if (end == cursor->at || errno || end > cursor->end)
        return h3_json_fail(cursor, "expected a number");
    cursor->at = end;
    *value = parsed;
    return 1;
}

static int json_bool(h3_json_cursor *cursor, int *value) {
    h3_json_ws(cursor);
    size_t left = (size_t)(cursor->end - cursor->at);
    if (left >= 4 && !strncmp(cursor->at, "true", 4)) {
        cursor->at += 4;
        *value = 1;
        return 1;
    }
    if (left >= 5 && !strncmp(cursor->at, "false", 5)) {
        cursor->at += 5;
        *value = 0;
        return 1;
    }
    return h3_json_fail(cursor, "expected true or false");
}

static int read_config_object(h3_json_cursor *cursor, q35_config *config,
                              int text_level);

static int read_config_value(h3_json_cursor *cursor, const char *key,
                             q35_config *config, int text_level) {
    struct { const char *name; double *slot; } numbers[] = {
        {"hidden_size", &config->hidden_size},
        {"num_hidden_layers", &config->num_hidden_layers},
        {"intermediate_size", &config->intermediate_size},
        {"vocab_size", &config->vocab_size},
        {"num_attention_heads", &config->num_attention_heads},
        {"num_key_value_heads", &config->num_key_value_heads},
        {"head_dim", &config->head_dim},
        {"linear_num_key_heads", &config->linear_num_key_heads},
        {"linear_num_value_heads", &config->linear_num_value_heads},
        {"linear_key_head_dim", &config->linear_key_head_dim},
        {"linear_value_head_dim", &config->linear_value_head_dim},
        {"linear_conv_kernel_dim", &config->linear_conv_kernel_dim},
        {"rms_norm_eps", &config->rms_norm_eps},
        {"rope_theta", &config->rope_theta},
        {"partial_rotary_factor", &config->partial_rotary_factor},
    };
    struct { const char *name; double *slot; } top[] = {
        {"vision_start_token_id", &config->vision_start_token_id},
        {"vision_end_token_id", &config->vision_end_token_id},
        {"image_token_id", &config->image_token_id},
    };
    for (size_t index = 0; index < sizeof(top) / sizeof(*top); index++)
        if (!strcmp(key, top[index].name))
            return json_number(cursor, top[index].slot);
    if (!text_level && strcmp(key, "text_config")) return h3_json_skip(cursor);
    if (!strcmp(key, "mrope_section")) {
        /* [T, H, W]: how the rotary frequencies are shared out among the
         * three axes of a multimodal position. */
        if (!h3_json_take(cursor, '[')) return 0;
        config->mrope_count = 0;
        while (h3_json_peek(cursor) != ']') {
            int value = 0;
            if (!h3_json_int(cursor, &value)) return 0;
            if (config->mrope_count < 3)
                config->mrope_section[config->mrope_count] = value;
            config->mrope_count++;
            if (h3_json_peek(cursor) == ',') h3_json_take(cursor, ',');
        }
        return h3_json_take(cursor, ']');
    }
    if (!strcmp(key, "text_config") || !strcmp(key, "rope_parameters")) {
        if (h3_json_peek(cursor) != '{') return h3_json_skip(cursor);
        return read_config_object(cursor, config, 1);
    }
    for (size_t index = 0; index < sizeof(numbers) / sizeof(*numbers);
         index++)
        if (!strcmp(key, numbers[index].name)) {
            if (h3_json_peek(cursor) == 'n') return h3_json_skip(cursor);
            return json_number(cursor, numbers[index].slot);
        }
    if (!strcmp(key, "attn_output_gate"))
        return json_bool(cursor, &config->attn_output_gate);
    if (!strcmp(key, "layer_types")) {
        if (!h3_json_take(cursor, '[')) return 0;
        config->layer_type_count = 0;
        if (h3_json_peek(cursor) == ']') return h3_json_take(cursor, ']');
        for (;;) {
            char *kind = h3_json_string(cursor);
            if (!kind) return 0;
            if (config->layer_type_count >= Q35_MAX_LAYERS) {
                free(kind);
                return h3_json_fail(cursor, "too many layer types");
            }
            config->layer_types[config->layer_type_count++] =
                !strcmp(kind, "linear_attention") ? 1 :
                !strcmp(kind, "full_attention") ? 0 : -1;
            free(kind);
            if (h3_json_peek(cursor) == ',') {
                h3_json_take(cursor, ',');
                continue;
            }
            return h3_json_take(cursor, ']');
        }
    }
    return h3_json_skip(cursor);
}

static int read_config_object(h3_json_cursor *cursor, q35_config *config,
                              int text_level) {
    if (!h3_json_take(cursor, '{')) return 0;
    if (h3_json_peek(cursor) == '}') return h3_json_take(cursor, '}');
    for (;;) {
        char *key = h3_json_string(cursor);
        if (!key) return 0;
        int ok = h3_json_take(cursor, ':') &&
                 read_config_value(cursor, key, config, text_level);
        free(key);
        if (!ok) return 0;
        if (h3_json_peek(cursor) == ',') {
            h3_json_take(cursor, ',');
            continue;
        }
        return h3_json_take(cursor, '}');
    }
}

static int read_config(const char *directory, q35_config *config,
                       char *error, size_t error_size) {
    memset(config, 0, sizeof(*config));
    config->attn_output_gate = -1;
    config->partial_rotary_factor = 1.0;
    char *path = NULL;
    if (asprintf(&path, "%s/config.json", directory) < 0) {
        fail(error, error_size, "out of memory");
        return 0;
    }
    FILE *file = fopen(path, "rb");
    free(path);
    if (!file) {
        fail(error, error_size, "the Qwen3.5 folder has no config.json");
        return 0;
    }
    char *text = NULL;
    long size = fseek(file, 0, SEEK_END) == 0 ? ftell(file) : -1;
    if (size > 0 && size < 4 * 1024 * 1024 && fseek(file, 0, SEEK_SET) == 0 &&
        (text = malloc((size_t)size + 1)) != NULL &&
        fread(text, 1, (size_t)size, file) == (size_t)size)
        text[size] = '\0';
    else {
        free(text);
        text = NULL;
    }
    fclose(file);
    if (!text) {
        fail(error, error_size, "cannot read the Qwen3.5 config.json");
        return 0;
    }
    char detail[256] = "";
    h3_json_cursor cursor = {text, text + size, detail, sizeof(detail), 0};
    /* A text model's config.json has the sizes at the top; a multimodal
     * one under text_config. */
    int text_level = strstr(text, "\"text_config\"") == NULL;
    int ok = read_config_object(&cursor, config, text_level);
    free(text);
    if (!ok) {
        fail(error, error_size, "the Qwen3.5 config.json is malformed: %s",
             detail);
        return 0;
    }
    return 1;
}

static int whole(double value, uint32_t minimum, uint32_t maximum,
                 uint32_t *out) {
    if (!(value >= minimum && value <= maximum) || value != floor(value))
        return 0;
    *out = (uint32_t)value;
    return 1;
}

/* ---- weights -------------------------------------------------------- */

typedef struct {
    h3_st_header header;
    float scale;           /* strength * alpha / rank */
    int open;
} q35_lora;

typedef struct {
    const h3_weight_store *store;
    q35_lora *lora;
    char *error;
    size_t error_size;
} q35_reader;

static const h3_st_tensor *find(const q35_reader *reader, const char *name,
                                const h3_st_header **header) {
    char full[256];
    snprintf(full, sizeof(full), "%s%s", PREFIX, name);
    return h3_weight_find(reader->store, full, header);
}

/* Reads `count` values of a tensor's payload range into F32. */
static int read_span(const h3_st_header *header, const h3_st_tensor *tensor,
                     uint64_t begin, size_t count, void *raw,
                     size_t element_size) {
    int file = open(header->path, O_RDONLY);
    if (file < 0) return 0;
    size_t bytes = count * element_size;
    off_t offset = (off_t)(tensor->file_offset + begin * element_size);
    size_t done = 0;
    while (done < bytes) {
        ssize_t got = pread(file, (char *)raw + done, bytes - done,
                            offset + (off_t)done);
        if (got <= 0) break;
        done += (size_t)got;
    }
    close(file);
    return done == bytes;
}

/* A plain tensor (BF16, F16 or F32) as F32. */
static int plain_to_f32(const h3_st_header *header, const h3_st_tensor *tensor,
                        uint64_t begin, size_t count, float *out) {
    size_t size = h3_dtype_size(tensor->dtype);
    if (tensor->quant || (tensor->dtype != H3_DTYPE_BF16 &&
                          tensor->dtype != H3_DTYPE_F16 &&
                          tensor->dtype != H3_DTYPE_F32)) return 0;
    void *raw = malloc(count * size);
    int ok = raw && read_span(header, tensor, begin, count, raw, size);
    for (size_t index = 0; ok && index < count; index++) {
        if (tensor->dtype == H3_DTYPE_F32)
            out[index] = ((const float *)raw)[index];
        else if (tensor->dtype == H3_DTYPE_BF16)
            out[index] = bf16_value(((const uint16_t *)raw)[index]);
        else
            out[index] = h3_half_to_float(((const uint16_t *)raw)[index]);
    }
    free(raw);
    return ok;
}

/* Rows [row_begin, row_begin + row_count) of a matrix [rows, columns] as
 * F32: plain, or MLX's affine quantization (a U32 `weight` with `scales`
 * and `biases` beside it). */
static int read_rows_f32(const q35_reader *reader, const char *name,
                         uint64_t rows, uint64_t columns, uint64_t row_begin,
                         uint64_t row_count, float *out) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = find(reader, name, &header);
    if (!tensor) {
        fail(reader->error, reader->error_size, "the Qwen3.5 weights lack %s",
             name);
        return 0;
    }
    if (tensor->dtype == H3_DTYPE_U32 && !tensor->quant) {
        size_t length = strlen(name);
        if (length < 7 || strcmp(name + length - 7, ".weight")) goto shape;
        char base[256], scales_name[256], biases_name[256];
        snprintf(base, sizeof(base), "%.*s", (int)(length - 7), name);
        snprintf(scales_name, sizeof(scales_name), "%s.scales", base);
        snprintf(biases_name, sizeof(biases_name), "%s.biases", base);
        const h3_st_header *scales_header = NULL, *biases_header = NULL;
        const h3_st_tensor *scales = find(reader, scales_name, &scales_header);
        const h3_st_tensor *biases = find(reader, biases_name, &biases_header);
        if (!scales || !biases || tensor->ndim != 2 || scales->ndim != 2 ||
            biases->ndim != 2 || tensor->shape[0] != rows ||
            scales->shape[0] != rows || biases->shape[0] != rows ||
            scales->shape[1] != biases->shape[1] || !scales->shape[1] ||
            columns % scales->shape[1] ||
            (tensor->shape[1] * 32) % columns ||
            scales->dtype != H3_DTYPE_BF16 || biases->dtype != H3_DTYPE_BF16)
            goto shape;
        uint32_t bits = (uint32_t)(tensor->shape[1] * 32 / columns);
        uint32_t group = (uint32_t)(columns / scales->shape[1]);
        uint64_t packed = tensor->shape[1], groups = scales->shape[1];
        uint32_t *words = malloc((size_t)(row_count * packed) * 4);
        uint16_t *scale = malloc((size_t)(row_count * groups) * 2);
        uint16_t *bias = malloc((size_t)(row_count * groups) * 2);
        int ok = words && scale && bias &&
            read_span(header, tensor, row_begin * packed,
                      (size_t)(row_count * packed), words, 4) &&
            read_span(scales_header, scales, row_begin * groups,
                      (size_t)(row_count * groups), scale, 2) &&
            read_span(biases_header, biases, row_begin * groups,
                      (size_t)(row_count * groups), bias, 2);
        for (uint64_t row = 0; ok && row < row_count; row++)
            ok = h3_mlx_dequantize_row(words + row * packed,
                                       scale + row * groups,
                                       bias + row * groups, (uint32_t)columns,
                                       bits, group, out + row * columns);
        free(words);
        free(scale);
        free(bias);
        if (!ok)
            fail(reader->error, reader->error_size, "cannot read %s (MLX "
                 "%u-bit)", name, bits);
        return ok;
    }
    if (tensor->quant) {
        fail(reader->error, reader->error_size, "%s is quantized in a GGUF "
             "form, which the Qwen3.5 encoder does not read yet", name);
        return 0;
    }
    if (h3_st_tensor_elements(tensor) != rows * columns) goto shape;
    if (!plain_to_f32(header, tensor, row_begin * columns,
                      (size_t)(row_count * columns), out)) {
        fail(reader->error, reader->error_size, "cannot read %s", name);
        return 0;
    }
    return 1;
shape:
    fail(reader->error, reader->error_size, "the Qwen3.5 weight %s is not "
         "of the shape [%llu, %llu] the config gives", name,
         (unsigned long long)rows, (unsigned long long)columns);
    return 0;
}

/* A vector (or a small tensor read flat) as F32. */
static int read_vector(const q35_reader *reader, const char *name,
                       size_t count, float *out) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = find(reader, name, &header);
    if (!tensor || h3_st_tensor_elements(tensor) != count ||
        !plain_to_f32(header, tensor, 0, count, out)) {
        fail(reader->error, reader->error_size, "the Qwen3.5 weights lack %s "
             "as %zu plain values", name, count);
        return 0;
    }
    return 1;
}

static int lora_open(q35_lora *lora, const char *path, float strength,
                     char *error, size_t error_size) {
    memset(lora, 0, sizeof(*lora));
    if (!h3_st_read_header(path, &lora->header, error, error_size)) return 0;
    lora->open = 1;
    /* One rank and one alpha for the file: metadata "rank" / "alpha" or the
     * first lora_A's rows. Each module's own .alpha wins (lora_module). */
    lora->scale = strength;
    return 1;
}

static void lora_close(q35_lora *lora) {
    if (lora->open) h3_st_free_header(&lora->header);
    memset(lora, 0, sizeof(*lora));
}

/* weight [rows, columns] F32 += scale * B @ A for the module `name`
 * (without ".weight"), when the LoRA has it. */
static int lora_add(const q35_reader *reader, const char *module,
                    uint64_t rows, uint64_t columns, float *weight) {
    q35_lora *lora = reader->lora;
    if (!lora || !lora->open || lora->scale == 0.0f) return 1;
    char name_a[256], name_b[256], name_alpha[256];
    /* A language layer's module is named from the language model on; a
     * full name (the vision tower's) is used as it is. */
    const char *prefix = strncmp(module, "model.", 6) ? PREFIX : "";
    snprintf(name_a, sizeof(name_a), "%s%s.lora_A", prefix, module);
    snprintf(name_b, sizeof(name_b), "%s%s.lora_B", prefix, module);
    snprintf(name_alpha, sizeof(name_alpha), "%s%s.alpha", prefix, module);
    const h3_st_tensor *a = h3_st_find(&lora->header, name_a);
    const h3_st_tensor *b = h3_st_find(&lora->header, name_b);
    if (!a && !b) return 1;
    if (!a || !b || a->ndim != 2 || b->ndim != 2 || a->shape[1] != columns ||
        b->shape[0] != rows || a->shape[0] != b->shape[1] || !a->shape[0] ||
        a->shape[0] > 4096) {
        fail(reader->error, reader->error_size, "the LoRA's %s does not fit "
             "the weight [%llu, %llu]", module, (unsigned long long)rows,
             (unsigned long long)columns);
        return 0;
    }
    uint64_t rank = a->shape[0];
    double alpha = (double)rank;
    const char *text = h3_st_metadata(&lora->header, "alpha");
    if (text) alpha = strtod(text, NULL);
    const h3_st_tensor *alpha_tensor = h3_st_find(&lora->header, name_alpha);
    if (alpha_tensor && h3_st_tensor_elements(alpha_tensor) == 1) {
        float value = 0;
        if (plain_to_f32(&lora->header, alpha_tensor, 0, 1, &value))
            alpha = value;
    }
    float scale = lora->scale * (float)(alpha / (double)rank);
    float *values_a = malloc((size_t)(rank * columns) * sizeof(float));
    float *values_b = malloc((size_t)(rows * rank) * sizeof(float));
    int ok = values_a && values_b &&
        plain_to_f32(&lora->header, a, 0, (size_t)(rank * columns), values_a) &&
        plain_to_f32(&lora->header, b, 0, (size_t)(rows * rank), values_b);
    if (ok)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rows,
                    (int)columns, (int)rank, scale, values_b, (int)rank,
                    values_a, (int)columns, 1.0f, weight, (int)columns);
    else
        fail(reader->error, reader->error_size, "cannot read the LoRA's %s",
             module);
    free(values_a);
    free(values_b);
    return ok;
}

/* A linear weight [rows, columns] with its LoRA added, as a GPU BF16
 * tensor: F32 on the host, rounded once. */
static h3_gpu_tensor *load_linear(const q35_reader *reader, h3_gpu *gpu,
                                  const char *module, uint64_t rows,
                                  uint64_t columns) {
    char name[256];
    snprintf(name, sizeof(name), "%s.weight", module);
    size_t count = (size_t)(rows * columns);
    float *values = malloc(count * sizeof(*values));
    uint16_t *bits = malloc(count * sizeof(*bits));
    h3_gpu_tensor *tensor = NULL;
    if (!values || !bits)
        fail(reader->error, reader->error_size, "out of memory reading %s",
             name);
    else if (read_rows_f32(reader, name, rows, columns, 0, rows, values) &&
             lora_add(reader, module, rows, columns, values)) {
        for (size_t index = 0; index < count; index++)
            bits[index] = bf16_bits(values[index]);
        tensor = h3_gpu_tensor_from_bf16(gpu, bits, count);
        if (!tensor)
            fail(reader->error, reader->error_size, "cannot place %s on the "
                 "GPU: %s", name, h3_gpu_error(gpu));
    }
    free(values);
    free(bits);
    return tensor;
}

/* A Qwen3.5 RMSNorm's scale, 1 + w, as an F32 GPU tensor. */
static h3_gpu_tensor *load_norm(const q35_reader *reader, h3_gpu *gpu,
                                const char *name, size_t width,
                                int holds_one) {
    float *values = malloc(width * sizeof(*values));
    h3_gpu_tensor *tensor = NULL;
    if (values && read_vector(reader, name, width, values)) {
        for (size_t index = 0; !holds_one && index < width; index++)
            values[index] += 1.0f;
        tensor = h3_gpu_tensor_from_f32(gpu, values, width);
        if (!tensor)
            fail(reader->error, reader->error_size, "cannot place %s on the "
                 "GPU", name);
    }
    free(values);
    return tensor;
}

/* ---- the shape ------------------------------------------------------ */

static int read_shape(const q35_reader *reader, const char *directory,
                      q35_shape *shape) {
    char *error = reader->error;
    size_t error_size = reader->error_size;
    memset(shape, 0, sizeof(*shape));
    q35_config config;
    if (!read_config(directory, &config, error, error_size)) return 0;
    if (!whole(config.hidden_size, 64, Q35_MAX_WIDTH, &shape->hidden) ||
        !whole(config.num_hidden_layers, 1, Q35_MAX_LAYERS, &shape->layers) ||
        !whole(config.intermediate_size, 1, 65536, &shape->intermediate) ||
        !whole(config.num_attention_heads, 1, 256, &shape->heads) ||
        !whole(config.num_key_value_heads, 1, 256, &shape->kv_heads) ||
        !whole(config.head_dim, 8, 1024, &shape->head_dim) ||
        !whole(config.linear_num_key_heads, 1, 256, &shape->linear_key_heads) ||
        !whole(config.linear_num_value_heads, 1, 256,
               &shape->linear_value_heads) ||
        !whole(config.linear_key_head_dim, 8, 1024, &shape->linear_key_dim) ||
        !whole(config.linear_value_head_dim, 8, 1024,
               &shape->linear_value_dim) ||
        !whole(config.linear_conv_kernel_dim, 1, 16, &shape->conv_kernel) ||
        !(config.rope_theta > 0) || !(config.rms_norm_eps > 0) ||
        !(config.partial_rotary_factor > 0 &&
          config.partial_rotary_factor <= 1) ||
        config.layer_type_count != (int)shape->layers ||
        shape->heads % shape->kv_heads ||
        shape->linear_value_heads % shape->linear_key_heads) {
        fail(error, error_size, "the Qwen3.5 config.json lacks a size this "
             "encoder needs or has one it does not support");
        return 0;
    }
    if (config.attn_output_gate == 0) {
        fail(error, error_size, "the Qwen3.5 config.json has attention without "
             "the output gate, which this encoder does not support");
        return 0;
    }
    double rope = config.partial_rotary_factor * shape->head_dim;
    if (rope != floor(rope) || (uint32_t)rope % 2 ||
        (uint32_t)rope > shape->head_dim) {
        fail(error, error_size, "the Qwen3.5 rotary part is not a whole even "
             "number of dimensions");
        return 0;
    }
    shape->rope_dims = (uint32_t)rope;
    shape->rope_theta = (float)config.rope_theta;
    shape->vision_start = (uint32_t)config.vision_start_token_id;
    shape->vision_end = (uint32_t)config.vision_end_token_id;
    shape->image_pad = (uint32_t)config.image_token_id;
    if (config.mrope_count == 3 &&
        (uint32_t)(config.mrope_section[0] + config.mrope_section[1] +
                   config.mrope_section[2]) == shape->rope_dims / 2) {
        for (int axis = 0; axis < 3; axis++)
            shape->mrope[axis] = (uint32_t)config.mrope_section[axis];
    } else {
        shape->mrope[0] = shape->rope_dims / 2;   /* text only: one axis */
    }
    shape->epsilon = (float)config.rms_norm_eps;
    const h3_st_tensor *embed = find(reader, "embed_tokens.weight", NULL);
    if (!embed || embed->ndim != 2) {
        fail(error, error_size, "the Qwen3.5 weights lack the token embedding");
        return 0;
    }
    shape->vocab = (uint32_t)embed->shape[0];
    int seen_linear = 0;
    for (uint32_t layer = 0; layer < shape->layers; layer++) {
        char name[160];
        snprintf(name, sizeof(name), "layers.%u.linear_attn.in_proj_qkv.weight",
                 layer);
        int linear = find(reader, name, NULL) != NULL;
        snprintf(name, sizeof(name), "layers.%u.self_attn.q_proj.weight",
                 layer);
        int attention = find(reader, name, NULL) != NULL;
        if (linear == attention || config.layer_types[layer] != linear) {
            fail(error, error_size, "the Qwen3.5 layer %u is not of the kind "
                 "config.json names", layer);
            return 0;
        }
        shape->linear[layer] = (uint8_t)linear;
        char conv[160];
        snprintf(conv, sizeof(conv), "layers.%u.linear_attn.conv1d.weight",
                 layer);
        const h3_st_tensor *weight = linear ? find(reader, conv, NULL) : NULL;
        if (!linear) continue;
        uint32_t channels = 2 * shape->linear_key_heads *
            shape->linear_key_dim + shape->linear_value_heads *
            shape->linear_value_dim;
        int release = weight && weight->ndim == 3 &&
            weight->shape[0] == channels && weight->shape[1] == 1 &&
            weight->shape[2] == shape->conv_kernel;
        int converted = weight && weight->ndim == 3 &&
            weight->shape[0] == channels &&
            weight->shape[1] == shape->conv_kernel && weight->shape[2] == 1 &&
            shape->conv_kernel != 1;
        if (!release && !converted) {
            fail(error, error_size, "the Qwen3.5 layer %u's convolution is "
                 "of neither the release's shape nor MLX's", layer);
            return 0;
        }
        if (seen_linear && converted != shape->norms_hold_one) {
            fail(error, error_size, "the Qwen3.5 layers mix the release's "
                 "convolution shape and MLX's");
            return 0;
        }
        shape->norms_hold_one = converted;
        seen_linear = 1;
    }
    return 1;
}

int h3_qwen35_is_model(const char *weight_directory) {
    char error[64];
    h3_weight_store *store = h3_weight_store_open(weight_directory, error,
                                                  sizeof(error));
    if (!store) return 0;
    q35_reader reader = {store, NULL, error, sizeof(error)};
    int found = find(&reader, "layers.0.linear_attn.in_proj_qkv.weight",
                     NULL) != NULL;
    h3_weight_store_free(store);
    return found;
}

/* ---- the token mixers (host, F32) ----------------------------------- */

static float sigmoid(float value) { return 1.0f / (1.0f + expf(-value)); }
static float silu(float value) { return value * sigmoid(value); }
static float softplus(float value) {
    return value > 20.0f ? value : log1pf(expf(value));
}

typedef struct {
    float *conv;      /* [channels, kernel] */
    float *a_log;     /* [value heads] */
    float *dt_bias;   /* [value heads] */
    float *norm;      /* [value dim] */
} gdn_weights;

/* Qwen3_5GatedDeltaNet between its input projections and out_proj:
 * qkv BF16 [T, 2 Kd + Vd], z [T, Vd], a and b [T, value heads] in; the
 * gated, normalized core [T, Vd] BF16 out. */
static void gated_delta(const q35_shape *S, const gdn_weights *W,
                        uint32_t tokens, const uint16_t *qkv,
                        const uint16_t *z, const uint16_t *a,
                        const uint16_t *b, uint16_t *core) {
    uint32_t nk = S->linear_key_heads, nv = S->linear_value_heads;
    uint32_t dk = S->linear_key_dim, dv = S->linear_value_dim;
    uint32_t key_width = nk * dk, value_width = nv * dv;
    uint32_t channels = 2 * key_width + value_width;
    uint32_t kernel = S->conv_kernel;
    float *mixed = malloc((size_t)tokens * channels * sizeof(*mixed));
    float *beta = malloc((size_t)tokens * nv * sizeof(*beta));
    float *decay = malloc((size_t)tokens * nv * sizeof(*decay));
    float *out = calloc((size_t)tokens * value_width, sizeof(*out));
    if (!mixed || !beta || !decay || !out) {
        free(mixed); free(beta); free(decay); free(out);
        memset(core, 0xff, (size_t)tokens * value_width * sizeof(*core));
        return;
    }
    /* The causal depthwise convolution (BF16 out), then SiLU (BF16 out). */
    dispatch_apply(tokens, DISPATCH_APPLY_AUTO, ^(size_t t) {
        for (uint32_t c = 0; c < channels; c++) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < kernel; k++) {
                long source = (long)t - (long)(kernel - 1) + (long)k;
                if (source < 0) continue;
                sum += W->conv[(size_t)c * kernel + k] *
                       bf16_value(qkv[(size_t)source * channels + c]);
            }
            mixed[(size_t)t * channels + c] = round_bf16(silu(round_bf16(sum)));
        }
        for (uint32_t h = 0; h < nv; h++) {
            beta[(size_t)t * nv + h] =
                round_bf16(sigmoid(bf16_value(b[(size_t)t * nv + h])));
            decay[(size_t)t * nv + h] = expf(-expf(W->a_log[h]) *
                softplus(bf16_value(a[(size_t)t * nv + h]) + W->dt_bias[h]));
        }
    });
    /* The L2 norms of the queries and keys, and the queries' 1/sqrt(dk). */
    float query_scale = 1.0f / sqrtf((float)dk);
    dispatch_apply(tokens, DISPATCH_APPLY_AUTO, ^(size_t t) {
        for (uint32_t part = 0; part < 2; part++)
            for (uint32_t h = 0; h < nk; h++) {
                float *row = mixed + (size_t)t * channels + part * key_width +
                             h * dk;
                float sum = 0.0f;
                for (uint32_t d = 0; d < dk; d++) sum += row[d] * row[d];
                float inverse = 1.0f / sqrtf(sum + 1e-6f);
                if (!part) inverse *= query_scale;
                for (uint32_t d = 0; d < dk; d++) row[d] *= inverse;
            }
    });
    /* The gated delta rule, one value head at a time; a key head serves
     * nv / nk consecutive value heads. */
    uint32_t group = nv / nk;
    dispatch_apply(nv, DISPATCH_APPLY_AUTO, ^(size_t h) {
        float *state = calloc((size_t)dk * dv, sizeof(*state));
        float *memory = malloc(dv * sizeof(*memory));
        if (!state || !memory) {
            free(state);
            free(memory);
            return;
        }
        uint32_t kh = (uint32_t)h / group;
        for (uint32_t t = 0; t < tokens; t++) {
            const float *q = mixed + (size_t)t * channels + kh * dk;
            const float *k = mixed + (size_t)t * channels + key_width + kh * dk;
            const float *v = mixed + (size_t)t * channels + 2 * key_width +
                             h * dv;
            float g = decay[(size_t)t * nv + h];
            float bt = beta[(size_t)t * nv + h];
            vDSP_vsmul(state, 1, &g, state, 1, (vDSP_Length)dk * dv);
            /* memory = k^T S; delta = (v - memory) * beta; S += k delta^T. */
            cblas_sgemv(CblasRowMajor, CblasTrans, (int)dk, (int)dv, 1.0f,
                        state, (int)dv, k, 1, 0.0f, memory, 1);
            for (uint32_t j = 0; j < dv; j++)
                memory[j] = (v[j] - memory[j]) * bt;
            cblas_sger(CblasRowMajor, (int)dk, (int)dv, 1.0f, k, 1, memory, 1,
                       state, (int)dv);
            cblas_sgemv(CblasRowMajor, CblasTrans, (int)dk, (int)dv, 1.0f,
                        state, (int)dv, q, 1, 0.0f,
                        out + (size_t)t * value_width + h * dv, 1);
        }
        free(state);
        free(memory);
    });
    /* The gated RMSNorm per head: normalized (BF16), times the weight,
     * times SiLU(z), BF16 out. */
    float epsilon = S->epsilon;
    dispatch_apply(tokens, DISPATCH_APPLY_AUTO, ^(size_t t) {
        for (uint32_t h = 0; h < nv; h++) {
            float *row = out + (size_t)t * value_width + h * dv;
            float sum = 0.0f;
            for (uint32_t j = 0; j < dv; j++) {
                row[j] = round_bf16(row[j]);
                sum += row[j] * row[j];
            }
            float inverse = 1.0f / sqrtf(sum / (float)dv + epsilon);
            for (uint32_t j = 0; j < dv; j++) {
                float normalized = round_bf16(row[j] * inverse);
                float gate = bf16_value(z[(size_t)t * value_width + h * dv + j]);
                core[(size_t)t * value_width + h * dv + j] =
                    bf16_bits(W->norm[j] * normalized * silu(gate));
            }
        }
    });
    free(mixed);
    free(beta);
    free(decay);
    free(out);
}

/* Qwen3_5Attention between its projections and o_proj: the query and its
 * gate (q_proj gives them per head, [query; gate]), the per-head norms,
 * RoPE on the first rope_dims, causal GQA, and the sigmoid gate. qg BF16
 * [T, heads * 2 * head_dim], k and v [T, kv_heads * head_dim] in;
 * [T, heads * head_dim] BF16 out. */
static void gated_attention(const q35_shape *S, const float *q_norm,
                            const float *k_norm, const float *cosines,
                            const float *sines, uint32_t tokens,
                            const uint16_t *qg, const uint16_t *k_in,
                            const uint16_t *v_in, uint16_t *output) {
    uint32_t heads = S->heads, kv_heads = S->kv_heads, dim = S->head_dim;
    uint32_t rope = S->rope_dims, half = rope / 2;
    size_t query_width = (size_t)heads * dim, kv_width = (size_t)kv_heads * dim;
    float *query = malloc((size_t)tokens * query_width * sizeof(*query));
    float *key = malloc((size_t)tokens * kv_width * sizeof(*key));
    float *value = malloc((size_t)tokens * kv_width * sizeof(*value));
    float *heads_out = malloc((size_t)tokens * query_width * sizeof(*heads_out));
    if (!query || !key || !value || !heads_out) {
        free(query); free(key); free(value); free(heads_out);
        memset(output, 0xff, (size_t)tokens * query_width * sizeof(*output));
        return;
    }
    float epsilon = S->epsilon;
    /* Norm (BF16 out), then RoPE with BF16 tables, each product rounded as
     * the reference's BF16 arithmetic rounds it. */
    void (^prepare)(const uint16_t *, size_t, size_t, const float *, float *) =
        ^(const uint16_t *source, size_t stride, size_t offset,
          const float *weight, float *target) {
        float row[1024];
        float sum = 0.0f;
        for (uint32_t d = 0; d < dim; d++) {
            row[d] = bf16_value(source[offset + d]);
            sum += row[d] * row[d];
        }
        (void)stride;
        float inverse = 1.0f / sqrtf(sum / (float)dim + epsilon);
        for (uint32_t d = 0; d < dim; d++)
            row[d] = round_bf16(row[d] * inverse * weight[d]);
        memcpy(target, row, dim * sizeof(*row));
    };
    dispatch_apply(tokens, DISPATCH_APPLY_AUTO, ^(size_t t) {
        const float *c = cosines + (size_t)t * rope;
        const float *s = sines + (size_t)t * rope;
        for (uint32_t h = 0; h < heads + kv_heads; h++) {
            int is_query = h < heads;
            uint32_t head = is_query ? h : h - heads;
            float *target = is_query ?
                query + (size_t)t * query_width + head * dim :
                key + (size_t)t * kv_width + head * dim;
            if (is_query)
                prepare(qg, 0, (size_t)t * 2 * query_width + head * 2 * dim,
                        q_norm, target);
            else
                prepare(k_in, 0, (size_t)t * kv_width + head * dim, k_norm,
                        target);
            float rotated[1024];
            for (uint32_t d = 0; d < rope; d++) {
                float other = d < half ? -target[d + half] : target[d - half];
                rotated[d] = round_bf16(round_bf16(target[d] * c[d]) +
                                        round_bf16(other * s[d]));
            }
            memcpy(target, rotated, rope * sizeof(*rotated));
        }
        for (size_t index = 0; index < kv_width; index++)
            value[(size_t)t * kv_width + index] =
                bf16_value(v_in[(size_t)t * kv_width + index]);
    });
    /* Causal attention per head, F32. */
    float scale = 1.0f / sqrtf((float)dim);
    uint32_t group = heads / kv_heads;
    dispatch_apply(heads, DISPATCH_APPLY_AUTO, ^(size_t h) {
        float *scores = malloc((size_t)tokens * tokens * sizeof(*scores));
        if (!scores) return;
        uint32_t kv = (uint32_t)h / group;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)tokens,
                    (int)tokens, (int)dim, scale, query + h * dim,
                    (int)query_width, key + kv * dim, (int)kv_width, 0.0f,
                    scores, (int)tokens);
        for (uint32_t i = 0; i < tokens; i++) {
            float *row = scores + (size_t)i * tokens;
            float maximum = -INFINITY;
            for (uint32_t j = 0; j <= i; j++)
                if (row[j] > maximum) maximum = row[j];
            float total = 0.0f;
            for (uint32_t j = 0; j <= i; j++) {
                row[j] = expf(row[j] - maximum);
                total += row[j];
            }
            for (uint32_t j = 0; j <= i; j++) row[j] /= total;
            for (uint32_t j = i + 1; j < tokens; j++) row[j] = 0.0f;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)tokens,
                    (int)dim, (int)tokens, 1.0f, scores, (int)tokens,
                    value + kv * dim, (int)kv_width, 0.0f, heads_out + h * dim,
                    (int)query_width);
        free(scores);
    });
    /* The output gate: BF16(attention) * BF16(sigmoid(gate)). */
    dispatch_apply(tokens, DISPATCH_APPLY_AUTO, ^(size_t t) {
        for (uint32_t h = 0; h < heads; h++)
            for (uint32_t d = 0; d < dim; d++) {
                float gate = bf16_value(qg[(size_t)t * 2 * query_width +
                                           h * 2 * dim + dim + d]);
                float attended = round_bf16(
                    heads_out[(size_t)t * query_width + h * dim + d]);
                output[(size_t)t * query_width + h * dim + d] =
                    bf16_bits(attended * round_bf16(sigmoid(gate)));
            }
    });
    free(query);
    free(key);
    free(value);
    free(heads_out);
}

/* ---- the encoder ---------------------------------------------------- */

static int gpu_ok(h3_gpu *gpu, int ok, char *error, size_t error_size,
                  const char *what, int layer) {
    if (ok) return 1;
    fail(error, error_size, "Qwen3.5 layer %d %s failed: %s", layer, what,
         h3_gpu_error(gpu));
    return 0;
}

static int accumulate(const h3_text_projection *projection, int tap,
                      const h3_gpu_tensor *hidden, size_t tokens,
                      size_t width, float *sum, char *error,
                      size_t error_size) {
    uint16_t *values = malloc(tokens * width * sizeof(*values));
    int ok = values && h3_gpu_tensor_read_bf16(hidden, values, tokens * width);
    if (!ok)
        fail(error, error_size, "cannot read Qwen3.5 hidden state %d",
             projection->taps[tap]);
    ok = ok && h3_text_projection_accumulate(projection, tap, values, tokens,
                                             sum, error, error_size);
    free(values);
    return ok;
}

int h3_qwen35_encode_projected_bf16(const char *weight_directory,
                                    const char *projection_path,
                                    const char *lora_path,
                                    float lora_strength,
                                    const char *shader_source_path,
                                    const char *prompt,
                                    h3_text_progress progress,
                                    void *progress_opaque,
                                    h3_text_embedding *output,
                                    uint32_t **token_ids, size_t *token_count,
                                    char *error, size_t error_size) {
    return h3_qwen35_encode_pictures_bf16(
        weight_directory, projection_path, lora_path, lora_strength,
        shader_source_path, prompt, NULL, 0, progress, progress_opaque,
        output, token_ids, token_count, error, error_size);
}

/* The vision tower's weights with the LoRA added (h3_vision_weight_hook). */
static int vision_lora_hook(void *opaque, const char *module,
                            h3_gpu_tensor *weight, uint64_t rows,
                            uint64_t columns, char *error, size_t error_size) {
    const q35_reader *reader = opaque;
    if (!reader->lora || !reader->lora->open || reader->lora->scale == 0.0f)
        return 1;
    char name_a[256];
    snprintf(name_a, sizeof(name_a), "%s.lora_A", module);
    if (!h3_st_find(&reader->lora->header, name_a)) return 1;
    size_t count = (size_t)(rows * columns);
    uint16_t *bits = malloc(count * sizeof(*bits));
    float *values = malloc(count * sizeof(*values));
    int ok = bits && values && h3_gpu_tensor_read_bf16(weight, bits, count);
    for (size_t index = 0; ok && index < count; index++)
        values[index] = bf16_value(bits[index]);
    q35_reader own = *reader;
    own.error = error;
    own.error_size = error_size;
    ok = ok && lora_add(&own, module, rows, columns, values);
    for (size_t index = 0; ok && index < count; index++)
        bits[index] = bf16_bits(values[index]);
    ok = ok && h3_gpu_tensor_write_bf16(weight, bits, count);
    if (!ok && error && !error[0])
        fail(error, error_size, "cannot add the LoRA to %s", module);
    free(bits);
    free(values);
    return ok;
}

int h3_qwen35_row_count(const h3_tokenizer *tokenizer, const char *prompt,
                        const h3_qwen35_picture *pictures,
                        size_t picture_count, size_t *rows,
                        char *error, size_t error_size) {
    if (rows) *rows = 0;
    if (!tokenizer || !prompt || !rows || (picture_count && !pictures)) {
        fail(error, error_size, "invalid Qwen3.5 row count arguments");
        return 0;
    }
    uint32_t *ids = NULL;
    size_t total = 0;
    if (!h3_tokenizer_encode(tokenizer, prompt, 0, &ids, &total, error,
                             error_size))
        return 0;
    h3_tokenizer_ids_free(ids);
    for (size_t index = 0; index < picture_count; index++) {
        char label[32];
        size_t label_count = 0;
        snprintf(label, sizeof(label), "<Picture %zu>: ", index + 1);
        if (!h3_tokenizer_encode(tokenizer, label, 0, &ids, &label_count,
                                 error, error_size))
            return 0;
        h3_tokenizer_ids_free(ids);
        total += label_count + 2 + (size_t)(pictures[index].height / 32) *
                                   (size_t)(pictures[index].width / 32);
    }
    *rows = total;
    return 1;
}

int h3_qwen35_encode_pictures_bf16(const char *weight_directory,
                                   const char *projection_path,
                                   const char *lora_path,
                                   float lora_strength,
                                   const char *shader_source_path,
                                   const char *prompt,
                                   const h3_qwen35_picture *pictures,
                                   size_t picture_count,
                                   h3_text_progress progress,
                                   void *progress_opaque,
                                   h3_text_embedding *output,
                                   uint32_t **token_ids, size_t *token_count,
                                   char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (token_ids) *token_ids = NULL;
    if (token_count) *token_count = 0;
    if (!weight_directory || !projection_path || !shader_source_path ||
        !prompt || !output || !isfinite(lora_strength) ||
        (picture_count && !pictures) || picture_count > 64) {
        fail(error, error_size, "invalid Qwen3.5 encoder arguments");
        return 0;
    }
    for (size_t index = 0; index < picture_count; index++)
        if (!pictures[index].pixels || pictures[index].height < 32 ||
            pictures[index].width < 32 || pictures[index].height % 32 ||
            pictures[index].width % 32) {
            fail(error, error_size, "picture %zu is not a multiple of 32 on "
                 "each side", index + 1);
            return 0;
        }
    h3_text_projection projection;
    if (!h3_text_projection_load(projection_path, &projection, error,
                                 error_size))
        return 0;
    h3_weight_store *store = NULL;
    h3_tokenizer *tokenizer = NULL;
    h3_gpu *gpu = NULL;
    q35_lora lora = {0};
    uint32_t *ids = NULL;
    size_t count = 0;
    /* The whole sequence (pictures, then the prompt), its tags and its
     * multimodal positions (3 x count, axis-major). */
    uint32_t *sequence = NULL;
    uint8_t *tags = NULL;
    uint32_t *positions = NULL;
    h3_vision_output *visions = NULL;
    float *sum = NULL, *cosines = NULL, *sines = NULL;
    uint16_t *host_a = NULL, *host_b = NULL, *host_c = NULL, *host_d = NULL;
    uint16_t *mixed = NULL;
    gdn_weights gdn = {0};
    float *q_norm = NULL, *k_norm = NULL;
    h3_gpu_tensor *hidden = NULL, *norm = NULL, *proj_a = NULL, *proj_b = NULL;
    h3_gpu_tensor *proj_c = NULL, *proj_d = NULL, *mix = NULL, *mix_out = NULL;
    h3_gpu_tensor *gate = NULL, *up = NULL, *mlp_out = NULL;
    int ok = 0;

    char *tokenizer_path = NULL;
    if (asprintf(&tokenizer_path, "%s/tokenizer.json", weight_directory) < 0)
        tokenizer_path = NULL;
    tokenizer = tokenizer_path ? h3_tokenizer_load(tokenizer_path, error,
                                                   error_size) : NULL;
    free(tokenizer_path);
    if (!tokenizer) goto done;
    if (!h3_tokenizer_encode(tokenizer, prompt, 0, &ids, &count, error,
                             error_size))
        goto done;
    if (!count || count > Q35_MAX_TOKENS) {
        fail(error, error_size, "the prompt is %s for the Qwen3.5 encoder",
             count ? "too long" : "empty");
        goto done;
    }
    store = h3_weight_store_open(weight_directory, error, error_size);
    if (!store) goto done;
    if (lora_path && lora_path[0] &&
        !lora_open(&lora, lora_path, lora_strength, error, error_size))
        goto done;
    q35_reader reader = {store, lora.open ? &lora : NULL, error, error_size};
    q35_shape shape;
    const q35_shape *S = &shape;
    if (!read_shape(&reader, weight_directory, &shape)) goto done;
    if (picture_count && S->norms_hold_one) {
        fail(error, error_size, "pictures with an MLX conversion of Qwen3.5 "
             "are not supported yet; use the BF16 release");
        goto done;
    }
    if (picture_count && (!S->vision_start || !S->vision_end ||
                          !S->image_pad)) {
        fail(error, error_size, "the Qwen3.5 config.json lacks the picture "
             "tokens");
        goto done;
    }
    {
        /* The sequence: "<Picture n>: " <|vision_start|> rows
         * <|vision_end|> for each picture, then the prompt. Positions as
         * Qwen3.5's get_rope_index: text one by one; a picture's rows on
         * its merged grid from the position it starts at (the same on the
         * time axis), the next text after the larger side of the grid. */
        size_t total = count;
        uint32_t *labels[64] = {NULL};
        size_t label_counts[64] = {0};
        int built = 1;
        for (size_t index = 0; built && index < picture_count; index++) {
            char label[32];
            snprintf(label, sizeof(label), "<Picture %zu>: ", index + 1);
            built = h3_tokenizer_encode(tokenizer, label, 0, &labels[index],
                                        &label_counts[index], error,
                                        error_size);
            size_t rows = (size_t)(pictures[index].height / 32) *
                          (size_t)(pictures[index].width / 32);
            total += label_counts[index] + 2 + rows;
        }
        if (built && total > Q35_MAX_TOKENS) {
            fail(error, error_size, "the prompt and pictures are too long for "
                 "the Qwen3.5 encoder (%zu tokens)", total);
            built = 0;
        }
        sequence = built ? malloc(total * sizeof(*sequence)) : NULL;
        tags = built ? malloc(total) : NULL;
        positions = built ? malloc(3 * total * sizeof(*positions)) : NULL;
        if (built && (!sequence || !tags || !positions)) {
            fail(error, error_size, "out of memory for the Qwen3.5 encoder");
            built = 0;
        }
        size_t at = 0;
        uint32_t position = 0;
#define TEXT(id, tag) do {                                                     \
    sequence[at] = (id); tags[at] = (tag);                                     \
    for (int axis = 0; axis < 3; axis++)                                       \
        positions[(size_t)axis * total + at] = position;                       \
    at++; position++;                                                          \
} while (0)
        for (size_t index = 0; built && index < picture_count; index++) {
            for (size_t token = 0; token < label_counts[index]; token++)
                TEXT(labels[index][token], 1);
            TEXT(S->vision_start, 0);
            uint32_t grid_h = (uint32_t)pictures[index].height / 32;
            uint32_t grid_w = (uint32_t)pictures[index].width / 32;
            for (uint32_t row = 0; row < grid_h; row++)
                for (uint32_t column = 0; column < grid_w; column++) {
                    sequence[at] = S->image_pad;
                    tags[at] = 0;
                    positions[at] = position;
                    positions[total + at] = position + row;
                    positions[2 * total + at] = position + column;
                    at++;
                }
            position += grid_h > grid_w ? grid_h : grid_w;
            TEXT(S->vision_end, 0);
        }
        for (size_t token = 0; built && token < count; token++)
            TEXT(ids[token], 1);
#undef TEXT
        for (size_t index = 0; index < picture_count; index++)
            h3_tokenizer_ids_free(labels[index]);
        if (!built) goto done;
        h3_tokenizer_ids_free(ids);
        ids = NULL;
        count = total;
    }
    for (size_t index = 0; index < count; index++)
        if (sequence[index] >= S->vocab) {
            fail(error, error_size, "token ID %u is outside the Qwen3.5 "
                 "vocabulary", sequence[index]);
            goto done;
        }
    if (picture_count) {
        /* The pictures' rows: Qwen3.5's vision tower, the LoRA added. */
        visions = calloc(picture_count, sizeof(*visions));
        if (!visions) {
            fail(error, error_size, "out of memory for the Qwen3.5 encoder");
            goto done;
        }
        for (size_t index = 0; index < picture_count; index++) {
            if (!h3_vision_encode_hooked_bf16(
                    weight_directory, shader_source_path,
                    pictures[index].pixels, 1, pictures[index].height,
                    pictures[index].width, vision_lora_hook, &reader, NULL,
                    NULL, &visions[index], error, error_size))
                goto done;
            if (visions[index].width != S->hidden) {
                fail(error, error_size, "the Qwen3.5 vision tower gives rows "
                     "%zu wide, the language model is %u wide",
                     visions[index].width, S->hidden);
                goto done;
            }
        }
    }
    if (projection.input_width != S->hidden) {
        fail(error, error_size, "the text projection is for a model %zu wide, "
             "this Qwen3.5 is %u wide", projection.input_width, S->hidden);
        goto done;
    }
    if (projection.depth && projection.depth != (int)S->layers) {
        fail(error, error_size, "the text projection was fitted on a model of "
             "%d layers, this Qwen3.5 has %u", projection.depth, S->layers);
        goto done;
    }
    int last = h3_text_projection_last_tap(&projection);
    if (last < 1 || last > (int)S->layers ||
        (last == (int)S->layers && !projection.depth)) {
        fail(error, error_size, "the text projection reads hidden state %d, "
             "this Qwen3.5 has %u layers", last, S->layers);
        goto done;
    }
    int layer_count = last;
    uint32_t tokens = (uint32_t)count;
    uint32_t H = S->hidden;
    uint32_t key_width = S->linear_key_heads * S->linear_key_dim;
    uint32_t value_width = S->linear_value_heads * S->linear_value_dim;
    uint32_t channels = 2 * key_width + value_width;
    uint32_t query_width = S->heads * S->head_dim;
    uint32_t kv_width = S->kv_heads * S->head_dim;
    size_t widest = channels > 2 * query_width ? channels : 2 * query_width;
    if (widest < H) widest = H;
    size_t mixed_width = value_width > query_width ? value_width : query_width;

    gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!gpu) goto done;
    h3_gpu_profile_set_label(gpu, "Qwen3.5 text encoder");
    hidden = h3_gpu_tensor_new_bf16(gpu, (size_t)tokens * H);
    norm = h3_gpu_tensor_new_bf16(gpu, (size_t)tokens * H);
    proj_a = h3_gpu_tensor_new_bf16(gpu, (size_t)tokens * widest);
    proj_b = h3_gpu_tensor_new_bf16(gpu, (size_t)tokens * widest);
    proj_c = h3_gpu_tensor_new_bf16(gpu, (size_t)tokens * widest);
    proj_d = h3_gpu_tensor_new_bf16(gpu, (size_t)tokens * widest);
    mix = h3_gpu_tensor_new_bf16(gpu, (size_t)tokens * mixed_width);
    mix_out = h3_gpu_tensor_new_bf16(gpu, (size_t)tokens * H);
    gate = h3_gpu_tensor_new_bf16(gpu, (size_t)tokens * S->intermediate);
    up = h3_gpu_tensor_new_bf16(gpu, (size_t)tokens * S->intermediate);
    mlp_out = h3_gpu_tensor_new_bf16(gpu, (size_t)tokens * H);
    host_a = malloc((size_t)tokens * widest * sizeof(*host_a));
    host_b = malloc((size_t)tokens * widest * sizeof(*host_b));
    host_c = malloc((size_t)tokens * widest * sizeof(*host_c));
    host_d = malloc((size_t)tokens * widest * sizeof(*host_d));
    mixed = malloc((size_t)tokens * mixed_width * sizeof(*mixed));
    sum = calloc((size_t)tokens * projection.output_width, sizeof(*sum));
    cosines = malloc((size_t)tokens * S->rope_dims * sizeof(*cosines));
    sines = malloc((size_t)tokens * S->rope_dims * sizeof(*sines));
    gdn.conv = malloc((size_t)channels * S->conv_kernel * sizeof(float));
    gdn.a_log = malloc(S->linear_value_heads * sizeof(float));
    gdn.dt_bias = malloc(S->linear_value_heads * sizeof(float));
    gdn.norm = malloc(S->linear_value_dim * sizeof(float));
    q_norm = malloc(S->head_dim * sizeof(float));
    k_norm = malloc(S->head_dim * sizeof(float));
    if (!hidden || !norm || !proj_a || !proj_b || !proj_c || !proj_d || !mix ||
        !mix_out || !gate || !up || !mlp_out || !host_a || !host_b ||
        !host_c || !host_d || !mixed || !sum || !cosines || !sines ||
        !gdn.conv || !gdn.a_log || !gdn.dt_bias || !gdn.norm || !q_norm ||
        !k_norm) {
        fail(error, error_size, "out of memory for the Qwen3.5 encoder");
        goto done;
    }
    /* RoPE tables over the rotary part: text only, so every axis of the
     * multimodal positions is the token's index. F32, then BF16 as the
     * reference casts them. */
    uint32_t half = S->rope_dims / 2;
    for (uint32_t t = 0; t < tokens; t++)
        for (uint32_t d = 0; d < S->rope_dims; d++) {
            uint32_t i = d % half;
            /* Interleaved multimodal RoPE: frequency i takes the height
             * axis when i % 3 == 1 within the first 3 x mrope[1], the width
             * axis when i % 3 == 2 within the first 3 x mrope[2], else the
             * time axis. */
            int axis = (i % 3 == 1 && i < 3 * S->mrope[1]) ? 1 :
                       (i % 3 == 2 && i < 3 * S->mrope[2]) ? 2 : 0;
            float frequency = 1.0f / powf(S->rope_theta,
                                          (float)(2 * i) / (float)S->rope_dims);
            float angle = (float)positions[(size_t)axis * tokens + t] *
                          frequency;
            cosines[(size_t)t * S->rope_dims + d] = round_bf16(cosf(angle));
            sines[(size_t)t * S->rope_dims + d] = round_bf16(sinf(angle));
        }
    /* The token embedding: only the rows the prompt uses. */
    {
        float *row = malloc(H * sizeof(*row));
        int read = row != NULL;
        size_t picture = 0, picture_row = 0;
        for (uint32_t t = 0; read && t < tokens; t++) {
            if (picture_count && sequence[t] == S->image_pad && tags[t] == 0) {
                /* A picture's row: the vision tower's, in place. */
                while (picture < picture_count &&
                       picture_row >= visions[picture].tokens) {
                    picture++;
                    picture_row = 0;
                }
                if (picture >= picture_count) { read = 0; break; }
                memcpy(host_a + (size_t)t * H,
                       visions[picture].merged + picture_row * H,
                       H * sizeof(*host_a));
                picture_row++;
                continue;
            }
            read = read_rows_f32(&reader, "embed_tokens.weight", S->vocab, H,
                                 sequence[t], 1, row);
            for (uint32_t c = 0; read && c < H; c++)
                host_a[(size_t)t * H + c] = bf16_bits(row[c]);
        }
        free(row);
        if (!read ||
            !h3_gpu_tensor_write_bf16(hidden, host_a, (size_t)tokens * H)) {
            if (error && !error[0])
                fail(error, error_size, "cannot read the Qwen3.5 embedding");
            goto done;
        }
    }

    for (int layer = 0; layer <= layer_count; layer++) {
        for (int tap = 0; tap < projection.tap_count; tap++) {
            if (projection.taps[tap] != layer) continue;
            if (layer == (int)S->layers) continue; /* after the norm, below */
            if (!accumulate(&projection, tap, hidden, tokens, H, sum, error,
                            error_size))
                goto done;
        }
        if (layer == layer_count) break;
        char module[160];
#define MODULE(suffix) (snprintf(module, sizeof(module), "layers.%d.%s", \
                                 layer, suffix), module)
        h3_gpu_tensor *input_norm = load_norm(&reader, gpu,
            MODULE("input_layernorm.weight"), H, S->norms_hold_one);
        h3_gpu_tensor *post_norm = input_norm ? load_norm(&reader, gpu,
            MODULE("post_attention_layernorm.weight"), H,
            S->norms_hold_one) : NULL;
        h3_gpu_tensor *w[4] = {NULL, NULL, NULL, NULL};
        h3_gpu_tensor *w_out = NULL, *w_gate = NULL, *w_up = NULL,
                      *w_down = NULL;
        int linear = S->linear[layer];
        int layer_ok = post_norm != NULL;
        if (layer_ok && linear) {
            w[0] = load_linear(&reader, gpu,
                               MODULE("linear_attn.in_proj_qkv"), channels, H);
            w[1] = w[0] ? load_linear(&reader, gpu,
                               MODULE("linear_attn.in_proj_z"), value_width,
                               H) : NULL;
            w[2] = w[1] ? load_linear(&reader, gpu,
                               MODULE("linear_attn.in_proj_a"),
                               S->linear_value_heads, H) : NULL;
            w[3] = w[2] ? load_linear(&reader, gpu,
                               MODULE("linear_attn.in_proj_b"),
                               S->linear_value_heads, H) : NULL;
            w_out = w[3] ? load_linear(&reader, gpu,
                               MODULE("linear_attn.out_proj"), H,
                               value_width) : NULL;
            layer_ok = w_out &&
                read_vector(&reader, MODULE("linear_attn.conv1d.weight"),
                            (size_t)channels * S->conv_kernel, gdn.conv) &&
                read_vector(&reader, MODULE("linear_attn.A_log"),
                            S->linear_value_heads, gdn.a_log) &&
                read_vector(&reader, MODULE("linear_attn.dt_bias"),
                            S->linear_value_heads, gdn.dt_bias) &&
                read_vector(&reader, MODULE("linear_attn.norm.weight"),
                            S->linear_value_dim, gdn.norm);
        } else if (layer_ok) {
            w[0] = load_linear(&reader, gpu, MODULE("self_attn.q_proj"),
                               2 * query_width, H);
            w[1] = w[0] ? load_linear(&reader, gpu, MODULE("self_attn.k_proj"),
                                      kv_width, H) : NULL;
            w[2] = w[1] ? load_linear(&reader, gpu, MODULE("self_attn.v_proj"),
                                      kv_width, H) : NULL;
            w_out = w[2] ? load_linear(&reader, gpu,
                                       MODULE("self_attn.o_proj"), H,
                                       query_width) : NULL;
            layer_ok = w_out &&
                read_vector(&reader, MODULE("self_attn.q_norm.weight"),
                            S->head_dim, q_norm) &&
                read_vector(&reader, MODULE("self_attn.k_norm.weight"),
                            S->head_dim, k_norm);
            for (uint32_t d = 0; layer_ok && !S->norms_hold_one &&
                                 d < S->head_dim; d++) {
                q_norm[d] += 1.0f;
                k_norm[d] += 1.0f;
            }
        }
        if (layer_ok) {
            w_gate = load_linear(&reader, gpu, MODULE("mlp.gate_proj"),
                                 S->intermediate, H);
            w_up = w_gate ? load_linear(&reader, gpu, MODULE("mlp.up_proj"),
                                        S->intermediate, H) : NULL;
            w_down = w_up ? load_linear(&reader, gpu, MODULE("mlp.down_proj"),
                                        H, S->intermediate) : NULL;
            layer_ok = w_down != NULL;
        }
#undef MODULE
        /* The input norm and projections. */
        if (layer_ok) {
            layer_ok =
                gpu_ok(gpu, h3_gpu_begin(gpu), error, error_size, "begin",
                       layer) &&
                gpu_ok(gpu, h3_gpu_rms_norm_f32w_bf16(gpu, norm, hidden,
                           input_norm, tokens, H, S->epsilon), error,
                       error_size, "input RMSNorm", layer);
            uint32_t widths[4] = {
                linear ? channels : 2 * query_width,
                linear ? value_width : kv_width,
                linear ? S->linear_value_heads : kv_width,
                linear ? S->linear_value_heads : 0};
            h3_gpu_tensor *outs[4] = {proj_a, proj_b, proj_c, proj_d};
            for (int index = 0; layer_ok && index < 4; index++)
                if (widths[index])
                    layer_ok = gpu_ok(gpu, h3_gpu_linear_bf16(
                        gpu, outs[index], norm, w[index], NULL, tokens, H,
                        widths[index]), error, error_size, "projection",
                        layer);
            layer_ok = layer_ok &&
                gpu_ok(gpu, h3_gpu_submit(gpu), error, error_size, "submit",
                       layer);
            uint16_t *hosts[4] = {host_a, host_b, host_c, host_d};
            for (int index = 0; layer_ok && index < 4; index++)
                if (widths[index])
                    layer_ok = h3_gpu_tensor_read_bf16(
                        outs[index], hosts[index],
                        (size_t)tokens * widths[index]);
            if (!layer_ok && error && !error[0])
                fail(error, error_size, "cannot read Qwen3.5 layer %d", layer);
        }
        /* The token mixer on the host. */
        size_t mixed_count = (size_t)tokens *
                             (linear ? value_width : query_width);
        if (layer_ok) {
            if (linear)
                gated_delta(S, &gdn, tokens, host_a, host_b, host_c, host_d,
                            mixed);
            else
                gated_attention(S, q_norm, k_norm, cosines, sines, tokens,
                                host_a, host_b, host_c, mixed);
            for (size_t index = 0; layer_ok && index < mixed_count; index++)
                if ((mixed[index] & 0x7f80u) == 0x7f80u) {
                    fail(error, error_size, "Qwen3.5 layer %d gave a "
                         "non-finite value", layer);
                    layer_ok = 0;
                }
            layer_ok = layer_ok &&
                h3_gpu_tensor_write_bf16(mix, mixed, mixed_count);
        }
        /* out_proj, the residual, the MLP. */
        if (layer_ok)
            layer_ok =
                gpu_ok(gpu, h3_gpu_begin(gpu), error, error_size, "begin",
                       layer) &&
                gpu_ok(gpu, h3_gpu_linear_bf16(gpu, mix_out, mix, w_out, NULL,
                           tokens, linear ? value_width : query_width, H),
                       error, error_size, "output projection", layer) &&
                gpu_ok(gpu, h3_gpu_add_bf16(gpu, hidden, hidden, mix_out,
                           tokens * H), error, error_size, "residual", layer) &&
                gpu_ok(gpu, h3_gpu_rms_norm_f32w_bf16(gpu, norm, hidden,
                           post_norm, tokens, H, S->epsilon), error,
                       error_size, "post RMSNorm", layer) &&
                gpu_ok(gpu, h3_gpu_linear_bf16(gpu, gate, norm, w_gate, NULL,
                           tokens, H, S->intermediate), error, error_size,
                       "MLP gate", layer) &&
                gpu_ok(gpu, h3_gpu_linear_bf16(gpu, up, norm, w_up, NULL,
                           tokens, H, S->intermediate), error, error_size,
                       "MLP up", layer) &&
                gpu_ok(gpu, h3_gpu_silu_mul_bf16(gpu, gate, gate, up,
                           tokens * S->intermediate), error, error_size,
                       "SwiGLU", layer) &&
                gpu_ok(gpu, h3_gpu_linear_bf16(gpu, mlp_out, gate, w_down,
                           NULL, tokens, S->intermediate, H), error,
                       error_size, "MLP down", layer) &&
                gpu_ok(gpu, h3_gpu_add_bf16(gpu, hidden, hidden, mlp_out,
                           tokens * H), error, error_size, "residual", layer) &&
                gpu_ok(gpu, h3_gpu_submit(gpu), error, error_size, "submit",
                       layer);
        h3_gpu_tensor_free(input_norm);
        h3_gpu_tensor_free(post_norm);
        for (int index = 0; index < 4; index++) h3_gpu_tensor_free(w[index]);
        h3_gpu_tensor_free(w_out);
        h3_gpu_tensor_free(w_gate);
        h3_gpu_tensor_free(w_up);
        h3_gpu_tensor_free(w_down);
        if (!layer_ok) {
            if (error && !error[0])
                fail(error, error_size, "Qwen3.5 layer %d failed", layer);
            goto done;
        }
        if (progress) progress(layer + 1, layer_count, progress_opaque);
    }
    /* A tap after the final norm. */
    for (int tap = 0; tap < projection.tap_count; tap++) {
        if (projection.taps[tap] != (int)S->layers) continue;
        h3_gpu_tensor *final_norm = load_norm(&reader, gpu, "norm.weight", H,
                                              S->norms_hold_one);
        int final_ok = final_norm &&
            gpu_ok(gpu, h3_gpu_begin(gpu), error, error_size, "begin", -1) &&
            gpu_ok(gpu, h3_gpu_rms_norm_f32w_bf16(gpu, norm, hidden,
                       final_norm, tokens, H, S->epsilon), error, error_size,
                   "final RMSNorm", -1) &&
            gpu_ok(gpu, h3_gpu_submit(gpu), error, error_size, "submit", -1) &&
            accumulate(&projection, tap, norm, tokens, H, sum, error,
                       error_size);
        h3_gpu_tensor_free(final_norm);
        if (!final_ok) goto done;
    }
    output->values = malloc((size_t)tokens * projection.output_width *
                            sizeof(*output->values));
    if (!output->values) {
        fail(error, error_size, "out of memory for the text rows");
        goto done;
    }
    if (!h3_text_projection_finish(&projection, sum, tokens, output->values,
                                   error, error_size) ||
        !h3_gpu_get_stats(gpu, &output->gpu_stats)) {
        h3_text_embedding_free(output);
        if (error && !error[0])
            fail(error, error_size, "cannot read the Qwen3.5 GPU statistics");
        goto done;
    }
    output->tokens = tokens;
    output->width = projection.output_width;
    if (picture_count) {
        output->tags = tags;
        tags = NULL;
    }
    if (token_ids) {
        *token_ids = malloc(count * sizeof(**token_ids));
        if (*token_ids) memcpy(*token_ids, sequence, count * sizeof(*sequence));
    }
    if (token_count) *token_count = count;
    ok = 1;
done:
    h3_gpu_tensor_free(hidden);
    h3_gpu_tensor_free(norm);
    h3_gpu_tensor_free(proj_a);
    h3_gpu_tensor_free(proj_b);
    h3_gpu_tensor_free(proj_c);
    h3_gpu_tensor_free(proj_d);
    h3_gpu_tensor_free(mix);
    h3_gpu_tensor_free(mix_out);
    h3_gpu_tensor_free(gate);
    h3_gpu_tensor_free(up);
    h3_gpu_tensor_free(mlp_out);
    if (gpu) h3_gpu_free(gpu);
    free(host_a); free(host_b); free(host_c); free(host_d);
    free(mixed); free(sum); free(cosines); free(sines);
    free(gdn.conv); free(gdn.a_log); free(gdn.dt_bias); free(gdn.norm);
    free(q_norm); free(k_norm);
    h3_tokenizer_ids_free(ids);
    free(sequence);
    free(tags);
    free(positions);
    for (size_t index = 0; visions && index < picture_count; index++)
        h3_vision_output_free(&visions[index]);
    free(visions);
    h3_tokenizer_free(tokenizer);
    lora_close(&lora);
    if (store) h3_weight_store_free(store);
    h3_text_projection_free(&projection);
    return ok;
}
