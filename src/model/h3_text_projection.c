#define ACCELERATE_NEW_LAPACK
#include "h3_text_projection.h"

#include "h3_quant.h"
#include "h3_safetensors.h"
#include "h3_text_encoder.h"

#include <Accelerate/Accelerate.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PROJECTION_MAX_INPUT = 8192, PROJECTION_MAX_TAP = 64,
       PROJECTION_MAX_MLP = 32768 };

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

/* A tensor of the file as F32 on the host: F32 as stored, F16 widened. */
static float *read_values(const h3_st_header *header, const char *name,
                          uint64_t rows, uint64_t columns, char *error,
                          size_t error_size) {
    /* rows x columns, or rows alone when columns is 0. */
    const h3_st_tensor *tensor = h3_st_find(header, name);
    if (!tensor) {
        fail(error, error_size, "the text projection has no %s", name);
        return NULL;
    }
    int shaped = columns ?
        tensor->ndim == 2 && tensor->shape[0] == rows &&
        tensor->shape[1] == columns :
        tensor->ndim == 1 && tensor->shape[0] == rows;
    if (!shaped || (tensor->dtype != H3_DTYPE_F32 &&
                    tensor->dtype != H3_DTYPE_F16)) {
        fail(error, error_size, "the text projection's %s is not F32 or F16 "
             "of %llu%s values", name, (unsigned long long)rows,
             columns ? " rows of its output's" : "");
        return NULL;
    }
    size_t count = (size_t)(rows * (columns ? columns : 1));
    float *values = malloc(count * sizeof(*values));
    if (!values) {
        fail(error, error_size, "out of memory reading the text projection");
        return NULL;
    }
    if (tensor->dtype == H3_DTYPE_F32) {
        if (!h3_st_read_data(header, tensor, values, count * sizeof(*values),
                             error, error_size)) {
            free(values);
            return NULL;
        }
    } else {
        uint16_t *halves = malloc(count * sizeof(*halves));
        if (!halves || !h3_st_read_data(header, tensor, halves,
                                        count * sizeof(*halves), error,
                                        error_size)) {
            if (!halves)
                fail(error, error_size,
                     "out of memory reading the text projection");
            free(halves);
            free(values);
            return NULL;
        }
        for (size_t index = 0; index < count; index++)
            values[index] = h3_half_to_float(halves[index]);
        free(halves);
    }
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(values[index])) {
            fail(error, error_size, "the text projection's %s has a "
                 "non-finite value", name);
            free(values);
            return NULL;
        }
    }
    return values;
}

void h3_text_projection_free(h3_text_projection *projection) {
    if (!projection) return;
    free(projection->weight);
    free(projection->input_mean);
    free(projection->input_std);
    free(projection->output_mean);
    free(projection->output_std);
    free(projection->sink);
    free(projection->mlp_in);
    free(projection->mlp_in_bias);
    free(projection->mlp_out);
    free(projection->mlp_out_bias);
    memset(projection, 0, sizeof(*projection));
}

int h3_text_projection_last_tap(const h3_text_projection *projection) {
    int last = 0;
    for (int index = 0; projection && index < projection->tap_count; index++)
        if (projection->taps[index] > last) last = projection->taps[index];
    return last;
}

static int parse_count(const char *text, long minimum, long maximum,
                       long *value) {
    char *end = NULL;
    errno = 0;
    long parsed = text ? strtol(text, &end, 10) : 0;
    if (!text || end == text || *end || errno || parsed < minimum ||
        parsed > maximum) return 0;
    *value = parsed;
    return 1;
}

/* fit.py's `layers`: a JSON list of hidden-state numbers, "[28]" or
 * "[0, 16, 24, 36]". */
static int parse_layers(const char *text, h3_text_projection *projection) {
    if (!text) return 0;
    const char *cursor = text;
    while (*cursor == ' ') cursor++;
    if (*cursor++ != '[') return 0;
    int count = 0;
    for (;;) {
        while (*cursor == ' ') cursor++;
        char *end = NULL;
        errno = 0;
        long value = strtol(cursor, &end, 10);
        if (end == cursor || errno || value < 0 || value > PROJECTION_MAX_TAP ||
            count >= H3_TEXT_PROJECTION_MAX_TAPS) return 0;
        for (int index = 0; index < count; index++)
            if (projection->taps[index] == value) return 0;
        projection->taps[count++] = (int)value;
        cursor = end;
        while (*cursor == ' ') cursor++;
        if (*cursor == ',') { cursor++; continue; }
        if (*cursor++ != ']') return 0;
        while (*cursor == ' ') cursor++;
        if (*cursor) return 0;
        break;
    }
    projection->tap_count = count;
    return count > 0;
}

/* Plato's Key (Alissonerdx/TE-PK-Minimax-H3, format
 * platos_key_v3_streaming_ridge): rows = (h - donor_mean) @ R * scale +
 * target_mean, h the donor's hidden state number donor_layer - negative
 * counting from the end of transformers' hidden_states, so -1 is the output
 * after the final norm - of a model of donor_num_layers layers. Written
 * from the file's own tensors and metadata. A key may carry the measured
 * first row (sink_out) and how H3's tags were fed (h3capp_tags); without
 * them the first row is projected like any and the tags are refused. */
static int load_platos_key(const h3_st_header *header,
                           h3_text_projection *projection, char *error,
                           size_t error_size) {
    const char *format = h3_st_metadata(header, "format");
    const char *method = h3_st_metadata(header, "method");
    if (!format || strcmp(format, "platos_key_v3_streaming_ridge") ||
        (method && strcmp(method, "ridge"))) {
        fail(error, error_size, "the key is of the format \"%s\", which is "
             "not supported", format ? format : "(none)");
        return 0;
    }
    const h3_st_tensor *r = h3_st_find(header, "R");
    const h3_st_tensor *donor = h3_st_find(header, "donor_mean");
    const h3_st_tensor *target = h3_st_find(header, "target_mean");
    const h3_st_tensor *scale_tensor = h3_st_find(header, "scale");
    if (!r || !donor || !target || !scale_tensor || r->ndim != 2 ||
        donor->ndim != 1 || target->ndim != 1 ||
        h3_st_tensor_elements(scale_tensor) != 1 ||
        r->shape[0] != donor->shape[0] || r->shape[1] != target->shape[0] ||
        target->shape[0] != H3_TEXT_HIDDEN_SIZE || !r->shape[0] ||
        r->shape[0] > (uint64_t)PROJECTION_MAX_INPUT *
                      H3_TEXT_PROJECTION_MAX_TAPS) {
        fail(error, error_size, "the key lacks R [donor, %u], donor_mean, "
             "target_mean or a single scale", H3_TEXT_HIDDEN_SIZE);
        return 0;
    }
    long layer = 0, depth = 0;
    const char *layer_text = h3_st_metadata(header, "donor_layer");
    const char *layers_text = h3_st_metadata(header, "donor_layers");
    if (!parse_count(h3_st_metadata(header, "donor_num_layers"), 1,
                     PROJECTION_MAX_TAP, &depth)) {
        fail(error, error_size, "the key lacks donor_num_layers");
        return 0;
    }
    if (layers_text && !layer_text) {
        /* Several hidden states, R's blocks in the list's order. */
        if (!parse_layers(layers_text, projection)) {
            fail(error, error_size, "the key's donor_layers is not a list of "
                 "hidden states");
            return 0;
        }
        for (int index = 0; index < projection->tap_count; index++)
            if (projection->taps[index] > depth) {
                fail(error, error_size, "the key reads hidden state %d of a "
                     "model of %ld layers", projection->taps[index], depth);
                return 0;
            }
    } else {
        if (!parse_count(layer_text, -PROJECTION_MAX_TAP - 1,
                         PROJECTION_MAX_TAP, &layer) ||
            (layer < 0 ? depth + 1 + layer : layer) < 1 ||
            (layer < 0 ? depth + 1 + layer : layer) > depth) {
            fail(error, error_size, "the key's donor_layer and "
                 "donor_num_layers do not name a hidden state past the "
                 "embedding");
            return 0;
        }
        projection->taps[0] = (int)(layer < 0 ? depth + 1 + layer : layer);
        projection->tap_count = 1;
    }
    projection->depth = (int)depth;
    const char *tags = h3_st_metadata(header, "h3capp_tags");
    projection->tags = !tags ? H3_TEXT_TAGS_REFUSE :
        !strcmp(tags, "keep") ? H3_TEXT_TAGS_KEEP :
        !strcmp(tags, "quotes") ? H3_TEXT_TAGS_QUOTES : H3_TEXT_TAGS_REFUSE;
    if (tags && projection->tags == H3_TEXT_TAGS_REFUSE) {
        fail(error, error_size, "the key feeds H3's tags as \"%s\", which is "
             "not supported", tags);
        return 0;
    }
    size_t input_width = (size_t)r->shape[0];
    size_t output_width = H3_TEXT_HIDDEN_SIZE;
    if (input_width % (size_t)projection->tap_count ||
        input_width / (size_t)projection->tap_count > PROJECTION_MAX_INPUT) {
        fail(error, error_size, "the key's R does not split into its %d "
             "layers", projection->tap_count);
        return 0;
    }
    projection->input_width = input_width / (size_t)projection->tap_count;
    projection->output_width = output_width;
    float scale = 0.0f;
    float *scale_value = read_values(header, "scale", 1, 0, error, error_size);
    if (!scale_value) return 0;
    scale = scale_value[0];
    free(scale_value);
    projection->weight = read_values(header, "R", input_width, output_width,
                                     error, error_size);
    projection->input_mean = projection->weight ?
        read_values(header, "donor_mean", input_width, 0, error, error_size) :
        NULL;
    projection->output_mean = projection->input_mean ?
        read_values(header, "target_mean", output_width, 0, error,
                    error_size) : NULL;
    projection->input_std = malloc(input_width * sizeof(float));
    projection->output_std = malloc(output_width * sizeof(float));
    if (!projection->output_mean || !projection->input_std ||
        !projection->output_std) {
        if (projection->output_mean)
            fail(error, error_size, "out of memory reading the key");
        return 0;
    }
    for (size_t index = 0; index < input_width; index++)
        projection->input_std[index] = 1.0f;
    for (size_t index = 0; index < output_width; index++)
        projection->output_std[index] = scale;
    if (h3_st_find(header, "sink_out")) {
        projection->sink = read_values(header, "sink_out", output_width, 0,
                                       error, error_size);
        if (!projection->sink) return 0;
    }
    snprintf(projection->kind, sizeof(projection->kind), "Plato's Key, %d "
             "layer%s", projection->tap_count,
             projection->tap_count == 1 ? "" : "s");
    return 1;
}

int h3_text_projection_load(const char *path, h3_text_projection *projection,
                            char *error, size_t error_size) {
    if (projection) memset(projection, 0, sizeof(*projection));
    if (!path || !projection) {
        fail(error, error_size, "invalid text projection arguments");
        return 0;
    }
    h3_st_header header;
    if (!h3_st_read_header(path, &header, error, error_size)) return 0;
    int ok = 0;
    /* A residual network beside the matrix is Linear, GELU, Linear: these
     * four tensors and no other mlp.* one. */
    const h3_st_tensor *mlp_in = h3_st_find(&header, "mlp.0.weight");
    const h3_st_tensor *mlp_in_bias = h3_st_find(&header, "mlp.0.bias");
    const h3_st_tensor *mlp_out = h3_st_find(&header, "mlp.2.weight");
    const h3_st_tensor *mlp_out_bias = h3_st_find(&header, "mlp.2.bias");
    int residual = mlp_in || mlp_in_bias || mlp_out || mlp_out_bias;
    for (size_t index = 0; index < header.tensor_count; index++) {
        const char *name = header.tensors[index].name;
        if (!strncmp(name, "mlp.", 4) && strcmp(name, "mlp.0.weight") &&
            strcmp(name, "mlp.0.bias") && strcmp(name, "mlp.2.weight") &&
            strcmp(name, "mlp.2.bias")) {
            fail(error, error_size, "the text projection carries a residual "
                 "network of another form (%s), which is not supported", name);
            goto done;
        }
    }
    if (residual && (!mlp_in || !mlp_in_bias || !mlp_out || !mlp_out_bias)) {
        fail(error, error_size, "the text projection carries an incomplete "
             "residual network (it needs mlp.0.weight, mlp.0.bias, "
             "mlp.2.weight and mlp.2.bias)");
        goto done;
    }
    if (h3_st_find(&header, "R")) {
        ok = load_platos_key(&header, projection, error, error_size);
        goto done;
    }
    const h3_st_tensor *input = h3_st_find(&header, "mean_in");
    const h3_st_tensor *output = h3_st_find(&header, "mean_out");
    const h3_st_tensor *weight = h3_st_find(&header, "W");
    if (!input || !output || !weight || input->ndim != 1 ||
        output->ndim != 1 || weight->ndim != 2) {
        fail(error, error_size, "the text projection lacks W, mean_in or "
             "mean_out");
        goto done;
    }
    const char *format = h3_st_metadata(&header, "format");
    int ridge = format && !strcmp(format, "h3capp_text_ridge_v1");
    if (format && !ridge) {
        fail(error, error_size, "the text projection is of the format \"%s\", "
             "which is not supported", format);
        goto done;
    }
    if (ridge) {
        long depth = 0;
        if (!parse_layers(h3_st_metadata(&header, "layers"), projection) ||
            !parse_count(h3_st_metadata(&header, "depth"), 1,
                         PROJECTION_MAX_TAP, &depth)) {
            fail(error, error_size, "the text projection's metadata lacks a "
                 "list of layers or the depth they count to");
            goto done;
        }
        projection->depth = (int)depth;
        for (int index = 0; index < projection->tap_count; index++)
            if (projection->taps[index] > projection->depth) {
                fail(error, error_size, "the text projection reads hidden "
                     "state %d of a model of %d layers",
                     projection->taps[index], projection->depth);
                goto done;
            }
        const char *tags = h3_st_metadata(&header, "tags");
        if (!tags || !strcmp(tags, "keep")) projection->tags = H3_TEXT_TAGS_KEEP;
        else if (!strcmp(tags, "quotes")) projection->tags = H3_TEXT_TAGS_QUOTES;
        else {
            fail(error, error_size, "the text projection feeds H3's tags as "
                 "\"%s\", which is not supported", tags);
            goto done;
        }
        if (residual) {
            fail(error, error_size, "the text projection's format has no "
                 "residual network");
            goto done;
        }
        snprintf(projection->kind, sizeof(projection->kind), "ridge, %d "
                 "layer%s", projection->tap_count,
                 projection->tap_count == 1 ? "" : "s");
    } else {
        const char *tap = h3_st_metadata(&header, "tap");
        long tap_value = 0;
        if (!parse_count(tap, 1, PROJECTION_MAX_TAP, &tap_value)) {
            fail(error, error_size, "the text projection's metadata has "
                 "%s%s%s, not the hidden state it reads",
                 tap ? "tap \"" : "no tap", tap ? tap : "", tap ? "\"" : "");
            goto done;
        }
        projection->taps[0] = (int)tap_value;
        projection->tap_count = 1;
        snprintf(projection->kind, sizeof(projection->kind), "%s",
                 residual ? "matrix and residual network" : "ClipProj");
    }
    uint64_t input_width = input->shape[0], output_width = output->shape[0];
    uint64_t taps = (uint64_t)projection->tap_count;
    if (input_width % taps || !input_width ||
        input_width / taps > PROJECTION_MAX_INPUT ||
        output_width != H3_TEXT_HIDDEN_SIZE) {
        fail(error, error_size, "the text projection goes from %llu to %llu "
             "values, not to the %u of H3's text rows",
             (unsigned long long)input_width,
             (unsigned long long)output_width, H3_TEXT_HIDDEN_SIZE);
        goto done;
    }
    if (weight->shape[0] != input_width || weight->shape[1] != output_width) {
        /* [output, input] would be a Linear's weight: another convention
         * than ClipProj's `hidden @ W`. */
        fail(error, error_size, "the text projection's W is [%llu, %llu], "
             "not [%llu, %llu]", (unsigned long long)weight->shape[0],
             (unsigned long long)weight->shape[1],
             (unsigned long long)input_width,
             (unsigned long long)output_width);
        goto done;
    }
    projection->input_width = (size_t)(input_width / taps);
    projection->output_width = (size_t)output_width;
    projection->weight = read_values(&header, "W", input_width, output_width,
                                     error, error_size);
    if (projection->weight)
        projection->input_mean = read_values(&header, "mean_in", input_width,
                                             0, error, error_size);
    if (projection->input_mean)
        projection->input_std = read_values(&header, "std_in", input_width, 0,
                                            error, error_size);
    if (projection->input_std)
        projection->output_mean = read_values(&header, "mean_out",
                                              output_width, 0, error,
                                              error_size);
    if (projection->output_mean)
        projection->output_std = read_values(&header, "std_out", output_width,
                                             0, error, error_size);
    if (!projection->output_std) goto done;
    /* A first row the matrix was never fitted on is the measured one,
     * except beside a residual network, which was trained on every row. */
    if (!residual || h3_st_find(&header, "sink_out")) {
        projection->sink = read_values(&header, "sink_out", output_width, 0,
                                       error, error_size);
        if (!projection->sink) goto done;
    }
    if (residual) {
        uint64_t width = mlp_in->ndim == 2 ? mlp_in->shape[0] : 0;
        if (taps != 1 || !width || width > PROJECTION_MAX_MLP) {
            fail(error, error_size, "the text projection's residual network "
                 "is not on one hidden state of a supported width");
            goto done;
        }
        projection->mlp_width = (size_t)width;
        projection->mlp_in = read_values(&header, "mlp.0.weight", width,
                                         input_width, error, error_size);
        if (projection->mlp_in)
            projection->mlp_in_bias = read_values(&header, "mlp.0.bias", width,
                                                  0, error, error_size);
        if (projection->mlp_in_bias)
            projection->mlp_out = read_values(&header, "mlp.2.weight",
                                              output_width, width, error,
                                              error_size);
        if (projection->mlp_out)
            projection->mlp_out_bias = read_values(&header, "mlp.2.bias",
                                                   output_width, 0, error,
                                                   error_size);
        if (!projection->mlp_out_bias) goto done;
    }
    for (size_t index = 0; index < (size_t)input_width; index++) {
        if (!(projection->input_std[index] > 0.0f)) {
            fail(error, error_size, "the text projection's std_in has a "
                 "value that is not positive");
            goto done;
        }
    }
    ok = 1;
done:
    h3_st_free_header(&header);
    if (!ok) h3_text_projection_free(projection);
    return ok;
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
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

int h3_text_projection_accumulate(const h3_text_projection *projection,
                                  int tap_index, const uint16_t *hidden,
                                  size_t tokens, float *sum,
                                  char *error, size_t error_size) {
    if (!projection || !projection->weight || !hidden || !sum || !tokens ||
        tokens > INT32_MAX || tap_index < 0 ||
        tap_index >= projection->tap_count) {
        fail(error, error_size, "invalid text projection arguments");
        return 0;
    }
    size_t input_width = projection->input_width;
    size_t output_width = projection->output_width;
    size_t offset = (size_t)tap_index * input_width;
    float *standardized = malloc(tokens * input_width * sizeof(*standardized));
    float *inner = projection->mlp_width ?
        malloc(tokens * projection->mlp_width * sizeof(*inner)) : NULL;
    if (!standardized || (projection->mlp_width && !inner)) {
        free(standardized);
        free(inner);
        fail(error, error_size, "out of memory for the text projection");
        return 0;
    }
    for (size_t token = 0; token < tokens; token++)
        for (size_t column = 0; column < input_width; column++)
            standardized[token * input_width + column] =
                (bf16_value(hidden[token * input_width + column]) -
                 projection->input_mean[offset + column]) /
                projection->input_std[offset + column];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)tokens,
                (int)output_width, (int)input_width, 1.0f, standardized,
                (int)input_width, projection->weight + offset * output_width,
                (int)output_width, 1.0f, sum, (int)output_width);
    if (projection->mlp_width) {
        /* mlp(z) = GELU(z @ A^T + a) @ B^T + b, the exact (erf) GELU. */
        size_t width = projection->mlp_width;
        for (size_t token = 0; token < tokens; token++)
            memcpy(inner + token * width, projection->mlp_in_bias,
                   width * sizeof(*inner));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)tokens,
                    (int)width, (int)input_width, 1.0f, standardized,
                    (int)input_width, projection->mlp_in, (int)input_width,
                    1.0f, inner, (int)width);
        for (size_t index = 0; index < tokens * width; index++)
            inner[index] = 0.5f * inner[index] *
                (1.0f + erff(inner[index] * 0.70710678118654752f));
        for (size_t token = 0; token < tokens; token++)
            for (size_t column = 0; column < output_width; column++)
                sum[token * output_width + column] +=
                    projection->mlp_out_bias[column];
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)tokens,
                    (int)output_width, (int)width, 1.0f, inner, (int)width,
                    projection->mlp_out, (int)width, 1.0f, sum,
                    (int)output_width);
    }
    free(standardized);
    free(inner);
    return 1;
}

int h3_text_projection_finish(const h3_text_projection *projection,
                              const float *sum, size_t tokens,
                              uint16_t *output, char *error,
                              size_t error_size) {
    if (!projection || !sum || !output || !tokens) {
        fail(error, error_size, "invalid text projection arguments");
        return 0;
    }
    size_t output_width = projection->output_width;
    for (size_t token = 0; token < tokens; token++)
        for (size_t column = 0; column < output_width; column++) {
            float value = token == 0 && projection->sink ?
                projection->sink[column] :
                sum[token * output_width + column] *
                projection->output_std[column] +
                projection->output_mean[column];
            if (!isfinite(value)) {
                fail(error, error_size, "the text projection produced a "
                     "non-finite value");
                return 0;
            }
            output[token * output_width + column] = bf16_bits(value);
        }
    return 1;
}

int h3_text_projection_apply(const h3_text_projection *projection,
                             const uint16_t *hidden, size_t tokens,
                             uint16_t *output, char *error,
                             size_t error_size) {
    if (!projection || !projection->weight || !hidden || !output || !tokens ||
        tokens > INT32_MAX || projection->tap_count != 1) {
        fail(error, error_size, "invalid text projection arguments");
        return 0;
    }
    float *sum = calloc(tokens * projection->output_width, sizeof(*sum));
    if (!sum) {
        fail(error, error_size, "out of memory for the text projection");
        return 0;
    }
    int ok = h3_text_projection_accumulate(projection, 0, hidden, tokens, sum,
                                           error, error_size) &&
             h3_text_projection_finish(projection, sum, tokens, output, error,
                                       error_size);
    free(sum);
    return ok;
}
