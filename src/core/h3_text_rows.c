/* Two diagnostics of the text rows a generation reads, for judging another
 * text encoder before the engine has one (docs/plans/QWEN35_ENCODER_PLAN.ja.md,
 * Q0). H3_TEXT_INPUT_DUMP writes what the text encoder is given and the
 * rows it gives; H3_TEXT_ROWS_FILE takes the rows from a file, computed
 * elsewhere from such a dump, in place of the text encoder and of Qwen's
 * vision tower. Neither is set by the app. */
#include "h3_private.h"

#include "h3_safetensors.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum { TEXT_ROWS_MAX = 65536 };

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

/* `embedding`, BF16 [rows, 5120], and optionally `tags`, U8 [rows]: 1 for a
 * language row and 0 for a row of a picture, its two boundary rows
 * included. Without `tags` every row is language. */
int h3_text_rows_load(const char *path, h3_text_embedding *output,
                      char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (!path || !output) {
        fail(error, error_size, "invalid text rows arguments");
        return 0;
    }
    h3_st_header header;
    if (!h3_st_read_header(path, &header, error, error_size)) return 0;
    int ok = 0;
    uint16_t *values = NULL;
    uint8_t *tags = NULL;
    const h3_st_tensor *embedding = h3_st_find(&header, "embedding");
    if (!embedding || embedding->dtype != H3_DTYPE_BF16 ||
        embedding->ndim != 2 || !embedding->shape[0] ||
        embedding->shape[0] > TEXT_ROWS_MAX ||
        embedding->shape[1] != H3_TEXT_HIDDEN_SIZE) {
        fail(error, error_size, "H3_TEXT_ROWS_FILE: %s has no BF16 "
             "`embedding` of [rows, %u]", path, H3_TEXT_HIDDEN_SIZE);
        goto done;
    }
    size_t rows = (size_t)embedding->shape[0];
    size_t count = rows * H3_TEXT_HIDDEN_SIZE;
    values = malloc(count * sizeof(*values));
    if (!values) {
        fail(error, error_size, "out of memory reading the text rows");
        goto done;
    }
    if (!h3_st_read_data(&header, embedding, values, count * sizeof(*values),
                         error, error_size)) goto done;
    for (size_t index = 0; index < count; index++) {
        if ((values[index] & 0x7f80u) == 0x7f80u) {
            fail(error, error_size, "H3_TEXT_ROWS_FILE: row %zu of %s has a "
                 "non-finite value", index / H3_TEXT_HIDDEN_SIZE, path);
            goto done;
        }
    }
    const h3_st_tensor *tagged = h3_st_find(&header, "tags");
    if (tagged) {
        if (tagged->dtype != H3_DTYPE_U8 || tagged->ndim != 1 ||
            tagged->shape[0] != rows) {
            fail(error, error_size, "H3_TEXT_ROWS_FILE: `tags` of %s is not "
                 "U8 of its %zu rows", path, rows);
            goto done;
        }
        tags = malloc(rows);
        if (!tags) {
            fail(error, error_size, "out of memory reading the text rows");
            goto done;
        }
        if (!h3_st_read_data(&header, tagged, tags, rows, error, error_size))
            goto done;
        for (size_t row = 0; row < rows; row++) {
            if (tags[row] > 1) {
                fail(error, error_size, "H3_TEXT_ROWS_FILE: tag %u at row "
                     "%zu of %s is neither 0 nor 1", tags[row], row, path);
                goto done;
            }
        }
    }
    output->tokens = rows;
    output->width = H3_TEXT_HIDDEN_SIZE;
    output->values = values;
    output->tags = tags;
    values = NULL;
    tags = NULL;
    ok = 1;
done:
    free(values);
    free(tags);
    h3_st_free_header(&header);
    return ok;
}

static int write_file(const char *directory, const char *name,
                      const void *bytes, size_t size,
                      char *error, size_t error_size) {
    char *path = h3_path(directory, name);
    if (!path) {
        fail(error, error_size, "out of memory naming a text input dump");
        return 0;
    }
    FILE *file = fopen(path, "wb");
    int ok = file && (!size || fwrite(bytes, 1, size, file) == size);
    if (file && fclose(file) != 0) ok = 0;
    if (!ok)
        fail(error, error_size, "H3_TEXT_INPUT_DUMP: cannot write %s: %s",
             path, strerror(errno));
    free(path);
    return ok;
}

static int dump_directory(const char *directory, char *error,
                          size_t error_size) {
    if (mkdir(directory, 0755) == 0 || errno == EEXIST) return 1;
    fail(error, error_size, "H3_TEXT_INPUT_DUMP: cannot create %s: %s",
         directory, strerror(errno));
    return 0;
}

/* image_<n>.f32, the pixels Qwen's vision tower is given: F32 [3, height,
 * width], RGB in [0,1]; and image_<n>.txt, "<height> <width>". n counts the
 * pictures from 1 in the order the presentation labels them. */
int h3_text_dump_image(const char *directory, size_t ordinal,
                       const float *pixels, int height, int width,
                       char *error, size_t error_size) {
    if (!directory || !pixels || height <= 0 || width <= 0) {
        fail(error, error_size, "invalid text input dump arguments");
        return 0;
    }
    if (!dump_directory(directory, error, error_size)) return 0;
    char name[64], shape[64];
    snprintf(name, sizeof(name), "image_%zu.f32", ordinal);
    if (!write_file(directory, name, pixels,
                    (size_t)3 * (size_t)height * (size_t)width *
                        sizeof(*pixels), error, error_size)) return 0;
    snprintf(name, sizeof(name), "image_%zu.txt", ordinal);
    int length = snprintf(shape, sizeof(shape), "%d %d\n", height, width);
    return write_file(directory, name, shape, (size_t)length,
                      error, error_size);
}

/* prompt.txt, the prompt as given; rows.bf16, the text rows [rows, 5120];
 * tags.u8, one tag per row; inputs.txt, "images <n>", "rows <n>" and
 * "width <n>", written last. */
int h3_text_dump_rows(const char *directory, const char *prompt,
                      size_t image_count, const h3_text_embedding *text,
                      char *error, size_t error_size) {
    if (!directory || !prompt || !text || !text->values) {
        fail(error, error_size, "invalid text input dump arguments");
        return 0;
    }
    if (!dump_directory(directory, error, error_size)) return 0;
    uint8_t *tags = malloc(text->tokens ? text->tokens : 1);
    if (!tags) {
        fail(error, error_size, "out of memory dumping the text rows");
        return 0;
    }
    if (text->tags) memcpy(tags, text->tags, text->tokens);
    else memset(tags, 1, text->tokens);
    char summary[128];
    int length = snprintf(summary, sizeof(summary),
                          "images %zu\nrows %zu\nwidth %zu\n", image_count,
                          text->tokens, text->width);
    int ok = write_file(directory, "prompt.txt", prompt, strlen(prompt),
                        error, error_size) &&
        write_file(directory, "rows.bf16", text->values,
                   text->tokens * text->width * sizeof(*text->values),
                   error, error_size) &&
        write_file(directory, "tags.u8", tags, text->tokens,
                   error, error_size) &&
        write_file(directory, "inputs.txt", summary, (size_t)length,
                   error, error_size);
    free(tags);
    return ok;
}

int h3_text_projection_choose(const h3_params *params,
                              h3_text_projection_choice *choice,
                              char *error, size_t error_size) {
    memset(choice, 0, sizeof(*choice));
    choice->strength = 1.0f;
    snprintf(choice->strength_text, sizeof(choice->strength_text), "1");
    if (params && params->text_projection && params->text_projection[0]) {
        choice->projection = params->text_projection;
        choice->encoder = params->text_encoder_directory &&
            params->text_encoder_directory[0] ?
            params->text_encoder_directory : NULL;
        choice->lora = params->text_encoder_lora &&
            params->text_encoder_lora[0] ? params->text_encoder_lora : NULL;
        if (params->text_encoder_lora_strength != 0.0f) {
            if (!isfinite(params->text_encoder_lora_strength)) {
                snprintf(error, error_size, "the text encoder's LoRA "
                         "strength is not a number");
                return 0;
            }
            choice->strength = params->text_encoder_lora_strength;
            snprintf(choice->strength_text, sizeof(choice->strength_text),
                     "%.9g", (double)choice->strength);
        }
        return 1;
    }
    const char *projection = h3_option("H3_TEXT_PROJECTION");
    if (!projection || !projection[0]) {
        const char *lora = h3_option("H3_TEXT_PROJECTION_LORA");
        if (lora && lora[0]) {
            snprintf(error, error_size,
                     "H3_TEXT_PROJECTION_LORA needs H3_TEXT_PROJECTION");
            return 0;
        }
        return 1;
    }
    choice->projection = projection;
    const char *encoder = h3_option("H3_TEXT_PROJECTION_ENCODER");
    choice->encoder = encoder && encoder[0] ? encoder : NULL;
    const char *lora = h3_option("H3_TEXT_PROJECTION_LORA");
    choice->lora = lora && lora[0] ? lora : NULL;
    const char *strength = h3_option("H3_TEXT_PROJECTION_LORA_STRENGTH");
    if (strength && strength[0]) {
        char *end = NULL;
        choice->strength = strtof(strength, &end);
        if (!end || *end || !isfinite(choice->strength)) {
            snprintf(error, error_size, "H3_TEXT_PROJECTION_LORA_STRENGTH is "
                     "not a number: %s", strength);
            return 0;
        }
        snprintf(choice->strength_text, sizeof(choice->strength_text), "%s",
                 strength);
    }
    return 1;
}
