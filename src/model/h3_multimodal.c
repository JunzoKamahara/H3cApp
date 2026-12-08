#include "h3_multimodal.h"

#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define H3_VISION_START UINT32_C(151652)
#define H3_VISION_END UINT32_C(151653)
#define H3_IMAGE_PAD UINT32_C(151655)
#define H3_VIDEO_PAD UINT32_C(151656)

typedef struct {
    uint32_t *values;
    size_t count;
    size_t capacity;
} h3_ids;

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int ids_reserve(h3_ids *ids, size_t extra) {
    if (extra > SIZE_MAX - ids->count) return 0;
    size_t needed = ids->count + extra;
    if (needed <= ids->capacity) return 1;
    size_t capacity = ids->capacity ? ids->capacity : 32;
    while (capacity < needed) {
        if (capacity > SIZE_MAX / 2) {
            capacity = needed;
            break;
        }
        capacity *= 2;
    }
    if (capacity > SIZE_MAX / sizeof(*ids->values)) return 0;
    uint32_t *values = realloc(ids->values, capacity * sizeof(*values));
    if (!values) return 0;
    ids->values = values;
    ids->capacity = capacity;
    return 1;
}

static int ids_append(h3_ids *ids, const uint32_t *values, size_t count) {
    if (!ids_reserve(ids, count)) return 0;
    if (count) memcpy(ids->values + ids->count, values,
                      count * sizeof(*values));
    ids->count += count;
    return 1;
}

static int ids_push(h3_ids *ids, uint32_t value) {
    return ids_append(ids, &value, 1);
}

static int tokenize_append(const h3_tokenizer *tokenizer, const char *text,
                           h3_ids *ids, char *error, size_t error_size) {
    uint32_t *values = NULL;
    size_t count = 0;
    if (!h3_tokenizer_encode(tokenizer, text, 0, &values, &count,
                             error, error_size)) return 0;
    int ok = ids_append(ids, values, count);
    h3_tokenizer_ids_free(values);
    if (!ok) fail(error, error_size,
                  "out of memory constructing multimodal token sequence");
    return ok;
}

static int build_positions(const h3_vision_output *const *images,
                           const h3_text_vision_span *spans,
                           size_t image_count, size_t sequence,
                           uint32_t *positions,
                           char *error, size_t error_size) {
    int64_t offset = 0;
    for (size_t image = 0; image < image_count; image++) {
        const h3_vision_output *vision = images[image];
        size_t start = spans[image].start;
        size_t end = start + spans[image].tokens;
        if (!vision || !start || start > sequence || end > sequence ||
            vision->grid_h < 2 || vision->grid_w < 2 ||
            vision->grid_h % 2 || vision->grid_w % 2) {
            fail(error, error_size, "invalid Qwen vision span geometry");
            return 0;
        }
        if (image == 0) {
            for (size_t axis = 0; axis < 3; axis++)
                for (size_t index = 0; index < start; index++)
                    positions[axis * sequence + index] = (uint32_t)index;
        }
        size_t merged_h = (size_t)vision->grid_h / 2;
        size_t merged_w = (size_t)vision->grid_w / 2;
        size_t length_max = merged_h > merged_w ? merged_h : merged_w;
        int64_t base = (int64_t)start + offset;
        int64_t next = (int64_t)start + (int64_t)length_max + offset;
        if (base < 0 || next < 0 ||
            (uint64_t)next + (uint64_t)(sequence - end) > UINT32_MAX) {
            fail(error, error_size, "multimodal mRoPE position overflow");
            return 0;
        }
        for (size_t index = start; index < end; index++)
            positions[index] = (uint32_t)base;
        size_t cursor = start;
        for (size_t row = 0; row < merged_h; row++) {
            for (size_t column = 0; column < merged_w; column++) {
                positions[sequence + cursor] = (uint32_t)(base + (int64_t)row);
                positions[2 * sequence + cursor] =
                    (uint32_t)(base + (int64_t)column);
                cursor++;
            }
        }
        if (cursor != end) {
            fail(error, error_size, "Qwen merged grid does not match token span");
            return 0;
        }
        for (size_t axis = 0; axis < 3; axis++)
            for (size_t index = end; index < sequence; index++)
                positions[axis * sequence + index] =
                    (uint32_t)(next + (int64_t)(index - end));
        offset += (int64_t)length_max - (int64_t)spans[image].tokens;
    }
    return 1;
}

/* count_only: a vision output with only its token count and grid set,
 * for h3_multimodal_*_token_count - the sequence is built the same way,
 * without embeddings. */
static int append_vision(h3_ids *ids, h3_text_vision_span *span,
                         const h3_vision_output *vision, uint32_t pad,
                         int count_only, char *error, size_t error_size) {
    if (!vision || !vision->tokens || vision->tokens > UINT32_MAX ||
        (!count_only && (!vision->merged || !vision->deepstack[0] ||
                         !vision->deepstack[1] || !vision->deepstack[2]))) {
        fail(error, error_size, "invalid Qwen vision output");
        return 0;
    }
    if (!ids_push(ids, H3_VISION_START)) return 0;
    span->start = ids->count;
    span->tokens = vision->tokens;
    span->width = vision->width;
    span->embeddings = vision->merged;
    for (size_t layer = 0; layer < H3_VISION_DEEPSTACKS; layer++)
        span->deepstack[layer] = vision->deepstack[layer];
    if (!ids_reserve(ids, vision->tokens + 1)) return 0;
    for (size_t token = 0; token < vision->tokens; token++)
        ids->values[ids->count++] = pad;
    ids->values[ids->count++] = H3_VISION_END;
    return 1;
}

/* CodecOPSD: the presentation with only the kept vision rows (span_keeps:
 * per span a byte per vision token, NULL keeps the span whole; a span keeps
 * at least its first token). Every other row stays. ids, tags and spans
 * are rewritten in place, the 3-axis positions are those of the dense
 * presentation at the kept rows (never recomputed), the spans' embeddings
 * and deepstack rows are gathered into *owned (freed by the caller), and
 * *dense_keep gets the row mask over the dense presentation. */
static int prune_presentation(h3_ids *ids, h3_text_vision_span *spans,
                              size_t span_count, const uint8_t *const *span_keeps,
                              uint8_t *tags, uint32_t **positions,
                              uint16_t **owned, uint8_t **dense_keep,
                              char *error, size_t error_size) {
    size_t dense = ids->count;
    uint8_t *keep = malloc(dense);
    if (!keep) {
        fail(error, error_size, "out of memory pruning the presentation");
        return 0;
    }
    memset(keep, 1, dense);
    for (size_t s = 0; s < span_count; s++) {
        if (!span_keeps[s]) continue;
        size_t any = 0;
        for (size_t t = 0; t < spans[s].tokens; t++) {
            keep[spans[s].start + t] = span_keeps[s][t] ? 1 : 0;
            any += keep[spans[s].start + t];
        }
        if (!any) keep[spans[s].start] = 1;
    }
    size_t kept = 0;
    for (size_t r = 0; r < dense; r++) kept += keep[r];
    uint32_t *packed = malloc(3 * kept * sizeof(*packed));
    if (!packed) {
        free(keep);
        fail(error, error_size, "out of memory pruning the presentation");
        return 0;
    }
    size_t row = 0;
    for (size_t r = 0; r < dense; r++) {
        if (!keep[r]) continue;
        for (size_t axis = 0; axis < 3; axis++)
            packed[axis * kept + row] = (*positions)[axis * dense + r];
        ids->values[row] = ids->values[r];
        tags[row] = tags[r];
        row++;
    }
    /* Each span's kept rows, embeddings and deepstack features. */
    for (size_t s = 0; s < span_count; s++) {
        size_t width = spans[s].width ? spans[s].width : H3_VISION_OUTPUT_WIDTH;
        size_t before = 0, tokens = 0;
        for (size_t r = 0; r < spans[s].start; r++) before += keep[r];
        for (size_t t = 0; t < spans[s].tokens; t++) tokens += keep[spans[s].start + t];
        if (span_keeps[s] && tokens != spans[s].tokens) {
            uint16_t *block = malloc(4 * tokens * width * sizeof(*block));
            if (!block) {
                free(keep); free(packed);
                fail(error, error_size, "out of memory pruning the presentation");
                return 0;
            }
            owned[s] = block;
            const uint16_t *sources[4] = {spans[s].embeddings, spans[s].deepstack[0],
                                          spans[s].deepstack[1], spans[s].deepstack[2]};
            for (size_t part = 0; part < 4; part++) {
                uint16_t *target = block + part * tokens * width;
                size_t out = 0;
                for (size_t t = 0; t < spans[s].tokens; t++)
                    if (keep[spans[s].start + t])
                        memcpy(target + (out++) * width, sources[part] + t * width,
                               width * sizeof(*target));
            }
            spans[s].embeddings = block;
            for (size_t layer = 0; layer < 3; layer++)
                spans[s].deepstack[layer] = block + (layer + 1) * tokens * width;
        }
        spans[s].start = before;
        spans[s].tokens = tokens;
    }
    ids->count = kept;
    free(*positions);
    *positions = packed;
    *dense_keep = keep;
    return 1;
}

static int encode_presentation(const char *weight_directory,
                               const char *projection_path,
                               const char *shader_source_path,
                               h3_ids *ids, h3_text_vision_span *spans,
                               const h3_vision_output *const *visions,
                               size_t span_count,
                               const uint8_t *const *span_keeps,
                               h3_text_progress progress,
                               void *progress_opaque,
                               h3_text_embedding *output,
                               char *error, size_t error_size) {
    if (!ids->count || ids->count > INT_MAX || ids->count > SIZE_MAX / 3 ||
        ids->count > SIZE_MAX / sizeof(uint32_t)) {
        fail(error, error_size, "multimodal presentation is too large");
        return 0;
    }
    uint32_t *positions = calloc(3 * ids->count, sizeof(*positions));
    uint8_t *tags = malloc(ids->count);
    if (!positions || !tags) {
        free(positions); free(tags);
        fail(error, error_size,
             "out of memory finalizing multimodal presentation");
        return 0;
    }
    memset(tags, 1, ids->count);
    for (size_t image = 0; image < span_count; image++) {
        size_t first = spans[image].start - 1;
        size_t count = spans[image].tokens + 2;
        if (first > ids->count || count > ids->count - first) {
            free(positions); free(tags);
            fail(error, error_size, "multimodal tag span overflow");
            return 0;
        }
        memset(tags + first, 0, count);
    }
    if (!build_positions(visions, spans, span_count, ids->count, positions,
                         error, error_size)) {
        free(positions); free(tags);
        return 0;
    }
    size_t dense_rows = ids->count;
    uint8_t *dense_keep = NULL;
    uint16_t **owned = NULL;
    int pruned = 0;
    for (size_t s = 0; span_keeps && s < span_count; s++) pruned |= span_keeps[s] != NULL;
    if (pruned) {
        owned = calloc(span_count, sizeof(*owned));
        if (!owned || !prune_presentation(ids, spans, span_count, span_keeps,
                                          tags, &positions, owned, &dense_keep,
                                          error, error_size)) {
            free(owned); free(positions); free(tags);
            if (!owned) fail(error, error_size, "out of memory pruning the presentation");
            return 0;
        }
    }
    int ok = projection_path ?
        h3_text_encode_multimodal_projected_bf16(
            weight_directory, projection_path, shader_source_path,
            ids->values, ids->count, spans, span_count, positions, tags,
            progress, progress_opaque, output, error, error_size) :
        h3_text_encode_multimodal_bf16(
            weight_directory, shader_source_path, ids->values, ids->count,
            spans, span_count, positions, tags, progress, progress_opaque,
            output, error, error_size);
    free(positions); free(tags);
    for (size_t s = 0; owned && s < span_count; s++) free(owned[s]);
    free(owned);
    if (ok && dense_keep) {
        output->dense_keep = dense_keep;
        output->dense_rows = dense_rows;
    } else {
        free(dense_keep);
    }
    return ok;
}

/* A picture's H3-grid keep mask (h x w) on Qwen's merged grid (height x
 * width, both spanning the picture): an output cell is kept when any input
 * cell it overlaps is (upstream vlm_drop.py _or_resize). */
static void or_resize(const uint8_t *keep, uint32_t h, uint32_t w,
                      size_t height, size_t width, uint8_t *out) {
    for (size_t y = 0; y < height; y++) {
        size_t y0 = y * h / height, y1 = ((y + 1) * h + height - 1) / height;
        if (y1 < y0 + 1) y1 = y0 + 1;
        for (size_t x = 0; x < width; x++) {
            size_t x0 = x * w / width, x1 = ((x + 1) * w + width - 1) / width;
            if (x1 < x0 + 1) x1 = x0 + 1;
            uint8_t any = 0;
            for (size_t i = y0; i < y1 && !any; i++)
                for (size_t j = x0; j < x1 && !any; j++) any = keep[i * w + j] != 0;
            out[y * width + x] = any;
        }
    }
}

/* A label and its image per picture, then the prompt. label has one %zu,
 * the picture's number from 1; prompt_limit cuts the prompt's own tokens
 * (0: no limit). */
static int build_pictures(const h3_tokenizer *tokenizer, const char *prompt,
                          const h3_vision_output *images, size_t image_count,
                          const char *label, size_t prompt_limit,
                          int count_only, h3_ids *ids,
                          h3_text_vision_span *spans,
                          const h3_vision_output **visions,
                          char *error, size_t error_size) {
    for (size_t image = 0; image < image_count; image++) {
        const h3_vision_output *vision = &images[image];
        char prefix[64];
        int length = snprintf(prefix, sizeof(prefix), label, image + 1);
        visions[image] = vision;
        if (length < 0 || (size_t)length >= sizeof(prefix) ||
            !tokenize_append(tokenizer, prefix, ids, error, error_size) ||
            !append_vision(ids, &spans[image], vision, H3_IMAGE_PAD,
                           count_only, error, error_size)) return 0;
    }
    size_t before = ids->count;
    if (!tokenize_append(tokenizer, prompt, ids, error, error_size)) return 0;
    if (ids->count == before) {
        fail(error, error_size, "the prompt is empty");
        return 0;
    }
    if (prompt_limit && ids->count - before > prompt_limit)
        ids->count = before + prompt_limit;
    return 1;
}

/* The FL2VA presentation: `<Picture n>: ` and its image per anchor, then
 * the prompt. */
static int build_fl2va(const h3_tokenizer *tokenizer, const char *prompt,
                       const h3_vision_output *images, size_t image_count,
                       int count_only, h3_ids *ids, h3_text_vision_span *spans,
                       const h3_vision_output **visions,
                       char *error, size_t error_size) {
    for (size_t image = 0; image < image_count; image++) {
        const h3_vision_output *vision = &images[image];
        char prefix[64];
        int length = snprintf(prefix, sizeof(prefix), "<Picture %zu>: ", image + 1);
        visions[image] = vision;
        if (length < 0 || (size_t)length >= sizeof(prefix) ||
            !tokenize_append(tokenizer, prefix, ids, error, error_size) ||
            !append_vision(ids, &spans[image], vision, H3_IMAGE_PAD,
                           count_only, error, error_size)) return 0;
    }
    return tokenize_append(tokenizer, prompt, ids, error, error_size);
}

static int image_edit_run(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *projection_path,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        const char *picture_label,
                        const uint8_t *const *picture_keeps,
                        const uint32_t *keep_h, const uint32_t *keep_w,
                        size_t prompt_limit, size_t *prompt_tokens,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (output) memset(output, 0, sizeof(*output));
    if (prompt_tokens) *prompt_tokens = 0;
    if (!tokenizer || !weight_directory || !shader_source_path || !prompt ||
        !*prompt || !images || !image_count || !output ||
        (picture_keeps && (!keep_h || !keep_w))) {
        fail(error, error_size, "invalid image edit presentation arguments");
        return 0;
    }
    h3_ids ids = {0};
    h3_text_vision_span *spans = calloc(image_count, sizeof(*spans));
    const h3_vision_output **visions = calloc(image_count, sizeof(*visions));
    int ok = 0;
    if (!spans || !visions) {
        fail(error, error_size, "out of memory constructing the edit presentation");
    } else if (build_pictures(tokenizer, prompt, images, image_count,
                              picture_label ? picture_label : "Picture %zu: ",
                              prompt_limit, 0, &ids, spans, visions, error,
                              error_size)) {
        if (prompt_tokens) {
            size_t last = spans[image_count - 1].start +
                          spans[image_count - 1].tokens + 1;
            *prompt_tokens = ids.count - last;
        }
        /* CodecOPSD: each picture's keep mask on its span's merged grid. */
        uint8_t **keeps = picture_keeps ? calloc(image_count, sizeof(*keeps))
                                        : NULL;
        int keep_ok = !picture_keeps || keeps;
        for (size_t p = 0; keeps && keep_ok && p < image_count; p++) {
            if (!picture_keeps[p] || !keep_h[p] || !keep_w[p]) continue;
            size_t mh = (size_t)images[p].grid_h / 2;
            size_t mw = (size_t)images[p].grid_w / 2;
            keeps[p] = mh * mw == spans[p].tokens ? malloc(mh * mw) : NULL;
            if (!keeps[p]) keep_ok = 0;
            else or_resize(picture_keeps[p], keep_h[p], keep_w[p], mh, mw,
                           keeps[p]);
        }
        if (!keep_ok)
            fail(error, error_size, "cannot map the CodecOPSD text encoder masks");
        else
            ok = encode_presentation(weight_directory, projection_path,
                shader_source_path, &ids, spans, visions, image_count,
                (const uint8_t *const *)keeps, progress, progress_opaque,
                output, error, error_size);
        for (size_t p = 0; keeps && p < image_count; p++) free(keeps[p]);
        free(keeps);
    }
    free(ids.values);
    free(spans);
    free(visions);
    return ok;
}

int h3_multimodal_encode_image_edit_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        const char *picture_label,
                        size_t prompt_limit, size_t *prompt_tokens,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size) {
    return image_edit_run(tokenizer, weight_directory, NULL,
                          shader_source_path, prompt, images, image_count,
                          picture_label, NULL, NULL, NULL, prompt_limit,
                          prompt_tokens,
                          progress, progress_opaque, output, error,
                          error_size);
}

int h3_multimodal_encode_image_edit_masked_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        const char *picture_label,
                        const uint8_t *const *picture_keeps,
                        const uint32_t *keep_h, const uint32_t *keep_w,
                        size_t prompt_limit, size_t *prompt_tokens,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size) {
    return image_edit_run(tokenizer, weight_directory, NULL,
                          shader_source_path, prompt, images, image_count,
                          picture_label, picture_keeps, keep_h, keep_w,
                          prompt_limit, prompt_tokens, progress,
                          progress_opaque, output, error, error_size);
}

int h3_multimodal_encode_image_edit_projected_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *projection_path,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        const char *picture_label,
                        size_t prompt_limit, size_t *prompt_tokens,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size) {
    if (!projection_path) {
        if (error && error_size) snprintf(error, error_size,
                                          "no light text encoder projection");
        return 0;
    }
    return image_edit_run(tokenizer, weight_directory, projection_path,
                          shader_source_path, prompt, images, image_count,
                          picture_label, NULL, NULL, NULL, prompt_limit,
                          prompt_tokens,
                          progress, progress_opaque, output, error,
                          error_size);
}

int h3_multimodal_image_edit_token_count(
                        const h3_tokenizer *tokenizer, const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        const char *picture_label,
                        size_t prompt_limit, size_t *tokens,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (tokens) *tokens = 0;
    if (!tokenizer || !prompt || !*prompt || !images || !image_count || !tokens) {
        fail(error, error_size, "invalid image edit token count arguments");
        return 0;
    }
    h3_ids ids = {0};
    h3_text_vision_span *spans = calloc(image_count, sizeof(*spans));
    const h3_vision_output **visions = calloc(image_count, sizeof(*visions));
    int ok = spans && visions &&
        build_pictures(tokenizer, prompt, images, image_count,
                       picture_label ? picture_label : "Picture %zu: ",
                       prompt_limit, 1, &ids, spans, visions, error, error_size);
    if (!spans || !visions)
        fail(error, error_size, "out of memory counting the edit's tokens");
    if (ok) *tokens = ids.count;
    free(ids.values);
    free(spans);
    free(visions);
    return ok;
}

static int fl2va_run(const h3_tokenizer *tokenizer,
                     const char *weight_directory,
                     const char *projection_path,
                     const char *shader_source_path,
                     const char *prompt,
                     const h3_vision_output *images, size_t image_count,
                     h3_text_progress progress, void *progress_opaque,
                     h3_text_embedding *output,
                     char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (output) memset(output, 0, sizeof(*output));
    if (!tokenizer || !weight_directory || !shader_source_path || !prompt ||
        !*prompt || !images || !image_count || !output) {
        fail(error, error_size, "invalid FL2VA multimodal presentation arguments");
        return 0;
    }
    h3_ids ids = {0};
    h3_text_vision_span *spans = calloc(image_count, sizeof(*spans));
    const h3_vision_output **visions = calloc(image_count, sizeof(*visions));
    int ok = 0;
    if (!spans || !visions) {
        fail(error, error_size, "out of memory constructing FL2VA presentation");
    } else if (build_fl2va(tokenizer, prompt, images, image_count, 0, &ids,
                           spans, visions, error, error_size)) {
        ok = encode_presentation(weight_directory, projection_path, shader_source_path,
            &ids, spans, visions, image_count, NULL, progress, progress_opaque,
            output, error, error_size);
    }
    free(ids.values);
    free(spans);
    free(visions);
    return ok;
}

int h3_multimodal_encode_fl2va_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size) {
    return fl2va_run(tokenizer, weight_directory, NULL, shader_source_path,
                     prompt, images, image_count, progress, progress_opaque,
                     output, error, error_size);
}

int h3_multimodal_encode_fl2va_projected_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *projection_path,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size) {
    if (!projection_path) {
        if (output) memset(output, 0, sizeof(*output));
        fail(error, error_size, "invalid FL2VA multimodal presentation arguments");
        return 0;
    }
    return fl2va_run(tokenizer, weight_directory, projection_path,
                     shader_source_path, prompt, images, image_count,
                     progress, progress_opaque, output, error, error_size);
}

int h3_multimodal_fl2va_token_count(const h3_tokenizer *tokenizer,
                                    const char *prompt,
                                    const h3_vision_output *images,
                                    size_t image_count, size_t *tokens,
                                    char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (tokens) *tokens = 0;
    if (!tokenizer || !prompt || !*prompt || !images || !image_count || !tokens) {
        fail(error, error_size, "invalid FL2VA token count arguments");
        return 0;
    }
    h3_ids ids = {0};
    h3_text_vision_span *spans = calloc(image_count, sizeof(*spans));
    const h3_vision_output **visions = calloc(image_count, sizeof(*visions));
    int ok = spans && visions &&
        build_fl2va(tokenizer, prompt, images, image_count, 1, &ids, spans,
                    visions, error, error_size);
    if (!spans || !visions)
        fail(error, error_size, "out of memory counting FL2VA tokens");
    if (ok) *tokens = ids.count;
    free(ids.values);
    free(spans);
    free(visions);
    return ok;
}

/* Checks the references and counts their Qwen vision spans. */
static int ref2va_spans(const h3_reference_presentation *references,
                        size_t reference_count, size_t *span_count,
                        char *error, size_t error_size) {
    size_t count = 0;
    int have_visual = 0;
    for (size_t index = 0; index < reference_count; index++) {
        const h3_reference_presentation *reference = &references[index];
        if (reference->kind == H3_PRESENTATION_IMAGE) {
            if (reference->has_audio || reference->vision_count != 1 ||
                !reference->vision) goto invalid;
            count++;
            have_visual = 1;
        } else if (reference->kind == H3_PRESENTATION_VIDEO) {
            if (!reference->vision || !reference->vision_count ||
                !reference->timestamps ||
                count > SIZE_MAX - reference->vision_count) goto invalid;
            count += reference->vision_count;
            have_visual = 1;
        } else if (reference->kind == H3_PRESENTATION_AUDIO) {
            if (!reference->has_audio || reference->vision ||
                reference->vision_count) goto invalid;
        } else if (reference->kind == H3_PRESENTATION_HIDDEN) {
            if (reference->has_audio || reference->vision ||
                reference->vision_count) goto invalid;
            /* A RefMod stands in for the visual Ref2VA needs; the prompt
             * is then encoded without any vision span. */
            have_visual = 1;
        } else goto invalid;
    }
    if (!have_visual) {
        fail(error, error_size,
             "Ref2VA audio requires an image or video reference");
        return 0;
    }
    *span_count = count;
    return 1;
invalid:
    fail(error, error_size, "invalid Ref2VA reference presentation");
    return 0;
}

/* The Ref2VA presentation: labels in exact request order, including
 * pending audio labels and per-block video timestamps, then the prompt. */
static int build_ref2va(const h3_tokenizer *tokenizer, const char *prompt,
                        const h3_reference_presentation *references,
                        size_t reference_count, size_t span_count,
                        int count_only, h3_ids *ids,
                        h3_text_vision_span *spans,
                        const h3_vision_output **visions,
                        char *error, size_t error_size) {
    size_t span_index = 0;
    size_t image_ordinal = 0, video_ordinal = 0, audio_ordinal = 0;
    for (size_t index = 0; index < reference_count; index++) {
        const h3_reference_presentation *reference = &references[index];
        char prefix[96];
        if (reference->has_audio) {
            int length = snprintf(prefix, sizeof(prefix), "<Audio %zu>: ",
                                  ++audio_ordinal);
            if (length < 0 || (size_t)length >= sizeof(prefix) ||
                !tokenize_append(tokenizer, prefix, ids,
                                 error, error_size)) return 0;
        }
        if (reference->kind == H3_PRESENTATION_AUDIO ||
            reference->kind == H3_PRESENTATION_HIDDEN) continue;
        if (reference->kind == H3_PRESENTATION_IMAGE) {
            int length = snprintf(prefix, sizeof(prefix), "<Picture %zu>: ",
                                  ++image_ordinal);
            visions[span_index] = reference->vision;
            if (length < 0 || (size_t)length >= sizeof(prefix) ||
                !tokenize_append(tokenizer, prefix, ids,
                                 error, error_size) ||
                !append_vision(ids, &spans[span_index], reference->vision,
                               H3_IMAGE_PAD, count_only,
                               error, error_size)) return 0;
            span_index++;
            continue;
        }
        video_ordinal++;
        for (size_t block = 0; block < reference->vision_count; block++) {
            if (!isfinite(reference->timestamps[block]) ||
                reference->timestamps[block] < 0.0) {
                fail(error, error_size, "invalid Ref2VA video timestamp");
                return 0;
            }
            if (block == 0) {
                int length = snprintf(prefix, sizeof(prefix), "<Video %zu>: ",
                                      video_ordinal);
                if (length < 0 || (size_t)length >= sizeof(prefix) ||
                    !tokenize_append(tokenizer, prefix, ids,
                                     error, error_size)) return 0;
            }
            int length = snprintf(prefix, sizeof(prefix), "<%.1f seconds>",
                                  reference->timestamps[block]);
            visions[span_index] = &reference->vision[block];
            if (length < 0 || (size_t)length >= sizeof(prefix) ||
                !tokenize_append(tokenizer, prefix, ids,
                                 error, error_size) ||
                !append_vision(ids, &spans[span_index],
                               &reference->vision[block], H3_VIDEO_PAD,
                               count_only, error, error_size)) return 0;
            span_index++;
        }
    }
    if (span_index != span_count) {
        fail(error, error_size, "invalid Ref2VA reference presentation");
        return 0;
    }
    return tokenize_append(tokenizer, prompt, ids, error, error_size);
}

static int ref2va_run(const h3_tokenizer *tokenizer,
                      const char *weight_directory,
                      const char *projection_path,
                      const char *shader_source_path, const char *prompt,
                      const h3_reference_presentation *references,
                      size_t reference_count, int count_only,
                      h3_text_progress progress, void *progress_opaque,
                      h3_text_embedding *output, size_t *tokens,
                      char *error, size_t error_size) {
    size_t span_count = 0;
    if (!ref2va_spans(references, reference_count, &span_count,
                      error, error_size)) return 0;
    h3_ids ids = {0};
    h3_text_vision_span *spans = calloc(span_count, sizeof(*spans));
    const h3_vision_output **visions = calloc(span_count, sizeof(*visions));
    int ok = 0;
    if (!spans || !visions) {
        fail(error, error_size, "out of memory constructing Ref2VA presentation");
    } else if (build_ref2va(tokenizer, prompt, references, reference_count,
                            span_count, count_only, &ids, spans, visions,
                            error, error_size)) {
        if (count_only) {
            *tokens = ids.count;
            ok = 1;
        } else if (span_count == 0) {
            /* Only hidden (RefMod) and audio references: the prompt alone,
             * through the same text-only path T2V uses, on the Ref2VA
             * weights. */
            ok = ids.count && ids.count <= INT_MAX &&
                 (projection_path ?
                  h3_text_encode_projected_bf16(
                      weight_directory, projection_path, shader_source_path,
                      ids.values, ids.count, progress, progress_opaque,
                      output, error, error_size) :
                  h3_text_encode_bf16(weight_directory, shader_source_path,
                                      ids.values, ids.count, progress,
                                      progress_opaque, output, error,
                                      error_size));
            if (!ok && (!error || !*error))
                fail(error, error_size, "Ref2VA prompt is empty");
        } else {
            /* CodecOPSD: each picture's keep mask on its span's merged
             * grid (spans follow the references, one per picture, one per
             * block of a video). */
            uint8_t **keeps = calloc(span_count, sizeof(*keeps));
            int keep_ok = keeps != NULL;
            size_t span = 0;
            for (size_t r = 0; keep_ok && r < reference_count; r++) {
                const h3_reference_presentation *reference = &references[r];
                if (reference->kind == H3_PRESENTATION_IMAGE) {
                    if (reference->vision_keep && reference->keep_h && reference->keep_w) {
                        size_t mh = (size_t)reference->vision->grid_h / 2;
                        size_t mw = (size_t)reference->vision->grid_w / 2;
                        keeps[span] = mh * mw == spans[span].tokens ?
                            malloc(mh * mw) : NULL;
                        if (!keeps[span]) keep_ok = 0;
                        else or_resize(reference->vision_keep, reference->keep_h,
                                       reference->keep_w, mh, mw, keeps[span]);
                    }
                    span++;
                } else if (reference->kind == H3_PRESENTATION_VIDEO) {
                    /* A video: one mask per block, in block order. */
                    size_t plane = (size_t)reference->keep_h * reference->keep_w;
                    for (size_t b = 0; keep_ok && b < reference->vision_count; b++) {
                        if (reference->vision_keep && plane) {
                            const h3_vision_output *vision = &reference->vision[b];
                            size_t mh = (size_t)vision->grid_h / 2;
                            size_t mw = (size_t)vision->grid_w / 2;
                            keeps[span + b] = mh * mw == spans[span + b].tokens ?
                                malloc(mh * mw) : NULL;
                            if (!keeps[span + b]) keep_ok = 0;
                            else or_resize(reference->vision_keep + b * plane,
                                           reference->keep_h, reference->keep_w,
                                           mh, mw, keeps[span + b]);
                        }
                    }
                    span += reference->vision_count;
                }
            }
            if (!keep_ok || span != span_count) {
                fail(error, error_size, "cannot map the CodecOPSD text encoder masks");
            } else {
                ok = encode_presentation(weight_directory, projection_path,
                    shader_source_path, &ids, spans, visions, span_count,
                    (const uint8_t *const *)keeps, progress, progress_opaque,
                    output, error, error_size);
            }
            for (size_t k = 0; keeps && k < span_count; k++) free(keeps[k]);
            free(keeps);
        }
    }
    free(ids.values);
    free(spans);
    free(visions);
    return ok;
}

int h3_multimodal_encode_ref2va_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_reference_presentation *references,
                        size_t reference_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (output) memset(output, 0, sizeof(*output));
    if (!tokenizer || !weight_directory || !shader_source_path || !prompt ||
        !*prompt || !references || !reference_count || !output) {
        fail(error, error_size, "invalid Ref2VA presentation arguments");
        return 0;
    }
    return ref2va_run(tokenizer, weight_directory, NULL, shader_source_path, prompt,
                      references, reference_count, 0, progress,
                      progress_opaque, output, NULL, error, error_size);
}

int h3_multimodal_encode_ref2va_projected_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *projection_path,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_reference_presentation *references,
                        size_t reference_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (output) memset(output, 0, sizeof(*output));
    if (!tokenizer || !weight_directory || !projection_path ||
        !shader_source_path || !prompt || !*prompt || !references ||
        !reference_count || !output) {
        fail(error, error_size, "invalid Ref2VA presentation arguments");
        return 0;
    }
    return ref2va_run(tokenizer, weight_directory, projection_path,
                      shader_source_path, prompt, references, reference_count,
                      0, progress, progress_opaque, output, NULL, error,
                      error_size);
}

int h3_multimodal_ref2va_token_count(
                        const h3_tokenizer *tokenizer, const char *prompt,
                        const h3_reference_presentation *references,
                        size_t reference_count, size_t *tokens,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (tokens) *tokens = 0;
    if (!tokenizer || !prompt || !*prompt || !references || !reference_count ||
        !tokens) {
        fail(error, error_size, "invalid Ref2VA token count arguments");
        return 0;
    }
    return ref2va_run(tokenizer, NULL, NULL, NULL, prompt, references,
                      reference_count, 1, NULL, NULL, NULL, tokens,
                      error, error_size);
}
