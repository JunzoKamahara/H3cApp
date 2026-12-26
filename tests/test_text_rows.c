/* External text rows (Issue #19): h3_text_rows_parse's strict reading of
 * the safetensors file H3cApp's API takes, the digest that names the rows
 * (and keys the conditioning cache), and the request checks shared by the
 * plan and the generation. No GPU, no weights.
 *
 *   ./h3_text_rows_tests */
#include "h3.h"
#include "h3_private.h"
#include <unistd.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks;

static void check(int condition, const char *what) {
    checks++;
    if (condition) return;
    fprintf(stderr, "FAIL tests/test_text_rows.c: %s\n", what);
    exit(1);
}

#define WIDTH H3_EXTERNAL_TEXT_WIDTH
#define META "\"__metadata__\":{\"format_version\":\"1\"," \
    "\"target_space\":\"minimax-h3-text-5120-pre-refiner\"," \
    "\"source_profile\":\"qwen3-vl-32b-l50-pre-final-norm\"," \
    "\"modality\":\"text\"}"

typedef struct {
    unsigned char *bytes;
    size_t size;
} blob;

/* 8-byte length, the header, then `data` (data_size bytes). */
static blob make(const char *header, const void *data, size_t data_size) {
    size_t header_size = strlen(header);
    blob out = {malloc(8 + header_size + data_size + 1), 8 + header_size +
                                                         data_size};
    for (int i = 0; i < 8; i++)
        out.bytes[i] = (unsigned char)((uint64_t)header_size >> (8 * i));
    memcpy(out.bytes + 8, header, header_size);
    if (data_size) memcpy(out.bytes + 8 + header_size, data, data_size);
    return out;
}

static char *format(const char *pattern, ...) {
    static char text[8][4096];
    static int slot;
    char *out = text[slot++ & 7];
    va_list arguments;
    va_start(arguments, pattern);
    vsnprintf(out, sizeof(text[0]), pattern, arguments);
    va_end(arguments);
    return out;
}

/* rows x WIDTH BF16 values (small finite numbers from `seed`), then
 * `tag_bytes` tags of value `tag`. */
static unsigned char *payload(size_t rows, unsigned seed, size_t tag_bytes,
                              unsigned char tag) {
    size_t value_bytes = rows * WIDTH * 2;
    unsigned char *data = malloc(value_bytes + tag_bytes + 1);
    uint16_t *values = (uint16_t *)data;
    uint32_t state = seed * 2654435761u + 1;
    for (size_t i = 0; i < rows * WIDTH; i++) {
        state = state * 1664525u + 1013904223u;
        /* sign, an exponent around 1.0, any mantissa: always finite */
        values[i] = (uint16_t)((state >> 16 & 0x8000u) | 0x3f00u |
                               (state >> 8 & 0x7fu));
    }
    memset(data + value_bytes, tag, tag_bytes);
    return data;
}

static const char *tensors(size_t rows, int with_tags) {
    size_t value_bytes = rows * WIDTH * 2;
    if (!with_tags)
        return format("\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%d],"
                      "\"data_offsets\":[0,%zu]}", rows, WIDTH, value_bytes);
    return format("\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%d],"
                  "\"data_offsets\":[0,%zu]},\"tags\":{\"dtype\":\"U8\","
                  "\"shape\":[%zu],\"data_offsets\":[%zu,%zu]}",
                  rows, WIDTH, value_bytes, rows, value_bytes,
                  value_bytes + rows);
}

static int parse(blob file, h3_text_rows *rows, char *error) {
    int ok = h3_text_rows_parse(file.bytes, file.size, rows, error, 512);
    free(file.bytes);
    return ok;
}

/* The file is refused, with a reason, and leaves *rows empty. */
static void refused(blob file, const char *what) {
    h3_text_rows rows;
    char error[512] = "";
    int ok = parse(file, &rows, error);
    if (ok) fprintf(stderr, "accepted: %s\n", what);
    check(!ok, what);
    check(error[0] != '\0', "a refusal says why");
    check(!rows.values && !rows.tags && !rows.rows, "a refusal keeps nothing");
}

static void accepted(blob file, const char *what, h3_text_rows *rows) {
    char error[512] = "";
    int ok = parse(file, rows, error);
    if (!ok) fprintf(stderr, "refused (%s): %s\n", what, error);
    check(ok, what);
}

int main(void) {
    const size_t rows = 7;
    const size_t value_bytes = rows * WIDTH * 2;
    unsigned char *with_tags = payload(rows, 1, rows, 1);
    char digest[65];

    /* ---- accepted, and the same rows give the same digest ---- */
    h3_text_rows a, b;
    accepted(make(format("{%s,%s}", tensors(rows, 1), META), with_tags,
                  value_bytes + rows), "embedding, tags and metadata", &a);
    check(a.rows == rows && a.values && a.tags, "rows copied out");
    check(!memcmp(a.values, with_tags, value_bytes), "values as given");
    check(a.tags[0] == 1 && a.tags[rows - 1] == 1, "tags as given");
    check(!strcmp(a.source, H3_EXTERNAL_TEXT_SOURCE_QWEN3_VL_32B), "source");
    check(strlen(a.digest) == 64, "a 64-digit digest");
    check(h3_text_rows_digest(a.values, a.tags, a.rows, a.source, digest) &&
          !strcmp(digest, a.digest), "the digest is h3_text_rows_digest");
    check(h3_text_rows_digest(a.values, NULL, a.rows, a.source, digest) &&
          !strcmp(digest, a.digest), "NULL tags digest as all 1");

    accepted(make(format("{%s,%s}", tensors(rows, 0), META), with_tags,
                  value_bytes), "tags left out", &b);
    check(b.tags && b.tags[0] == 1 && b.tags[rows - 1] == 1,
          "left-out tags become 1");
    check(!strcmp(a.digest, b.digest), "tags left out: the same digest");
    h3_text_rows_free(&b);

    /* Order, spacing and padding of the header do not change the rows. */
    const char *spaced = format(
        "{ \"__metadata__\" : {\"modality\":\"text\",\"source_profile\":"
        "\"qwen3-vl-32b-l50-pre-final-norm\",\"target_space\":"
        "\"minimax-h3-text-5120-pre-refiner\",\"format_version\":\"1\"},\n"
        "  \"tags\": {\"data_offsets\": [%zu, %zu], \"shape\": [%zu], "
        "\"dtype\": \"U8\"},\n  \"embedding\": {\"shape\": [%zu, %d], "
        "\"dtype\": \"BF16\", \"data_offsets\": [0, %zu]} }        ",
        value_bytes, value_bytes + rows, rows, rows, WIDTH, value_bytes);
    accepted(make(spaced, with_tags, value_bytes + rows),
             "reordered, spaced, padded header", &b);
    check(!strcmp(a.digest, b.digest), "reordered header: the same digest");
    h3_text_rows_free(&b);

    /* Tags stored before the embedding. */
    {
        unsigned char *swapped = malloc(value_bytes + rows);
        memset(swapped, 1, rows);
        memcpy(swapped + rows, with_tags, value_bytes);
        accepted(make(format("{\"tags\":{\"dtype\":\"U8\",\"shape\":[%zu],"
                             "\"data_offsets\":[0,%zu]},\"embedding\":{"
                             "\"dtype\":\"BF16\",\"shape\":[%zu,%d],"
                             "\"data_offsets\":[%zu,%zu]},%s}", rows, rows,
                             rows, WIDTH, rows, rows + value_bytes, META),
                      swapped, value_bytes + rows), "tags stored first", &b);
        check(!strcmp(a.digest, b.digest), "tags first: the same digest");
        h3_text_rows_free(&b);
        free(swapped);
    }

    /* One value changed: another digest. */
    {
        unsigned char *changed = malloc(value_bytes + rows);
        memcpy(changed, with_tags, value_bytes + rows);
        ((uint16_t *)changed)[rows * WIDTH / 2] ^= 1;
        accepted(make(format("{%s,%s}", tensors(rows, 1), META), changed,
                      value_bytes + rows), "one value changed", &b);
        check(strcmp(a.digest, b.digest) != 0, "one value: another digest");
        h3_text_rows_free(&b);
        free(changed);
    }
    /* Another row count or source: another digest. */
    check(h3_text_rows_digest(a.values, a.tags, rows - 1, a.source, digest) &&
          strcmp(digest, a.digest) != 0, "fewer rows: another digest");
    check(h3_text_rows_digest(a.values, a.tags, rows, "other", digest) &&
          strcmp(digest, a.digest) != 0, "another source: another digest");

    /* The smallest and the largest row counts. */
    {
        unsigned char *one = payload(1, 2, 0, 1);
        accepted(make(format("{%s,%s}", tensors(1, 0), META), one, WIDTH * 2),
                 "one row", &b);
        h3_text_rows_free(&b);
        free(one);
        size_t most = H3_EXTERNAL_TEXT_MAX_ROWS;
        unsigned char *many = payload(most, 3, most, 1);
        accepted(make(format("{%s,%s}", tensors(most, 1), META), many,
                      most * WIDTH * 2 + most), "2048 rows", &b);
        check(b.rows == most, "2048 rows copied");
        h3_text_rows_free(&b);
        free(many);
        unsigned char *too_many = payload(most + 1, 3, 0, 1);
        refused(make(format("{%s,%s}", tensors(most + 1, 0), META), too_many,
                     (most + 1) * WIDTH * 2), "2049 rows");
        free(too_many);
    }

    /* ---- refused: the frame of the file ---- */
    {
        blob tiny = {malloc(4), 4};
        memset(tiny.bytes, 0, 4);
        refused(tiny, "shorter than 8 bytes");
        blob big = make("{}", NULL, 0);
        uint64_t length = (uint64_t)H3_EXTERNAL_TEXT_MAX_HEADER + 1;
        for (int i = 0; i < 8; i++) big.bytes[i] = (unsigned char)(length >> (8 * i));
        refused(big, "header length over 256 KiB");
        blob past = make(format("{%s,%s}", tensors(rows, 0), META), with_tags,
                         value_bytes);
        uint64_t beyond = past.size;  /* longer than the file */
        for (int i = 0; i < 8; i++) past.bytes[i] = (unsigned char)(beyond >> (8 * i));
        refused(past, "header length past the end");
        refused(make(format("{%s,%s", tensors(rows, 0), META), with_tags,
                     value_bytes), "unterminated JSON");
        refused(make(format("{%s,%s}x", tensors(rows, 0), META), with_tags,
                     value_bytes), "a byte after the JSON object");
        refused(make(format("{%s,%s}", tensors(rows, 0), META), with_tags,
                     value_bytes - 1), "truncated data");
        refused(make(format("{%s,%s}", tensors(rows, 0), META), with_tags,
                     value_bytes + 1), "a trailing data byte");
        refused(make("{" META "}", NULL, 0), "no embedding");
    }

    /* ---- refused: keys ---- */
    refused(make(format("{%s,%s,%s}", tensors(rows, 0), tensors(rows, 0), META),
                 with_tags, value_bytes), "embedding named twice");
    refused(make(format("{%s,%s,%s}", tensors(rows, 0), META, META),
                 with_tags, value_bytes), "metadata named twice");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"dtype\":\"BF16\","
                        "\"shape\":[%zu,%d],\"data_offsets\":[0,%zu]},%s}",
                        rows, WIDTH, value_bytes, META), with_tags,
                 value_bytes), "a tensor field named twice");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%d],"
                        "\"data_offsets\":[0,%zu],\"extra\":1},%s}",
                        rows, WIDTH, value_bytes, META), with_tags,
                 value_bytes), "an unknown tensor field");
    refused(make(format("{%s,\"ids\":{\"dtype\":\"U8\",\"shape\":[%zu],"
                        "\"data_offsets\":[%zu,%zu]},%s}", tensors(rows, 0),
                        rows, value_bytes, value_bytes + rows, META),
                 with_tags, value_bytes + rows), "an extra tensor");

    /* ---- refused: metadata ---- */
    refused(make(format("{%s}", tensors(rows, 0)), with_tags, value_bytes),
            "no metadata");
    const char *metadata_cases[][2] = {
        {"{\"format_version\":\"2\",\"target_space\":\"minimax-h3-text-5120-pre-refiner\","
         "\"source_profile\":\"qwen3-vl-32b-l50-pre-final-norm\",\"modality\":\"text\"}",
         "format_version 2"},
        {"{\"format_version\":\"1\",\"target_space\":\"minimax-h3-text-5376\","
         "\"source_profile\":\"qwen3-vl-32b-l50-pre-final-norm\",\"modality\":\"text\"}",
         "another target_space"},
        {"{\"format_version\":\"1\",\"target_space\":\"minimax-h3-text-5120-pre-refiner\","
         "\"source_profile\":\"qwen3-vl-4b-l28\",\"modality\":\"text\"}",
         "an unknown source_profile"},
        {"{\"format_version\":\"1\",\"target_space\":\"minimax-h3-text-5120-pre-refiner\","
         "\"source_profile\":\"qwen3-vl-32b-l50-pre-final-norm\",\"modality\":\"image\"}",
         "modality image"},
        {"{\"format_version\":\"1\",\"target_space\":\"minimax-h3-text-5120-pre-refiner\","
         "\"source_profile\":\"qwen3-vl-32b-l50-pre-final-norm\"}",
         "modality missing"},
        {"{\"format_version\":\"1\",\"target_space\":\"minimax-h3-text-5120-pre-refiner\","
         "\"source_profile\":\"qwen3-vl-32b-l50-pre-final-norm\",\"modality\":\"text\","
         "\"producer\":\"x\"}", "an unknown metadata key"},
        {"{\"format_version\":\"1\",\"format_version\":\"1\",\"target_space\":"
         "\"minimax-h3-text-5120-pre-refiner\",\"source_profile\":"
         "\"qwen3-vl-32b-l50-pre-final-norm\",\"modality\":\"text\"}",
         "a metadata key twice"},
        {"{\"format_version\":\"1\",\"target_space\":\"minimax-h3-text-5120-pre-refiner\","
         "\"source_profile\":\"qwen3-vl-32b-l50-pre-final-norm\",\"modality\":\"t\\u00e9xt\"}",
         "a non-ASCII escape"},
        {"{\"format_version\":1,\"target_space\":\"minimax-h3-text-5120-pre-refiner\","
         "\"source_profile\":\"qwen3-vl-32b-l50-pre-final-norm\",\"modality\":\"text\"}",
         "a metadata number"},
    };
    for (size_t i = 0; i < sizeof(metadata_cases) / sizeof(metadata_cases[0]); i++)
        refused(make(format("{%s,\"__metadata__\":%s}", tensors(rows, 0),
                            metadata_cases[i][0]), with_tags, value_bytes),
                metadata_cases[i][1]);

    /* ---- refused: dtype, shape, offsets ---- */
    refused(make(format("{\"embedding\":{\"dtype\":\"F32\",\"shape\":[%zu,%d],"
                        "\"data_offsets\":[0,%zu]},%s}", rows, WIDTH,
                        value_bytes, META), with_tags, value_bytes), "F32");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[1,%zu,%d],"
                        "\"data_offsets\":[0,%zu]},%s}", rows, WIDTH,
                        value_bytes, META), with_tags, value_bytes),
            "[1, N, 5120] (batch axis kept)");
    {
        size_t projected = rows * 5376 * 2;
        unsigned char *wide = payload(rows * 2, 4, 0, 1);
        refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,5376],"
                            "\"data_offsets\":[0,%zu]},%s}", rows, projected,
                            META), wide, projected), "5376 wide (projected)");
        free(wide);
    }
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[0,%d],"
                        "\"data_offsets\":[0,0]},%s}", WIDTH, META), NULL, 0),
            "0 rows");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%d],"
                        "\"data_offsets\":[%zu,0]},%s}", rows, WIDTH,
                        value_bytes, META), with_tags, value_bytes),
            "begin after end");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%d],"
                        "\"data_offsets\":[0,%zu]},%s}", rows, WIDTH,
                        value_bytes - 2, META), with_tags, value_bytes - 2),
            "offsets shorter than the shape");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%d],"
                        "\"data_offsets\":[2,%zu]},%s}", rows, WIDTH,
                        value_bytes + 2, META), with_tags, value_bytes + 2),
            "a gap before the first tensor");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%d],"
                        "\"data_offsets\":[0,%zu]},\"tags\":{\"dtype\":\"U8\","
                        "\"shape\":[%zu],\"data_offsets\":[%zu,%zu]},%s}",
                        rows, WIDTH, value_bytes, rows, value_bytes - 1,
                        value_bytes - 1 + rows, META), with_tags,
                 value_bytes + rows - 1), "overlapping tensors");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%d],"
                        "\"data_offsets\":[0,%zu]},\"tags\":{\"dtype\":\"U8\","
                        "\"shape\":[%zu],\"data_offsets\":[%zu,%zu]},%s}",
                        rows, WIDTH, value_bytes, rows, value_bytes + 1,
                        value_bytes + 1 + rows, META), with_tags,
                 value_bytes + rows + 1), "a gap between tensors");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":"
                        "[4611686018427387904,%d],\"data_offsets\":[0,0]},%s}",
                        WIDTH, META), NULL, 0), "a row count that overflows");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":"
                        "[99999999999999999999,%d],\"data_offsets\":[0,0]},%s}",
                        WIDTH, META), NULL, 0), "a number past 64 bits");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[07,%d],"
                        "\"data_offsets\":[0,%zu]},%s}", WIDTH, value_bytes,
                        META), with_tags, value_bytes), "a leading zero");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[7.0,%d],"
                        "\"data_offsets\":[0,%zu]},%s}", WIDTH, value_bytes,
                        META), with_tags, value_bytes), "a fraction");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%d],"
                        "\"data_offsets\":[0,%zu]},\"tags\":{\"dtype\":\"I64\","
                        "\"shape\":[%zu],\"data_offsets\":[%zu,%zu]},%s}",
                        rows, WIDTH, value_bytes, rows, value_bytes,
                        value_bytes + rows, META), with_tags,
                 value_bytes + rows), "tags of another dtype");
    refused(make(format("{\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%d],"
                        "\"data_offsets\":[0,%zu]},\"tags\":{\"dtype\":\"U8\","
                        "\"shape\":[%zu],\"data_offsets\":[%zu,%zu]},%s}",
                        rows, WIDTH, value_bytes, rows - 1, value_bytes,
                        value_bytes + rows - 1, META), with_tags,
                 value_bytes + rows - 1), "fewer tags than rows");

    /* ---- refused: values ---- */
    {
        unsigned char *bad = malloc(value_bytes + rows);
        uint16_t specials[] = {0x7fc0u /* NaN */, 0x7f80u /* +Inf */,
                               0xff80u /* -Inf */};
        const char *names[] = {"a NaN", "an Inf", "a -Inf"};
        for (int i = 0; i < 3; i++) {
            memcpy(bad, with_tags, value_bytes + rows);
            ((uint16_t *)bad)[rows * WIDTH - 1] = specials[i];
            refused(make(format("{%s,%s}", tensors(rows, 1), META), bad,
                         value_bytes + rows), names[i]);
        }
        for (int tag = 0; tag <= 2; tag += 2) {
            memcpy(bad, with_tags, value_bytes + rows);
            bad[value_bytes + 3] = (unsigned char)tag;
            refused(make(format("{%s,%s}", tensors(rows, 1), META), bad,
                         value_bytes + rows),
                    tag ? "a tag of 2" : "a picture tag (0) in format 1");
        }
        free(bad);
    }

    /* ---- the request checks (h3_external_text_check) ---- */
    {
        char error[512];
        h3_params params = H3_PARAMS_DEFAULT;
        check(!h3_external_text_given(&params), "a plain request");
        check(h3_external_text_check(&params, error, sizeof(error)),
              "a plain request passes");
        params.external_text_values = a.values;
        params.external_text_tags = a.tags;
        params.external_text_rows = a.rows;
        params.external_text_source = a.source;
        check(h3_external_text_given(&params), "an external request");
        check(h3_external_text_check(&params, error, sizeof(error)),
              "external rows pass");
        params.external_text_tags = NULL;
        check(h3_external_text_check(&params, error, sizeof(error)),
              "external rows without tags pass");

        h3_params changed = params;
        changed.external_text_source = "qwen3-vl-4b-l28";
        check(!h3_external_text_check(&changed, error, sizeof(error)),
              "an unknown source is refused");
        changed = params;
        changed.external_text_source = NULL;
        check(!h3_external_text_check(&changed, error, sizeof(error)),
              "no source is refused");
        changed = params;
        changed.external_text_rows = 0;
        check(!h3_external_text_check(&changed, error, sizeof(error)),
              "0 rows are refused");
        changed = params;
        changed.external_text_values = NULL;
        check(!h3_external_text_check(&changed, error, sizeof(error)),
              "rows without values are refused");
        changed = params;
        changed.external_text_rows = H3_EXTERNAL_TEXT_MAX_ROWS + 1;
        check(!h3_external_text_check(&changed, error, sizeof(error)),
              "too many rows are refused");

        h3_reference reference = {H3_REFERENCE_IMAGE, "x.png", 0, 0, 0, 0};
        changed = params;
        changed.references = &reference;
        changed.reference_count = 1;
        check(!h3_external_text_check(&changed, error, sizeof(error)),
              "references are refused");
        /* An empty array from Swift or another caller may have an address. */
        changed = params;
        changed.references = &reference;
        changed.reference_count = 0;
        check(h3_external_text_check(&changed, error, sizeof(error)),
              "an empty reference array with an address is taken");
        changed = params;
        changed.first_frame = "x.png";
        check(!h3_external_text_check(&changed, error, sizeof(error)),
              "a first frame is refused");
        changed = params;
        changed.forced_audio_path = "x.wav";
        check(!h3_external_text_check(&changed, error, sizeof(error)),
              "a given sound is refused");
        changed = params;
        changed.continue_latent_path = "x.h3lt";
        check(!h3_external_text_check(&changed, error, sizeof(error)),
              "a continuation is refused");
        changed = params;
        changed.initial_latent_path = "x.h3lt";
        changed.denoise = 0.6f;
        check(h3_external_text_check(&changed, error, sizeof(error)),
              "an initial latent (regeneration, P2-4) is taken");
        changed = params;
        changed.text_projection = "key.safetensors";
        check(!h3_external_text_check(&changed, error, sizeof(error)),
              "a light text encoder is refused");
        setenv("H3_TEXT_ROWS_FILE", "rows.safetensors", 1);
        check(!h3_external_text_check(&params, error, sizeof(error)),
              "H3_TEXT_ROWS_FILE with them is refused");
        unsetenv("H3_TEXT_ROWS_FILE");
        setenv("H3_TEXT_PROJECTION", "key.safetensors", 1);
        check(!h3_external_text_check(&params, error, sizeof(error)),
              "H3_TEXT_PROJECTION with them is refused");
        unsetenv("H3_TEXT_PROJECTION");

        uint8_t *picture_tags = malloc(a.rows);
        memset(picture_tags, 1, a.rows);
        picture_tags[2] = 0;
        changed = params;
        changed.external_text_tags = picture_tags;
        check(!h3_external_text_check(&changed, error, sizeof(error)),
              "picture tags are refused");
        free(picture_tags);
        uint16_t *nan_values = malloc(value_bytes);
        memcpy(nan_values, a.values, value_bytes);
        nan_values[5] = 0x7fc0u;
        changed = params;
        changed.external_text_values = nan_values;
        check(!h3_external_text_check(&changed, error, sizeof(error)),
              "a non-finite value is refused");
        free(nan_values);
    }

    h3_text_rows_free(&a);
    check(!a.values && !a.rows, "free empties");
    h3_text_rows_free(&a);  /* twice is harmless */
    free(with_tags);
    /* h3_text_rows_write (Phase 1b): what the encoder gives, as a client
     * gets it - read back the same, refused when it could not be sent. */
    {
        const size_t counts[] = {1, 35, H3_EXTERNAL_TEXT_MAX_ROWS};
        for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); c++) {
            size_t n = counts[c];
            h3_text_rows written;
            memset(&written, 0, sizeof(written));
            written.rows = n;
            written.values = malloc(n * WIDTH * sizeof(uint16_t));
            for (size_t i = 0; i < n * WIDTH; i++)
                written.values[i] = (uint16_t)(0x3f80 + (i * 7919 % 0x40) - 0x20);
            snprintf(written.source, sizeof(written.source), "%s",
                     H3_EXTERNAL_TEXT_SOURCE_QWEN3_VL_32B);
            char expected[65];
            check(h3_text_rows_digest(written.values, NULL, n, written.source, expected),
                  "write: digest");
            void *bytes = NULL;
            size_t size = 0;
            char why[256];
            check(h3_text_rows_write(&written, &bytes, &size, why, sizeof(why)),
                  "write: written");
            size_t header_length = 0;
            for (int i = 7; i >= 0; i--)
                header_length = header_length << 8 | ((unsigned char *)bytes)[i];
            check(header_length % 8 == 0 &&
                  size == 8 + header_length + n * WIDTH * 2 + n,
                  "write: header length + data");
            h3_text_rows read_back;
            check(h3_text_rows_parse(bytes, size, &read_back, why, sizeof(why)),
                  "write: parsed back");
            check(read_back.rows == n && strcmp(read_back.digest, expected) == 0 &&
                  strcmp(read_back.source, written.source) == 0, "write: same digest");
            check(memcmp(read_back.values, written.values, n * WIDTH * 2) == 0,
                  "write: same values");
            for (size_t i = 0; i < n; i++)
                if (read_back.tags[i] != 1) check(0, "write: tags 1");
            h3_text_rows_free(&read_back);
            free(bytes);
            /* Given tags (all 1) write the same file. */
            written.tags = malloc(n);
            memset(written.tags, 1, n);
            void *again = NULL;
            size_t again_size = 0;
            check(h3_text_rows_write(&written, &again, &again_size, why, sizeof(why)) &&
                  again_size == size, "write: tags given");
            free(again);
            if (n == 35) {
                void *nothing = (void *)1;
                size_t nothing_size = 1;
                written.tags[3] = 0;
                check(!h3_text_rows_write(&written, &nothing, &nothing_size, why, sizeof(why)) &&
                      !nothing && !nothing_size && strstr(why, "tagged"), "write: a picture's tag refused");
                written.tags[3] = 1;
                written.values[100] = 0x7fc0; /* NaN */
                check(!h3_text_rows_write(&written, &nothing, &nothing_size, why, sizeof(why)),
                      "write: a NaN refused");
                written.values[100] = 0xff80; /* -Inf */
                check(!h3_text_rows_write(&written, &nothing, &nothing_size, why, sizeof(why)),
                      "write: an infinity refused");
                written.values[100] = 0x3f80;
                snprintf(written.source, sizeof(written.source), "qwen3-vl-4b");
                check(!h3_text_rows_write(&written, &nothing, &nothing_size, why, sizeof(why)) &&
                      strstr(why, "source_profile"), "write: unknown source refused");
                snprintf(written.source, sizeof(written.source), "%s",
                         H3_EXTERNAL_TEXT_SOURCE_QWEN3_VL_32B);
                written.rows = 0;
                check(!h3_text_rows_write(&written, &nothing, &nothing_size, why, sizeof(why)),
                      "write: 0 rows refused");
                written.rows = H3_EXTERNAL_TEXT_MAX_ROWS + 1;
                check(!h3_text_rows_write(&written, &nothing, &nothing_size, why, sizeof(why)),
                      "write: 2049 rows refused");
                written.rows = n;
                check(!h3_text_rows_write(NULL, &nothing, &nothing_size, why, sizeof(why)),
                      "write: no rows refused");
            }
            h3_text_rows_free(&written);
        }
        h3_text_rows unset;
        memset(&unset, 0, sizeof(unset));
        check(!h3_text_rows_encode(NULL, "a", &unset, NULL, NULL),
              "encode: no context refused");
    }
    /* ---- the prepared DiT's key (kept between generations when the app
     * keeps the model): the files the environment and the LoRAs give it ---- */
    {
        char lora_path[] = "/tmp/h3_prepared_key_lora_XXXXXX";
        char cache_path[] = "/tmp/h3_prepared_key_cache_XXXXXX";
        int lora_fd = mkstemp(lora_path), cache_fd = mkstemp(cache_path);
        check(lora_fd >= 0 && cache_fd >= 0, "prepared key: temp files");
        if (lora_fd >= 0 && cache_fd >= 0) {
            check(write(lora_fd, "a", 1) == 1 && write(cache_fd, "a", 1) == 1,
                  "prepared key: temp files written");
            unsetenv("H3_ATTENTION_CACHE");
            unsetenv("H3_INT8_STREAM_MLP");
            unsetenv("H3_ADALN_CURVE");
            h3_params params;
            memset(&params, 0, sizeof(params));
            params.frames = 25;
            params.steps = 8;
            params.dit_layers = 50;
            char *plain = h3_prepared_key("text", &params, 512, 512);
            char *again = h3_prepared_key("text", &params, 512, 512);
            check(plain && again && !strcmp(plain, again), "prepared key: same request, same key");
            setenv("H3_ATTENTION_CACHE", cache_path, 1);
            char *cached = h3_prepared_key("text", &params, 512, 512);
            setenv("H3_INT8_STREAM_MLP", "1", 1);
            char *streamed = h3_prepared_key("text", &params, 512, 512);
            check(cached && streamed && strcmp(plain, cached) && strcmp(cached, streamed),
                  "prepared key: the int8 cache file and MLP streaming are in it");
            check(write(cache_fd, "b", 1) == 1, "prepared key: cache file grows");
            char *rebuilt = h3_prepared_key("text", &params, 512, 512);
            check(rebuilt && strcmp(rebuilt, streamed), "prepared key: a rebuilt cache file is not the same");
            unsetenv("H3_ATTENTION_CACHE");
            unsetenv("H3_INT8_STREAM_MLP");
            setenv("H3_ADALN_CURVE", cache_path, 1);
            char *curve = h3_prepared_key("text", &params, 512, 512);
            check(curve && strcmp(curve, plain), "prepared key: the AdaLN curve file is in it");
            unsetenv("H3_ADALN_CURVE");
            h3_lora adapter = {.path = lora_path, .strength = 1.0f};
            params.loras = &adapter;
            params.lora_count = 1;
            char *with_lora = h3_prepared_key("text", &params, 512, 512);
            check(write(lora_fd, "b", 1) == 1, "prepared key: LoRA file grows");
            char *replaced = h3_prepared_key("text", &params, 512, 512);
            check(with_lora && replaced && strcmp(with_lora, plain) && strcmp(with_lora, replaced),
                  "prepared key: a LoRA file replaced under the same name is not the same");
            adapter.strength = 0.5f;
            char *weaker = h3_prepared_key("text", &params, 512, 512);
            check(weaker && strcmp(weaker, replaced), "prepared key: the LoRA strength is in it");
            free(plain); free(again); free(cached); free(streamed); free(rebuilt);
            free(curve); free(with_lora); free(replaced); free(weaker);
        }
        if (lora_fd >= 0) { close(lora_fd); unlink(lora_path); }
        if (cache_fd >= 0) { close(cache_fd); unlink(cache_path); }
    }
    printf("ok: %d checks (external text rows)\n", checks);
    return 0;
}
