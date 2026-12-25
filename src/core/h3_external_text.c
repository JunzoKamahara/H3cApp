/* External text rows (Issue #19): a strict reader of the safetensors file
 * H3cApp's API takes in place of a prompt, the digest that names its rows,
 * and the checks of h3_params.external_text_* shared by the plan and the
 * generation. Unlike the diagnostic H3_TEXT_ROWS_FILE (h3_text_rows.c), it
 * reads from memory, trusts nothing in the file and accepts one layout. */
#include "h3_private.h"

#include <CommonCrypto/CommonDigest.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static const char *const h3_external_sources[] = H3_EXTERNAL_TEXT_SOURCES;

static int h3_external_source_known(const char *source) {
    if (!source) return 0;
    for (size_t i = 0; i < sizeof(h3_external_sources) /
                           sizeof(h3_external_sources[0]); i++)
        if (!strcmp(source, h3_external_sources[i])) return 1;
    return 0;
}

/* ---- A JSON reader for the header, no more than the layout needs ---- */

typedef struct {
    const char *text;
    size_t size;
    size_t at;
    char *error;
    size_t error_size;
} h3_json;

static void json_space(h3_json *json) {
    while (json->at < json->size &&
           (json->text[json->at] == ' ' || json->text[json->at] == '\t' ||
            json->text[json->at] == '\n' || json->text[json->at] == '\r'))
        json->at++;
}

static int json_expect(h3_json *json, char c) {
    json_space(json);
    if (json->at >= json->size || json->text[json->at] != c) {
        fail(json->error, json->error_size, "the header is not valid JSON "
             "(expected '%c' at byte %zu)", c, json->at);
        return 0;
    }
    json->at++;
    return 1;
}

static int json_peek(h3_json *json, char c) {
    json_space(json);
    return json->at < json->size && json->text[json->at] == c;
}

/* A string into out (NUL-terminated, at most out_size - 1 bytes). Escapes
 * are decoded; \u only below 0x80 (every name and value here is ASCII). */
static int json_string(h3_json *json, char *out, size_t out_size) {
    if (!json_expect(json, '"')) return 0;
    size_t length = 0;
    while (json->at < json->size) {
        unsigned char c = (unsigned char)json->text[json->at++];
        if (c == '"') {
            out[length] = '\0';
            return 1;
        }
        if (c < 0x20) break;
        if (c == '\\') {
            if (json->at >= json->size) break;
            char escape = json->text[json->at++];
            switch (escape) {
            case '"': c = '"'; break;
            case '\\': c = '\\'; break;
            case '/': c = '/'; break;
            case 'b': c = '\b'; break;
            case 'f': c = '\f'; break;
            case 'n': c = '\n'; break;
            case 'r': c = '\r'; break;
            case 't': c = '\t'; break;
            case 'u': {
                unsigned value = 0;
                for (int i = 0; i < 4; i++) {
                    if (json->at >= json->size) goto bad;
                    char h = json->text[json->at++];
                    value <<= 4;
                    if (h >= '0' && h <= '9') value |= (unsigned)(h - '0');
                    else if (h >= 'a' && h <= 'f') value |= (unsigned)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') value |= (unsigned)(h - 'A' + 10);
                    else goto bad;
                }
                if (value == 0 || value >= 0x80) {
                    fail(json->error, json->error_size, "the header has a "
                         "string with a character this format does not use");
                    return 0;
                }
                c = (unsigned char)value;
                break;
            }
            default: goto bad;
            }
        }
        if (length + 1 >= out_size) {
            fail(json->error, json->error_size, "the header has a string "
                 "longer than %zu bytes", out_size - 1);
            return 0;
        }
        out[length++] = (char)c;
    }
bad:
    fail(json->error, json->error_size, "the header has a malformed string");
    return 0;
}

/* A non-negative integer without sign, fraction, exponent or leading zero. */
static int json_uint(h3_json *json, uint64_t *value) {
    json_space(json);
    size_t start = json->at;
    uint64_t result = 0;
    while (json->at < json->size && json->text[json->at] >= '0' &&
           json->text[json->at] <= '9') {
        uint64_t digit = (uint64_t)(json->text[json->at] - '0');
        if (result > (UINT64_MAX - digit) / 10) {
            fail(json->error, json->error_size, "the header has a number too "
                 "large");
            return 0;
        }
        result = result * 10 + digit;
        json->at++;
    }
    size_t digits = json->at - start;
    if (!digits || (digits > 1 && json->text[start] == '0') ||
        (json->at < json->size &&
         (json->text[json->at] == '.' || json->text[json->at] == 'e' ||
          json->text[json->at] == 'E'))) {
        fail(json->error, json->error_size, "the header has a number that is "
             "not a plain non-negative integer");
        return 0;
    }
    *value = result;
    return 1;
}

/* [a, b, ...] of at most `capacity` integers. */
static int json_uint_array(h3_json *json, uint64_t *values, size_t capacity,
                           size_t *count) {
    *count = 0;
    if (!json_expect(json, '[')) return 0;
    if (json_peek(json, ']')) {
        json->at++;
        return 1;
    }
    for (;;) {
        if (*count >= capacity) {
            fail(json->error, json->error_size, "the header has a list "
                 "longer than this format allows");
            return 0;
        }
        if (!json_uint(json, &values[(*count)++])) return 0;
        if (json_peek(json, ',')) {
            json->at++;
            continue;
        }
        return json_expect(json, ']');
    }
}

typedef struct {
    int present;
    char dtype[16];
    uint64_t shape[4];
    size_t ndim;
    uint64_t begin, end;
} h3_xt_entry;

static int json_tensor(h3_json *json, h3_xt_entry *entry) {
    int has_dtype = 0, has_shape = 0, has_offsets = 0;
    if (!json_expect(json, '{')) return 0;
    if (json_peek(json, '}')) goto missing;
    for (;;) {
        char key[32];
        if (!json_string(json, key, sizeof(key)) || !json_expect(json, ':'))
            return 0;
        if (!strcmp(key, "dtype")) {
            if (has_dtype++) goto duplicate;
            if (!json_string(json, entry->dtype, sizeof(entry->dtype)))
                return 0;
        } else if (!strcmp(key, "shape")) {
            if (has_shape++) goto duplicate;
            if (!json_uint_array(json, entry->shape, 4, &entry->ndim))
                return 0;
        } else if (!strcmp(key, "data_offsets")) {
            if (has_offsets++) goto duplicate;
            uint64_t offsets[2];
            size_t count;
            if (!json_uint_array(json, offsets, 2, &count)) return 0;
            if (count != 2) {
                fail(json->error, json->error_size, "data_offsets must be "
                     "[begin, end]");
                return 0;
            }
            entry->begin = offsets[0];
            entry->end = offsets[1];
        } else {
            fail(json->error, json->error_size, "a tensor has an unknown "
                 "field \"%s\"", key);
            return 0;
        }
        if (json_peek(json, ',')) {
            json->at++;
            continue;
        }
        if (!json_expect(json, '}')) return 0;
        break;
    }
    if (!has_dtype || !has_shape || !has_offsets) goto missing;
    entry->present = 1;
    return 1;
duplicate:
    fail(json->error, json->error_size, "a tensor names a field twice");
    return 0;
missing:
    fail(json->error, json->error_size, "a tensor lacks dtype, shape or "
         "data_offsets");
    return 0;
}

typedef struct {
    int present;
    char format_version[16];
    char target_space[64];
    char source_profile[64];
    char modality[16];
    int seen;  /* bit per key */
} h3_xt_metadata;

static int json_metadata(h3_json *json, h3_xt_metadata *metadata) {
    if (!json_expect(json, '{')) return 0;
    metadata->present = 1;
    if (json_peek(json, '}')) {
        json->at++;
        return 1;
    }
    for (;;) {
        char key[32];
        char value[64];
        if (!json_string(json, key, sizeof(key)) || !json_expect(json, ':') ||
            !json_string(json, value, sizeof(value)))
            return 0;
        static const char *const names[] = {"format_version", "target_space",
                                            "source_profile", "modality"};
        char *fields[] = {metadata->format_version, metadata->target_space,
                          metadata->source_profile, metadata->modality};
        size_t sizes[] = {sizeof(metadata->format_version),
                          sizeof(metadata->target_space),
                          sizeof(metadata->source_profile),
                          sizeof(metadata->modality)};
        int found = -1;
        for (int i = 0; i < 4; i++)
            if (!strcmp(key, names[i])) found = i;
        if (found < 0) {
            fail(json->error, json->error_size, "__metadata__ has an unknown "
                 "key \"%s\"", key);
            return 0;
        }
        if (metadata->seen & (1 << found)) {
            fail(json->error, json->error_size, "__metadata__ names \"%s\" "
                 "twice", key);
            return 0;
        }
        metadata->seen |= 1 << found;
        if (strlen(value) >= sizes[found]) {
            fail(json->error, json->error_size, "__metadata__ \"%s\" is too "
                 "long", key);
            return 0;
        }
        memcpy(fields[found], value, strlen(value) + 1);
        if (json_peek(json, ',')) {
            json->at++;
            continue;
        }
        return json_expect(json, '}');
    }
}

/* ---- The file ---- */

static int multiply(uint64_t a, uint64_t b, uint64_t *out) {
    if (a && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

void h3_text_rows_free(h3_text_rows *rows) {
    if (!rows) return;
    free(rows->values);
    free(rows->tags);
    memset(rows, 0, sizeof(*rows));
}

int h3_text_rows_parse(const void *bytes, size_t size, h3_text_rows *rows,
                       char *error, size_t error_size) {
    if (rows) memset(rows, 0, sizeof(*rows));
    if (!bytes || !rows) {
        fail(error, error_size, "invalid text rows arguments");
        return 0;
    }
    const unsigned char *data = bytes;
    if (size < 8) {
        fail(error, error_size, "the file is shorter than a safetensors "
             "header");
        return 0;
    }
    uint64_t header_size = 0;
    for (int i = 7; i >= 0; i--) header_size = header_size << 8 | data[i];
    if (header_size < 2 || header_size > H3_EXTERNAL_TEXT_MAX_HEADER) {
        fail(error, error_size, "the safetensors header's length (%llu) is "
             "not between 2 and %u bytes", (unsigned long long)header_size,
             H3_EXTERNAL_TEXT_MAX_HEADER);
        return 0;
    }
    if (header_size > size - 8) {
        fail(error, error_size, "the file ends inside its header");
        return 0;
    }
    uint64_t data_size = (uint64_t)size - 8 - header_size;
    const unsigned char *payload = data + 8 + header_size;

    h3_json json = {(const char *)data + 8, (size_t)header_size, 0, error,
                    error_size};
    h3_xt_entry embedding, tags;
    h3_xt_metadata metadata;
    memset(&embedding, 0, sizeof(embedding));
    memset(&tags, 0, sizeof(tags));
    memset(&metadata, 0, sizeof(metadata));
    if (!json_expect(&json, '{')) return 0;
    if (json_peek(&json, '}')) {
        fail(error, error_size, "the file holds no `embedding`");
        return 0;
    }
    for (;;) {
        char key[32];
        if (!json_string(&json, key, sizeof(key)) || !json_expect(&json, ':'))
            return 0;
        if (!strcmp(key, "embedding")) {
            if (embedding.present) goto duplicate;
            if (!json_tensor(&json, &embedding)) return 0;
        } else if (!strcmp(key, "tags")) {
            if (tags.present) goto duplicate;
            if (!json_tensor(&json, &tags)) return 0;
        } else if (!strcmp(key, "__metadata__")) {
            if (metadata.present) goto duplicate;
            if (!json_metadata(&json, &metadata)) return 0;
        } else {
            fail(error, error_size, "the file holds \"%s\"; only `embedding`, "
                 "`tags` and `__metadata__` are taken", key);
            return 0;
        }
        if (json_peek(&json, ',')) {
            json.at++;
            continue;
        }
        if (!json_expect(&json, '}')) return 0;
        break;
    }
    /* Only spaces may pad the header after its object (as safetensors
     * writers align the data). */
    for (size_t at = json.at; at < json.size; at++)
        if (json.text[at] != ' ') {
            fail(error, error_size, "the header has bytes after its JSON "
                 "object");
            return 0;
        }

    /* The metadata: exactly this format. */
    if (!metadata.present || metadata.seen != 0xf) {
        fail(error, error_size, "__metadata__ must give format_version, "
             "target_space, source_profile and modality");
        return 0;
    }
    if (strcmp(metadata.format_version, H3_EXTERNAL_TEXT_FORMAT_VERSION)) {
        fail(error, error_size, "format_version %s is not supported (only "
             H3_EXTERNAL_TEXT_FORMAT_VERSION ")", metadata.format_version);
        return 0;
    }
    if (strcmp(metadata.target_space, H3_EXTERNAL_TEXT_TARGET_SPACE)) {
        fail(error, error_size, "target_space must be "
             H3_EXTERNAL_TEXT_TARGET_SPACE);
        return 0;
    }
    if (!h3_external_source_known(metadata.source_profile)) {
        fail(error, error_size, "source_profile is not one this engine "
             "takes");
        return 0;
    }
    if (strcmp(metadata.modality, "text")) {
        fail(error, error_size, "modality must be \"text\"");
        return 0;
    }

    /* The tensors. */
    if (!embedding.present) {
        fail(error, error_size, "the file holds no `embedding`");
        return 0;
    }
    if (strcmp(embedding.dtype, "BF16") || embedding.ndim != 2 ||
        embedding.shape[1] != H3_EXTERNAL_TEXT_WIDTH) {
        fail(error, error_size, "`embedding` must be BF16 [rows, %d]",
             H3_EXTERNAL_TEXT_WIDTH);
        return 0;
    }
    uint64_t count = embedding.shape[0];
    if (count < 1 || count > H3_EXTERNAL_TEXT_MAX_ROWS) {
        fail(error, error_size, "`embedding` has %llu rows; 1 to %d are taken",
             (unsigned long long)count, H3_EXTERNAL_TEXT_MAX_ROWS);
        return 0;
    }
    uint64_t elements, embedding_bytes;
    if (!multiply(count, H3_EXTERNAL_TEXT_WIDTH, &elements) ||
        !multiply(elements, 2, &embedding_bytes)) {
        fail(error, error_size, "`embedding` is too large");
        return 0;
    }
    if (tags.present &&
        (strcmp(tags.dtype, "U8") || tags.ndim != 1 || tags.shape[0] != count)) {
        fail(error, error_size, "`tags` must be U8 [%llu], one per row",
             (unsigned long long)count);
        return 0;
    }
    /* The offsets: each tensor its exact size, in order from 0, the last
     * ending where the data does - no gap, overlap or trailing byte. */
    const h3_xt_entry *parts[2] = {&embedding, tags.present ? &tags : NULL};
    uint64_t expected[2] = {embedding_bytes, count};
    size_t part_count = tags.present ? 2 : 1;
    for (size_t i = 0; i < part_count; i++)
        if (parts[i]->begin > parts[i]->end ||
            parts[i]->end - parts[i]->begin != expected[i]) {
            fail(error, error_size, "a tensor's data_offsets do not match its "
                 "shape");
            return 0;
        }
    if (part_count == 2 && parts[1]->begin < parts[0]->begin) {
        const h3_xt_entry *first = parts[1];
        parts[1] = parts[0];
        parts[0] = first;
    }
    uint64_t cursor = 0;
    for (size_t i = 0; i < part_count; i++) {
        if (parts[i]->begin != cursor) {
            fail(error, error_size, "the tensors' data has a gap or overlap");
            return 0;
        }
        cursor = parts[i]->end;
    }
    if (cursor != data_size) {
        fail(error, error_size, "the data is %llu bytes; the tensors cover "
             "%llu", (unsigned long long)data_size,
             (unsigned long long)cursor);
        return 0;
    }

    /* The values. */
    size_t row_count = (size_t)count;
    uint16_t *values = malloc((size_t)embedding_bytes);
    uint8_t *row_tags = malloc(row_count);
    if (!values || !row_tags) {
        free(values);
        free(row_tags);
        fail(error, error_size, "out of memory reading the text rows");
        return 0;
    }
    memcpy(values, payload + embedding.begin, (size_t)embedding_bytes);
    for (size_t i = 0; i < (size_t)elements; i++)
        if ((values[i] & 0x7f80u) == 0x7f80u) {
            fail(error, error_size, "row %zu has a non-finite value",
                 i / H3_EXTERNAL_TEXT_WIDTH);
            goto refuse;
        }
    if (tags.present) {
        memcpy(row_tags, payload + tags.begin, row_count);
        for (size_t i = 0; i < row_count; i++)
            if (row_tags[i] != 1) {
                fail(error, error_size, "tag %u at row %zu: format "
                     H3_EXTERNAL_TEXT_FORMAT_VERSION " takes text rows only "
                     "(every tag 1)", row_tags[i], i);
                goto refuse;
            }
    } else {
        memset(row_tags, 1, row_count);
    }
    rows->values = values;
    rows->tags = row_tags;
    rows->rows = row_count;
    snprintf(rows->source, sizeof(rows->source), "%s", metadata.source_profile);
    if (!h3_text_rows_digest(values, row_tags, row_count, rows->source,
                             rows->digest)) {
        fail(error, error_size, "cannot compute the rows' digest");
        h3_text_rows_free(rows);
        return 0;
    }
    return 1;
refuse:
    free(values);
    free(row_tags);
    return 0;
duplicate:
    fail(error, error_size, "the header names a tensor twice");
    return 0;
}

int h3_text_rows_digest(const uint16_t *values, const uint8_t *tags,
                        size_t rows, const char *source, char digest[65]) {
    if (!values || !rows || !source || !digest) return 0;
    CC_SHA256_CTX sha;
    CC_SHA256_Init(&sha);
    static const char domain[] = "h3-external-text-rows\0v1";
    CC_SHA256_Update(&sha, domain, sizeof(domain));
    uint64_t source_length = strlen(source);
    unsigned char fields[24];
    uint64_t numbers[3] = {source_length, rows, H3_EXTERNAL_TEXT_WIDTH};
    for (int n = 0; n < 3; n++)
        for (int i = 0; i < 8; i++)
            fields[n * 8 + i] = (unsigned char)(numbers[n] >> (8 * i));
    CC_SHA256_Update(&sha, fields, sizeof(fields));
    CC_SHA256_Update(&sha, source, (CC_LONG)source_length);
    /* The values as little-endian BF16, in pieces CC_LONG can count. */
    const unsigned char *bytes = (const unsigned char *)values;
    size_t remaining = rows * H3_EXTERNAL_TEXT_WIDTH * sizeof(*values);
    while (remaining) {
        CC_LONG part = remaining > (1u << 30) ? (1u << 30) : (CC_LONG)remaining;
        CC_SHA256_Update(&sha, bytes, part);
        bytes += part;
        remaining -= part;
    }
    unsigned char one = 1;
    if (tags) CC_SHA256_Update(&sha, tags, (CC_LONG)rows);
    else
        for (size_t i = 0; i < rows; i++) CC_SHA256_Update(&sha, &one, 1);
    unsigned char sum[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(sum, &sha);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++)
        snprintf(digest + 2 * i, 3, "%02x", sum[i]);
    return 1;
}

int h3_text_rows_write(const h3_text_rows *rows, void **bytes, size_t *size,
                       char *error, size_t error_size) {
    if (bytes) *bytes = NULL;
    if (size) *size = 0;
    if (!rows || !bytes || !size || !rows->values) {
        fail(error, error_size, "invalid text rows arguments");
        return 0;
    }
    if (!rows->rows || rows->rows > H3_EXTERNAL_TEXT_MAX_ROWS) {
        fail(error, error_size, "%zu rows: from 1 to %u can be written",
             rows->rows, H3_EXTERNAL_TEXT_MAX_ROWS);
        return 0;
    }
    if (!h3_external_source_known(rows->source)) {
        fail(error, error_size, "unknown source_profile \"%s\"", rows->source);
        return 0;
    }
    /* Format 1 is text only: every tag 1. */
    for (size_t i = 0; rows->tags && i < rows->rows; i++)
        if (rows->tags[i] != 1) {
            fail(error, error_size, "row %zu is tagged %u, not text", i,
                 (unsigned)rows->tags[i]);
            return 0;
        }
    size_t value_bytes = rows->rows * H3_EXTERNAL_TEXT_WIDTH * sizeof(uint16_t);
    char header[1024];
    int length = snprintf(header, sizeof(header),
        "{\"__metadata__\":{\"format_version\":\"%s\",\"modality\":\"text\","
        "\"source_profile\":\"%s\",\"target_space\":\"%s\"},"
        "\"embedding\":{\"dtype\":\"BF16\",\"shape\":[%zu,%u],"
        "\"data_offsets\":[0,%zu]},"
        "\"tags\":{\"dtype\":\"U8\",\"shape\":[%zu],"
        "\"data_offsets\":[%zu,%zu]}}",
        H3_EXTERNAL_TEXT_FORMAT_VERSION, rows->source,
        H3_EXTERNAL_TEXT_TARGET_SPACE, rows->rows, H3_EXTERNAL_TEXT_WIDTH,
        value_bytes, rows->rows, value_bytes, value_bytes + rows->rows);
    if (length <= 0 || (size_t)length + 8 > sizeof(header)) {
        fail(error, error_size, "the safetensors header does not fit");
        return 0;
    }
    size_t padded = ((size_t)length + 7) & ~(size_t)7;
    size_t total = 8 + padded + value_bytes + rows->rows;
    unsigned char *out = malloc(total);
    if (!out) {
        fail(error, error_size, "out of memory writing %zu rows", rows->rows);
        return 0;
    }
    for (int i = 0; i < 8; i++) out[i] = (unsigned char)((uint64_t)padded >> (8 * i));
    memcpy(out + 8, header, (size_t)length);
    memset(out + 8 + length, ' ', padded - (size_t)length);
    memcpy(out + 8 + padded, rows->values, value_bytes);
    memset(out + 8 + padded + value_bytes, 1, rows->rows);
    /* Read back as a receiver reads it: non-finite values, and anything
     * else the parser refuses, are refused here too. */
    h3_text_rows back;
    char reason[256];
    char digest[65];
    int same = h3_text_rows_parse(out, total, &back, reason, sizeof(reason));
    if (!same) {
        fail(error, error_size, "the rows cannot be sent: %s", reason);
    } else if (!h3_text_rows_digest(rows->values, rows->tags, rows->rows,
                                    rows->source, digest) ||
               strcmp(digest, back.digest) != 0) {
        same = 0;
        fail(error, error_size, "the written rows read back differently");
    }
    h3_text_rows_free(&back);
    if (!same) {
        free(out);
        return 0;
    }
    *bytes = out;
    *size = total;
    return 1;
}

/* ---- h3_params.external_text_* ---- */

int h3_external_text_given(const h3_params *params) {
    return params && (params->external_text_values ||
                      params->external_text_rows ||
                      params->external_text_tags ||
                      params->external_text_source);
}

int h3_external_text_check(const h3_params *params, char *error,
                           size_t error_size) {
    if (!h3_external_text_given(params)) return 1;
    if (!params->external_text_values || !params->external_text_rows ||
        params->external_text_rows > H3_EXTERNAL_TEXT_MAX_ROWS) {
        fail(error, error_size, "external text rows need their values and "
             "1 to %d rows", H3_EXTERNAL_TEXT_MAX_ROWS);
        return 0;
    }
    if (!h3_external_source_known(params->external_text_source)) {
        fail(error, error_size, "external text rows need a source this engine "
             "takes (%s)", H3_EXTERNAL_TEXT_SOURCE_QWEN3_VL_32B);
        return 0;
    }
    size_t rows = params->external_text_rows;
    const uint16_t *values = params->external_text_values;
    for (size_t i = 0; i < rows * H3_EXTERNAL_TEXT_WIDTH; i++)
        if ((values[i] & 0x7f80u) == 0x7f80u) {
            fail(error, error_size, "external text row %zu has a non-finite "
                 "value", i / H3_EXTERNAL_TEXT_WIDTH);
            return 0;
        }
    for (size_t i = 0; params->external_text_tags && i < rows; i++)
        if (params->external_text_tags[i] != 1) {
            fail(error, error_size, "external text rows are text only (every "
                 "tag 1)");
            return 0;
        }
    const char *problem = NULL;
    /* By the count: a caller's empty array may still have an address. */
    if (params->reference_count)
        problem = "references";
    else if (params->first_frame || params->last_frame ||
             params->first_frame_latent || params->last_frame_latent)
        problem = "a first or last frame";
    else if (params->forced_audio_path)
        problem = "a given sound";
    else if (params->continue_latent_path)
        problem = "a clip to continue";
    else if (params->initial_latent_path)
        problem = "an initial latent";
    if (problem) {
        fail(error, error_size, "external text rows are text only: they take "
             "no %s", problem);
        return 0;
    }
    h3_text_projection_choice choice;
    char choice_error[256];
    if (!h3_text_projection_choose(params, &choice, choice_error,
                                   sizeof(choice_error)) || choice.projection) {
        fail(error, error_size, "external text rows replace every text "
             "encoder: no light text encoder (or H3_TEXT_PROJECTION) with them");
        return 0;
    }
    const char *file = h3_option("H3_TEXT_ROWS_FILE");
    const char *dump = h3_option("H3_TEXT_INPUT_DUMP");
    if ((file && file[0]) || (dump && dump[0])) {
        fail(error, error_size, "external text rows cannot be combined with "
             "H3_TEXT_ROWS_FILE or H3_TEXT_INPUT_DUMP");
        return 0;
    }
    return 1;
}
