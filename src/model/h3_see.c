#include "h3_see.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h3_options.h"

static int see_fail(char *error, size_t error_size, const char *format, ...) {
    if (error && error_size) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, error_size, format, args);
        va_end(args);
    }
    return 0;
}

/* Reads a whole file of exactly `size` bytes and its SHA-256 (hex). */
static int read_exact(const char *path, void *data, size_t size,
                      char sha256[65], char *error, size_t error_size) {
    FILE *file = fopen(path, "rb");
    if (!file)
        return see_fail(error, error_size, "SEE: cannot open %s: %s", path,
                        strerror(errno));
    size_t got = fread(data, 1, size, file);
    int extra = fgetc(file) != EOF;
    fclose(file);
    if (got != size || extra)
        return see_fail(error, error_size, "SEE: %s is not %zu bytes", path,
                        size);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, (CC_LONG)size, digest);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++)
        snprintf(sha256 + 2 * i, 3, "%02x", digest[i]);
    return 1;
}

static int read_float(const char *name, const char *text, float fallback,
                      float *out, char *error, size_t error_size) {
    *out = fallback;
    if (!text) return 1;
    char *end = NULL;
    double value = strtod(text, &end);
    if (!*text || *end || !isfinite(value))
        return see_fail(error, error_size, "SEE: %s=%s is not a number",
                        name, text);
    *out = (float)value;
    return 1;
}

int h3_see_configure(h3_see_config *config, char *error, size_t error_size) {
    memset(config, 0, sizeof(*config));
    config->force_layer = config->force_head = -1;
    config->shift = !h3_option("H3_SEE_NO_SHIFT");
    const char *table = h3_option("H3_SEE_TAU_TABLE");
    const char *groups = h3_option("H3_SEE_GROUPS");
    const char *position = h3_option("H3_SEE_POSITION");
    const char *force = h3_option("H3_SEE_FORCE_EXACT");
    config->counts_path = h3_option("H3_SEE_COUNTS");
    if (table && *table) {
        if (!read_exact(table, config->tau, sizeof(config->tau),
                        config->table_sha256, error, error_size)) return 0;
        /* Little-endian on every Mac this runs on. */
        for (size_t i = 0; i < H3_SEE_STEPS * H3_SEE_LAYERS * H3_SEE_HEADS; i++) {
            float tau = config->tau[i];
            if (!isfinite(tau) || tau < 0.0f || tau > 4.0f)
                return see_fail(error, error_size, "SEE: %s value %zu (%g) "
                                "is not in 0..4", table, i, (double)tau);
        }
        config->has_table = 1;
    }
    if (groups && *groups) {
        if (!read_exact(groups, config->temporal, sizeof(config->temporal),
                        config->groups_sha256, error, error_size)) return 0;
        for (size_t i = 0; i < H3_SEE_LAYERS * H3_SEE_HEADS; i++)
            if (config->temporal[i] > 1)
                return see_fail(error, error_size, "SEE: %s byte %zu is %u, "
                                "not 0 or 1", groups, i,
                                (unsigned)config->temporal[i]);
        config->has_groups = 1;
    }
    if (position && *position) {
        if (!strcmp(position, "T")) config->position = 1;
        else if (!strcmp(position, "S")) config->position = 2;
        else if (!strcmp(position, "TS")) config->position = 3;
        else return see_fail(error, error_size, "SEE: H3_SEE_POSITION=%s is "
                             "not T, S or TS", position);
        if (!config->has_groups)
            return see_fail(error, error_size, "SEE: H3_SEE_POSITION needs "
                            "H3_SEE_GROUPS");
    }
    if (!read_float("H3_SEE_LAMBDA", h3_option("H3_SEE_LAMBDA"), 0.0f,
                    &config->lambda, error, error_size) ||
        !read_float("H3_SEE_C_T", h3_option("H3_SEE_C_T"), 0.0f,
                    &config->c_temporal, error, error_size) ||
        !read_float("H3_SEE_C_S", h3_option("H3_SEE_C_S"), 0.0f,
                    &config->c_spatial, error, error_size) ||
        !read_float("H3_SEE_TAU_MIN", h3_option("H3_SEE_TAU_MIN"), 0.1f,
                    &config->tau_min, error, error_size) ||
        !read_float("H3_SEE_TAU_MAX", h3_option("H3_SEE_TAU_MAX"), 1.5f,
                    &config->tau_max, error, error_size))
        return 0;
    if (config->tau_min > config->tau_max)
        return see_fail(error, error_size, "SEE: H3_SEE_TAU_MIN is above "
                        "H3_SEE_TAU_MAX");
    if (force && *force) {
        int layer = -1, head = -1;
        char tail = 0;
        if (sscanf(force, "%d:%d%c", &layer, &head, &tail) != 2 ||
            layer < 2 || layer >= (int)H3_SEE_LAYERS || head < 0 ||
            head >= (int)H3_SEE_HEADS)
            return see_fail(error, error_size, "SEE: H3_SEE_FORCE_EXACT=%s is "
                            "not layer:head (layer 2..49, head 0..55)", force);
        config->force_layer = layer;
        config->force_head = head;
    }
    config->active = config->has_table || config->position ||
                     config->force_layer >= 0;
    if (!config->active && (groups || config->counts_path))
        return see_fail(error, error_size, "SEE: H3_SEE_GROUPS or "
                        "H3_SEE_COUNTS without a table, position bias or "
                        "forced head does nothing");
    return 1;
}

uint32_t h3_see_shift(unsigned layer, uint32_t size) {
    return size ? (layer / 2u + (layer % 2u) * (size / 2u)) % size : 0;
}

int h3_see_build_tiles(h3_see_tile *tiles, uint32_t blocks,
                       uint32_t block_size, uint32_t rows,
                       uint32_t video_start, uint32_t frames,
                       uint32_t height, uint32_t width, unsigned layer,
                       int shift, int *cells_valid,
                       char *error, size_t error_size) {
    if (!tiles || !block_size || block_size > 255 ||
        blocks != (rows + block_size - 1) / block_size)
        return see_fail(error, error_size, "SEE: bad tile arguments");
    if (video_start > rows ||
        (uint64_t)frames * height * width != rows - video_start ||
        !frames || !height || !width)
        return see_fail(error, error_size, "SEE: %u video rows from row %u "
                        "are not %u x %u x %u", rows - video_start,
                        video_start, frames, height, width);
    int cells = height % 3u == 0 && width % 3u == 0;
    if (cells_valid) *cells_valid = cells;
    uint32_t a = height / 3u, b = width / 3u;
    uint32_t dy = cells && shift ? h3_see_shift(layer, a) : 0;
    uint32_t dx = cells && shift ? h3_see_shift(layer, b) : 0;
    memset(tiles, 0, sizeof(*tiles) * blocks);
    for (uint32_t j = 0; j < blocks; j++) {
        h3_see_tile *tile = &tiles[j];
        tile->g0 = tile->g1 = 0;
        uint32_t first = j * block_size;
        uint32_t end = first + block_size < rows ? first + block_size : rows;
        if (first < video_start) continue; /* Sol protects it */
        tile->count = (uint8_t)(end - first);
        int groups = 0;
        for (uint32_t row = first; row < end; row++) {
            uint32_t r = row - video_start;
            uint32_t t = r / (height * width);
            uint32_t y = (r / width) % height, x = r % width;
            if (cells) {
                uint32_t cy = ((y + height - dy) % height) / a;
                uint32_t cx = ((x + width - dx) % width) / b;
                tile->cell[3 * cy + cx]++;
            }
            int16_t g = (t == 0 || t + 1 == frames) ? -1 : (int16_t)(t / 5u);
            if (groups > 0 && tile->g0 == g) tile->n0++;
            else if (groups > 1 && tile->g1 == g) tile->n1++;
            else if (groups == 0) { tile->g0 = g; tile->n0 = 1; groups = 1; }
            else if (groups == 1) { tile->g1 = g; tile->n1 = 1; groups = 2; }
            else
                return see_fail(error, error_size, "SEE: block %u spans more "
                                "than two time chunks (%u tokens per frame)",
                                j, height * width);
        }
    }
    return 1;
}

static int near_chunk(int16_t a, int16_t b) {
    return a == -1 || b == -1 || abs((int)a - (int)b) <= 1;
}

uint32_t h3_see_tile_hits(const h3_see_tile *a, const h3_see_tile *b,
                          int temporal) {
    uint32_t hits = 0;
    if (temporal) {
        for (int c = 0; c < 9; c++) hits += (uint32_t)a->cell[c] * b->cell[c];
        return hits;
    }
    const int16_t ga[2] = { a->g0, a->g1 }, gb[2] = { b->g0, b->g1 };
    const uint32_t na[2] = { a->n0, a->n1 }, nb[2] = { b->n0, b->n1 };
    for (int i = 0; i < 2; i++)
        for (int k = 0; k < 2; k++)
            if (na[i] && nb[k] && near_chunk(ga[i], gb[k]))
                hits += na[i] * nb[k];
    return hits;
}
