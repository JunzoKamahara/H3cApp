/* Checks h3_see_build_tiles / h3_see_tile_hits against the Python geometry
 * of tools/see_attn/tile_geometry.py (its default output, geometry.csv):
 * the same counts of Q64/K64 tile pairs with one or more preferred token
 * pairs, and with half or more, protected pairs included, for every shape,
 * layer and head group there. Also a few argument refusals.
 * Usage: h3_see_tiles_check tools/see_attn/geometry.csv */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h3_see.h"

static int count_pairs(uint32_t F, uint32_t H, uint32_t W, uint32_t P,
                       int temporal, unsigned layer, unsigned long long *forced,
                       unsigned long long *any, unsigned long long *half,
                       uint32_t *blocks_out) {
    uint32_t rows = P + F * H * W, blocks = (rows + 63) / 64;
    h3_see_tile *tiles = calloc(blocks, sizeof(*tiles));
    char error[256];
    int cells = 0;
    if (!tiles || !h3_see_build_tiles(tiles, blocks, 64, rows, P, F, H, W,
                                      layer, 1, &cells, error, sizeof(error))) {
        fprintf(stderr, "%s\n", tiles ? error : "out of memory");
        free(tiles);
        return 0;
    }
    *forced = *any = *half = 0;
    for (uint32_t i = 0; i < blocks; i++) {
        for (uint32_t j = 0; j < blocks; j++) {
            int protect = i * 64 < P || j * 64 < P ||
                          (i > j ? i - j : j - i) <= 1;
            if (protect) { ++*forced; ++*any; ++*half; continue; }
            uint32_t hits = h3_see_tile_hits(&tiles[i], &tiles[j], temporal);
            *any += hits > 0;
            *half += 2ull * hits >= (unsigned long long)tiles[i].count * tiles[j].count;
        }
    }
    *blocks_out = blocks;
    free(tiles);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s geometry.csv\n", argv[0]);
        return 2;
    }
    FILE *file = fopen(argv[1], "r");
    if (!file) { perror(argv[1]); return 2; }
    char line[512];
    int rows = 0, bad = 0;
    if (!fgets(line, sizeof(line), file)) return 2; /* header */
    while (fgets(line, sizeof(line), file)) {
        unsigned F, H, W, P, J;
        char group, layer_text[16];
        unsigned long long pairs, protect, any, half;
        if (sscanf(line, "%u,%u,%u,%u,%c,%15[^,],%u,%llu,%llu,%llu,%llu",
                   &F, &H, &W, &P, &group, layer_text, &J, &pairs, &protect,
                   &any, &half) != 11) {
            fprintf(stderr, "cannot parse: %s", line);
            return 2;
        }
        unsigned layer = group == 'T' ? (unsigned)atoi(layer_text) : 2;
        unsigned long long f, a, h;
        uint32_t blocks;
        if (!count_pairs(F, H, W, P, group == 'T', layer, &f, &a, &h, &blocks))
            return 1;
        rows++;
        if (blocks != J || f != protect || a != any || h != half) {
            bad++;
            fprintf(stderr, "mismatch F=%u H=%u W=%u P=%u %c layer %s: "
                    "C J=%u protected=%llu any=%llu half=%llu, Python "
                    "J=%u protected=%llu any=%llu half=%llu\n", F, H, W, P,
                    group, layer_text, blocks, f, a, h, J, protect, any, half);
        }
    }
    fclose(file);

    /* Refusals: wrong video size, a block over three frames. */
    h3_see_tile tiles[64];
    char error[256];
    int cells;
    int refused = !h3_see_build_tiles(tiles, 2, 64, 100, 10, 2, 3, 14, 2, 1,
                                      &cells, error, sizeof(error)) &&
                  !h3_see_build_tiles(tiles, 16, 64, 1000, 0, 100, 1, 10, 2, 1,
                                      &cells, error, sizeof(error));
    /* 15 x 26 grid: not a multiple of 3 across, cells invalid, chunks fine. */
    h3_see_tile big[8];
    int odd_ok = h3_see_build_tiles(big, 7, 64, 390, 0, 1, 15, 26, 2, 1,
                                    &cells, error, sizeof(error)) && !cells;
    /* Shifts of the plan's example (24 x 42 grid: cells 8 x 14). */
    int shifts = h3_see_shift(0, 8) == 0 && h3_see_shift(0, 14) == 0 &&
                 h3_see_shift(1, 8) == 4 && h3_see_shift(1, 14) == 7 &&
                 h3_see_shift(2, 8) == 1 && h3_see_shift(2, 14) == 1 &&
                 h3_see_shift(49, 8) == 4 && h3_see_shift(49, 14) == 3;
    printf("see tiles: %d geometry rows, %d mismatches; refusals %s; "
           "odd grid %s; shifts %s\n", rows, bad, refused ? "ok" : "FAILED",
           odd_ok ? "ok" : "FAILED", shifts ? "ok" : "FAILED");
    return bad || !rows || !refused || !odd_ok || !shifts;
}
