/* Synthetic LightX2V-style tensors. Optional arguments exercise both
 * schedule paths on a full transformer and its own external curve:
 *   h3_dense_adaln_tests [<full> <curve> [<turbo lora> [<pruned dir>]]]
 * The last one runs the pruned path with the full model's time_embedder. */
#include "h3_adaln_curve.h"
#include "h3_dit_schedule.h"
#include "h3_lora.h"
#include "h3_private.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { D = 96768, F = 10752, K = 2688, N = 17 };
static char error[512];
static char path[] = "/tmp/h3-dense-adaln.XXXXXX";

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "FAIL %s:%d %s (%s)\n", __FILE__, __LINE__, #expr, error); \
    exit(1); \
} } while (0)

static void remove_fixture(void) { unlink(path); }

/* Only the first and last diagonal corners are nonzero, so the expected
 * output at those columns is independent of the implementation's BLAS. */
static void corners(FILE *file, int elements, uint16_t first, uint16_t last) {
    CHECK(fwrite(&first, 2, 1, file) == 1);
    CHECK(!fseek(file, (long)(elements - 2) * 2, SEEK_CUR));
    CHECK(fwrite(&last, 2, 1, file) == 1);
}

static void write_fixture(const char *file_path, int r, int k, int final_width,
                          float alpha, const char *extra) {
    int a = 2 * r * k, b = a + 2 * D * r, c = b + 4;
    int d = c + 2 * r * K, e = d + 2 * final_width * r;
    char header[2048];
    int len = snprintf(header, sizeof(header),
        "{\"transformer_blocks.49.adaln_proj.linear.lora_A.default.weight\":"
        "{\"dtype\":\"BF16\",\"shape\":[%d,%d],\"data_offsets\":[0,%d]},"
        "\"transformer_blocks.49.adaln_proj.linear.lora_B.default.weight\":"
        "{\"dtype\":\"BF16\",\"shape\":[%d,%d],\"data_offsets\":[%d,%d]},"
        "\"transformer_blocks.49.adaln_proj.linear.alpha\":"
        "{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[%d,%d]},"
        "\"norm_out.linear.lora_A.default.weight\":"
        "{\"dtype\":\"BF16\",\"shape\":[%d,%d],\"data_offsets\":[%d,%d]},"
        "\"norm_out.linear.lora_B.default.weight\":"
        "{\"dtype\":\"BF16\",\"shape\":[%d,%d],\"data_offsets\":[%d,%d]},"
        "\"%s\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[%d,%d]}}",
        r, k, a, D, r, a, b, b, c, r, K, c, d, final_width, r, d, e,
        extra, e, e + 4);
    CHECK(len > 0 && (size_t)len + 8 < sizeof(header));
    while (len % 8) header[len++] = ' ';
    uint64_t length = (uint64_t)len;
    FILE *file = fopen(file_path, "wb");
    CHECK(file && fwrite(&length, 8, 1, file) == 1);
    CHECK(fwrite(header, 1, length, file) == length);
    corners(file, r * k, 0x3f80, 0x4000);           /* 1, 2 */
    corners(file, D * r, 0x4000, 0xbf80);           /* 2, -1 */
    CHECK(fwrite(&alpha, 4, 1, file) == 1);
    corners(file, r * K, 0x4000, 0xbf80);           /* 2, -1 */
    corners(file, final_width * r, 0x4000, 0x4000); /* 2, 2 */
    float final_alpha = (float)r;
    CHECK(fwrite(&final_alpha, 4, 1, file) == 1);
    CHECK(!fclose(file));
}

static void fixture(int r, int k, int final_width, float alpha, const char *extra) {
    write_fixture(path, r, k, final_width, alpha, extra);
}

static h3_lora_set *load(h3_gpu *gpu, const h3_lora *list, size_t count) {
    error[0] = 0;
    return h3_lora_set_load(gpu, list, count, error, sizeof(error));
}

/* Different ranks and scales make it visible which entry contributed. */
static char second_path[] = "/tmp/h3-dense-second.XXXXXX";
static void remove_second(void) { unlink(second_path); }

static void two_dense_adapters(h3_gpu *gpu) {
    int fd = mkstemp(second_path);
    CHECK(fd >= 0 && !close(fd) && !atexit(remove_second));
    fixture(33, K, F, 33, "norm_out.linear.alpha");
    write_fixture(second_path, 16, K, F, 128, "norm_out.linear.alpha");
    const float strengths[][2] = {{0, 1}, {1, 0}, {0, 0}, {0, -0.5f}, {-0.5f, 1}, {1, 1}};
    const char *off[] = {NULL, "", "0", "1"};
    float x[K] = {1};
    x[K-1] = 2;
    for (size_t m = 0; m < sizeof(off)/sizeof(*off); m++) {
        if (off[m]) CHECK(!setenv("H3_LORA_NO_ADALN", off[m], 1));
        else CHECK(!unsetenv("H3_LORA_NO_ADALN"));
        for (size_t i = 0; i < sizeof(strengths)/sizeof(*strengths); i++) {
            float a = strengths[i][0], b = strengths[i][1];
            h3_lora list[] = {{path, a}, {second_path, b}};
            h3_lora_set *set = load(gpu, list, 2);
            int active = (m != 3) && (a != 0 || b != 0);
            CHECK(set && h3_lora_set_has_dense(set) == active);
            for (unsigned slot = 49; slot <= 50; slot++) {
                float *y = NULL;
                CHECK(h3_lora_dense_delta(set, slot, x, 1, &y, error, sizeof(error)));
                if (!active) { CHECK(!y); continue; }
                int width = slot == 49 ? D : F;
                float scale = a + (slot == 49 ? 8 : 1) * b;
                CHECK(y && y[0] == scale * (slot == 49 ? 2 : 4));
                CHECK(y[width-1] == -4 * scale);
                for (int j = 1; j < width-1; j++) CHECK(y[j] == 0);
                free(y);
            }
            h3_lora_set_free(set);
        }
    }
    CHECK(!unsetenv("H3_LORA_NO_ADALN"));
    puts("PASS two synthetic Dense AdaLN files, 24 cases");
}

/* Sparse fixture with an independent marker per block. Include the same
 * final projection on its own to check that it disables schedule reuse. */
static void all_slots(h3_gpu *gpu, unsigned first) {
    char header[32768] = "{";
    int len = 1, offset = 0;
    for (unsigned i = first; i <= 50; i++) {
        char name[96];
        if (i < 50) snprintf(name, sizeof(name), "transformer_blocks.%u.adaln_proj.linear", i);
        else strcpy(name, "norm_out.linear");
        int width = i == 50 ? F : D;
        int a = offset + 2*16*K, b = a + 2*16*width;
        int added = snprintf(header + len, sizeof(header) - (size_t)len,
            "%s\"%s.lora_A.default.weight\":{\"dtype\":\"BF16\","
            "\"shape\":[16,2688],\"data_offsets\":[%d,%d]},"
            "\"%s.lora_B.default.weight\":{\"dtype\":\"BF16\","
            "\"shape\":[%d,16],\"data_offsets\":[%d,%d]}",
            i == first ? "" : ",", name, offset, a, name, width, a, b);
        CHECK(added > 0 && (size_t)(len + added) < sizeof(header));
        len += added;
        offset = b;
        if (i == 50 && first == 50) break; /* Missing alpha defaults to rank. */
        added = snprintf(header + len, sizeof(header) - (size_t)len,
            ",\"%s.alpha\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[%d,%d]}",
            name, b, b+4);
        CHECK(added > 0 && (size_t)(len + added) < sizeof(header));
        len += added;
        offset += 4;
    }
    header[len++] = '}';
    memset(header+len, ' ', sizeof(header) - (size_t)len);
    uint64_t bytes = sizeof(header);
    FILE *file = fopen(path, "wb");
    CHECK(file && fwrite(&bytes, 8, 1, file) == 1);
    CHECK(fwrite(header, 1, bytes, file) == bytes);
    for (unsigned i = first; i <= 50; i++) {
        corners(file, 16*K, 0x3f80, 0);
        uint32_t marker = 0;
        float value = (float)(i+1);
        memcpy(&marker, &value, 4);
        corners(file, 16*(i == 50 ? F : D), (uint16_t)(marker >> 16), 0);
        float alpha = 128;
        if (first == 0) CHECK(fwrite(&alpha, 4, 1, file) == 1);
    }
    CHECK(!fclose(file));
    h3_lora_info info;
    CHECK(h3_lora_inspect(path, &info, error, sizeof(error)));
    CHECK(info.adaln_blocks == (int)(50-first) && !info.pi_h3 && !info.unsupported);
    CHECK(info.dense_adaln == (int)(51-first));
    h3_lora adapter = {path, 0.5f};
    h3_lora_set *set = load(gpu, &adapter, 1);
    CHECK(set && h3_lora_set_has_adaln(set));
    float x[K] = {1};
    for (unsigned i = 0; i <= 50; i++) {
        float *delta = NULL;
        CHECK(h3_lora_dense_delta(set, i, x, 1, &delta, error, sizeof(error)));
        if (i < first) CHECK(!delta);
        else CHECK(delta && delta[0] == (float)(i+1)*(first == 0 ? 4 : 0.5f));
        free(delta);
    }
    h3_lora_set_free(set);
    printf("PASS %u blocks + final (rank 16, %d payload bytes)\n", 50-first, offset);
}


static void factor_test(h3_gpu *gpu, int r) {
    fixture(r, K, F, (float)(8 * r), "norm_out.linear.alpha");
    h3_lora_info info;
    CHECK(h3_lora_inspect(path, &info, error, sizeof(error)));
    CHECK(info.adaln_blocks == 1 && info.rank_min == r && info.rank_max == r &&
          !info.pi_h3 && !info.unsupported);
    h3_lora list[] = {{path, 0.5f}, {path, -0.25f}};
    h3_lora_set *set = load(gpu, list, 2);
    CHECK(set && h3_lora_set_has_dense(set) && !h3_lora_set_has_curve(set));
    float *x = calloc(N * K, sizeof(float)), *y = NULL;
    CHECK(x);
    for (int i = 0; i < N; i++) {
        x[i*K] = (float)(i + 1);
        x[i*K + K-1] = (float)(i - 8);
    }
    CHECK(h3_lora_dense_delta(set, 0, x, N, &y, error, sizeof(error)) && !y);
    CHECK(!h3_lora_dense_delta(set, 51, x, N, &y, error, sizeof(error)));
    for (unsigned slot = 49; slot <= 50; slot++) {
        CHECK(h3_lora_dense_delta(set, slot, x, N, &y, error, sizeof(error)) && y);
        int width = slot == 49 ? D : F;
        for (int i = 0; i < N; i++) {
            CHECK(y[i*width] == (slot == 49 ? 4 : 1) * x[i*K]);
            CHECK(y[i*width + width-1] == (slot == 49 ? -4 : -0.5f) * x[i*K + K-1]);
            for (int j = 1; j < width-1; j++) CHECK(y[i*width+j] == 0);
        }
        free(y);
        y = NULL;
    }
    h3_lora_release_dense(set);
    CHECK(!h3_lora_set_has_adaln(set));
    h3_lora_set_free(set);
    free(x);
}

static void key_test(h3_lora *lora) {
    float sigmas[] = {1, 0.5f, 0};
    h3_params p = {.loras = lora, .lora_count = 1, .steps = 2,
                   .audio_sigma_shift = 3, .video_sigmas = sigmas, .video_sigma_count = 3};
    char *base = h3_prepared_key("input", &p, 512, 512);
    CHECK(base);
    /* The same file and steps on Pika's grid bake other AdaLN values. */
    p.sampler = H3_SAMPLER_PIKA_FLEX;
    char *flex = h3_prepared_key("input", &p, 512, 512);
    CHECK(flex && strcmp(flex, base));
    free(flex);
    p.sampler = 0;
    for (int i = 0; i < 6; i++) {
        lora->strength = i == 0 ? nextafterf(0.5f, 1) : 0.5f;
        p.audio_sigma_shift = i == 1 ? nextafterf(3, 4) : 3;
        sigmas[1] = i == 2 ? nextafterf(0.5f, 1) : 0.5f;
        p.steps = i == 3 ? 3 : 2;
        if (i == 4) CHECK(!setenv("H3_LORA_NO_ADALN", "1", 1));
        if (i == 5) CHECK(!truncate(path, 0));
        char *key = h3_prepared_key("input", &p, 512, 512);
        CHECK(key && strcmp(key, base));
        free(key);
        CHECK(!unsetenv("H3_LORA_NO_ADALN"));
    }
    free(base);
}

static float widen(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

static const h3_gpu_tensor *tensor(h3_dit_schedule *s, unsigned slot) {
    return slot == 50 ? h3_dit_schedule_final(s) : h3_dit_schedule_block(s, slot);
}

static void schedule_test(h3_gpu *gpu, const h3_lora_set *set,
                          h3_weight_store *weights, h3_adaln_curve *curve) {
    h3_sigma_schedule grid = {.steps=2, .video={1, 0.75f, 0}, .audio={1, 0.5f, 0}};
    const float times[] = {0, 0.25f, 0.5f, 0.999f, 1};
    float x[5*K];
    CHECK(h3_dit_time_silu(weights, gpu, times, 5, x, error, sizeof(error)));
    if (curve) {
        CHECK(!h3_dit_schedule_precompute_curve(set, NULL, curve, gpu, &grid,
                                               1, 1, NULL, NULL, error, sizeof(error)));
        CHECK(strstr(error, "time_embedder"));
    }
    h3_dit_schedule *base = curve ?
        h3_dit_schedule_precompute_curve(NULL, NULL, curve, gpu, &grid, 1, 1,
                                         NULL, NULL, error, sizeof(error)) :
        h3_dit_schedule_precompute(weights, gpu, &grid, 1, 1, NULL, NULL,
                                   error, sizeof(error));
    CHECK(base);
    h3_dit_schedule *adapted = curve ?
        h3_dit_schedule_precompute_curve_with_weights(weights, set, NULL, curve,
            gpu, &grid, 1, 1, NULL, NULL, error, sizeof(error)) :
        h3_dit_schedule_precompute_with_lora(set, weights, gpu, &grid, 1, 1,
                                              NULL, NULL, error, sizeof(error));
    CHECK(adapted && h3_dit_schedule_time_rows(adapted) == 5);
    CHECK(h3_dit_schedule_video_row(adapted, 1) == 1 &&
          h3_dit_schedule_audio_row(adapted, 1) == 2 &&
          h3_dit_schedule_visual_condition_row(adapted, 0) == 3 &&
          h3_dit_schedule_audio_condition_row(adapted, 0) == 4);
    uint16_t *a = malloc(5*D*2), *b = malloc(5*D*2);
    CHECK(a && b);
    for (unsigned slot = 0; slot <= 50; slot++) {
        int w = slot == 50 ? F : D;
        CHECK(h3_gpu_tensor_read_bf16(tensor(base, slot), a, (size_t)(5*w)));
        CHECK(h3_gpu_tensor_read_bf16(tensor(adapted, slot), b, (size_t)(5*w)));
        if (slot < 49) {
            CHECK(!memcmp(a, b, (size_t)(5*w*2)));
            continue;
        }
        int changed = 0;
        for (int i = 0; i < 5; i++) {
            CHECK(!memcmp(a+i*w+1, b+i*w+1, (size_t)(w-2)*2));
            for (int j = 0; j < 2; j++) {
                int at = i*w + j*(w-1);
                float scale = slot == 49 ? (j ? -8 : 8) : (j ? -1 : 2);
                float before = widen(a[at]), after = widen(b[at]);
                float expected = before + scale*x[i*K + j*(K-1)];
                /* External curve adds before its first BF16 rounding. */
                float tol = 1e-6f + 0.008f * (fabsf(expected) + (curve ? fabsf(before) : 0));
                CHECK(isfinite(after) && fabsf(after - expected) <= tol);
                changed |= before != after;
            }
        }
        CHECK(changed);
    }
    free(a);
    free(b);
    h3_dit_schedule_free(base);
    h3_dit_schedule_free(adapted);
    printf("PASS schedule (%s)\n", curve ? "external curve" : "dense");
}

/* Compare all projections under the 8-step serving grid. Accept a local
 * Turbo file as the last argument or use the sparse 50-block fixture. */
static void turbo_test(h3_gpu *gpu, h3_weight_store *weights, h3_adaln_curve *curve,
                       const char *adapter_path) {
    h3_lora_info info;
    CHECK(h3_lora_inspect(adapter_path, &info, error, sizeof(error)));
    CHECK(info.adaln_blocks == 50 && info.dense_adaln == 51 && !info.pi_h3);
    h3_lora adapter = {adapter_path, 1};
    h3_lora_set *set = load(gpu, &adapter, 1);
    CHECK(set && h3_lora_set_has_dense(set) && !h3_lora_set_has_curve(set));
    h3_sigma_schedule grid;
    CHECK(h3_serving_schedule_build(8, &grid));
    h3_dit_schedule *base = h3_dit_schedule_precompute_curve(
        NULL, NULL, curve, gpu, &grid, 1, 1, NULL, NULL, error, sizeof(error));
    CHECK(base && h3_dit_schedule_time_rows(base) == N);
    h3_dit_schedule *adapted = h3_dit_schedule_precompute_curve_with_weights(
        weights, set, NULL, curve, gpu, &grid, 1, 1, NULL, NULL, error, sizeof(error));
    CHECK(adapted && h3_dit_schedule_time_rows(adapted) == N);
    h3_lora_set_free(set);
    uint16_t *a = malloc(N*D*2), *b = malloc(N*D*2);
    CHECK(a && b);
    for (unsigned i = 0; i <= 50; i++) {
        size_t count = (i == 50 ? F : D)*N;
        CHECK(h3_gpu_tensor_read_bf16(tensor(base, i), a, count));
        CHECK(h3_gpu_tensor_read_bf16(tensor(adapted, i), b, count));
        if (!memcmp(a, b, count*2)) {
            fprintf(stderr, "No BF16 change for AdaLN projection %u\n", i);
            exit(1);
        }
        for (size_t j = 0; j < count; j++) CHECK(isfinite(widen(b[j])));
    }
    free(a);
    free(b);
    h3_dit_schedule_free(base);
    h3_dit_schedule_free(adapted);
    puts("PASS 8-step external curve (17 rows, 50 blocks + final changed, finite BF16)");
}

/* A file with only a time_embedder under ComfyUI's prefix (what
 * H3_TIME_EMBEDDER takes for a pruned model) loses the prefix like a whole
 * DiT; other partial files keep their names. Zero weights give X = 0. */
static void prefix_test(h3_gpu *gpu) {
    static const char *names[] = {"proj_in.weight", "proj_in.bias",
                                  "proj_out.weight", "proj_out.bias"};
    static const char *dtypes[] = {"BF16", "F32", "BF16", "F32"};
    static const char *shapes[] = {"[5376,256]", "[5376]", "[2688,5376]", "[2688]"};
    static const long bytes[] = {5376L*256*2, 5376L*4, 2688L*5376*2, 2688L*4};
    for (int variant = 0; variant < 2; variant++) {
        char header[1024];
        int len = 0;
        long at = 0;
        len += snprintf(header + len, sizeof(header) - (size_t)len, "{");
        for (int i = 0; i < 4; i++) {
            len += snprintf(header + len, sizeof(header) - (size_t)len,
                "%s\"model.diffusion_model.%s%s\":{\"dtype\":\"%s\",\"shape\":%s,"
                "\"data_offsets\":[%ld,%ld]}", i ? "," : "",
                variant ? "other." : "time_embedder.", names[i], dtypes[i],
                shapes[i], at, at + bytes[i]);
            at += bytes[i];
        }
        len += snprintf(header + len, sizeof(header) - (size_t)len, "}");
        CHECK(len > 0 && (size_t)len + 8 < sizeof(header));
        while (len % 8) header[len++] = ' ';
        uint64_t length = (uint64_t)len;
        FILE *file = fopen(path, "wb");
        CHECK(file && fwrite(&length, 8, 1, file) == 1);
        CHECK(fwrite(header, 1, length, file) == length);
        CHECK(!ftruncate(fileno(file), (off_t)(8 + length) + at));
        CHECK(!fclose(file));
        h3_weight_store *store = h3_weight_store_open_file(path, error, sizeof(error));
        CHECK(store);
        int found = h3_weight_find(store, "time_embedder.proj_in.weight", NULL) != NULL;
        CHECK(found == !variant);
        if (!variant) {
            const float times[] = {0, 1};
            float x[2*K];
            CHECK(h3_dit_time_silu(store, gpu, times, 2, x, error, sizeof(error)));
            for (int i = 0; i < 2*K; i++) CHECK(x[i] == 0);
        }
        h3_weight_store_free(store);
    }
    puts("PASS time_embedder-only file (ComfyUI prefix)");
}

/* A curve-form ("pruned") checkpoint has no time_embedder: refused alone,
 * accepted with another store's (here the full model's). */
static void pruned_test(h3_gpu *gpu, h3_weight_store *time_store,
                        const char *pruned_dir, const char *adapter_path) {
    h3_weight_store *pruned = h3_weight_store_open(pruned_dir, error, sizeof(error));
    CHECK(pruned && h3_adaln_curve_in_store(pruned));
    CHECK(!h3_weight_find(pruned, "time_embedder.proj_in.weight", NULL));
    h3_adaln_curve *curve = h3_adaln_curve_from_store(pruned, error, sizeof(error));
    CHECK(curve);
    h3_lora adapter = {adapter_path, 1};
    h3_lora_set *set = load(gpu, &adapter, 1);
    CHECK(set && h3_lora_set_has_dense(set));
    h3_sigma_schedule grid;
    CHECK(h3_serving_schedule_build(8, &grid));
    CHECK(!h3_dit_schedule_precompute_curve_with_weights(
        pruned, set, NULL, curve, gpu, &grid, 1, 1, NULL, NULL, error, sizeof(error)));
    CHECK(strstr(error, "H3_TIME_EMBEDDER"));
    h3_dit_schedule *base = h3_dit_schedule_precompute_curve(
        NULL, NULL, curve, gpu, &grid, 1, 1, NULL, NULL, error, sizeof(error));
    h3_dit_schedule *adapted = h3_dit_schedule_precompute_curve_with_weights(
        time_store, set, NULL, curve, gpu, &grid, 1, 1, NULL, NULL, error, sizeof(error));
    CHECK(base && adapted && h3_dit_schedule_time_rows(adapted) == N);
    h3_lora_set_free(set);
    uint16_t *a = malloc(N*D*2), *b = malloc(N*D*2);
    CHECK(a && b);
    for (unsigned i = 0; i <= 50; i++) {
        size_t count = (i == 50 ? F : D)*N;
        CHECK(h3_gpu_tensor_read_bf16(tensor(base, i), a, count));
        CHECK(h3_gpu_tensor_read_bf16(tensor(adapted, i), b, count));
        CHECK(memcmp(a, b, count*2));
        for (size_t j = 0; j < count; j++) CHECK(isfinite(widen(b[j])));
    }
    free(a);
    free(b);
    h3_dit_schedule_free(base);
    h3_dit_schedule_free(adapted);
    h3_adaln_curve_free(curve);
    h3_weight_store_free(pruned);
    puts("PASS pruned model with an external time_embedder (refused without it)");
}

int main(int argc, char **argv) {
    CHECK(argc == 1 || argc == 3 || argc == 4 || argc == 5);
    int fd = mkstemp(path);
    CHECK(fd >= 0 && !close(fd) && !atexit(remove_fixture));
    CHECK(!unsetenv("H3_LORA_NO_ADALN"));
    h3_gpu *gpu = h3_gpu_create("h3_shaders.metal", error, sizeof(error));
    CHECK(gpu);
    if (argc != 3) all_slots(gpu, 0);
    all_slots(gpu, 50);
    two_dense_adapters(gpu);
    factor_test(gpu, 16);
    factor_test(gpu, 33); /* B crosses two tile boundaries. */
    h3_lora lora = {path, 0.5f};
    h3_lora_set *set = load(gpu, &lora, 1);
    CHECK(set);
    key_test(&lora);
    float *y = NULL, x[K] = {1};
    CHECK(!h3_lora_dense_delta(set, 49, x, 1, &y, error, sizeof(error)) && !y);
    h3_lora_set_free(set);

    const char *bad[] = {"norm_out.linear.dora_scale", "norm_out.linear.diff_b",
                         "final_layer.adaln_proj.linear.lora_A.weight", "adaln_t_table",
                         "model.diffusion_model.adaln_t_table",
                         "final_layer.adaLN_modulation.1.lora_A.weight",
                         "lora_unet_blocks_2_adaln_proj_linear_dora_scale",
                         "blocks.0.adaln_proj.linear.lora_A.weight"};
    for (size_t i = 0; i < sizeof(bad)/sizeof(*bad); i++) {
        fixture(16, K, F, 128, bad[i]);
        h3_lora_info info;
        CHECK(!h3_lora_inspect(path, &info, error, sizeof(error)));
        CHECK(!load(gpu, &lora, 1));
    }
    fixture(16, 65, F, 128, "norm_out.linear.alpha");
    CHECK(!load(gpu, &lora, 1));
    fixture(16, K, F-1, 128, "norm_out.linear.alpha");
    CHECK(!load(gpu, &lora, 1));
    fixture(16, K, F, -1, "norm_out.linear.alpha");
    CHECK(!load(gpu, &lora, 1));
    fixture(16, K, F, NAN, "norm_out.linear.alpha");
    CHECK(!load(gpu, &lora, 1));
    fixture(16, 8, F, 128, "norm_out.linear.alpha");
    set = load(gpu, &lora, 1);
    CHECK(set && h3_lora_set_has_curve(set) && h3_lora_set_has_dense(set));
    uint32_t rank = 0;
    const float *delta = h3_lora_set_adaln_delta(set, 49, &rank);
    CHECK(delta && rank == 8 && delta[0] == 8 && delta[D*8-1] == -8);
    h3_lora_set_free(set);

    fixture(16, K, F, 128, "norm_out.linear.alpha");
    CHECK(!setenv("H3_LORA_NO_ADALN", "1", 1));
    set = load(gpu, &lora, 1);
    CHECK(set && !h3_lora_set_has_adaln(set));
    h3_lora_set_free(set);
    CHECK(!unsetenv("H3_LORA_NO_ADALN"));
    lora.strength = 0;
    set = load(gpu, &lora, 1);
    CHECK(set && !h3_lora_set_has_adaln(set));
    h3_lora_set_free(set);
    puts("PASS synthetic factors, stacking, validation, cache and release");
    if (argc >= 3) {
        h3_weight_store *weights = h3_weight_store_open(argv[1], error, sizeof(error));
        CHECK(weights && !h3_adaln_curve_in_store(weights));
        uint8_t id[32];
        h3_weight_store_fingerprint(weights, id);
        h3_adaln_curve *curve = h3_adaln_curve_open(argv[2], id, error, sizeof(error));
        CHECK(curve);
        lora.strength = 0.5f;
        set = load(gpu, &lora, 1);
        CHECK(set);
        schedule_test(gpu, set, weights, NULL);
        schedule_test(gpu, set, weights, curve);
        h3_lora_set_free(set);
        if (argc == 3) all_slots(gpu, 0);
        turbo_test(gpu, weights, curve, argc >= 4 ? argv[3] : path);
        if (argc == 5) pruned_test(gpu, weights, argv[4], argv[3]);
        h3_adaln_curve_free(curve);
        h3_weight_store_free(weights);
    }
    prefix_test(gpu); /* Last: it reuses the fixture path. */
    h3_gpu_free(gpu);
    return 0;
}
