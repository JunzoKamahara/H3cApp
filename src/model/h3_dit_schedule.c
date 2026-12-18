#include "h3_options.h"
#include "h3_dit_schedule.h"

#include "h3_adaln_curve.h"
#include "h3_lora.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    TIME_INPUT = 256,
    TIME_HIDDEN = 5376,
    BLOCK_OUTPUT = H3_DIT_MODALITIES * H3_DIT_ADALN_SLOTS * H3_DIT_HIDDEN,
    FINAL_OUTPUT = 2 * H3_DIT_HIDDEN
};

struct h3_dit_schedule {
    h3_gpu *gpu;
    int steps;
    uint32_t time_rows;
    uint32_t *video_rows;
    uint32_t *audio_rows;
    uint32_t *visual_condition_rows;
    uint32_t *audio_condition_rows;
    h3_gpu_tensor *blocks[H3_DIT_BLOCKS];
    h3_gpu_tensor *final;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int gpu_op(h3_gpu *gpu, int ok, char *error, size_t error_size,
                  const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(gpu));
    return 0;
}

static h3_gpu_tensor *weight_f32_1d(const h3_weight_store *store, h3_gpu *gpu,
                                    const char *name, uint64_t width,
                                    char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_f32(store, gpu, name, 1, shape, error, error_size);
}

static h3_gpu_tensor *weight_f32_2d(const h3_weight_store *store, h3_gpu *gpu,
                                    const char *name, uint64_t rows,
                                    uint64_t columns, char *error,
                                    size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_f32(store, gpu, name, 2, shape, error, error_size);
}

static h3_gpu_tensor *weight_bf16_1d(const h3_weight_store *store, h3_gpu *gpu,
                                     const char *name, uint64_t width,
                                     char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_bf16(store, gpu, name, 1, shape, error, error_size);
}

static h3_gpu_tensor *weight_bf16_2d(const h3_weight_store *store, h3_gpu *gpu,
                                     const char *name, uint64_t rows,
                                     uint64_t columns, char *error,
                                     size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_bf16(store, gpu, name, 2, shape, error, error_size);
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static int prepare_rows(h3_dit_schedule *schedule,
                        const h3_sigma_schedule *sigmas,
                        int visual_condition, int audio_condition,
                        float **times_out, char *error,
                        size_t error_size) {
    schedule->steps = sigmas->steps;
    schedule->video_rows = calloc((size_t)sigmas->steps,
                                  sizeof(*schedule->video_rows));
    schedule->audio_rows = calloc((size_t)sigmas->steps,
                                  sizeof(*schedule->audio_rows));
    if (visual_condition)
        schedule->visual_condition_rows = calloc(
            (size_t)sigmas->steps, sizeof(*schedule->visual_condition_rows));
    if (audio_condition)
        schedule->audio_condition_rows = calloc(
            (size_t)sigmas->steps, sizeof(*schedule->audio_condition_rows));
    if (!schedule->video_rows || !schedule->audio_rows ||
        (visual_condition && !schedule->visual_condition_rows) ||
        (audio_condition && !schedule->audio_condition_rows)) {
        fail(error, error_size, "out of memory allocating timestep row maps");
        return 0;
    }
    uint32_t count = 0;
    for (int step = 0; step < sigmas->steps; step++) {
        float video = 1.0f - sigmas->video[step];
        float audio = 1.0f - sigmas->audio[step];
        if (video == audio) {
            schedule->video_rows[step] = count;
            schedule->audio_rows[step] = count++;
        } else if (video < audio) {
            schedule->video_rows[step] = count++;
            schedule->audio_rows[step] = count++;
        } else {
            schedule->audio_rows[step] = count++;
            schedule->video_rows[step] = count++;
        }
    }
    uint32_t visual_condition_row = UINT32_MAX;
    uint32_t audio_condition_row = UINT32_MAX;
    if (visual_condition) visual_condition_row = count++;
    if (audio_condition) audio_condition_row = count++;
    for (int step = 0; step < sigmas->steps; step++) {
        float video = 1.0f - sigmas->video[step];
        float audio = 1.0f - sigmas->audio[step];
        if (visual_condition)
            schedule->visual_condition_rows[step] = video >= 0.999f ?
                schedule->video_rows[step] : visual_condition_row;
        if (audio_condition)
            schedule->audio_condition_rows[step] = audio >= 1.0f ?
                schedule->audio_rows[step] : audio_condition_row;
    }
    schedule->time_rows = count;
    if (!count || count > UINT32_MAX / TIME_INPUT) {
        fail(error, error_size, "invalid number of timestep rows");
        return 0;
    }
    float *times = calloc(count, sizeof(*times));
    if (!times) {
        fail(error, error_size, "out of memory allocating timestep rows");
        return 0;
    }
    for (int step = 0; step < sigmas->steps; step++) {
        times[schedule->video_rows[step]] = 1.0f - sigmas->video[step];
        times[schedule->audio_rows[step]] = 1.0f - sigmas->audio[step];
    }
    if (visual_condition) times[visual_condition_row] = 0.999f;
    if (audio_condition) times[audio_condition_row] = 1.0f;
    *times_out = times;
    return 1;
}

/* Sinusoidal timestep features, [count, TIME_INPUT]. */
static float *time_features(const float *times, uint32_t count,
                            char *error, size_t error_size) {
    float *features = malloc((size_t)count * TIME_INPUT * sizeof(*features));
    if (!features) {
        fail(error, error_size, "out of memory allocating timestep features");
        return NULL;
    }
    for (uint32_t row = 0; row < count; row++) {
        for (uint32_t index = 0; index < TIME_INPUT / 2; index++) {
            float frequency = expf(-logf(10000.0f) *
                                   (float)index / (float)(TIME_INPUT / 2));
            float angle = times[row] * frequency;
            features[(size_t)row * TIME_INPUT + index] = cosf(angle);
            features[(size_t)row * TIME_INPUT + TIME_INPUT / 2 + index] =
                sinf(angle);
        }
    }
    return features;
}

static h3_gpu_tensor *time_embeddings(const h3_weight_store *weights,
                                      h3_gpu *gpu, uint32_t rows,
                                      const float *features, char *error,
                                      size_t error_size) {
    h3_gpu_tensor *input = h3_gpu_tensor_from_f32(
        gpu, features, (size_t)rows * TIME_INPUT);
    h3_gpu_tensor *in_w = weight_f32_2d(weights, gpu,
        "time_embedder.proj_in.weight", TIME_HIDDEN, TIME_INPUT,
        error, error_size);
    h3_gpu_tensor *in_b = weight_f32_1d(weights, gpu,
        "time_embedder.proj_in.bias", TIME_HIDDEN, error, error_size);
    h3_gpu_tensor *out_w = weight_f32_2d(weights, gpu,
        "time_embedder.proj_out.weight", H3_DIT_TIME_DIM, TIME_HIDDEN,
        error, error_size);
    h3_gpu_tensor *out_b = weight_f32_1d(weights, gpu,
        "time_embedder.proj_out.bias", H3_DIT_TIME_DIM, error, error_size);
    h3_gpu_tensor *hidden = h3_gpu_tensor_new_f32(
        gpu, (size_t)rows * TIME_HIDDEN);
    h3_gpu_tensor *activated = h3_gpu_tensor_new_f32(
        gpu, (size_t)rows * TIME_HIDDEN);
    h3_gpu_tensor *output = h3_gpu_tensor_new_f32(
        gpu, (size_t)rows * H3_DIT_TIME_DIM);
    h3_gpu_tensor *bf16 = h3_gpu_tensor_new_bf16(
        gpu, (size_t)rows * H3_DIT_TIME_DIM);
    h3_gpu_tensor *silu = h3_gpu_tensor_new_bf16(
        gpu, (size_t)rows * H3_DIT_TIME_DIM);
    h3_gpu_tensor *result = NULL;
    h3_gpu_tensor *all[] = {input, in_w, in_b, out_w, out_b, hidden,
                            activated, output, bf16, silu};
    for (size_t index = 0; index < sizeof(all) / sizeof(*all); index++) {
        if (!all[index]) {
            if (!error || !*error)
                fail(error, error_size, "cannot allocate timestep tensors: %s",
                     h3_gpu_error(gpu));
            goto cleanup;
        }
    }
    if (!gpu_op(gpu, h3_gpu_begin(gpu), error, error_size,
                "begin timestep embedding") ||
        !gpu_op(gpu, h3_gpu_linear_f32(gpu, hidden, input, in_w, in_b, rows,
                                       TIME_INPUT, TIME_HIDDEN),
                error, error_size, "timestep input projection") ||
        !gpu_op(gpu, h3_gpu_silu_f32(gpu, activated, hidden,
                                     rows * TIME_HIDDEN),
                error, error_size, "timestep SiLU") ||
        !gpu_op(gpu, h3_gpu_linear_f32(gpu, output, activated, out_w, out_b,
                                       rows, TIME_HIDDEN, H3_DIT_TIME_DIM),
                error, error_size, "timestep output projection") ||
        !gpu_op(gpu, h3_gpu_cast_f32_to_bf16(
                        gpu, bf16, output, rows * H3_DIT_TIME_DIM),
                error, error_size, "timestep BF16 cast") ||
        !gpu_op(gpu, h3_gpu_silu_bf16(gpu, silu, bf16,
                                      rows * H3_DIT_TIME_DIM),
                error, error_size, "timestep AdaLN SiLU") ||
        !gpu_op(gpu, h3_gpu_submit(gpu), error, error_size,
                "submit timestep embedding")) {
        goto cleanup;
    }
    result = silu;
    silu = NULL;
cleanup:
    free_tensor(&input);
    free_tensor(&in_w);
    free_tensor(&in_b);
    free_tensor(&out_w);
    free_tensor(&out_b);
    free_tensor(&hidden);
    free_tensor(&activated);
    free_tensor(&output);
    free_tensor(&bf16);
    free_tensor(&silu);
    return result;
}

/* H3_ADALN_F32_REFERENCE=1 (diagnostic): the dense projections in F32
 * (BF16 weights and inputs widened, F32 accumulation, one rounding to BF16
 * at the end) instead of h3_gpu_linear_bf16. Both are equally close to the
 * exact values; comparing videos made either way shows how far a
 * rounding-sized change to the AdaLN schedule moves a generation, which is
 * the yardstick for the curve form's differences. */
static int dense_linear(h3_gpu *gpu, h3_gpu_tensor *output,
                        const h3_gpu_tensor *input,
                        const h3_gpu_tensor *weight,
                        const h3_gpu_tensor *bias, uint32_t rows,
                        uint32_t outputs) {
    static int reference = -1;
    if (reference < 0) {
        const char *value = h3_option("H3_ADALN_F32_REFERENCE");
        reference = value && *value && strcmp(value, "0") != 0;
    }
    if (!reference)
        return h3_gpu_linear_bf16(gpu, output, input, weight, bias, rows,
                                  H3_DIT_TIME_DIM, outputs);
    h3_gpu_tensor *input32 = h3_gpu_tensor_new_f32(
        gpu, (size_t)rows * H3_DIT_TIME_DIM);
    h3_gpu_tensor *weight32 = h3_gpu_tensor_new_f32(
        gpu, (size_t)outputs * H3_DIT_TIME_DIM);
    h3_gpu_tensor *bias32 = h3_gpu_tensor_new_f32(gpu, outputs);
    h3_gpu_tensor *output32 = h3_gpu_tensor_new_f32(gpu, (size_t)rows * outputs);
    int ok = input32 && weight32 && bias32 && output32 &&
        h3_gpu_cast_bf16_to_f32(gpu, input32, input, rows * H3_DIT_TIME_DIM) &&
        h3_gpu_cast_bf16_to_f32(gpu, weight32, weight,
                                outputs * H3_DIT_TIME_DIM) &&
        h3_gpu_cast_bf16_to_f32(gpu, bias32, bias, outputs) &&
        h3_gpu_linear_f32(gpu, output32, input32, weight32, bias32, rows,
                          H3_DIT_TIME_DIM, outputs) &&
        h3_gpu_cast_f32_to_bf16(gpu, output, output32, rows * outputs) &&
        h3_gpu_submit(gpu) && h3_gpu_begin(gpu);
    h3_gpu_tensor_free(input32);
    h3_gpu_tensor_free(weight32);
    h3_gpu_tensor_free(bias32);
    h3_gpu_tensor_free(output32);
    return ok;
}

static int read_silu(const h3_gpu_tensor *silu, uint32_t count, float *out,
                     char *error, size_t error_size) {
    size_t elements = (size_t)count * H3_DIT_TIME_DIM;
    uint16_t *bits = malloc(elements * sizeof(*bits));
    int ok = bits && h3_gpu_tensor_read_bf16(silu, bits, elements);
    if (!ok) {
        free(bits);
        fail(error, error_size, "cannot read the time embedding back");
        return 0;
    }
    for (size_t index = 0; index < elements; index++) {
        uint32_t widened = (uint32_t)bits[index] << 16;
        memcpy(&out[index], &widened, sizeof(widened));
    }
    free(bits);
    return 1;
}

/* [time_rows, outputs], distinct from a curve branch's [outputs, rank].
 * Keep only one projection's staging buffers alive through submit. */
typedef struct {
    h3_gpu_tensor *delta, *sum, *wide;
} row_correction;

static void free_correction(row_correction *c) {
    free_tensor(&c->delta);
    free_tensor(&c->sum);
    free_tensor(&c->wide);
}

static int prepare_correction(row_correction *c, const h3_lora_set *loras,
                              unsigned target, const float *x, h3_gpu *gpu,
                              uint32_t rows, uint32_t outputs, int bf16_base,
                              char *error, size_t error_size) {
    float *delta = NULL;
    if (!h3_lora_dense_delta(loras, target, x, rows, &delta, error, error_size))
        return 0;
    if (!delta) return 1;
    size_t n = (size_t)rows * outputs;
    c->delta = h3_gpu_tensor_from_f32(gpu, delta, n);
    free(delta);
    c->sum = h3_gpu_tensor_new_f32(gpu, n);
    if (bf16_base) c->wide = h3_gpu_tensor_new_f32(gpu, n);
    if (c->delta && c->sum && (!bf16_base || c->wide)) return 1;
    fail(error, error_size, "cannot allocate AdaLN LoRA buffers: %s",
         h3_gpu_error(gpu));
    free_correction(c);
    return 0;
}

static int finish_rows(h3_gpu *gpu, h3_gpu_tensor *result,
                       const h3_gpu_tensor *base, const row_correction *c,
                       uint32_t n) {
    /* The dense base has already been rounded to BF16. The curve base
     * stays in F32 through addition. Never change untouched dense rows. */
    if (c && c->delta) {
        if (!base) {
            if (!h3_gpu_cast_bf16_to_f32(gpu, c->wide, result, n)) return 0;
            base = c->wide;
        }
        if (!h3_gpu_add_scaled_f32(gpu, c->sum, base, c->delta, 1, 1, n))
            return 0;
        base = c->sum;
    }
    return !base || h3_gpu_cast_f32_to_bf16(gpu, result, base, n);
}

static int dense_projection(h3_gpu *gpu, const h3_lora_set *loras,
                            unsigned target, const float *x,
                            h3_gpu_tensor *result, const h3_gpu_tensor *time,
                            const h3_gpu_tensor *weight, const h3_gpu_tensor *bias,
                            uint32_t rows, uint32_t outputs, const char *operation,
                            char *error, size_t error_size) {
    row_correction c = {0};
    if (!prepare_correction(&c, loras, target, x, gpu, rows, outputs, 1,
                            error, error_size)) return 0;
    int ok = gpu_op(gpu, h3_gpu_begin(gpu) &&
                    dense_linear(gpu, result, time, weight, bias, rows, outputs) &&
                    finish_rows(gpu, result, NULL, &c, rows * outputs) &&
                    h3_gpu_submit(gpu), error, error_size, operation);
    free_correction(&c);
    return ok;
}

h3_dit_schedule *h3_dit_schedule_precompute(
    const h3_weight_store *weights, h3_gpu *gpu,
    const h3_sigma_schedule *sigmas, int visual_condition,
    int audio_condition,
    h3_dit_schedule_progress progress, void *progress_opaque,
    char *error, size_t error_size) {
    return h3_dit_schedule_precompute_with_lora(
        NULL, weights, gpu, sigmas, visual_condition,
        audio_condition, progress, progress_opaque, error, error_size);
}

h3_dit_schedule *h3_dit_schedule_precompute_with_lora(
    const h3_lora_set *loras,
    const h3_weight_store *weights, h3_gpu *gpu,
    const h3_sigma_schedule *sigmas, int visual_condition,
    int audio_condition,
    h3_dit_schedule_progress progress, void *progress_opaque,
    char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weights || !gpu || !sigmas || sigmas->steps < 1 ||
        sigmas->steps > H3_MAX_STEPS) {
        fail(error, error_size, "invalid AdaLN schedule arguments");
        return NULL;
    }
    h3_dit_schedule *schedule = calloc(1, sizeof(*schedule));
    if (!schedule) {
        fail(error, error_size, "out of memory creating AdaLN schedule");
        return NULL;
    }
    schedule->gpu = gpu;
    float *x = NULL;
    float *features = NULL;
    float *times = NULL;
    if (!prepare_rows(schedule, sigmas, visual_condition, audio_condition,
                      &times, error, error_size)) goto failed;
    features = time_features(times, schedule->time_rows, error, error_size);
    free(times);
    if (!features) goto failed;
    h3_gpu_tensor *time = time_embeddings(weights, gpu, schedule->time_rows,
                                           features, error, error_size);
    free(features);
    features = NULL;
    if (!time) goto failed;
    if (h3_lora_set_has_dense(loras)) {
        x = malloc((size_t)schedule->time_rows * H3_DIT_TIME_DIM * sizeof(*x));
        if (!x || !read_silu(time, schedule->time_rows, x, error, error_size)) {
            if (!x) fail(error, error_size, "out of memory for AdaLN LoRA input");
            h3_gpu_tensor_free(time);
            goto failed;
        }
    }

    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        char weight_name[128], bias_name[128], operation[128];
        snprintf(weight_name, sizeof(weight_name),
                 "blocks.%u.adaln_proj.linear.weight", block);
        snprintf(bias_name, sizeof(bias_name),
                 "blocks.%u.adaln_proj.linear.bias", block);
        h3_gpu_tensor *weight = weight_bf16_2d(
            weights, gpu, weight_name, BLOCK_OUTPUT, H3_DIT_TIME_DIM,
            error, error_size);
        h3_gpu_tensor *bias = weight_bf16_1d(
            weights, gpu, bias_name, BLOCK_OUTPUT, error, error_size);
        schedule->blocks[block] = h3_gpu_tensor_new_bf16(
            gpu, (size_t)schedule->time_rows * BLOCK_OUTPUT);
        if (!weight || !bias || !schedule->blocks[block]) {
            if (!error || !*error)
                fail(error, error_size, "cannot allocate AdaLN block %u: %s",
                     block, h3_gpu_error(gpu));
            free_tensor(&weight);
            free_tensor(&bias);
            h3_gpu_tensor_free(time);
            goto failed;
        }
        snprintf(operation, sizeof(operation), "AdaLN block %u", block);
        int ok = dense_projection(gpu, loras, block, x, schedule->blocks[block],
                                  time, weight, bias, schedule->time_rows,
                                  BLOCK_OUTPUT, operation, error, error_size);
        free_tensor(&weight);
        free_tensor(&bias);
        if (!ok) {
            h3_gpu_tensor_free(time);
            goto failed;
        }
        if (progress) progress((int)block + 1, (int)H3_DIT_BLOCKS,
                               progress_opaque);
    }

    h3_gpu_tensor *final_w = weight_bf16_2d(
        weights, gpu, "final_layer.adaln_proj.linear.weight",
        FINAL_OUTPUT, H3_DIT_TIME_DIM, error, error_size);
    h3_gpu_tensor *final_b = weight_bf16_1d(
        weights, gpu, "final_layer.adaln_proj.linear.bias",
        FINAL_OUTPUT, error, error_size);
    schedule->final = h3_gpu_tensor_new_bf16(
        gpu, (size_t)schedule->time_rows * FINAL_OUTPUT);
    if (!final_w || !final_b || !schedule->final ||
        !dense_projection(gpu, loras, H3_DIT_BLOCKS, x, schedule->final, time,
                          final_w, final_b, schedule->time_rows, FINAL_OUTPUT,
                          "final AdaLN projection", error, error_size)) {
        if ((!error || !*error) && (!final_w || !final_b || !schedule->final))
            fail(error, error_size, "cannot allocate final AdaLN tensors: %s",
                 h3_gpu_error(gpu));
        free_tensor(&final_w);
        free_tensor(&final_b);
        h3_gpu_tensor_free(time);
        goto failed;
    }
    free_tensor(&final_w);
    free_tensor(&final_b);
    h3_gpu_tensor_free(time);
    free(x);
    return schedule;

failed:
    free(x);
    free(features);
    h3_dit_schedule_free(schedule);
    return NULL;
}

static h3_gpu_tensor *project_rows(h3_gpu *gpu, const char *prefix,
                                   h3_gpu_tensor *weight, h3_gpu_tensor *bias,
                                   const h3_gpu_tensor *coordinates,
                                   uint32_t rows, uint32_t rank,
                                   uint32_t outputs, const float *delta,
                                   const row_correction *correction,
                                   char *error, size_t error_size);

/* One curve-form projection: coordinates [rows, rank] times the projected
 * weight [outputs, rank]^T plus bias, in F32, then rounded to the BF16 the
 * dense path produces. */
static h3_gpu_tensor *curve_projection(const h3_adaln_curve *curve,
                                       const h3_weight_store *overlay,
                                       h3_gpu *gpu, const char *prefix,
                                       const h3_gpu_tensor *coordinates,
                                       uint32_t rows, uint32_t outputs,
                                       const float *delta,
                                       const h3_lora_set *loras,
                                       unsigned target, const float *x,
                                       char *error, size_t error_size) {
    row_correction c = {0};
    if (!prepare_correction(&c, loras, target, x, gpu, rows, outputs, 0,
                            error, error_size)) return NULL;
    uint32_t rank = h3_adaln_curve_rank(curve);
    char weight_name[128], bias_name[128];
    snprintf(weight_name, sizeof(weight_name), "%s.weight", prefix);
    snprintf(bias_name, sizeof(bias_name), "%s.bias", prefix);
    uint64_t weight_shape[] = {outputs, rank}, bias_shape[] = {outputs};
    h3_gpu_tensor *weight = overlay && h3_weight_find(overlay, weight_name, NULL) ?
        h3_weight_load_f32(overlay, gpu, weight_name, 2, weight_shape, error,
                           error_size) :
        h3_adaln_curve_load_weight(curve, gpu, prefix, outputs, error,
                                   error_size);
    h3_gpu_tensor *bias = !weight ? NULL :
        overlay && h3_weight_find(overlay, bias_name, NULL) ?
        h3_weight_load_f32(overlay, gpu, bias_name, 1, bias_shape, error,
                           error_size) :
        h3_adaln_curve_load_bias(curve, gpu, prefix, outputs, error,
                                 error_size);
    h3_gpu_tensor *result = project_rows(gpu, prefix, weight, bias, coordinates,
                                         rows, rank, outputs, delta, &c,
                                         error, error_size);
    free_correction(&c);
    return result;
}

/* coordinates [rows, rank] times weight [outputs, rank]^T (plus a LoRA
 * delta when given) plus bias, in F32, rounded to BF16. Takes ownership of
 * weight and bias (either may be NULL after a failed load). */
static h3_gpu_tensor *project_rows(h3_gpu *gpu, const char *prefix,
                                   h3_gpu_tensor *weight, h3_gpu_tensor *bias,
                                   const h3_gpu_tensor *coordinates,
                                   uint32_t rows, uint32_t rank,
                                   uint32_t outputs, const float *delta,
                                   const row_correction *correction,
                                   char *error, size_t error_size) {
    h3_gpu_tensor *wide = h3_gpu_tensor_new_f32(gpu, (size_t)rows * outputs);
    h3_gpu_tensor *result = h3_gpu_tensor_new_bf16(gpu, (size_t)rows * outputs);
    /* A LoRA curve branch: weight += delta before the projection. */
    h3_gpu_tensor *patch = delta ? h3_gpu_tensor_from_f32(
        gpu, delta, (size_t)outputs * rank) : NULL;
    h3_gpu_tensor *patched = delta ? h3_gpu_tensor_new_f32(
        gpu, (size_t)outputs * rank) : NULL;
    if (!weight || !bias || !wide || !result || (delta && (!patch || !patched))) {
        if (!error || !*error)
            fail(error, error_size, "cannot allocate %s: %s", prefix,
                 h3_gpu_error(gpu));
        goto failed;
    }
    if (!gpu_op(gpu, h3_gpu_begin(gpu), error, error_size, prefix) ||
        (delta && !gpu_op(gpu, h3_gpu_add_scaled_f32(gpu, patched, weight, patch,
                                                     1.0f, 1.0f, outputs * rank),
                          error, error_size, prefix)) ||
        !gpu_op(gpu, h3_gpu_linear_f32(gpu, wide, coordinates,
                                       delta ? patched : weight, bias,
                                       rows, rank, outputs),
                error, error_size, prefix) ||
        !gpu_op(gpu, finish_rows(gpu, result, wide, correction, rows * outputs),
                error, error_size, prefix) ||
        !gpu_op(gpu, h3_gpu_submit(gpu), error, error_size, prefix))
        goto failed;
    free_tensor(&weight);
    free_tensor(&bias);
    free_tensor(&wide);
    free_tensor(&patch);
    free_tensor(&patched);
    return result;
failed:
    free_tensor(&weight);
    free_tensor(&bias);
    free_tensor(&wide);
    free_tensor(&patch);
    free_tensor(&patched);
    free_tensor(&result);
    return NULL;
}

h3_dit_schedule *h3_dit_schedule_precompute_curve(
    const h3_lora_set *loras, const h3_weight_store *overlay,
    const h3_adaln_curve *curve, h3_gpu *gpu,
    const h3_sigma_schedule *sigmas, int visual_condition,
    int audio_condition,
    h3_dit_schedule_progress progress, void *progress_opaque,
    char *error, size_t error_size) {
    return h3_dit_schedule_precompute_curve_with_weights(
        NULL, loras, overlay, curve, gpu, sigmas, visual_condition,
        audio_condition, progress, progress_opaque, error, error_size);
}

h3_dit_schedule *h3_dit_schedule_precompute_curve_with_weights(
    const h3_weight_store *weights,
    const h3_lora_set *loras, const h3_weight_store *overlay,
    const h3_adaln_curve *curve, h3_gpu *gpu,
    const h3_sigma_schedule *sigmas, int visual_condition,
    int audio_condition,
    h3_dit_schedule_progress progress, void *progress_opaque,
    char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!curve || !gpu || !sigmas || sigmas->steps < 1 ||
        sigmas->steps > H3_MAX_STEPS) {
        fail(error, error_size, "invalid AdaLN curve schedule arguments");
        return NULL;
    }
    h3_dit_schedule *schedule = calloc(1, sizeof(*schedule));
    if (!schedule) {
        fail(error, error_size, "out of memory creating AdaLN schedule");
        return NULL;
    }
    schedule->gpu = gpu;
    float *x = NULL;
    float *times = NULL;
    float *coordinates = NULL;
    h3_gpu_tensor *coordinate_tensor = NULL;
    if (!prepare_rows(schedule, sigmas, visual_condition, audio_condition,
                      &times, error, error_size)) goto failed;
    if (h3_lora_set_has_dense(loras)) {
        if (!weights || overlay ||
            !h3_weight_find(weights, "time_embedder.proj_in.weight", NULL)) {
            fail(error, error_size, "dense AdaLN LoRA needs a time_embedder "
                 "(a full model, or H3_TIME_EMBEDDER for a pruned one)");
            goto failed;
        }
        x = malloc((size_t)schedule->time_rows * H3_DIT_TIME_DIM * sizeof(*x));
        if (!x) {
            fail(error, error_size, "out of memory for AdaLN LoRA input");
            goto failed;
        }
        if (!h3_dit_time_silu(weights, gpu, times, schedule->time_rows, x,
                              error, error_size)) goto failed;
    }
    uint32_t rank = h3_adaln_curve_rank(curve);
    coordinates = malloc((size_t)schedule->time_rows * rank *
                         sizeof(*coordinates));
    if (!coordinates) {
        fail(error, error_size, "out of memory for AdaLN curve coordinates");
        goto failed;
    }
    h3_adaln_curve_coordinates(curve, times, schedule->time_rows, coordinates);
    coordinate_tensor = h3_gpu_tensor_from_f32(
        gpu, coordinates, (size_t)schedule->time_rows * rank);
    if (!coordinate_tensor) {
        fail(error, error_size, "cannot upload AdaLN curve coordinates: %s",
             h3_gpu_error(gpu));
        goto failed;
    }
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        char prefix[96];
        snprintf(prefix, sizeof(prefix), "blocks.%u.adaln_proj.linear", block);
        uint32_t delta_rank = 0;
        const float *delta = h3_lora_set_adaln_delta(loras, block, &delta_rank);
        if (delta && delta_rank != rank) {
            fail(error, error_size, "a LoRA's AdaLN curve branch expects a "
                 "%u-dim curve, this checkpoint's curve is %u-dim",
                 delta_rank, rank);
            goto failed;
        }
        schedule->blocks[block] = curve_projection(
            curve, overlay, gpu, prefix, coordinate_tensor, schedule->time_rows,
            BLOCK_OUTPUT, delta, loras, block, x, error, error_size);
        if (!schedule->blocks[block]) goto failed;
        if (progress) progress((int)block + 1, (int)H3_DIT_BLOCKS,
                               progress_opaque);
    }
    schedule->final = curve_projection(
        curve, overlay, gpu, "final_layer.adaln_proj.linear", coordinate_tensor,
        schedule->time_rows, FINAL_OUTPUT, NULL, loras, H3_DIT_BLOCKS, x,
        error, error_size);
    if (!schedule->final) goto failed;
    free(x);
    free(times);
    free(coordinates);
    h3_gpu_tensor_free(coordinate_tensor);
    return schedule;
failed:
    free(x);
    free(times);
    free(coordinates);
    h3_gpu_tensor_free(coordinate_tensor);
    h3_dit_schedule_free(schedule);
    return NULL;
}

static uint32_t find_or_add_pair(h3_dit_time_pair *pairs, uint32_t *count,
                                 uint32_t capacity, float t, float r) {
    for (uint32_t row = 0; row < *count; row++)
        if (pairs[row].t == t && pairs[row].r == r) return row;
    if (*count >= capacity) return UINT32_MAX;
    pairs[*count] = (h3_dit_time_pair){t, r};
    return (*count)++;
}

uint32_t h3_dit_two_time_rows(const h3_sigma_schedule *sigmas,
                              int visual_condition, int audio_condition,
                              h3_dit_time_pair *pairs, uint32_t capacity,
                              uint32_t *video_rows, uint32_t *audio_rows,
                              uint32_t *visual_condition_rows,
                              uint32_t *audio_condition_rows) {
    if (!sigmas || sigmas->steps < 1 || sigmas->steps > H3_MAX_STEPS ||
        !pairs || !video_rows || !audio_rows ||
        (visual_condition && !visual_condition_rows) ||
        (audio_condition && !audio_condition_rows))
        return 0;
    uint32_t count = 0;
    for (int step = 0; step < sigmas->steps; step++) {
        float video_t = 1.0f - sigmas->video[step];
        float video_r = 1.0f - sigmas->video[step + 1];
        float audio_t = 1.0f - sigmas->audio[step];
        float audio_r = 1.0f - sigmas->audio[step + 1];
        video_rows[step] = find_or_add_pair(pairs, &count, capacity,
                                            video_t, video_r);
        audio_rows[step] = find_or_add_pair(pairs, &count, capacity,
                                            audio_t, audio_r);
        if (video_rows[step] == UINT32_MAX || audio_rows[step] == UINT32_MAX)
            return 0;
    }
    for (int step = 0; step < sigmas->steps; step++) {
        if (visual_condition) {
            float video_t = 1.0f - sigmas->video[step];
            float t = video_t > 0.999f ? video_t : 0.999f;
            visual_condition_rows[step] = find_or_add_pair(
                pairs, &count, capacity, t, t);
            if (visual_condition_rows[step] == UINT32_MAX) return 0;
        }
        if (audio_condition) {
            audio_condition_rows[step] = find_or_add_pair(
                pairs, &count, capacity, 1.0f, 1.0f);
            if (audio_condition_rows[step] == UINT32_MAX) return 0;
        }
    }
    return count;
}

/* One time embedder (prefix.proj_in -> SiLU -> prefix.proj_out, all F32)
 * applied to features [rows, TIME_INPUT]; output [rows, time_dim]. */
static int embed_time_f32(const h3_weight_store *weights, h3_gpu *gpu,
                          const char *prefix, const h3_gpu_tensor *features,
                          uint32_t rows, uint32_t time_dim,
                          h3_gpu_tensor *output, char *error,
                          size_t error_size) {
    char name[96];
    snprintf(name, sizeof(name), "%s.proj_in.weight", prefix);
    h3_gpu_tensor *in_w = weight_f32_2d(weights, gpu, name, TIME_HIDDEN,
                                        TIME_INPUT, error, error_size);
    snprintf(name, sizeof(name), "%s.proj_in.bias", prefix);
    h3_gpu_tensor *in_b = in_w ? weight_f32_1d(weights, gpu, name,
                                               TIME_HIDDEN, error,
                                               error_size) : NULL;
    snprintf(name, sizeof(name), "%s.proj_out.weight", prefix);
    h3_gpu_tensor *out_w = in_b ? weight_f32_2d(weights, gpu, name, time_dim,
                                                TIME_HIDDEN, error,
                                                error_size) : NULL;
    snprintf(name, sizeof(name), "%s.proj_out.bias", prefix);
    h3_gpu_tensor *out_b = out_w ? weight_f32_1d(weights, gpu, name,
                                                 time_dim, error,
                                                 error_size) : NULL;
    h3_gpu_tensor *hidden = h3_gpu_tensor_new_f32(
        gpu, (size_t)rows * TIME_HIDDEN);
    h3_gpu_tensor *activated = h3_gpu_tensor_new_f32(
        gpu, (size_t)rows * TIME_HIDDEN);
    int ok = 0;
    if (!in_w || !in_b || !out_w || !out_b || !hidden || !activated) {
        if (!error || !*error)
            fail(error, error_size, "cannot allocate %s tensors: %s", prefix,
                 h3_gpu_error(gpu));
    } else {
        ok = gpu_op(gpu, h3_gpu_begin(gpu), error, error_size, prefix) &&
            gpu_op(gpu, h3_gpu_linear_f32(gpu, hidden, features, in_w, in_b,
                                          rows, TIME_INPUT, TIME_HIDDEN),
                   error, error_size, prefix) &&
            gpu_op(gpu, h3_gpu_silu_f32(gpu, activated, hidden,
                                        rows * TIME_HIDDEN),
                   error, error_size, prefix) &&
            gpu_op(gpu, h3_gpu_linear_f32(gpu, output, activated, out_w,
                                          out_b, rows, TIME_HIDDEN, time_dim),
                   error, error_size, prefix) &&
            gpu_op(gpu, h3_gpu_submit(gpu), error, error_size, prefix);
    }
    free_tensor(&in_w);
    free_tensor(&in_b);
    free_tensor(&out_w);
    free_tensor(&out_b);
    free_tensor(&hidden);
    free_tensor(&activated);
    return ok;
}

h3_dit_schedule *h3_dit_schedule_precompute_two_time(
    const h3_weight_store *weights, h3_gpu *gpu,
    const h3_sigma_schedule *sigmas, int visual_condition,
    int audio_condition, float gate, uint32_t time_dim,
    unsigned block_count,
    h3_dit_schedule_progress progress, void *progress_opaque,
    char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weights || !gpu || !sigmas || sigmas->steps < 1 ||
        sigmas->steps > H3_MAX_STEPS || !isfinite(gate) || !time_dim ||
        time_dim > TIME_HIDDEN || !block_count ||
        block_count > H3_DIT_BLOCKS) {
        fail(error, error_size, "invalid two-time AdaLN schedule arguments");
        return NULL;
    }
    h3_dit_schedule *schedule = calloc(1, sizeof(*schedule));
    if (!schedule) {
        fail(error, error_size, "out of memory creating AdaLN schedule");
        return NULL;
    }
    schedule->gpu = gpu;
    schedule->steps = sigmas->steps;
    uint32_t capacity = 2u * (uint32_t)sigmas->steps + 2u;
    h3_dit_time_pair *pairs = calloc(capacity, sizeof(*pairs));
    float *times = calloc(capacity, sizeof(*times));
    float *ends = calloc(capacity, sizeof(*ends));
    float *t_features = NULL, *r_features = NULL;
    h3_gpu_tensor *t_input = NULL, *r_input = NULL, *t_embed = NULL,
                  *r_embed = NULL, *mixed = NULL, *coordinates = NULL;
    schedule->video_rows = calloc((size_t)sigmas->steps,
                                  sizeof(*schedule->video_rows));
    schedule->audio_rows = calloc((size_t)sigmas->steps,
                                  sizeof(*schedule->audio_rows));
    if (visual_condition)
        schedule->visual_condition_rows = calloc(
            (size_t)sigmas->steps, sizeof(*schedule->visual_condition_rows));
    if (audio_condition)
        schedule->audio_condition_rows = calloc(
            (size_t)sigmas->steps, sizeof(*schedule->audio_condition_rows));
    if (!pairs || !times || !ends || !schedule->video_rows ||
        !schedule->audio_rows ||
        (visual_condition && !schedule->visual_condition_rows) ||
        (audio_condition && !schedule->audio_condition_rows)) {
        fail(error, error_size, "out of memory allocating timestep rows");
        goto failed;
    }
    schedule->time_rows = h3_dit_two_time_rows(
        sigmas, visual_condition, audio_condition, pairs, capacity,
        schedule->video_rows, schedule->audio_rows,
        schedule->visual_condition_rows, schedule->audio_condition_rows);
    if (!schedule->time_rows) {
        fail(error, error_size, "invalid two-time timestep rows");
        goto failed;
    }
    uint32_t rows = schedule->time_rows;
    for (uint32_t row = 0; row < rows; row++) {
        times[row] = pairs[row].t;
        ends[row] = pairs[row].r;
    }
    t_features = time_features(times, rows, error, error_size);
    r_features = t_features ? time_features(ends, rows, error, error_size)
                            : NULL;
    if (!t_features || !r_features) goto failed;
    t_input = h3_gpu_tensor_from_f32(gpu, t_features, (size_t)rows * TIME_INPUT);
    r_input = h3_gpu_tensor_from_f32(gpu, r_features, (size_t)rows * TIME_INPUT);
    t_embed = h3_gpu_tensor_new_f32(gpu, (size_t)rows * time_dim);
    r_embed = h3_gpu_tensor_new_f32(gpu, (size_t)rows * time_dim);
    mixed = h3_gpu_tensor_new_f32(gpu, (size_t)rows * time_dim);
    coordinates = h3_gpu_tensor_new_f32(gpu, (size_t)rows * time_dim);
    if (!t_input || !r_input || !t_embed || !r_embed || !mixed ||
        !coordinates) {
        fail(error, error_size, "cannot allocate two-time embeddings: %s",
             h3_gpu_error(gpu));
        goto failed;
    }
    if (!embed_time_f32(weights, gpu, "time_embedder", t_input, rows,
                        time_dim, t_embed, error, error_size) ||
        !embed_time_f32(weights, gpu, "endpoint_time_embedder", r_input, rows,
                        time_dim, r_embed, error, error_size))
        goto failed;
    /* temb = E_t + gate (E_r - E_t), then the SiLU the AdaLN projection
     * applies to its input (as the dense H3 path does). */
    if (!gpu_op(gpu, h3_gpu_begin(gpu), error, error_size,
                "begin two-time mix") ||
        !gpu_op(gpu, h3_gpu_add_scaled_f32(gpu, mixed, t_embed, r_embed,
                                           1.0f - gate, gate, rows * time_dim),
                error, error_size, "two-time mix") ||
        !gpu_op(gpu, h3_gpu_silu_f32(gpu, coordinates, mixed,
                                     rows * time_dim),
                error, error_size, "two-time SiLU") ||
        !gpu_op(gpu, h3_gpu_submit(gpu), error, error_size,
                "submit two-time mix"))
        goto failed;
    for (unsigned block = 0; block < block_count; block++) {
        char prefix[96], name[128];
        snprintf(prefix, sizeof(prefix), "blocks.%u.adaln_proj.linear", block);
        snprintf(name, sizeof(name), "%s.weight", prefix);
        h3_gpu_tensor *weight = weight_f32_2d(weights, gpu, name, BLOCK_OUTPUT,
                                              time_dim, error, error_size);
        snprintf(name, sizeof(name), "%s.bias", prefix);
        h3_gpu_tensor *bias = weight ? weight_f32_1d(
            weights, gpu, name, BLOCK_OUTPUT, error, error_size) : NULL;
        schedule->blocks[block] = project_rows(
            gpu, prefix, weight, bias, coordinates, rows, time_dim,
            BLOCK_OUTPUT, NULL, NULL, error, error_size);
        if (!schedule->blocks[block]) goto failed;
        if (progress) progress((int)block + 1, (int)block_count,
                               progress_opaque);
    }
    {
        const char *prefix = "final_layer.adaln_proj.linear";
        h3_gpu_tensor *weight = weight_f32_2d(
            weights, gpu, "final_layer.adaln_proj.linear.weight", FINAL_OUTPUT,
            time_dim, error, error_size);
        h3_gpu_tensor *bias = weight ? weight_f32_1d(
            weights, gpu, "final_layer.adaln_proj.linear.bias", FINAL_OUTPUT,
            error, error_size) : NULL;
        schedule->final = project_rows(gpu, prefix, weight, bias, coordinates,
                                       rows, time_dim, FINAL_OUTPUT, NULL, NULL,
                                       error, error_size);
        if (!schedule->final) goto failed;
    }
    free(pairs);
    free(times);
    free(ends);
    free(t_features);
    free(r_features);
    free_tensor(&t_input);
    free_tensor(&r_input);
    free_tensor(&t_embed);
    free_tensor(&r_embed);
    free_tensor(&mixed);
    free_tensor(&coordinates);
    return schedule;
failed:
    free(pairs);
    free(times);
    free(ends);
    free(t_features);
    free(r_features);
    free_tensor(&t_input);
    free_tensor(&r_input);
    free_tensor(&t_embed);
    free_tensor(&r_embed);
    free_tensor(&mixed);
    free_tensor(&coordinates);
    h3_dit_schedule_free(schedule);
    return NULL;
}

int h3_dit_schedule_perturb_ulps(h3_dit_schedule *schedule, double fraction,
                                 uint64_t seed) {
    if (!schedule || !(fraction > 0.0)) return 1;
    uint64_t state = seed ? seed : 0x9e3779b97f4a7c15ull;
    for (unsigned index = 0; index <= H3_DIT_BLOCKS; index++) {
        h3_gpu_tensor *tensor = index < H3_DIT_BLOCKS ?
            schedule->blocks[index] : schedule->final;
        if (!tensor) continue; /* pruned */
        size_t count = (size_t)schedule->time_rows *
            (index < H3_DIT_BLOCKS ? BLOCK_OUTPUT : FINAL_OUTPUT);
        uint16_t *values = malloc(count * sizeof(*values));
        if (!values || !h3_gpu_tensor_read_bf16(tensor, values, count)) {
            free(values);
            return 0;
        }
        for (size_t item = 0; item < count; item++) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            double draw = (double)(state >> 11) * (1.0 / 9007199254740992.0);
            uint16_t bits = values[item];
            /* Skip zeros, infinities and NaNs; move one BF16 step up or
             * down in magnitude otherwise. */
            if (draw >= fraction || (bits & 0x7fffu) == 0 ||
                (bits & 0x7f80u) == 0x7f80u)
                continue;
            values[item] = (state & (1ull << 3)) ? (uint16_t)(bits + 1u)
                                                 : (uint16_t)(bits - 1u);
        }
        int ok = h3_gpu_tensor_write_bf16(tensor, values, count);
        free(values);
        if (!ok) return 0;
    }
    return 1;
}

int h3_dit_time_silu(const h3_weight_store *weights, h3_gpu *gpu,
                     const float *times, uint32_t count, float *out,
                     char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weights || !gpu || !times || !out || !count ||
        count > UINT32_MAX / TIME_INPUT) {
        fail(error, error_size, "invalid time embedding arguments");
        return 0;
    }
    float *features = time_features(times, count, error, error_size);
    if (!features) return 0;
    h3_gpu_tensor *silu = time_embeddings(weights, gpu, count, features,
                                          error, error_size);
    free(features);
    if (!silu) return 0;
    int ok = read_silu(silu, count, out, error, error_size);
    h3_gpu_tensor_free(silu);
    return ok;
}

void h3_dit_schedule_free(h3_dit_schedule *schedule) {
    if (!schedule) return;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        h3_gpu_tensor_free(schedule->blocks[block]);
    h3_gpu_tensor_free(schedule->final);
    free(schedule->video_rows);
    free(schedule->audio_rows);
    free(schedule->visual_condition_rows);
    free(schedule->audio_condition_rows);
    free(schedule);
}

struct h3_dit_schedule_host {
    int steps;
    uint32_t time_rows;
    uint32_t *video_rows;
    uint32_t *audio_rows;
    uint32_t *visual_condition_rows;
    uint32_t *audio_condition_rows;
    uint16_t *blocks[H3_DIT_BLOCKS];
    uint16_t *final;
};

void h3_dit_schedule_host_free(h3_dit_schedule_host *host) {
    if (!host) return;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        free(host->blocks[block]);
    free(host->final);
    free(host->video_rows);
    free(host->audio_rows);
    free(host->visual_condition_rows);
    free(host->audio_condition_rows);
    free(host);
}

static uint32_t *copy_rows(const uint32_t *rows, int steps) {
    if (!rows) return NULL;
    uint32_t *copy = malloc((size_t)steps * sizeof(*copy));
    if (copy) memcpy(copy, rows, (size_t)steps * sizeof(*copy));
    return copy;
}

h3_dit_schedule_host *h3_dit_schedule_export(const h3_dit_schedule *schedule) {
    if (!schedule) return NULL;
    h3_dit_schedule_host *host = calloc(1, sizeof(*host));
    if (!host) return NULL;
    host->steps = schedule->steps;
    host->time_rows = schedule->time_rows;
    host->video_rows = copy_rows(schedule->video_rows, schedule->steps);
    host->audio_rows = copy_rows(schedule->audio_rows, schedule->steps);
    host->visual_condition_rows =
        copy_rows(schedule->visual_condition_rows, schedule->steps);
    host->audio_condition_rows =
        copy_rows(schedule->audio_condition_rows, schedule->steps);
    int ok = host->video_rows && host->audio_rows &&
             (!schedule->visual_condition_rows || host->visual_condition_rows) &&
             (!schedule->audio_condition_rows || host->audio_condition_rows);
    size_t block_count = (size_t)schedule->time_rows * BLOCK_OUTPUT;
    /* Block 0 always exists; a NULL block after it is one a two-time
     * checkpoint does not have (pruned blocks are pruned after export). */
    for (unsigned block = 0; ok && block < H3_DIT_BLOCKS; block++) {
        if (block && !schedule->blocks[block]) continue;
        host->blocks[block] = malloc(block_count * sizeof(uint16_t));
        ok = schedule->blocks[block] && host->blocks[block] &&
             h3_gpu_tensor_read_bf16(schedule->blocks[block],
                                     host->blocks[block], block_count);
    }
    size_t final_count = (size_t)schedule->time_rows * FINAL_OUTPUT;
    if (ok) {
        host->final = malloc(final_count * sizeof(uint16_t));
        ok = host->final &&
             h3_gpu_tensor_read_bf16(schedule->final, host->final, final_count);
    }
    if (!ok) {
        h3_dit_schedule_host_free(host);
        return NULL;
    }
    return host;
}

h3_dit_schedule *h3_dit_schedule_import(const h3_dit_schedule_host *host,
                                        h3_gpu *gpu, char *error,
                                        size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!host || !gpu) {
        fail(error, error_size, "invalid AdaLN schedule import arguments");
        return NULL;
    }
    h3_dit_schedule *schedule = calloc(1, sizeof(*schedule));
    if (!schedule) {
        fail(error, error_size, "out of memory creating AdaLN schedule");
        return NULL;
    }
    schedule->gpu = gpu;
    schedule->steps = host->steps;
    schedule->time_rows = host->time_rows;
    schedule->video_rows = copy_rows(host->video_rows, host->steps);
    schedule->audio_rows = copy_rows(host->audio_rows, host->steps);
    schedule->visual_condition_rows =
        copy_rows(host->visual_condition_rows, host->steps);
    schedule->audio_condition_rows =
        copy_rows(host->audio_condition_rows, host->steps);
    int ok = schedule->video_rows && schedule->audio_rows &&
             (!host->visual_condition_rows || schedule->visual_condition_rows) &&
             (!host->audio_condition_rows || schedule->audio_condition_rows);
    size_t block_count = (size_t)host->time_rows * BLOCK_OUTPUT;
    for (unsigned block = 0; ok && block < H3_DIT_BLOCKS; block++) {
        if (block && !host->blocks[block]) continue;
        schedule->blocks[block] =
            h3_gpu_tensor_from_bf16(gpu, host->blocks[block], block_count);
        ok = schedule->blocks[block] != NULL;
    }
    if (ok) {
        schedule->final = h3_gpu_tensor_from_bf16(
            gpu, host->final, (size_t)host->time_rows * FINAL_OUTPUT);
        ok = schedule->final != NULL;
    }
    if (!ok) {
        fail(error, error_size, "cannot restore AdaLN schedule: %s",
             h3_gpu_error(gpu));
        h3_dit_schedule_free(schedule);
        return NULL;
    }
    return schedule;
}

size_t h3_dit_schedule_host_bytes(const h3_dit_schedule_host *host) {
    if (!host) return 0;
    size_t rows = (size_t)host->time_rows;
    size_t present = 0;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        present += host->blocks[block] != NULL;
    size_t bytes = (rows * BLOCK_OUTPUT * present + rows * FINAL_OUTPUT) *
                   sizeof(uint16_t);
    size_t maps = 2 + (host->visual_condition_rows != NULL) +
                  (host->audio_condition_rows != NULL);
    return bytes + maps * (size_t)host->steps * sizeof(uint32_t);
}

int h3_dit_schedule_steps(const h3_dit_schedule *schedule) {
    return schedule ? schedule->steps : 0;
}

uint32_t h3_dit_schedule_time_rows(const h3_dit_schedule *schedule) {
    return schedule ? schedule->time_rows : 0;
}

uint32_t h3_dit_schedule_video_row(const h3_dit_schedule *schedule, int step) {
    return schedule && step >= 0 && step < schedule->steps ?
        schedule->video_rows[step] : UINT32_MAX;
}

uint32_t h3_dit_schedule_audio_row(const h3_dit_schedule *schedule, int step) {
    return schedule && step >= 0 && step < schedule->steps ?
        schedule->audio_rows[step] : UINT32_MAX;
}

uint32_t h3_dit_schedule_visual_condition_row(
    const h3_dit_schedule *schedule, int step) {
    return schedule && schedule->visual_condition_rows && step >= 0 &&
        step < schedule->steps ? schedule->visual_condition_rows[step] :
        UINT32_MAX;
}

uint32_t h3_dit_schedule_audio_condition_row(
    const h3_dit_schedule *schedule, int step) {
    return schedule && schedule->audio_condition_rows && step >= 0 &&
        step < schedule->steps ? schedule->audio_condition_rows[step] :
        UINT32_MAX;
}

const h3_gpu_tensor *h3_dit_schedule_block(const h3_dit_schedule *schedule,
                                           unsigned block) {
    return schedule && block < H3_DIT_BLOCKS ? schedule->blocks[block] : NULL;
}

double h3_dit_schedule_gate_score(const h3_dit_schedule *schedule,
                                  unsigned block) {
    if (!schedule || block >= H3_DIT_BLOCKS || !schedule->blocks[block])
        return -1.0;
    size_t count = (size_t)schedule->time_rows * BLOCK_OUTPUT;
    uint16_t *values = malloc(count * sizeof(*values));
    if (!values || !h3_gpu_tensor_read_bf16(schedule->blocks[block], values,
                                             count)) {
        free(values);
        return -1.0;
    }
    double total = 0.0;
    size_t samples = 0;
    for (uint32_t row = 0; row < schedule->time_rows; row++)
        for (uint32_t modality = 0; modality < H3_DIT_MODALITIES; modality++)
            for (uint32_t slot = 2; slot <= 5; slot += 3) {
                size_t base = ((size_t)row * H3_DIT_MODALITIES *
                               H3_DIT_ADALN_SLOTS +
                               (size_t)modality * H3_DIT_ADALN_SLOTS + slot) *
                              H3_DIT_HIDDEN;
                for (uint32_t column = 0; column < H3_DIT_HIDDEN; column++) {
                    uint32_t bits = (uint32_t)values[base + column] << 16;
                    float value;
                    memcpy(&value, &bits, sizeof(value));
                    total += fabs((double)value);
                }
                samples += H3_DIT_HIDDEN;
            }
    free(values);
    return samples ? total / (double)samples : -1.0;
}

void h3_dit_schedule_prune(h3_dit_schedule *schedule,
                           const uint8_t *active_blocks, size_t count) {
    if (!schedule || !active_blocks || count != H3_DIT_BLOCKS) return;
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
        if (active_blocks[block]) continue;
        h3_gpu_tensor_free(schedule->blocks[block]);
        schedule->blocks[block] = NULL;
    }
}

const h3_gpu_tensor *h3_dit_schedule_final(const h3_dit_schedule *schedule) {
    return schedule ? schedule->final : NULL;
}

int h3_dit_schedule_row_map(const h3_dit_schedule *schedule, int step,
                            const h3_layout *layout,
                            const uint8_t *text_tags, size_t text_tag_count,
                            uint32_t *rows, size_t row_count) {
    if (!schedule || step < 0 || step >= schedule->steps || !layout || !rows ||
        row_count != layout->seq_len || !layout->segments ||
        (text_tags && text_tag_count != (size_t)layout->signature[0])) return 0;
    size_t text_index = 0;
    for (size_t seg_index = 0; seg_index < layout->segment_count; seg_index++) {
        const h3_segment *segment = &layout->segments[seg_index];
        if (segment->start > segment->stop || segment->stop > row_count)
            return 0;
        uint32_t time_row;
        uint32_t tag;
        switch (segment->kind) {
        case H3_SEG_TEXT:
            time_row = schedule->video_rows[step];
            for (size_t row = segment->start; row < segment->stop; row++) {
                uint32_t text_tag = text_tags ? text_tags[text_index] : 1u;
                if (text_tag >= H3_DIT_MODALITIES) return 0;
                rows[row] = time_row * H3_DIT_MODALITIES + text_tag;
                text_index++;
            }
            continue;
        case H3_SEG_COND:
        case H3_SEG_REF_IMAGE:
            if (!schedule->visual_condition_rows) return 0;
            time_row = schedule->visual_condition_rows[step];
            tag = 0;
            break;
        case H3_SEG_REF_AUDIO:
            if (!schedule->audio_condition_rows) return 0;
            time_row = schedule->audio_condition_rows[step];
            tag = 2;
            break;
        case H3_SEG_AUDIO:
            time_row = schedule->audio_rows[step];
            tag = 2;
            break;
        case H3_SEG_VIDEO:
            time_row = schedule->video_rows[step];
            tag = 0;
            break;
        default:
            return 0;
        }
        uint32_t modulation = time_row * H3_DIT_MODALITIES + tag;
        for (size_t row = segment->start; row < segment->stop; row++)
            rows[row] = modulation;
    }
    return text_index == (size_t)layout->signature[0];
}
