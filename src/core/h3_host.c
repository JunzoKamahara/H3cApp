#include "h3_host.h"

#include <Accelerate/Accelerate.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const int h3_frame_per_token[5] = {1, 4, 4, 4, 4};
static const double h3_frame_rescale = 5.0 / 3.0;

int h3_align_frame_count(int requested) {
    int value = requested < 5 ? 5 : requested;
    int remainder = (value - 5) % 17;
    if (remainder < 0) remainder += 17;
    if (remainder != 0) value += 17 - remainder;
    return value;
}

int h3_video_latent_t(int frame_count) {
    if (frame_count <= 5) return 2;
    return ((frame_count - 5) / 17) * 5 + 2;
}

int h3_video_encoder_latent_t(int frame_count) {
    return frame_count > 0 ? (frame_count + 3) / 4 : 0;
}

h3_temporal_shape h3_temporal(int requested_frames) {
    h3_temporal_shape result;
    result.frame_count = h3_align_frame_count(requested_frames);
    result.video_t = h3_video_latent_t(result.frame_count);
    result.audio_t = (int)llround((double)result.frame_count *
                                  H3_AUDIO_LATENT_FPS / H3_FPS);
    return result;
}

void h3_latent_canvas(int width, int height, int *latent_w, int *latent_h) {
    if (latent_w) *latent_w = width / H3_VAE_SPATIAL_RATIO;
    if (latent_h) *latent_h = height / H3_VAE_SPATIAL_RATIO;
}

int h3_reference_max_pixels(uint64_t physical_memory_bytes) {
    /* Reference conditioning tokens are attended to by every DiT layer on
     * every evaluated denoise step (h3_dit.c's joint h3_gpu_sdpa_bf16 call),
     * not just encoded once - so a bigger reference canvas multiplies the
     * cost of the *entire* generation, and attention scales at least
     * quadratically with token count. H3_MAX_PIXELS was sized for the
     * largest *output* canvas, which turned out far too generous to also
     * apply to reference conditioning: measured on a 24 GB M5, a reference
     * video sized up to H3_MAX_PIXELS turned an otherwise few-minute
     * generation into ~4 hours, while a 256x256 reference on the same
     * machine stayed fast. Scaling the cap by physical memory - rather
     * than one fixed constant - lets machines with more headroom (and
     * typically more GPU compute) use a larger reference canvas while
     * modest machines stay conservative by default. The two anchor points
     * below are deliberately round numbers bracketing the only two data
     * points actually measured (256x256 good, H3_MAX_PIXELS bad, both at
     * 24 GB) rather than a precisely fitted curve - expect to retune once
     * more machines/sizes have been tried. */
    const double floor_gb = 8.0, floor_pixels = 256.0 * 256.0;
    const double ceiling_gb = 32.0, ceiling_pixels = (double)H3_MAX_PIXELS;
    double gb = (double)physical_memory_bytes / (1024.0 * 1024.0 * 1024.0);
    double fraction = (gb - floor_gb) / (ceiling_gb - floor_gb);
    if (fraction < 0.0) fraction = 0.0;
    if (fraction > 1.0) fraction = 1.0;
    return (int)(floor_pixels + fraction * (ceiling_pixels - floor_pixels));
}

int h3_adapt_canvas(int width, int height, int max_pixels,
                    int *adapted_w, int *adapted_h) {
    if (width <= 0 || height <= 0 || max_pixels <= 0 || !adapted_w ||
        !adapted_h) return 0;
    double ratio = (double)width / (double)height;
    double nominal_w;
    double nominal_h;
    if (ratio >= 1.0) {
        nominal_w = 768.0 * ratio;
        nominal_h = 768.0;
    } else {
        nominal_w = 768.0;
        nominal_h = 768.0 / ratio;
    }
    double pixels = nominal_w * nominal_h;
    if (pixels > max_pixels) {
        double scale = sqrt((double)max_pixels / pixels);
        nominal_w *= scale;
        nominal_h *= scale;
    }
    int out_w = (int)(nearbyint(nominal_w / H3_CANVAS_MULTIPLE) *
                      H3_CANVAS_MULTIPLE);
    int out_h = (int)(nearbyint(nominal_h / H3_CANVAS_MULTIPLE) *
                      H3_CANVAS_MULTIPLE);
    *adapted_w = out_w < H3_CANVAS_MULTIPLE ? H3_CANVAS_MULTIPLE : out_w;
    *adapted_h = out_h < H3_CANVAS_MULTIPLE ? H3_CANVAS_MULTIPLE : out_h;
    return 1;
}

int h3_reference_image_canvas(int width, int height,
                              int target_width, int target_height,
                              int max_short_edge,
                              int *adapted_w, int *adapted_h) {
    if (width < 1 || height < 1 || target_width < 1 || target_height < 1 ||
        max_short_edge < 0 || !adapted_w || !adapted_h) return 0;
    double scale;
    if (max_short_edge) {
        int short_edge = width < height ? width : height;
        scale = fmin(1.0, (double)max_short_edge / (double)short_edge);
    } else {
        double target_area = (double)target_width * (double)target_height;
        double source_area = (double)width * (double)height;
        scale = fmin(1.0, sqrt(target_area / source_area));
    }
    double out_w = nearbyint((double)width * scale / H3_CANVAS_MULTIPLE) *
                   H3_CANVAS_MULTIPLE;
    double out_h = nearbyint((double)height * scale / H3_CANVAS_MULTIPLE) *
                   H3_CANVAS_MULTIPLE;
    if (out_w < H3_CANVAS_MULTIPLE) out_w = H3_CANVAS_MULTIPLE;
    if (out_h < H3_CANVAS_MULTIPLE) out_h = H3_CANVAS_MULTIPLE;
    if (out_w > INT_MAX || out_h > INT_MAX) return 0;
    *adapted_w = (int)out_w;
    *adapted_h = (int)out_h;
    return 1;
}

int h3_reference_video_canvas(int width, int height, int max_pixels,
                              int *adapted_w, int *adapted_h) {
    if (width < 1 || height < 1 || !adapted_w || !adapted_h ||
        !h3_adapt_canvas(width, height, max_pixels, adapted_w, adapted_h)) return 0;
    double source_area = (double)width * (double)height;
    double target_area = (double)*adapted_w * (double)*adapted_h;
    if (source_area < target_area) {
        int out_w = (int)(nearbyint((double)width / H3_CANVAS_MULTIPLE) *
                          H3_CANVAS_MULTIPLE);
        int out_h = (int)(nearbyint((double)height / H3_CANVAS_MULTIPLE) *
                          H3_CANVAS_MULTIPLE);
        *adapted_w = out_w < H3_CANVAS_MULTIPLE ? H3_CANVAS_MULTIPLE : out_w;
        *adapted_h = out_h < H3_CANVAS_MULTIPLE ? H3_CANVAS_MULTIPLE : out_h;
    }
    return 1;
}

double h3_time_shift_sigma(double sigma, double from_shift, double to_shift) {
    double base = sigma / (from_shift + sigma * (1.0 - from_shift));
    return to_shift * base / (1.0 + (to_shift - 1.0) * base);
}

double h3_time_shift_slope(double sigma, double from_shift, double to_shift) {
    double base = sigma / (from_shift + sigma * (1.0 - from_shift));
    double a = 1.0 + (from_shift - 1.0) * base;
    double b = 1.0 + (to_shift - 1.0) * base;
    return to_shift * a * a / (from_shift * b * b);
}

static float h3_shifted_sigma(int index, int steps, float shift) {
    int base_index = (index * 1000) / steps;
    float base = (float)(1000 - base_index) / 1000.0f;
    return shift * base / (1.0f + (shift - 1.0f) * base);
}

int h3_schedule_build(int steps, h3_sigma_schedule *schedule) {
    if (!schedule || steps < 1 || steps > H3_MAX_STEPS) return 0;
    memset(schedule, 0, sizeof(*schedule));
    schedule->steps = steps;
    for (int index = 0; index < steps; index++) {
        schedule->video[index] = h3_shifted_sigma(
            index, steps, (float)H3_VIDEO_SIGMA_SHIFT);
        schedule->audio[index] = h3_shifted_sigma(
            index, steps, (float)H3_AUDIO_SIGMA_SHIFT);
    }
    schedule->video[steps] = 0.0f;
    schedule->audio[steps] = 0.0f;
    return 1;
}

int h3_serving_schedule_build(int evaluations, h3_sigma_schedule *schedule) {
    return h3_serving_schedule_build_shifted(
        evaluations, (float)H3_AUDIO_SIGMA_SHIFT, schedule);
}

int h3_serving_schedule_build_shifted(int evaluations, float audio_shift,
                                      h3_sigma_schedule *schedule) {
    if (!schedule || evaluations < 2 || evaluations > H3_MAX_STEPS ||
        !(audio_shift > 0.0f)) return 0;
    memset(schedule, 0, sizeof(*schedule));
    schedule->steps = evaluations;
    float denominator = (float)evaluations;
    for (int index = 0; index <= evaluations; index++) {
        float base = 1.0f - (float)index / denominator;
        schedule->video[index] = (float)H3_VIDEO_SIGMA_SHIFT * base /
            (1.0f + ((float)H3_VIDEO_SIGMA_SHIFT - 1.0f) * base);
        schedule->audio[index] = audio_shift * base /
            (1.0f + (audio_shift - 1.0f) * base);
    }
    schedule->video[evaluations] = 0.0f;
    schedule->audio[evaluations] = 0.0f;
    return 1;
}

/* Pika-Labs/Pika-H3-Flex, core/sampler.py and core/schedules.py.
 * Shift the base knots in double precision before rounding to float. */
int h3_pika_flex_schedule_build(int steps, h3_sigma_schedule *out) {
    static const int knots[] = {1000, 750, 500, 250, 100, 40, 0};
    if (!out || steps != 6) return 0;
    memset(out, 0, sizeof(*out));
    out->steps = steps;
    for (int i = 0; i <= steps; ++i) {
        double q = knots[i] / 1000.0;
        out->video[i] = (float)h3_time_shift_sigma(q, 1.0, 12.0);
        out->audio[i] = (float)h3_time_shift_sigma(q, 1.0, 3.0);
    }
    return 1;
}

int h3_pi_h3_schedule_build(int steps, double audio_shift, int version,
                            h3_sigma_schedule *schedule) {
    if (!schedule || (steps != 2 && steps != 4)) return 0;
    if (version != 0 && version != 1) return 0;
    if (!(audio_shift > 0.0)) audio_shift = H3_PI_H3_AUDIO_SIGMA_SHIFT;
    memset(schedule, 0, sizeof(*schedule));
    schedule->steps = steps;
    /* 1.0: max_raw_t 0.93 (2 steps) or 0.96 (4), final scale 0.6.
     * 1.5: 1.0 and 0.5 for both step counts. */
    const double max_raw =
        version == 1 ? 1.0 : (steps == 2 ? 0.93 : 0.96);
    const double final_scale = version == 1 ? 0.5 : 0.6;
    const double last = max_raw * final_scale / ((double)steps - 1.0 + final_scale);
    const double video_shift = (double)H3_VIDEO_SIGMA_SHIFT;
    for (int index = 0; index < steps; index++) {
        /* numpy.linspace in float32, as the scheduler computes it */
        float raw = (float)(max_raw + (last - max_raw) * (double)index /
                            (double)(steps - 1));
        schedule->video[index] = (float)(video_shift * raw /
                                         (1.0 + (video_shift - 1.0) * raw));
        schedule->audio[index] = (float)(audio_shift * raw /
                                         (1.0 + (audio_shift - 1.0) * raw));
    }
    schedule->video[steps] = 0.0f;
    schedule->audio[steps] = 0.0f;
    return 1;
}

int h3_pi_h3_version_for_path(const char *path) {
    if (!path) return 0;
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    if (strncmp(base, "pi_h3_1_5_", 10) == 0) return 1;
    /* A single file speaks for itself; only the fixed Diffusers file name
     * defers to the folder above it, so a 1.0 file kept inside a folder
     * named pi_h3_1_5_* is not misread as 1.5. */
    if (strcmp(base, "diffusion_pytorch_model.safetensors") != 0 ||
        base <= path + 1)
        return 0;
    const char *parent = base - 2;
    while (parent > path && parent[-1] != '/') parent--;
    return strncmp(parent, "pi_h3_1_5_", 10) == 0 ? 1 : 0;
}

/* The base grids of HyperFlow H3 Flash's schedule.py (Apache-2.0). */
static const float hyperflow_grid4[] = {
    1.0f, 0.681872f, 0.205019f, 0.036496f, 0.0f
};
static const float hyperflow_grid6[] = {
    1.0f, 0.825217f, 0.471725f, 0.147401f, 0.049626f, 0.015517f, 0.0f
};
static const float hyperflow_grid8[] = {
    1.0f, 0.931506f, 0.839236f, 0.703462f, 0.5f, 0.296538f, 0.160764f,
    0.068494f, 0.0f
};

int h3_hyperflow_schedule_build(int steps, h3_sigma_schedule *schedule) {
    const float *grid = steps == 4 ? hyperflow_grid4 :
                        steps == 6 ? hyperflow_grid6 :
                        steps == 8 ? hyperflow_grid8 : NULL;
    if (!schedule || !grid) return 0;
    memset(schedule, 0, sizeof(*schedule));
    schedule->steps = steps;
    const float video_shift = (float)H3_VIDEO_SIGMA_SHIFT;
    const float audio_shift = (float)H3_AUDIO_SIGMA_SHIFT;
    for (int index = 0; index <= steps; index++) {
        float base = grid[index];
        schedule->video[index] = video_shift * base /
            (1.0f + (video_shift - 1.0f) * base);
        schedule->audio[index] = audio_shift * base /
            (1.0f + (audio_shift - 1.0f) * base);
    }
    return 1;
}

typedef struct {
    h3_layout *layout;
    size_t position_capacity;
    size_t segment_capacity;
    char *error;
    size_t error_size;
} h3_layout_builder;

static int h3_builder_fail(h3_layout_builder *builder, const char *message) {
    if (builder->error && builder->error_size) {
        snprintf(builder->error, builder->error_size, "%s", message);
    }
    return 0;
}

static int h3_reserve_positions(h3_layout_builder *builder, size_t add) {
    h3_layout *layout = builder->layout;
    if (add > SIZE_MAX - layout->seq_len) {
        return h3_builder_fail(builder, "layout row count overflow");
    }
    size_t wanted = layout->seq_len + add;
    if (wanted <= builder->position_capacity) return 1;
    size_t capacity = builder->position_capacity ? builder->position_capacity : 256;
    while (capacity < wanted) {
        if (capacity > SIZE_MAX / 2) {
            capacity = wanted;
            break;
        }
        capacity *= 2;
    }
    h3_position *positions = realloc(layout->positions,
                                     capacity * sizeof(*positions));
    if (!positions) return h3_builder_fail(builder, "out of memory for positions");
    layout->positions = positions;
    builder->position_capacity = capacity;
    return 1;
}

static int h3_reserve_segment(h3_layout_builder *builder) {
    h3_layout *layout = builder->layout;
    if (layout->segment_count < builder->segment_capacity) return 1;
    size_t capacity = builder->segment_capacity ? builder->segment_capacity * 2 : 16;
    h3_segment *segments = realloc(layout->segments,
                                   capacity * sizeof(*segments));
    if (!segments) return h3_builder_fail(builder, "out of memory for segments");
    layout->segments = segments;
    builder->segment_capacity = capacity;
    return 1;
}

static int h3_emit(h3_layout_builder *builder, h3_segment_kind kind,
                   const h3_position *positions, size_t count) {
    h3_layout *layout = builder->layout;
    if (!h3_reserve_positions(builder, count) || !h3_reserve_segment(builder)) {
        return 0;
    }
    size_t start = layout->seq_len;
    if (count) memcpy(layout->positions + start, positions, count * sizeof(*positions));
    layout->seq_len += count;
    layout->segments[layout->segment_count++] =
        (h3_segment){start, layout->seq_len, kind};
    return 1;
}

static int h3_frame_grid(int latent_h, int latent_w, h3_position **positions,
                         size_t *count, double **w_axis, size_t *w_count) {
    if (latent_h < 2 || latent_w < 2 || latent_h % 2 || latent_w % 2) return 0;
    size_t nh = (size_t)latent_h / 2;
    size_t nw = (size_t)latent_w / 2;
    if (nh > SIZE_MAX / nw) return 0;
    size_t total = nh * nw;
    h3_position *grid = malloc(total * sizeof(*grid));
    double *widths = malloc(nw * sizeof(*widths));
    if (!grid || !widths) {
        free(grid);
        free(widths);
        return 0;
    }
    double area = sqrt((double)latent_h * (double)latent_w);
    double ratio_h = latent_h / area;
    double ratio_w = latent_w / area;
    double step_h = ratio_h / (double)nh;
    double step_w = ratio_w / (double)nw;
    double base_h = (1.0 - ratio_h) / 2.0;
    double base_w = (1.0 - ratio_w) / 2.0;
    for (size_t column = 0; column < nw; column++) {
        widths[column] = ((double)column * step_w + base_w) * 32.0;
    }
    size_t offset = 0;
    for (size_t row = 0; row < nh; row++) {
        double hh = ((double)row * step_h + base_h) * 32.0;
        for (size_t column = 0; column < nw; column++) {
            grid[offset++] = (h3_position){0.0, hh, widths[column]};
        }
    }
    *positions = grid;
    *count = total;
    *w_axis = widths;
    *w_count = nw;
    return 1;
}

int h3_video_step_frame(int step) {
    int frame = 0;
    for (int index = 0; index < step; index++)
        frame += h3_frame_per_token[index % 5];
    return frame;
}

static double h3_video_span_sum(int latent_t) {
    double sum = 0.0;
    for (int index = 0; index < latent_t; index++) {
        sum += h3_frame_rescale * h3_frame_per_token[index % 5];
    }
    return sum;
}

static h3_position *h3_audio_grid(double cursor, int audio_t,
                                  double low, double high, size_t *count) {
    if (audio_t < 0 || (size_t)audio_t > SIZE_MAX / (2 * sizeof(h3_position))) {
        return NULL;
    }
    size_t rows = (size_t)audio_t * 2;
    h3_position *grid = malloc((rows ? rows : 1) * sizeof(*grid));
    if (!grid) return NULL;
    for (int index = 0; index < audio_t; index++) {
        grid[index] = (h3_position){cursor + index, 0.0, low};
        grid[(size_t)audio_t + (size_t)index] =
            (h3_position){cursor + index, 0.0, high};
    }
    *count = rows;
    return grid;
}

static h3_position *h3_video_grid(double cursor, int latent_t,
                                  const h3_position *frame, size_t frame_rows,
                                  size_t *count) {
    if (latent_t < 0 || (size_t)latent_t > SIZE_MAX / frame_rows) return NULL;
    size_t rows = (size_t)latent_t * frame_rows;
    h3_position *grid = malloc((rows ? rows : 1) * sizeof(*grid));
    if (!grid) return NULL;
    size_t offset = 0;
    double time = cursor;
    for (int index = 0; index < latent_t; index++) {
        for (size_t spatial = 0; spatial < frame_rows; spatial++) {
            grid[offset++] = (h3_position){time, frame[spatial].h, frame[spatial].w};
        }
        time += h3_frame_rescale * h3_frame_per_token[index % 5];
    }
    *count = rows;
    return grid;
}

int h3_layout_build(const h3_layout_spec *spec, h3_layout *layout,
                    char *error, size_t error_size) {
    if (!spec || !layout) return 0;
    memset(layout, 0, sizeof(*layout));
    if (error && error_size) error[0] = '\0';
    h3_layout_builder builder = {layout, 0, 0, error, error_size};
    if (spec->text_len < 1 || spec->latent_t < 1 || spec->audio_t < 0 ||
        spec->frame_count < 5) {
        return h3_builder_fail(&builder, "invalid target layout dimensions");
    }

    h3_position *frame = NULL;
    double *w_axis = NULL;
    size_t frame_rows = 0;
    size_t w_count = 0;
    if (!h3_frame_grid(spec->latent_h, spec->latent_w, &frame, &frame_rows,
                       &w_axis, &w_count)) {
        return h3_builder_fail(&builder, "invalid latent canvas or out of memory");
    }

    h3_position *text = malloc((size_t)spec->text_len * sizeof(*text));
    if (!text) goto oom;
    for (int index = 0; index < spec->text_len; index++) {
        text[index] = (h3_position){(double)index, 0.0, 0.0};
    }
    if (!h3_emit(&builder, H3_SEG_TEXT, text, (size_t)spec->text_len)) {
        free(text);
        goto fail;
    }
    free(text);

    double cursor = (double)spec->text_len;
    /* Ref2VA references pack between the keyframes and the targets, so the
     * target timeline (which the keyframes are placed on) starts after
     * their spans - as ComfyUI's PackedLayout does. Without references it
     * starts right after the text, as before. */
    double origin = cursor;
    for (size_t index = 0; index < spec->reference_count; index++) {
        const h3_layout_ref *reference = &spec->references[index];
        if (reference->kind == H3_LAYOUT_REF_IMAGE) origin += 1.0;
        else if (reference->kind == H3_LAYOUT_REF_AUDIO) origin += reference->audio_t;
        else if (reference->kind == H3_LAYOUT_REF_VIDEO)
            origin += fmax((double)reference->audio_t,
                           h3_video_span_sum(reference->latent_t));
    }
    /* A one-step condition latent sits at its pixel frame's time: the first
     * frame at the start of the clip, the last one span - rescale later,
     * and a continuation's pinned steps at their own frames in between. */
    for (size_t index = 0; index < spec->keyframe_count; index++) {
        int keyframe = spec->keyframes[index];
        if (keyframe < 0 || keyframe >= spec->frame_count) {
            h3_builder_fail(&builder, "keyframe lies outside the clip");
            goto fail;
        }
        /* The last frame keeps its original span-based form, so its
         * position stays bit-identical to earlier releases. */
        double condition_time = keyframe == spec->frame_count - 1
            ? origin + h3_video_span_sum(spec->latent_t) - h3_frame_rescale
            : origin + h3_frame_rescale * (double)keyframe;
        for (size_t row = 0; row < frame_rows; row++) frame[row].t = condition_time;
        if (!h3_emit(&builder, H3_SEG_COND, frame, frame_rows)) goto fail;
        layout->img_cond_rows += frame_rows;
    }
    if (spec->keyframe_audio_t > 0) {
        size_t rows = 0;
        h3_position *audio = h3_audio_grid(
            origin + spec->keyframe_audio_start,
            spec->keyframe_audio_t, w_axis[0], w_axis[w_count - 1], &rows);
        if (!audio) goto oom;
        int ok = h3_emit(&builder, H3_SEG_REF_AUDIO, audio, rows);
        free(audio);
        if (!ok) goto fail;
        layout->audio_cond_rows += rows;
    }

    for (size_t index = 0; index < spec->reference_count; index++) {
        const h3_layout_ref *reference = &spec->references[index];
        if (reference->kind == H3_LAYOUT_REF_IMAGE) {
            h3_position *ref_frame = NULL;
            double *ref_w = NULL;
            size_t ref_rows = 0;
            size_t ref_w_count = 0;
            if (!h3_frame_grid(reference->latent_h, reference->latent_w,
                               &ref_frame, &ref_rows, &ref_w, &ref_w_count)) goto oom;
            for (size_t row = 0; row < ref_rows; row++) ref_frame[row].t = cursor;
            int ok = h3_emit(&builder, H3_SEG_REF_IMAGE, ref_frame, ref_rows);
            free(ref_frame);
            free(ref_w);
            if (!ok) goto fail;
            layout->img_cond_rows += ref_rows;
            cursor += 1.0;
        } else if (reference->kind == H3_LAYOUT_REF_AUDIO) {
            size_t rows = 0;
            h3_position *audio = h3_audio_grid(cursor, reference->audio_t,
                                               w_axis[0], w_axis[w_count - 1], &rows);
            if (!audio) goto oom;
            int ok = 1;
            if (rows) ok = h3_emit(&builder, H3_SEG_REF_AUDIO, audio, rows);
            free(audio);
            if (!ok) goto fail;
            layout->audio_cond_rows += rows;
            cursor += reference->audio_t;
        } else if (reference->kind == H3_LAYOUT_REF_VIDEO) {
            h3_position *ref_frame = NULL;
            double *ref_w = NULL;
            size_t ref_rows = 0;
            size_t ref_w_count = 0;
            if (!h3_frame_grid(reference->latent_h, reference->latent_w,
                               &ref_frame, &ref_rows, &ref_w, &ref_w_count)) goto oom;
            if (reference->audio_t > 0) {
                size_t audio_rows = 0;
                h3_position *audio = h3_audio_grid(cursor, reference->audio_t,
                                                   ref_w[0], ref_w[ref_w_count - 1],
                                                   &audio_rows);
                if (!audio) {
                    free(ref_frame);
                    free(ref_w);
                    goto oom;
                }
                int ok = h3_emit(&builder, H3_SEG_REF_AUDIO, audio, audio_rows);
                free(audio);
                if (!ok) {
                    free(ref_frame);
                    free(ref_w);
                    goto fail;
                }
                layout->audio_cond_rows += audio_rows;
            }
            size_t video_rows = 0;
            h3_position *video = h3_video_grid(cursor, reference->latent_t,
                                               ref_frame, ref_rows, &video_rows);
            free(ref_frame);
            free(ref_w);
            if (!video) goto oom;
            int ok = h3_emit(&builder, H3_SEG_REF_IMAGE, video, video_rows);
            free(video);
            if (!ok) goto fail;
            layout->img_cond_rows += video_rows;
            double video_span = h3_video_span_sum(reference->latent_t);
            cursor += fmax((double)reference->audio_t, video_span);
        } else {
            h3_builder_fail(&builder, "unknown reference layout type");
            goto fail;
        }
    }

    size_t audio_rows = 0;
    h3_position *audio = h3_audio_grid(cursor, spec->audio_t,
                                       w_axis[0], w_axis[w_count - 1], &audio_rows);
    if (!audio) goto oom;
    if (!h3_emit(&builder, H3_SEG_AUDIO, audio, audio_rows)) {
        free(audio);
        goto fail;
    }
    free(audio);

    size_t video_rows = 0;
    h3_position *video = h3_video_grid(cursor, spec->latent_t,
                                       frame, frame_rows, &video_rows);
    if (!video) goto oom;
    if (!h3_emit(&builder, H3_SEG_VIDEO, video, video_rows)) {
        free(video);
        goto fail;
    }
    free(video);

    layout->img_target_rows = video_rows;
    layout->audio_target_rows = audio_rows;
    layout->signature[0] = spec->text_len;
    layout->signature[1] = spec->latent_t;
    layout->signature[2] = spec->latent_h;
    layout->signature[3] = spec->latent_w;
    layout->signature[4] = spec->audio_t;
    free(frame);
    free(w_axis);
    return 1;

oom:
    h3_builder_fail(&builder, "out of memory while building layout");
fail:
    free(frame);
    free(w_axis);
    h3_layout_free(layout);
    return 0;
}

void h3_layout_free(h3_layout *layout) {
    if (!layout) return;
    free(layout->segments);
    free(layout->positions);
    memset(layout, 0, sizeof(*layout));
}

const char *h3_segment_name(h3_segment_kind kind) {
    switch (kind) {
        case H3_SEG_TEXT: return "text";
        case H3_SEG_COND: return "cond";
        case H3_SEG_REF_IMAGE: return "ref_img";
        case H3_SEG_REF_AUDIO: return "ref_audio";
        case H3_SEG_AUDIO: return "audio";
        case H3_SEG_VIDEO: return "video";
    }
    return "unknown";
}

uint32_t h3_rng_u32(h3_rng *rng) {
    uint64_t old_state = rng->state;
    rng->state = old_state * UINT64_C(6364136223846793005) + rng->increment;
    uint32_t shifted = (uint32_t)(((old_state >> 18u) ^ old_state) >> 27u);
    uint32_t rotation = (uint32_t)(old_state >> 59u);
    return (shifted >> rotation) | (shifted << ((-(int32_t)rotation) & 31));
}

void h3_rng_seed(h3_rng *rng, uint64_t seed) {
    memset(rng, 0, sizeof(*rng));
    rng->increment = (seed << 1u) | 1u;
    (void)h3_rng_u32(rng);
    rng->state += seed ^ UINT64_C(0x9e3779b97f4a7c15);
    (void)h3_rng_u32(rng);
}

/* Advance the generator as if h3_rng_u32 had been called `steps` times
 * (the LCG's jump-ahead: state_n = A * state + C, built by squaring). Any
 * spare normal is dropped: call it between pairs of normals. */
void h3_rng_advance(h3_rng *rng, uint64_t steps) {
    uint64_t multiplier = UINT64_C(6364136223846793005);
    uint64_t increment = rng->increment;
    uint64_t total_multiplier = 1, total_increment = 0;
    while (steps) {
        if (steps & 1u) {
            total_multiplier *= multiplier;
            total_increment = total_increment * multiplier + increment;
        }
        increment = (multiplier + 1u) * increment;
        multiplier *= multiplier;
        steps >>= 1u;
    }
    rng->state = total_multiplier * rng->state + total_increment;
    rng->has_spare = 0;
}

float h3_rng_normal(h3_rng *rng) {
    if (rng->has_spare) {
        rng->has_spare = 0;
        return rng->spare;
    }
    double u1 = ((double)h3_rng_u32(rng) + 1.0) / 4294967297.0;
    double u2 = ((double)h3_rng_u32(rng) + 0.5) / 4294967296.0;
    double radius = sqrt(-2.0 * log(u1));
    double angle = 2.0 * 3.14159265358979323846 * u2;
    rng->spare = (float)(radius * sin(angle));
    rng->has_spare = 1;
    return (float)(radius * cos(angle));
}

/* The seeded condition augmentation (t = 0.999) of `count` values with
 * the next draws of rng. The one place the expression lives, so the dense
 * pass (h3_augment_conditions) and the kept-rows pass
 * (h3_codec_augment_kept_rows) round alike. */
void h3_augment_draws(float *values, size_t count, h3_rng *rng) {
    for (size_t index = 0; index < count; index++)
        values[index] = 0.999f * values[index] +
                        0.001f * h3_rng_normal(rng);
}

void h3_rng_fill_normal(h3_rng *rng, float *values, size_t count) {
    for (size_t index = 0; index < count; index++) {
        values[index] = h3_rng_normal(rng);
    }
}

int h3_resize_rgb24_high_quality(const uint8_t *input, int frames,
                                 int input_width, int input_height,
                                 int output_width, int output_height,
                                 uint8_t **output) {
    if (output) *output = NULL;
    if (!input || !output || frames < 1 || input_width < 1 ||
        input_height < 1 || output_width < 1 || output_height < 1)
        return 0;
    size_t input_area = (size_t)input_width * (size_t)input_height;
    size_t output_area = (size_t)output_width * (size_t)output_height;
    if (input_area > SIZE_MAX / 3 || output_area > SIZE_MAX / 3 ||
        (size_t)frames > SIZE_MAX / (output_area * 3)) return 0;
    size_t output_bytes = (size_t)frames * output_area * 3;
    uint8_t *pixels = malloc(output_bytes);
    if (!pixels) return 0;
    if (input_width == output_width && input_height == output_height) {
        if ((size_t)frames > SIZE_MAX / (input_area * 3)) {
            free(pixels);
            return 0;
        }
        memcpy(pixels, input, (size_t)frames * input_area * 3);
        *output = pixels;
        return 1;
    }
    if (input_area > SIZE_MAX / 4 || output_area > SIZE_MAX / 4) {
        free(pixels);
        return 0;
    }
    uint8_t *source_argb = malloc(input_area * 4);
    uint8_t *output_argb = malloc(output_area * 4);
    if (!source_argb || !output_argb) {
        free(source_argb); free(output_argb); free(pixels);
        return 0;
    }
    size_t input_frame_bytes = input_area * 3;
    size_t output_frame_bytes = output_area * 3;
    vImage_Buffer source_buffer = {
        source_argb, (vImagePixelCount)input_height,
        (vImagePixelCount)input_width, (size_t)input_width * 4
    };
    vImage_Buffer output_buffer = {
        output_argb, (vImagePixelCount)output_height,
        (vImagePixelCount)output_width, (size_t)output_width * 4
    };
    for (int frame = 0; frame < frames; frame++) {
        const uint8_t *source_frame = input + (size_t)frame * input_frame_bytes;
        uint8_t *output_frame = pixels + (size_t)frame * output_frame_bytes;
        for (size_t pixel = 0; pixel < input_area; pixel++) {
            source_argb[4 * pixel] = 255;
            source_argb[4 * pixel + 1] = source_frame[3 * pixel];
            source_argb[4 * pixel + 2] = source_frame[3 * pixel + 1];
            source_argb[4 * pixel + 3] = source_frame[3 * pixel + 2];
        }
        if (vImageScale_ARGB8888(
                &source_buffer, &output_buffer, NULL,
                kvImageHighQualityResampling | kvImageEdgeExtend) !=
            kvImageNoError) {
            free(source_argb); free(output_argb); free(pixels);
            return 0;
        }
        for (size_t pixel = 0; pixel < output_area; pixel++) {
            output_frame[3 * pixel] = output_argb[4 * pixel + 1];
            output_frame[3 * pixel + 1] = output_argb[4 * pixel + 2];
            output_frame[3 * pixel + 2] = output_argb[4 * pixel + 3];
        }
    }
    free(source_argb); free(output_argb);
    *output = pixels;
    return 1;
}

static double h3_phi1(double value) {
    return expm1(value) / value;
}

int h3_res_step(float *output, const float *sample, const float *denoised,
                const float *old_denoised, size_t count,
                const float *sigmas, int step, int total_steps) {
    if (!output || !sample || !denoised || !sigmas || step < 0 ||
        total_steps < 1 || step >= total_steps) return 0;
    double sigma = sigmas[step];
    double next = sigmas[step + 1];
    if (!(sigma > next && next >= 0.0)) return 0;
    if (!old_denoised || next == 0.0) {
        double delta = next - sigma;
        for (size_t index = 0; index < count; index++) {
            double derivative = ((double)sample[index] - denoised[index]) / sigma;
            output[index] = (float)((double)sample[index] + derivative * delta);
        }
        return 1;
    }
    if (step == 0) return 0;
    double t = -log(sigma);
    double t_next = -log(next);
    double t_previous = -log(sigmas[step - 1]);
    double h = t_next - t;
    double c2 = (t_previous - t) / h;
    double phi1 = h3_phi1(-h);
    double phi2 = (phi1 - 1.0) / -h;
    double b1 = phi1 - phi2 / c2;
    double b2 = phi2 / c2;
    double decay = exp(-h);
    for (size_t index = 0; index < count; index++) {
        output[index] = (float)(decay * sample[index] + h *
            (b1 * denoised[index] + b2 * old_denoised[index]));
    }
    return 1;
}

int h3_euler_velocity_step(float *sample, const float *velocity, size_t count,
                           float sigma, float sigma_next) {
    if (!sample || !velocity || !isfinite(sigma) || !isfinite(sigma_next) ||
        !(sigma > sigma_next) || sigma_next < 0.0f) return 0;
    float delta = sigma - sigma_next;
    for (size_t index = 0; index < count; index++)
        sample[index] += delta * velocity[index];
    return 1;
}

/* PCG-RXS-M-XS 32-bit hash (Jarzynski & Olano, "Hash Functions for GPU
 * Rendering", 2020). Must match h3_pcg_hash in h3_shaders.metal. */
uint32_t h3_pcg_hash(uint32_t value) {
    uint32_t state = value * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

void h3_renoise_keys(uint64_t seed, int step, int stream, uint32_t keys[2]) {
    uint32_t key = h3_pcg_hash((uint32_t)(step * 2 + stream) + 0x9e3779b9u);
    key = h3_pcg_hash((uint32_t)(seed >> 32) ^ key);
    keys[0] = h3_pcg_hash((uint32_t)seed ^ key);
    keys[1] = h3_pcg_hash(keys[0] + 0x632be5abu);
}

/* Box-Muller from two hashed uniforms; u1 is in (0, 1] so log() is finite.
 * The element index goes through the hash before the key is mixed in, so
 * different steps get unrelated fields rather than shifted copies. */
float h3_renoise_normal(uint32_t index, const uint32_t keys[2]) {
    uint32_t a = h3_pcg_hash(h3_pcg_hash(index) ^ keys[0]);
    uint32_t b = h3_pcg_hash(a ^ keys[1]);
    float u1 = ((float)(a >> 8) + 1.0f) * (1.0f / 16777216.0f);
    float u2 = (float)(b >> 8) * (1.0f / 16777216.0f);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530717958647692f * u2);
}

int h3_renoise_velocity_step(float *sample, const float *velocity,
                             size_t count, float sigma, float sigma_next,
                             const uint32_t keys[2]) {
    if (!sample || !velocity || !keys || count > UINT32_MAX ||
        !isfinite(sigma) || !isfinite(sigma_next) ||
        !(sigma > sigma_next) || sigma_next < 0.0f) return 0;
    for (size_t index = 0; index < count; index++) {
        float clean = sample[index] + sigma * velocity[index];
        float noise = h3_renoise_normal((uint32_t)index, keys);
        sample[index] = clean + sigma_next * (noise - clean);
    }
    return 1;
}

int h3_forced_trajectory_start(float *sample, float *velocity,
                               const float *clean, size_t count, float sigma) {
    if (!sample || !velocity || !clean || !isfinite(sigma) ||
        sigma < 0.0f || sigma > 1.0f) return 0;
    for (size_t index = 0; index < count; index++) {
        float noise = sample[index];
        velocity[index] = clean[index] - noise;
        sample[index] = sigma * noise + (1.0f - sigma) * clean[index];
    }
    return 1;
}
