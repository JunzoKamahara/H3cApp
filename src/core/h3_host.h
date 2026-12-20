#ifndef H3_HOST_H
#define H3_HOST_H

#include <stddef.h>
#include <stdint.h>

#define H3_CANVAS_MULTIPLE 32
#define H3_MAX_PIXELS (768 * 1344)
#define H3_FPS 24
#define H3_AUDIO_LATENT_FPS 40
#define H3_VAE_SPATIAL_RATIO 16
#define H3_VIDEO_SIGMA_SHIFT 12.0
#define H3_AUDIO_SIGMA_SHIFT 3.0
#define H3_MAX_STEPS 1000

typedef struct {
    int frame_count;
    int video_t;
    int audio_t;
} h3_temporal_shape;

typedef struct {
    double t;
    double h;
    double w;
} h3_position;

typedef enum {
    H3_SEG_TEXT,
    H3_SEG_COND,
    H3_SEG_REF_IMAGE,
    H3_SEG_REF_AUDIO,
    H3_SEG_AUDIO,
    H3_SEG_VIDEO
} h3_segment_kind;

typedef struct {
    size_t start;
    size_t stop;
    h3_segment_kind kind;
} h3_segment;

typedef enum {
    H3_LAYOUT_REF_IMAGE,
    H3_LAYOUT_REF_AUDIO,
    H3_LAYOUT_REF_VIDEO
} h3_layout_ref_kind;

typedef struct {
    h3_layout_ref_kind kind;
    int latent_t;
    int latent_h;
    int latent_w;
    int audio_t;
} h3_layout_ref;

typedef struct {
    int text_len;
    int latent_t;
    int latent_h;
    int latent_w;
    int audio_t;
    int frame_count;
    const int *keyframes;
    size_t keyframe_count;
    const h3_layout_ref *references;
    size_t reference_count;
    /* Audio keyframe (clip continuation): audio condition rows on the
     * clip's own timeline, keyframe_audio_t steps starting at
     * keyframe_audio_start (in audio steps from the start of the clip). */
    int keyframe_audio_t;
    double keyframe_audio_start;
} h3_layout_spec;

typedef struct {
    size_t seq_len;
    h3_segment *segments;
    size_t segment_count;
    h3_position *positions;
    size_t img_cond_rows;
    size_t img_target_rows;
    size_t audio_cond_rows;
    size_t audio_target_rows;
    int signature[5];
} h3_layout;

typedef struct {
    int steps;
    float video[H3_MAX_STEPS + 1];
    float audio[H3_MAX_STEPS + 1];
} h3_sigma_schedule;

typedef struct {
    uint64_t state;
    uint64_t increment;
    float spare;
    int has_spare;
} h3_rng;

int h3_align_frame_count(int requested);
int h3_video_latent_t(int frame_count);
int h3_video_encoder_latent_t(int frame_count);
h3_temporal_shape h3_temporal(int requested_frames);
void h3_latent_canvas(int width, int height, int *latent_w, int *latent_h);
/* A memory-scaled pixel budget for h3_adapt_canvas/h3_reference_video_canvas
 * - see h3_reference_max_pixels()'s own comment for why reference
 * conditioning needs a tighter, machine-aware cap instead of H3_MAX_PIXELS. */
int h3_reference_max_pixels(uint64_t physical_memory_bytes);
int h3_adapt_canvas(int width, int height, int max_pixels,
                    int *adapted_w, int *adapted_h);
/* Ref2VA image sizing is down-only and aspect preserving. max_short_edge=0
 * matches the output pixel area; a positive value selects a short-edge cap. */
int h3_reference_image_canvas(int width, int height,
                              int target_width, int target_height,
                              int max_short_edge,
                              int *adapted_w, int *adapted_h);
/* Ref2VA video references use the normal target-style canvas, except that a
 * smaller source is never enlarged. max_pixels should come from
 * h3_reference_max_pixels(), not H3_MAX_PIXELS directly. */
int h3_reference_video_canvas(int width, int height, int max_pixels,
                              int *adapted_w, int *adapted_h);

double h3_time_shift_sigma(double sigma, double from_shift, double to_shift);
double h3_time_shift_slope(double sigma, double from_shift, double to_shift);
int h3_schedule_build(int steps, h3_sigma_schedule *schedule);
/* Released linear base grid: evaluations model forwards plus terminal zero. */
int h3_serving_schedule_build(int evaluations, h3_sigma_schedule *schedule);
/* Same grid with another audio shift (the video shift stays 12). */
int h3_serving_schedule_build_shifted(int evaluations, float audio_shift,
                                      h3_sigma_schedule *schedule);
/* Pika H3 Flex v1: six evaluations, one shared base grid, two shifts. */
int h3_pika_flex_schedule_build(int steps, h3_sigma_schedule *schedule);
/* HyperFlow H3 Flash's distilled sampler: one of its fixed, unevenly
 * spaced base grids (steps 4, 6 or 8; anything else fails) with the video
 * shift 12 and the audio shift 3 applied to the same grid. */
int h3_hyperflow_schedule_build(int steps, h3_sigma_schedule *schedule);
/* pi-H3's sampler (LakonLab's FlowEulerODEScheduler as its pi-H3 pipeline
 * sets it up): raw times spaced evenly from max_raw_t down to
 * max_raw_t * final_step_size_scale / (steps - 1 + final_step_size_scale),
 * then 0, with the video shift 12 and audio_shift on the same raw times.
 * 1.0 uses max_raw_t 0.93 for 2 steps, 0.96 for 4, and a final scale of
 * 0.6; 1.5 uses 1.0 and 0.5 for both step counts (ComfyUI-piFlow
 * docs/piH3.md). version selects 1.0 (0) or 1.5 (1); anything else fails.
 * LakonLab's pipeline uses audio shift 3, but the released adapters' audio
 * predictions break at its low last audio sigmas (0.62 for 2 steps, 0.36
 * for 4) into a loud rumble under 100 Hz; audio_shift <= 0 is
 * H3_PI_H3_AUDIO_SIGMA_SHIFT, the video's shift, which keeps the audio on
 * the video's sigmas (docs/plans/PI_H3_AUDIO.ja.md). */
#define H3_PI_H3_AUDIO_SIGMA_SHIFT 12.0
int h3_pi_h3_schedule_build(int steps, double audio_shift, int version,
                            h3_sigma_schedule *schedule);
/* The pi-H3 adapter version (0 for 1.0, 1 for 1.5) read from a registered
 * adapter's path: 1.5 keeps 1.0's tensor names, so only the name tells -
 * the file's own pi_h3_1_5_ prefix, or, for the fixed Diffusers file name
 * inside a pi_h3_1_5_* folder, that folder's. Anything else is 1.0. */
int h3_pi_h3_version_for_path(const char *path);

int h3_layout_build(const h3_layout_spec *spec, h3_layout *layout,
                    char *error, size_t error_size);
void h3_layout_free(h3_layout *layout);
const char *h3_segment_name(h3_segment_kind kind);

void h3_rng_seed(h3_rng *rng, uint64_t seed);
uint32_t h3_rng_u32(h3_rng *rng);
void h3_rng_advance(h3_rng *rng, uint64_t steps);
float h3_rng_normal(h3_rng *rng);
void h3_rng_fill_normal(h3_rng *rng, float *values, size_t count);
void h3_augment_draws(float *values, size_t count, h3_rng *rng);

/* Resize interleaved RGB24 frames with Accelerate/vImage high-quality
 * resampling. The caller owns *output. Identity geometry still returns an
 * independent copy. */
int h3_resize_rgb24_high_quality(const uint8_t *input, int frames,
                                 int input_width, int input_height,
                                 int output_width, int output_height,
                                 uint8_t **output);

int h3_res_step(float *output, const float *sample, const float *denoised,
                const float *old_denoised, size_t count,
                const float *sigmas, int step, int total_steps);
int h3_euler_velocity_step(float *sample, const float *velocity, size_t count,
                           float sigma, float sigma_next);

/* Re-noise step rule (DMD-style few-step sampling): predict the clean latent
 * x0 = sample + sigma * velocity, then draw fresh noise at the next sigma:
 * sample = (1 - sigma_next) * x0 + sigma_next * noise. The noise is a
 * counter-based hash of (seed, step, stream, element), so the CPU and the
 * GPU (h3_gpu_renoise_bf16) produce the same values. stream is 0 for video
 * and 1 for audio. */
uint32_t h3_pcg_hash(uint32_t value);
void h3_renoise_keys(uint64_t seed, int step, int stream, uint32_t keys[2]);
float h3_renoise_normal(uint32_t index, const uint32_t keys[2]);
int h3_renoise_velocity_step(float *sample, const float *velocity,
                             size_t count, float sigma, float sigma_next,
                             const uint32_t keys[2]);

/* Forced audio: hold a stream on the noise trajectory of a known clean
 * latent, sample = sigma * noise + (1 - sigma) * clean. On entry sample
 * holds the initial noise; it is moved onto the trajectory at sigma and
 * velocity receives clean - noise, the data-ward velocity of every point
 * on it, so each Euler step lands exactly on the next trajectory point and
 * the last one (sigma 0) on the clean latent. */
/* The first pixel frame of latent step `step` in a clip (steps cover
 * 1, 4, 4, 4, 4 frames in turn), so frame_count - h3_video_step_frame(n)
 * frames remain after n steps. */
int h3_video_step_frame(int step);

int h3_forced_trajectory_start(float *sample, float *velocity,
                               const float *clean, size_t count, float sigma);

#endif
