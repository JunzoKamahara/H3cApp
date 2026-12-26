/* What the files of the generation flow share among themselves (h3.c and h3_*.c beside it): file-scope helpers and state. Not an API; include/h3.h is. */
#ifndef H3_PRIVATE_H
#define H3_PRIVATE_H

#include "h3_options.h"
#include "h3_internal.h"
#include "h3_audio_vae.h"
#include "h3_gpu.h"
#include "h3_host.h"
#include "h3_av_reader.h"
#include "h3_av_writer.h"
#include "h3_dit.h"
#include "h3_hyperflow.h"
#include "h3_model_family.h"
#include "h3_lora.h"
#include "h3_memory.h"
#include "h3_metal.h"
#include "h3_multimodal.h"
#include "h3_plan.h"
#include "h3_refmod.h"
#include "h3_safetensors.h"
#include "h3_text_encoder.h"
#include "h3_qwen35_encoder.h"
#include "h3_tokenizer.h"
#include "h3_video_encoder.h"
#include "h3_video_vae.h"
#include "h3_pixel_head.h"
#include "h3_vision_encoder.h"
#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct {
    char *text;
    size_t length;
    size_t capacity;
} h3_key;

/* What a continuation pins, worked out from the earlier clip's latent file
 * header and the params: one condition step per pinned latent step, at its
 * own pixel frame, and an audio window that ends where those frames end. */
typedef struct {
    int active;
    int steps;              /* pinned latent steps */
    int keyframes[17];      /* their pixel frames in this clip */
    int audio_t;            /* pinned audio steps (0: none) */
    double audio_start;     /* first one's place, in audio steps */
    int file_t, file_h, file_w, file_audio_t, file_frames;
} h3_continuation;

typedef struct {
    h3_ctx *ctx;
    const h3_params *params;
    int cancelled;
} h3_generation_progress;

/* The RGB frames handed to the encoder, hashed as one stream in frame order,
 * so the value does not depend on how the decoder split the video into
 * chunks (streamed) or not (monolithic). */
typedef struct {
    uint64_t hash;
    size_t frames;
} h3_debug_video_hash;

/* h3_video_vae_decoder_decode_streamed callback: converts one temporal
 * chunk to u8, upscales it to the requested output size if needed,
 * delivers it through on_frame, and (if an output path was given) writes it
 * to the AVFoundation writer - all before the next chunk is decoded, so only
 * one chunk's worth of RGB is ever resident instead of the whole video. */
typedef struct {
    h3_av_writer *writer;
    h3_frame_callback on_frame;
    void *callback_opaque;
    h3_generation_progress *progress;
    int output_width;
    int output_height;
    int need_resize;
    int total_frames;
    int emitted;
    h3_debug_video_hash rgb_hash;
} h3_stream_encode_ctx;

/* File-scope functions and state used by more than one of the files. */
void h3_conditioning_cache_clear(h3_ctx *ctx);
int h3_cache_target(const h3_ctx *ctx, unsigned target);
int h3_key_append(h3_key *key, const char *format, ...);
int h3_latent_file_write(const char *path, const float *video,
                                int latent_t, int latent_h, int latent_w,
                                const float *audio, int audio_t, int frames,
                                char *error, size_t error_size);
int h3_continuation_plan(const h3_params *params, int latent_h,
                                int latent_w, h3_temporal_shape temporal,
                                h3_continuation *plan,
                                char *error, size_t error_size);
int h3_continuation_rows(const h3_params *params,
                                const h3_continuation *plan,
                                float **video_rows, size_t *video_elements,
                                float **audio_rows, size_t *audio_elements,
                                char *error, size_t error_size);
int h3_initial_latent_check(const h3_params *params, int latent_h,
                                   int latent_w, h3_temporal_shape temporal,
                                   char *error, size_t error_size);
int h3_initial_latent_apply(const char *path, float *video,
                                   size_t video_count, float sigma0,
                                   size_t audio_count, float **audio_out,
                                   char *error, size_t error_size);
int h3_join_rows(float **rows, size_t *elements,
                        const float *more, size_t count, int first);
char *h3_conditioning_key(const char *prompt, const h3_params *params,
                                 int render_width, int render_height,
                                 int ref2va);
float h3_audio_sigma_shift(const h3_params *params);
int h3_forced_audio_clean(const h3_params *params);
char *h3_prepared_key(const char *conditioning,
                             const h3_params *params,
                             int render_width, int render_height);
/* h3_external_text.c: h3_params.external_text_* (Issue #19). Whether any
 * of them is set, and whether they make a request the engine takes (with
 * the reason in error when not). */
int h3_external_text_given(const h3_params *params);
int h3_external_text_check(const h3_params *params, char *error,
                           size_t error_size);

/* h3_text_rows.c: the diagnostics H3_TEXT_ROWS_FILE and H3_TEXT_INPUT_DUMP. */
int h3_text_rows_load(const char *path, h3_text_embedding *output,
                      char *error, size_t error_size);
int h3_text_dump_image(const char *directory, size_t ordinal,
                       const float *pixels, int height, int width,
                       char *error, size_t error_size);
int h3_text_dump_rows(const char *directory, const char *prompt,
                      size_t image_count, const h3_text_embedding *text,
                      char *error, size_t error_size);
int h3_conditioning_cache_store(
        h3_ctx *ctx, const char *key, const h3_text_embedding *text,
        const float *video, size_t video_elements,
        const float *audio, size_t audio_elements,
        const h3_layout_ref *references, size_t reference_count,
        int conditioned);
int h3_conditioning_cache_load(
        const h3_ctx *ctx, h3_text_embedding *text,
        float **video, size_t *video_elements,
        float **audio, size_t *audio_elements,
        h3_layout_ref **references, size_t *reference_count,
        int *conditioned);
/* The CodecOPSD masks made with the conditioning just stored (after
 * h3_conditioning_cache_store), and back on a hit. Per reference index,
 * count <= 16; NULL where none. */
int h3_conditioning_cache_store_codec(h3_ctx *ctx, uint8_t *const *dit,
                                      uint8_t *const *vlm,
                                      const size_t *tokens, size_t count);
int h3_conditioning_cache_load_codec(const h3_ctx *ctx, uint8_t **dit,
                                     uint8_t **vlm, size_t *tokens,
                                     size_t count);
int h3_augment_conditions(const h3_params *params, int ref2va,
                                 int render_width, int render_height,
                                 const h3_layout_ref *references,
                                 size_t keyframe_count,
                                 size_t keyframe_audio_elements,
                                 float *video, size_t video_elements,
                                 float *audio, size_t audio_elements);
void h3_core_fail(char *error, size_t error_size, const char *format, ...);
char *h3_path(const char *root, const char *relative);
/* The light text encoder a generation uses: from h3_params when it names
 * one, else from the H3_TEXT_PROJECTION* environment settings. projection
 * NULL: H3's own text encoder. strength_text is what the key of the
 * conditioning cache records ("1" when none was given). */
typedef struct {
    const char *projection;
    const char *encoder;
    const char *lora;
    float strength;
    char strength_text[32];
} h3_text_projection_choice;
int h3_text_projection_choose(const h3_params *params,
                              h3_text_projection_choice *choice,
                              char *error, size_t error_size);

int h3_dir_has_gguf(const char *root, const char *component);
int h3_check_pika_flex(const h3_params *params, char *error, size_t size);
int h3_valid_params(h3_ctx *ctx, const h3_params *params);
void h3_debug_hash_frames(h3_debug_video_hash *state,
                                 const uint8_t *rgb, size_t frames,
                                 size_t frame_bytes);
void h3_progress_emit(h3_generation_progress *state, const char *phase,
                             int completed, int total);
uint8_t *h3_rgb_f32_to_u8(const float *rgb, size_t count);
float *h3_extract_vision_pair(const float *pixels, int frames,
                                     int height, int width,
                                     int first, int second);
int h3_stream_encode_chunk(void *opaque, const float *rgb,
                                  int frame_count, int height, int width,
                                  char *error, size_t error_size);
int h3_pooled_vision_encode(const char *weight_directory,
                                   const float *pixels, int frames,
                                   int height, int width,
                                   h3_vision_progress progress, void *opaque,
                                   h3_vision_output *output,
                                   char *error, size_t error_size);
int h3_pooled_video_encode(const char *vae_path, const float *pixels,
                                  int frames, int height, int width,
                                  h3_video_encoder_progress progress,
                                  void *opaque, h3_video_latent *latent,
                                  char *error, size_t error_size);
/* Reference videos in 17-frame clips (h3_video_vae_encode_clips, as ComfyUI
 * and CodecOPSD encode them; CodecOPSD's video masks are on that grid) or,
 * with H3_REFERENCE_VIDEO_CLIPS=0, in one causal pass (h3_video_vae_encode,
 * v0.13.2 and earlier). */
int h3_reference_video_clips(void);
/* In clips, the encoder's 2D-convolution form unless
 * H3_REFERENCE_VIDEO_EXACT=1 (a new path: no earlier result to keep). */
int h3_reference_video_fast(void);
/* The audio VAE's latent [32, 2, audio_t] of `pcm` (stereo, channel-major,
 * 32 kHz) cut or padded with silence to audio_t * 800 samples; NULL pcm is
 * silence. *values is malloc'd. (h3_av_encode.c, Issue #19 P2-5) */
int h3_audio_latent_of_wave(const char *audio_vae_path, const float *pcm,
                            int samples, int audio_t, float **values,
                            char *error, size_t error_size);
/* How many samples (32 kHz) of a reference sound are used, and whether a
 * longer one is cut there (*cut) or refused. `video_frames`: the frames
 * read of the video it belongs to, 0 for a sound of its own. A video's
 * sound goes as far as those frames and a sound of its own is used whole,
 * up to 15 seconds; with Pika-H3-Flex both are cut at the output's length
 * (at least the encoder's 2 seconds), as in Pika's and MiniMax's code. */
int h3_reference_sound_limit(const h3_params *params, int video_frames,
                             int *cut);
/* A reference video's latent steps either way. */
int h3_reference_video_latent_t(int frames, int clips);
int h3_pooled_video_encode_clips(const char *vae_path, const float *pixels,
                                 int frames, int height, int width,
                                 h3_video_encoder_progress progress,
                                 void *opaque, h3_video_latent *latent,
                                 char *error, size_t error_size);
/* A frame's own latent in place of encoding its image (h3_params.
 * first_frame_latent): reads "latent" F32 [24, latent_h, latent_w] of the
 * H3 VAE's normalized latent space into values. Returns 0 with the reason
 * when the file is not that - the caller then encodes the image. */
int h3_frame_latent_load(const char *path, int latent_h, int latent_w,
                         float *values, char *reason, size_t reason_size);
int h3_pooled_audio_encode(const char *audio_vae_path,
                                  const float *pcm, int samples,
                                  h3_audio_vae_progress progress, void *opaque,
                                  h3_audio_latent *latent,
                                  char *error, size_t error_size);
int h3_refmod_reference(const h3_reference *reference, size_t index,
                               h3_layout_ref *layout, h3_refmod_member *member,
                               char *error, size_t error_size);
int h3_reference_limits(const h3_params *params,
                               const h3_layout_ref *layout_references,
                               char *error, size_t error_size);
int h3_reference_canvas(const h3_ctx *ctx, const h3_params *params,
                               const h3_reference *reference,
                               int render_width, int render_height,
                               int source_width, int source_height,
                               int *width, int *height);

#endif
