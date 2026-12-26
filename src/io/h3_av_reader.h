#ifndef H3_AV_READER_H
#define H3_AV_READER_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    H3_IMAGE_FIT_STRETCH = 0,
    H3_IMAGE_FIT_COVER = 1
} h3_image_fit;

/* Inspect the first visual stream (image or video) without decoding it. */
int h3_av_visual_size(const char *path, int *width, int *height,
                      char *error, size_t error_size);

/* How many frames h3_av_read_video_f32 would decode from the first video
 * stream at 24 fps (before its 5+17k trim), from the asset's duration
 * without decoding anything. */
int h3_av_video_frame_count(const char *path, int *frames,
                            char *error, size_t error_size);

/* The length of the first audio stream in 32 kHz samples, from its
 * duration without decoding. */
int h3_av_audio_sample_count(const char *path, int64_t *samples,
                             char *error, size_t error_size);

/* Decode one visual stream. The caller owns channel-major F32 [3,height,width]
 * RGB in [0,1]. */
int h3_av_read_image_f32(const char *path, int width, int height,
                         h3_image_fit fit, float **pixels,
                         char *error, size_t error_size);

/* Decode a 24 fps visual stream to channel-major F32 [3,T,H,W] in [0,1].
 * The returned frame count is trimmed down to the released 5+17k cadence. */
int h3_av_read_video_f32(const char *path, int width, int height,
                         int max_frames, float **pixels, int *frames,
                         char *error, size_t error_size);

/* The 24 fps frames whose indices (ascending, counted as
 * h3_av_video_frame_count counts them) are listed, scaled to fill width x
 * height as h3_av_read_video_f32 does, as channel-major F32 [3,count,H,W]
 * in [0,1]. Decodes sequentially and keeps only the listed frames, so a
 * long clip costs the memory of `count` frames. Used to extract a RefMod. */
int h3_av_read_video_frames_f32(const char *path, int width, int height,
                                const int *indices, int count,
                                float **pixels, char *error, size_t error_size);

/* The last `frames` frames of a video at 24 fps, scaled to fill width x
 * height and centred (the overflow cropped), as channel-major F32
 * [3,frames,H,W] in [0,1]; *start_seconds is where the first of them is.
 * Used to continue a video that wasn't generated here. */
int h3_av_read_video_tail_f32(const char *path, int width, int height,
                              int frames, float **pixels, double *start_seconds,
                              char *error, size_t error_size);

/* `frames` frames of a video at 24 fps from start_seconds on, scaled to
 * fill width x height and centred (the overflow cropped) as the tail
 * reader does, as interleaved RGB24 [frames,H,W,3]; *first_seconds is
 * where the first of them is. A video that has fewer frames from there is
 * an error. Used to encode a video into latents (POST /api/encode/video). */
int h3_av_read_video_span_rgb24(const char *path, int width, int height,
                                double start_seconds, int frames,
                                uint8_t **rgb, double *first_seconds,
                                char *error, size_t error_size);

/* Decode the first audio stream as channel-major stereo F32 at 32 kHz.
 * max_samples bounds allocation. truncate_at_limit is used for a video's
 * soundtrack; standalone clips report an error instead of silently trimming. */
int h3_av_read_audio_f32(const char *path, int max_samples,
                         int truncate_at_limit,
                         float **pcm, int *samples,
                         char *error, size_t error_size);

/* Decode exactly `samples` stereo 32 kHz frames of the first audio stream,
 * starting `start_seconds` into it, as channel-major F32 [2,samples]. A
 * stream that ends early is padded with silence; one that ends before
 * start_seconds is an error. Used for forced audio, which may come from a
 * long track. */
int h3_av_read_audio_range_f32(const char *path, double start_seconds,
                               int samples, float **pcm,
                               char *error, size_t error_size);

#endif
