#ifndef H3_INTERNAL_H
#define H3_INTERNAL_H

#include "h3.h"
#include "h3_host.h"

#include <stdarg.h>

struct h3_dit;
struct h3_video_vae_decoder;

struct h3_ctx {
    char *model_dir;
    char error[512];
    h3_device_info device;
    h3_model_info model;
    unsigned cache_targets; /* H3_CACHE_* bits */
    char *conditioning_key;
    size_t conditioning_tokens;
    size_t conditioning_width;
    uint16_t *conditioning_values;
    uint8_t *conditioning_tags;
    float *conditioning_video_rows;
    size_t conditioning_video_elements;
    float *conditioning_audio_rows;
    size_t conditioning_audio_elements;
    h3_layout_ref *conditioning_references;
    size_t conditioning_reference_count;
    int conditioning_present;
    /* With a pruned text encoder (CodecOPSD): which dense presentation
     * rows the cached text rows are. */
    uint8_t *conditioning_dense_keep;
    size_t conditioning_dense_rows;
    /* CodecOPSD masks computed with the cached conditioning, per reference
     * index (NULL where none): DiT and text-encoder keep, one byte a token. */
    uint8_t *conditioning_codec_dit[16];
    uint8_t *conditioning_codec_vlm[16];
    size_t conditioning_codec_tokens[16];
    char *dit_key;
    struct h3_dit *dit;
    /* Token refiner output / AdaLN schedule (H3_CACHE_REFINED_TEXT,
     * H3_CACHE_ADALN), created when one of them is first enabled. */
    struct h3_dit_prep *dit_prep;
    char *video_decoder_key;
    struct h3_video_vae_decoder *video_decoder;
};

void h3_set_error(h3_ctx *ctx, const char *format, ...)
    __attribute__((format(printf, 2, 3)));

#endif
