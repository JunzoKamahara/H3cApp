/* The arithmetic behind h3_plan_generation (h3.h): memory per stage, the
 * verdict and its message, from token counts and reference geometry that
 * h3.c has already worked out the way h3_generate will. Kept apart from
 * reading media so tests can drive it directly. */
#ifndef H3_PLAN_H
#define H3_PLAN_H

#include "h3.h"

#include <stddef.h>
#include <stdint.h>

/* One image or video the video VAE and Qwen's vision tower will see. */
typedef struct {
    int width;
    int height;
    int frames;        /* 1 for an image */
    int clip_frames;   /* 17: encoded in clips of that many, else 0 */
} h3_plan_visual;

typedef struct {
    uint64_t memory_bytes;     /* RAM */
    int ssd_streaming;         /* h3_params.ssd_streaming */
    int full_sdpa;             /* the GPU runs dense attention in one call */
    int text_prefetch_depth;   /* Qwen layers read ahead (H3_QWEN_PREFETCH_DEPTH) */
    /* DiT weights held for the whole denoise beyond what SSD streaming and
     * the int8 attention cache keep (both stream blocks): the resident
     * mode's whole transformer, LoRA factors, and what the GGUF int8
     * stream's buffers take beyond the cache's two slots. */
    uint64_t dit_resident_bytes;
    size_t text_tokens;
    size_t vision_tokens;
    size_t dit_tokens;
    size_t dit_generated_tokens;   /* the target video and audio rows */
    size_t dit_reference_tokens;   /* Ref2VA reference rows */
    const h3_plan_visual *visuals;
    size_t visual_count;
    /* The DiT's dense linears run in int8 (a GPU with tensor units, and
     * neither SSD streaming - unless the GGUF int8 stream takes it over -
     * nor a HyperFlow checkpoint): fewer and smaller
     * activation buffers per token. */
    int dit_int8;
    /* The video VAE decoder's block linears run in int8 (a GPU with tensor
     * units, H3_VAE_INT8 not 0); F32 elsewhere, four times the weights. */
    int video_decoder_int8;
    /* Pixels x frames of decoded video held while it decodes: the whole
     * video, or one chunk where the frames are handed on as they come (a
     * decoder kept between generations, or one showing the denoise). 0
     * where no video is decoded (a still image): no decoder stage. */
    double decoded_pixel_frames;
    /* The decoder is loaded before the denoise and stays beside the DiT
     * (h3_params.preview_denoise). */
    int video_decoder_with_dit;
    /* Tokens of a pi-H3 pixel head's grid (latent steps x 16-pixel cells),
     * where that head gives the frames in place of the video decoder
     * (h3_pixel_head.h); 0 otherwise. */
    size_t pixel_head_tokens;
    /* A light text encoder (h3_params.text_projection) in place of H3's
     * own: its measured footprint (h3_plan_light_text_encoder_bytes), which
     * replaces the Qwen3-VL-32B estimate; 0 for H3's own. */
    uint64_t light_text_encoder_bytes;
    /* With a light text encoder: 1 when it is Qwen3.5, whose footprint
     * covers its own vision tower; a small Qwen3-VL's vision tower is
     * counted as its own stage (by the 32B's tower, the larger). */
    int light_text_encoder_qwen35;
    /* External text rows (h3_params.external_text_values): no text encoder
     * runs, and the text stage holds external_text_bytes (the rows and
     * their copies). */
    int external_text;
    uint64_t external_text_bytes;
} h3_plan_input;

/* What a light text encoder holds at its peak: a small Qwen3-VL by the size
 * of its folder's weights, a Qwen3.5 a fixed figure; plus its projection.
 * Measured with the engine's tools (plan Q3): Qwen3-VL-4B 1.9 GB (2.2 with
 * the 4-layer key), 2B 1.2 GB, Qwen3.5-9B with its LoRA 4.2-7.1 GB (BF16
 * and MLX 4-bit alike), whatever the prompt's length. */
uint64_t h3_plan_light_text_encoder_bytes(int qwen35, uint64_t weight_bytes,
                                          uint64_t projection_bytes);

/* Qwen's causal attention (MPSGraph) refuses sequences whose mask would
 * pass 512 MiB (h3_gpu_attention.m). */
#define H3_PLAN_TEXT_TOKEN_LIMIT 16384
/* From this many tokens it runs through MPSGraph (H3_GQA_GRAPH_MIN_SEQUENCE). */
#define H3_PLAN_TEXT_GRAPH_MIN_TOKENS 256

void h3_plan_compute(const h3_plan_input *input, h3_plan *plan);

/* h3_plan_generation with CodecOPSD's changes to the counts (h3.c,
 * h3_plan_generation_ex): extra_resident_bytes beside the DiT's blocks,
 * text_dropped vision rows left out of the text encoder's sequence (and
 * so of the DiT's), dit_dropped reference rows left out of the DiT's.
 * Sets picture_tokens (one per 32-pixel patch, the same in the text
 * encoder's sequence and the DiT's) and picture_count, the picture
 * references' totals. NULL: h3_plan_generation. */
typedef struct {
    uint64_t extra_resident_bytes;
    size_t text_dropped;
    size_t dit_dropped;
    size_t picture_tokens;      /* out */
    size_t picture_count;       /* out */
    size_t video_tokens;        /* out: the reference videos' DiT rows */
} h3_plan_adjust;

int h3_plan_generation_adjusted(const h3_ctx *ctx, const char *prompt,
                                const h3_params *params,
                                h3_plan_adjust *adjust, h3_plan *plan);

/* DiT compute of a sequence relative to one of `base` tokens. */
double h3_plan_dit_cost_ratio(size_t tokens, size_t base);

#endif
