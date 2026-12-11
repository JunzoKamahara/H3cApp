#ifndef H3_CODEC_MASK_H
#define H3_CODEC_MASK_H

/* CodecOPSD keep masks of a picture, computed in the process from the
 * pixels the VAE reads (docs/plans/CODECOPSD_SPEC.ja.md §4). One token is a
 * 32 x 32 pixel patch; masks are one byte per token, row-major.
 *
 * native-v1 (§4.2 as written): the luma error of the best of the DC,
 * vertical and horizontal 4 x 4 intra predictions from the original
 * neighbours.
 * native-v2: the same three predictions from the reconstructed neighbours,
 * the residual coded as H.264 codes an intra 4 x 4 luma block (integer
 * transform, quantization at a fixed QP with an intra dead zone,
 * dequantization, inverse transform); the signal is the decoded residual,
 * the quantity the upstream masks threshold (their x264 re-encode, CRF 35).
 * Both are written from the method's description and the H.264 standard,
 * not from upstream code.
 *
 * Signal per token: the mean |residual| over its pixels. The DiT keeps a
 * token whose signal exceeds threshold * sqrt(1024 / max(1024, short side));
 * the text encoder one above vlm_scale times that, or kept by the DiT. A
 * mask that keeps nothing keeps its first token. */

#include <stddef.h>
#include <stdint.h>

typedef enum {
    H3_CODEC_MASK_NATIVE_V1 = 1,
    H3_CODEC_MASK_NATIVE_V2 = 2
} h3_codec_mask_method;

typedef struct {
    h3_codec_mask_method method;
    float threshold;     /* 1.5, given at a 1024 short side */
    float vlm_scale;     /* 0.25 */
    int qp;              /* native-v2's QP */
    /* Videos (§4.2): residual threshold (no size scaling), motion threshold
     * in pixels at 480 x 640 (times sqrt(H * W / (480 * 640))), and the
     * share a video drops at least (priority drop). */
    float video_residual;   /* 1.0 */
    float video_motion;     /* 5.0 */
    float video_drop;       /* 0.70 */
} h3_codec_mask_profile;

/* The profile a method uses by default. */
h3_codec_mask_profile h3_codec_mask_default(h3_codec_mask_method method);
const char *h3_codec_mask_name(h3_codec_mask_method method);

/* RGB [0, 1] to 8-bit as the masks read it: clamped, times 255, rounded to
 * nearest even. */
uint8_t h3_codec_to_u8(float value);

/* pixels: channel-major F32 [3, height, width] in [0, 1]. The grid is
 * ceil(height / 32) x ceil(width / 32) tokens; dit_keep and vlm_keep
 * (either may be NULL) and signal (F32 per token, may be NULL) receive
 * that many values. Returns 0 on bad arguments or out of memory. */
int h3_codec_mask_picture(const float *pixels, int width, int height,
                          const h3_codec_mask_profile *profile,
                          uint8_t *dit_keep, uint8_t *vlm_keep,
                          float *signal);

/* A video (native-v1 only): pixels channel-major F32 [3, frames, height,
 * width] in [0, 1], frames 17n + 5. The token grid is groups x
 * ceil(height / 32) x ceil(width / 32), groups the 17-frame clip grid
 * (h3_codec_frame_groups: 1 + 4 + 4 + 4 + 4 frames per clip). Frame 0 is
 * predicted as a picture (4 x 4 DC / vertical / horizontal); every later
 * frame per 16 x 16 block from the previous frame's luma (integer search:
 * +-8 in steps of 4, then +-3 around the best, within +-8 and the frame;
 * equal SADs: the shorter vector, then dy, then dx) or from the block's
 * own intra predictions when their SADs sum to less. Per token: the mean
 * |residual| over its pixels and the longest vector of its blocks, each
 * the most over the frames of its group. Kept: motion >= the motion
 * threshold or residual > the residual threshold; when that keeps more
 * than (1 - drop) of the tokens, the max(1, round-half-even((1 - drop) * N))
 * of highest rank(residual) * (1 + rank(motion)) instead (percentile ranks
 * over all tokens, ties at their mean; equal scores: the earlier token).
 * vlm_keep (may be NULL) is the same mask. residual and motion (F32 per
 * token, may be NULL) receive the signals. */
int h3_codec_mask_video(const float *pixels, int frames, int width, int height,
                        const h3_codec_mask_profile *profile,
                        uint8_t *dit_keep, uint8_t *vlm_keep,
                        float *residual, float *motion);
/* Tokens of that grid. */
size_t h3_codec_mask_video_tokens(int frames, int width, int height);

#endif
