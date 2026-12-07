#ifndef H3_CODEC_MASK_H
#define H3_CODEC_MASK_H

/* CodecOPSD keep masks of a picture, computed in the process from the
 * pixels the VAE reads (plans/CODECOPSD_SPEC.ja.md §4). One token is a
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

#endif
