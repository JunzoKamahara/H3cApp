#ifndef H3_MULTIMODAL_H
#define H3_MULTIMODAL_H

#include "h3_text_encoder.h"
#include "h3_tokenizer.h"
#include "h3_vision_encoder.h"

#include <stddef.h>

/* Construct the released `<Picture n>` presentation around already encoded
 * Qwen vision outputs, then run the language decoder. FL2VA anchors and
 * image-only Ref2VA entries intentionally share this exact presentation.
 * Keeping the builder separate lets vision and text release their large
 * temporary weights independently. */
int h3_multimodal_encode_fl2va_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size);

/* The same through a small Qwen3-VL and a projection (a light text
 * encoder): `images` from that model's own vision tower. */
int h3_multimodal_encode_fl2va_projected_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *projection_path,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size);

/* The length of the sequence h3_multimodal_encode_fl2va_bf16 would encode
 * (prompt, labels and image tokens), without running anything: `images`
 * need only their tokens and grid set. */
int h3_multimodal_fl2va_token_count(const h3_tokenizer *tokenizer,
                                    const char *prompt,
                                    const h3_vision_output *images,
                                    size_t image_count, size_t *tokens,
                                    char *error, size_t error_size);

/* The presentation an image model edits with: a label and its image per
 * reference, in order, then the prompt, whose own tokens are cut to
 * prompt_limit (0: no limit) and counted into *prompt_tokens. Positions and
 * tags as for FL2VA. picture_label has one %zu, the picture's number from 1:
 * NULL is H3 Image's `Picture n: ` (no angle brackets, unlike the video
 * models' label); P-H3-Image uses the video models' `<Picture n>: `. */
#define H3_PICTURE_LABEL_VIDEO "<Picture %zu>: "
int h3_multimodal_encode_image_edit_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        const char *picture_label,
                        size_t prompt_limit, size_t *prompt_tokens,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size);

/* The same with CodecOPSD's text encoder masks: picture_keeps[p] (NULL
 * keeps the picture whole) is keep_h[p] x keep_w[p] bytes on the picture's
 * 32-pixel grid, mapped onto Qwen's merged grid (a cell is kept when any
 * cell it overlaps is). The output then has dense_keep / dense_rows. */
int h3_multimodal_encode_image_edit_masked_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        const char *picture_label,
                        const uint8_t *const *picture_keeps,
                        const uint32_t *keep_h, const uint32_t *keep_w,
                        size_t prompt_limit, size_t *prompt_tokens,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size);

/* The same through a light text encoder (h3_text_projection.h): a small
 * Qwen3-VL in weight_directory, whose vision tower read the images, and
 * the projection to H3's rows. */
int h3_multimodal_encode_image_edit_projected_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *projection_path,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        const char *picture_label,
                        size_t prompt_limit, size_t *prompt_tokens,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size);

/* The length of the sequence h3_multimodal_encode_image_edit_bf16 would
 * encode, without running anything: `images` need only their tokens and
 * grid set. */
int h3_multimodal_image_edit_token_count(
                        const h3_tokenizer *tokenizer, const char *prompt,
                        const h3_vision_output *images, size_t image_count,
                        const char *picture_label,
                        size_t prompt_limit, size_t *tokens,
                        char *error, size_t error_size);

typedef enum {
    H3_PRESENTATION_IMAGE = 1,
    H3_PRESENTATION_VIDEO = 2,
    H3_PRESENTATION_AUDIO = 3,
    /* A reference the DiT sees but Qwen does not (a RefMod): no label, no
     * vision span, and the other kinds' ordinals are unaffected. */
    H3_PRESENTATION_HIDDEN = 4
} h3_presentation_kind;

/* A video owns one Qwen vision output per sampled two-frame block and one
 * timestamp per block. Images own exactly one output; audio and hidden
 * references own none. */
typedef struct {
    h3_presentation_kind kind;
    int has_audio;
    const h3_vision_output *vision;
    size_t vision_count;
    const double *timestamps;
    /* CodecOPSD (docs/plans/CODECOPSD_SPEC.ja.md §5.1): a picture's text
     * encoder keep mask on its H3 token grid (keep_h x keep_w, one byte
     * per token), a video's one such mask per two-frame block
     * (vision_count x keep_h x keep_w); the language model then reads only
     * the vision tokens of Qwen's merged grid that overlap a kept token.
     * NULL: every token. */
    const uint8_t *vision_keep;
    uint32_t keep_h, keep_w;
} h3_reference_presentation;

/* Construct Ref2VA labels in exact request order, including pending audio
 * labels and per-block video timestamps, then run the Qwen decoder. */
int h3_multimodal_encode_ref2va_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_reference_presentation *references,
                        size_t reference_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size);

/* The same through a small Qwen3-VL and a projection (a light text
 * encoder): the references' vision outputs from that model's own tower. */
int h3_multimodal_encode_ref2va_projected_bf16(
                        const h3_tokenizer *tokenizer,
                        const char *weight_directory,
                        const char *projection_path,
                        const char *shader_source_path,
                        const char *prompt,
                        const h3_reference_presentation *references,
                        size_t reference_count,
                        h3_text_progress progress, void *progress_opaque,
                        h3_text_embedding *output,
                        char *error, size_t error_size);

/* Same for h3_multimodal_encode_ref2va_bf16. */
int h3_multimodal_ref2va_token_count(
                        const h3_tokenizer *tokenizer, const char *prompt,
                        const h3_reference_presentation *references,
                        size_t reference_count, size_t *tokens,
                        char *error, size_t error_size);

#endif
