#ifndef H3_TEXT_PROJECTION_H
#define H3_TEXT_PROJECTION_H

#include <stddef.h>
#include <stdint.h>

/* A map from the hidden states of a small language model to the text rows
 * H3's own text encoder, the first 50 layers of Qwen3-VL-32B, gives the
 * DiT. Four kinds of file, told apart by their contents:
 *
 *   ClipProj (NicoLab28/ClipProj-MiniMax-H3): one hidden state of a small
 *   Qwen3-VL, `tap` in the metadata, a matrix and the measured first row.
 *
 *   h3capp_text_ridge_v1 (tools/qwen35_phase0/fit.py): the same formula
 *   over one or more hidden states (`layers`, a JSON list), `depth` the
 *   small model's layer count, so that a layer of `depth` is the output
 *   after the final norm; `tags` says how H3's <d> and </d> are fed
 *   ("keep": as they are, "quotes": as quotation marks).
 *
 *   Plato's Key (Alissonerdx/TE-PK-Minimax-H3, platos_key_v3_streaming_
 *   ridge): R, donor_mean, target_mean and a scale, the hidden state named
 *   by donor_layer (negative from the end; -1 after the final norm) of a
 *   model of donor_num_layers layers; optionally sink_out and h3capp_tags.
 *
 *   The H3 projection of Qwen3.5 (Alissonerdx/Qwen3.5-9B-Minimax-H3): one
 *   hidden state (`tap`), the matrix and a residual network beside it
 *   (Linear, GELU, Linear: tensors mlp.0.* and mlp.2.*), no fixed first
 *   row.
 *
 *     z_l  = (hidden_l - mean_in_l) / std_in_l      for each tap l
 *     rows = (sum_l z_l @ W_l + mlp(z)) * std_out + mean_out
 *     rows[0] = sink_out                            where the file has one
 *
 * hidden_l is hidden_states[l] in transformers' numbering: 0 the token
 * embedding, l the input of layer l (counting from 0), the model's layer
 * count the output after its final norm. W is [taps x input, output],
 * the taps' blocks one under the other; mean_in and std_in likewise. The
 * arithmetic is F32. */
typedef enum {
    H3_TEXT_TAGS_REFUSE = 0, /* a prompt with H3's tags is refused */
    H3_TEXT_TAGS_KEEP,       /* <d>, </d> fed as their own token IDs */
    H3_TEXT_TAGS_QUOTES      /* fed as an opening and a closing quote */
} h3_text_tags;

enum { H3_TEXT_PROJECTION_MAX_TAPS = 8 };

typedef struct {
    int taps[H3_TEXT_PROJECTION_MAX_TAPS];
    int tap_count;
    /* The small model's layer count the file names (0: not named, and no
     * tap may then be the output after the final norm). */
    int depth;
    h3_text_tags tags;
    size_t input_width;      /* one hidden state's width */
    size_t output_width;
    float *weight;           /* [tap_count * input_width, output_width] */
    float *input_mean;       /* [tap_count * input_width] */
    float *input_std;
    float *output_mean;
    float *output_std;
    float *sink;             /* NULL: the first row is projected as any */
    size_t mlp_width;        /* 0: no residual network */
    float *mlp_in;           /* [mlp_width, input_width] */
    float *mlp_in_bias;      /* [mlp_width] */
    float *mlp_out;          /* [output_width, mlp_width] */
    float *mlp_out_bias;     /* [output_width] */
    char kind[48];           /* for messages and the record */
} h3_text_projection;

int h3_text_projection_load(const char *path, h3_text_projection *projection,
                            char *error, size_t error_size);
void h3_text_projection_free(h3_text_projection *projection);

/* The largest tap: how far the small model has to run. */
int h3_text_projection_last_tap(const h3_text_projection *projection);

/* Adds tap number `tap_index`'s share (hidden BF16 [tokens, input_width])
 * to sum (F32 [tokens, output_width], zeroed by the caller first). */
int h3_text_projection_accumulate(const h3_text_projection *projection,
                                  int tap_index, const uint16_t *hidden,
                                  size_t tokens, float *sum,
                                  char *error, size_t error_size);
/* The rows from the sum of every tap's share: BF16 [tokens, output_width]. */
int h3_text_projection_finish(const h3_text_projection *projection,
                              const float *sum, size_t tokens,
                              uint16_t *output, char *error,
                              size_t error_size);

/* One tap: accumulate and finish. */
int h3_text_projection_apply(const h3_text_projection *projection,
                             const uint16_t *hidden, size_t tokens,
                             uint16_t *output, char *error, size_t error_size);

#endif
