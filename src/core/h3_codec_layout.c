#include "h3_codec_layout.h"
#include "h3_codec_mask.h"

#include <CommonCrypto/CommonDigest.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum { CLIP_FRAMES = 17, FRAMES_PER_STEP = 4 };

static int fail(char *error, size_t error_size, const char *format, ...) {
    if (error && error_size) {
        va_list arguments;
        va_start(arguments, format);
        vsnprintf(error, error_size, format, arguments);
        va_end(arguments);
    }
    return 0;
}

size_t h3_codec_frame_groups(int frames, int *starts, size_t capacity) {
    size_t count = 0;
    for (int clip = 0; clip < frames; clip += CLIP_FRAMES) {
        int end = clip + CLIP_FRAMES < frames ? clip + CLIP_FRAMES : frames;
        for (int first = clip; first < end;
             first = first == clip ? clip + 1 : first + FRAMES_PER_STEP) {
            if (starts && count < capacity) starts[count] = first;
            count++;
        }
    }
    return count;
}

int h3_codec_clip_latent_t(int frames) {
    return frames > 0 ? (int)h3_codec_frame_groups(frames, NULL, 0) : 0;
}

void h3_codec_compaction_free(h3_codec_compaction *compaction) {
    if (!compaction) return;
    h3_layout_free(&compaction->layout);
    free(compaction->source_rows);
    free(compaction->reference_ranges);
    free(compaction->condition_source_rows);
    memset(compaction, 0, sizeof(*compaction));
}

int h3_layout_compact(const h3_layout *dense,
                      const h3_codec_keep *visual, size_t visual_count,
                      const uint8_t *text_keep,
                      h3_codec_compaction *out,
                      char *error, size_t error_size) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (error && error_size) error[0] = '\0';
    if (!dense || !dense->segments || !dense->positions || !dense->seq_len ||
        (visual_count && !visual))
        return fail(error, error_size, "invalid layout or keep masks");

    /* Pass 1: check the masks against the segments and count. */
    size_t references = 0, kept = 0, text_kept = 0, condition = 0;
    size_t dense_condition = 0, dropped_video_condition = 0;
    size_t cursor = 0;
    for (size_t s = 0; s < dense->segment_count; s++) {
        const h3_segment *segment = &dense->segments[s];
        size_t rows = segment->stop - segment->start;
        if (segment->start != cursor || segment->stop < segment->start ||
            segment->stop > dense->seq_len)
            return fail(error, error_size, "layout segments are not contiguous");
        cursor = segment->stop;
        size_t keep_rows = rows;
        if (segment->kind == H3_SEG_TEXT && text_keep) {
            keep_rows = 0;
            for (size_t r = 0; r < rows; r++) keep_rows += text_keep[segment->start + r] != 0;
        } else if (segment->kind == H3_SEG_REF_IMAGE) {
            if (visual_count) {
                if (references >= visual_count)
                    return fail(error, error_size,
                                "more visual references in the layout than keep masks");
                const h3_codec_keep *mask = &visual[references];
                if (!mask->keep || mask->count != rows)
                    return fail(error, error_size,
                                "keep mask %zu has %zu rows for a reference of %zu",
                                references, mask->count, rows);
                keep_rows = 0;
                for (size_t r = 0; r < rows; r++) {
                    if (mask->keep[r] > 1)
                        return fail(error, error_size,
                                    "keep mask %zu holds a value other than 0 or 1",
                                    references);
                    keep_rows += mask->keep[r];
                }
                if (!keep_rows)
                    return fail(error, error_size,
                                "keep mask %zu drops every row", references);
            }
            references++;
        }
        if (segment->kind == H3_SEG_TEXT) text_kept += keep_rows;
        if (segment->kind == H3_SEG_COND || segment->kind == H3_SEG_REF_IMAGE) {
            dense_condition += rows;
            condition += keep_rows;
            dropped_video_condition += rows - keep_rows;
        }
        kept += keep_rows;
    }
    if (cursor != dense->seq_len)
        return fail(error, error_size, "layout segments do not cover the sequence");
    if (visual_count && references != visual_count)
        return fail(error, error_size, "%zu keep masks for %zu visual references",
                    visual_count, references);
    if (!text_kept)
        return fail(error, error_size, "every text row is dropped");
    if (dense_condition != dense->img_cond_rows)
        return fail(error, error_size, "layout video condition rows are inconsistent");

    out->layout.segments = malloc(dense->segment_count * sizeof(*out->layout.segments));
    out->layout.positions = malloc(kept * sizeof(*out->layout.positions));
    out->source_rows = malloc(kept * sizeof(*out->source_rows));
    out->reference_ranges = malloc((references ? references : 1) *
                                   sizeof(*out->reference_ranges));
    out->condition_source_rows = malloc((condition ? condition : 1) *
                                        sizeof(*out->condition_source_rows));
    if (!out->layout.segments || !out->layout.positions || !out->source_rows ||
        !out->reference_ranges || !out->condition_source_rows) {
        h3_codec_compaction_free(out);
        return fail(error, error_size, "out of memory compacting the layout");
    }

    /* Pass 2: copy the kept rows. */
    size_t row = 0, condition_row = 0, dense_condition_row = 0, reference = 0;
    for (size_t s = 0; s < dense->segment_count; s++) {
        const h3_segment *segment = &dense->segments[s];
        const uint8_t *mask = NULL;
        if (segment->kind == H3_SEG_TEXT && text_keep) mask = text_keep + segment->start;
        if (segment->kind == H3_SEG_REF_IMAGE && visual_count)
            mask = visual[reference].keep;
        int conditional = segment->kind == H3_SEG_COND ||
                          segment->kind == H3_SEG_REF_IMAGE;
        size_t first = row;
        for (size_t r = 0; r < segment->stop - segment->start; r++) {
            if (!mask || mask[r]) {
                size_t source = segment->start + r;
                out->layout.positions[row] = dense->positions[source];
                out->source_rows[row] = source;
                if (conditional)
                    out->condition_source_rows[condition_row++] = dense_condition_row + r;
                row++;
            }
        }
        if (conditional) dense_condition_row += segment->stop - segment->start;
        out->layout.segments[s] = (h3_segment){first, row, segment->kind};
        if (segment->kind == H3_SEG_REF_IMAGE)
            out->reference_ranges[reference++] = (h3_row_range){first, row};
    }

    out->layout.seq_len = kept;
    out->layout.segment_count = dense->segment_count;
    out->layout.img_cond_rows = dense->img_cond_rows - dropped_video_condition;
    out->layout.img_target_rows = dense->img_target_rows;
    out->layout.audio_cond_rows = dense->audio_cond_rows;
    out->layout.audio_target_rows = dense->audio_target_rows;
    memcpy(out->layout.signature, dense->signature, sizeof(dense->signature));
    out->layout.signature[0] = (int)text_kept;
    out->reference_range_count = references;
    out->condition_rows = condition;
    out->dense_condition_rows = dense_condition;
    return 1;
}

int h3_codec_gather_rows(const float *rows, size_t row_count, size_t width,
                         const size_t *source_rows, size_t count,
                         float *out) {
    if ((count && (!rows || !source_rows || !out)) || !width) return 0;
    for (size_t j = 0; j < count; j++) {
        if (source_rows[j] >= row_count) return 0;
        memcpy(out + j * width, rows + source_rows[j] * width,
               width * sizeof(*out));
    }
    return 1;
}

int h3_codec_gather_positions(const uint32_t *src, size_t sequence,
                              const size_t *rows, size_t count,
                              uint32_t *dst) {
    if (count && (!src || !rows || !dst)) return 0;
    for (size_t j = 0; j < count; j++)
        if (rows[j] >= sequence || (j && rows[j] <= rows[j - 1])) return 0;
    for (size_t axis = 0; axis < 3; axis++)
        for (size_t j = 0; j < count; j++)
            dst[axis * count + j] = src[axis * sequence + rows[j]];
    return 1;
}

int h3_codec_augment_kept_rows(float *rows, const size_t *source_rows,
                               size_t count, size_t width, uint64_t seed) {
    if (!width || width % 2 || (count && (!rows || !source_rows))) return 0;
    for (size_t j = 1; j < count; j++)
        if (source_rows[j] <= source_rows[j - 1]) return 0;
    for (size_t j = 0; j < count; ) {
        size_t run = 1;
        while (j + run < count && source_rows[j + run] == source_rows[j] + run) run++;
        /* Two draws of the generator per pair of normals and an even row
         * width: the run starts on a pair, with no spare. */
        h3_rng rng;
        h3_rng_seed(&rng, seed);
        h3_rng_advance(&rng, (uint64_t)source_rows[j] * width);
        h3_augment_draws(rows + j * width, run * width, &rng);
        j += run;
    }
    return 1;
}

char *h3_codec_prepared_key(const char *base, const h3_codecopsd_config *codec) {
    if (!base) return NULL;
    if (!codec) return strdup(base);
    CC_SHA256_CTX sha;
    CC_SHA256_Init(&sha);
    uint64_t header[4] = {codec->mask_count, codec->profile_version,
                          codec->mask_method, codec->prune_text_encoder};
    CC_SHA256_Update(&sha, header, sizeof(header));
    if (codec->strength > 0.0f && codec->adapter_path) {
        /* The adapter by path and the file's size and time, as the other
         * cache keys name files. */
        CC_SHA256_Update(&sha, codec->adapter_path,
                         (CC_LONG)strlen(codec->adapter_path) + 1);
        struct stat status;
        int64_t identity[3] = {-1, -1, -1};
        if (!stat(codec->adapter_path, &status)) {
            identity[0] = (int64_t)status.st_size;
            identity[1] = (int64_t)status.st_mtimespec.tv_sec;
            identity[2] = (int64_t)status.st_mtimespec.tv_nsec;
        }
        CC_SHA256_Update(&sha, identity, sizeof(identity));
    }
    for (size_t i = 0; i < codec->mask_count; i++) {
        const h3_codecopsd_mask *mask = &codec->masks[i];
        uint64_t fields[2] = {mask->reference_index, mask->count};
        CC_SHA256_Update(&sha, fields, sizeof(fields));
        for (size_t done = 0; done < mask->count; ) {
            size_t part = mask->count - done > (1u << 30) ? (1u << 30) : mask->count - done;
            CC_SHA256_Update(&sha, mask->dit_keep + done, (CC_LONG)part);
            done += part;
        }
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &sha);
    size_t length = strlen(base) + 96;
    char *key = malloc(length);
    if (!key) return NULL;
    int used = snprintf(key, length, "%s|codecopsd:v%u:s%.9g:", base,
                        codec->profile_version, (double)codec->strength);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH && used > 0 && (size_t)used + 2 < length; i++)
        used += snprintf(key + used, length - (size_t)used, "%02x", digest[i]);
    return key;
}

int h3_codec_text_dropped(const uint8_t *dense_keep, size_t dense_rows,
                          size_t tokens, size_t *dropped) {
    if (!dense_keep) {
        if (dense_rows && dense_rows != tokens) return 0;
        *dropped = 0;
        return 1;
    }
    if (dense_rows < tokens) return 0;
    size_t zeros = 0;
    for (size_t row = 0; row < dense_rows; row++) zeros += dense_keep[row] == 0;
    if (zeros != dense_rows - tokens) return 0;
    *dropped = zeros;
    return 1;
}

void h3_codec_mask_drops(const h3_codecopsd_config *codec,
                         size_t reference_count, uint8_t *const *dit,
                         uint8_t *const *vlm, const size_t *tokens,
                         const size_t *text_dropped,
                         size_t known_text_dropped, size_t *dit_dropped,
                         size_t *text_dropped_total) {
    size_t dit_sum = 0, text_sum = 0;
    for (size_t i = 0; i < codec->mask_count; i++) {
        const h3_codecopsd_mask *mask = &codec->masks[i];
        size_t kept = 0;
        for (size_t t = 0; t < mask->count; t++) kept += mask->dit_keep[t] != 0;
        dit_sum += mask->count - kept;
    }
    for (size_t index = 0; index < reference_count &&
                           index < H3_CODECOPSD_MAX_REFERENCES; index++) {
        if (!dit[index]) continue;
        int given = 0;
        for (size_t i = 0; i < codec->mask_count; i++)
            given |= codec->masks[i].reference_index == index;
        size_t dit_kept = 0, vlm_kept = 0;
        for (size_t t = 0; t < tokens[index]; t++) {
            dit_kept += dit[index][t] != 0;
            vlm_kept += vlm[index][t] != 0;
        }
        if (!given) dit_sum += tokens[index] - dit_kept;
        if (codec->prune_text_encoder && known_text_dropped == SIZE_MAX)
            text_sum += text_dropped && text_dropped[index] != SIZE_MAX ?
                        text_dropped[index] : tokens[index] - vlm_kept;
    }
    if (codec->prune_text_encoder && known_text_dropped != SIZE_MAX)
        text_sum = known_text_dropped;
    *dit_dropped = dit_sum;
    *text_dropped_total = text_sum;
}

int h3_codec_rows_differ(size_t planned_text, size_t planned_dit,
                         size_t text, size_t dit) {
    return planned_text != text || planned_dit != dit;
}

/* What CodecOPSD supports (docs/plans/CODECOPSD_SPEC.ja.md): Ref2VA with at
 * least one picture or video reference, masks on those, the reference-row
 * LoRA without token reduction or the fast attention paths. With Pika H3
 * Flex (its Ref2VA adapter) the LoRA runs at strength 1 or not at all.
 * Shared by planning and generation: NULL when the settings can run,
 * otherwise the reason, written into `error`. */
#define H3_CODEC_REFUSE(...) do { snprintf(error, size, __VA_ARGS__); \
                                  return error; } while (0)
const char *h3_codecopsd_problem(const h3_params *params,
                                 const h3_codecopsd_config *codec,
                                 char *error, size_t size) {
    if (!codec) return NULL;
    if (!params) H3_CODEC_REFUSE("generation parameters are required");
    if (params->sampler == H3_SAMPLER_PIKA_FLEX &&
        codec->struct_size >= sizeof(*codec) &&
        codec->strength != 0.0f && codec->strength != 1.0f)
        H3_CODEC_REFUSE("Pika H3 Flex takes the CodecOPSD reference-row LoRA "
                        "at strength 1 or none");
    if (codec->struct_size < sizeof(*codec) ||
        codec->profile_version != H3_CODECOPSD_PROFILE_VERSION) {
        H3_CODEC_REFUSE("CodecOPSD settings of an unknown version");
    }
    if (!(codec->strength >= 0.0f) || codec->strength > 4.0f ||
        (codec->strength > 0.0f && !codec->adapter_path)) {
        H3_CODEC_REFUSE("CodecOPSD strength must be 0 to 4, and a positive "
                     "one needs the adapter file");
    }
    if (codec->strength > 0.0f &&
        (params->token_reduction || params->fast_attention ||
         params->sparse_attention)) {
        H3_CODEC_REFUSE("CodecOPSD reference-row LoRA runs without token "
                     "reduction, fast attention or Sol attention");
    }
    if (!params->reference_count) {
        H3_CODEC_REFUSE("CodecOPSD needs Ref2VA picture or video references");
    }
    size_t visual = 0;
    for (size_t index = 0; index < params->reference_count; index++) {
        h3_reference_kind kind = params->references[index].kind;
        if (kind == H3_REFERENCE_REFMOD) {
            H3_CODEC_REFUSE("CodecOPSD does not take RefMod references yet");
        }
        if (kind != H3_REFERENCE_AUDIO) visual++;
    }
    if (!visual || visual > H3_CODECOPSD_MAX_REFERENCES) {
        H3_CODEC_REFUSE("CodecOPSD needs 1 to %d picture or video references",
                     H3_CODECOPSD_MAX_REFERENCES);
    }
    if (params->continue_latent_path) {
        H3_CODEC_REFUSE("CodecOPSD does not take clip continuation yet");
    }
    if (codec->mask_count && !codec->masks) {
        H3_CODEC_REFUSE("CodecOPSD masks are missing");
    }
    if (codec->mask_method > H3_CODEC_MASK_NATIVE_V2 ||
        (codec->prune_text_encoder && !codec->mask_method)) {
        H3_CODEC_REFUSE("CodecOPSD: unknown mask method, or text encoder "
                     "pruning without one");
    }

    for (size_t i = 0; i < codec->mask_count; i++) {
        const h3_codecopsd_mask *mask = &codec->masks[i];
        if (mask->reference_index >= params->reference_count ||
            params->references[mask->reference_index].kind == H3_REFERENCE_AUDIO ||
            !mask->dit_keep || !mask->count) {
            H3_CODEC_REFUSE("CodecOPSD mask %zu names no picture or video "
                         "reference", i);
        }
        for (size_t j = 0; j < i; j++)
            if (codec->masks[j].reference_index == mask->reference_index) {
                H3_CODEC_REFUSE("CodecOPSD masks name reference %zu twice",
                             mask->reference_index + 1);
            }
    }
    return NULL;
}
#undef H3_CODEC_REFUSE
