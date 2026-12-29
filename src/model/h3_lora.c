#define ACCELERATE_NEW_LAPACK
#include "h3_options.h"
#include "h3_lora.h"

#include "h3_safetensors.h"

#include "h3_dit_schedule.h"
#include <Accelerate/Accelerate.h>
#include <sys/stat.h>
#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    HIDDEN = H3_LORA_HIDDEN,
    HEAD_DIM = H3_LORA_HEAD_DIM,
    INNER = H3_LORA_INNER,
    FFN = H3_LORA_FFN,
    PARTS = 5,
    MAX_TOKENS = 24,
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

/* --- key parsing ------------------------------------------------------- */

static int is_number(const char *token) {
    if (!*token) return 0;
    for (const char *c = token; *c; c++)
        if (!isdigit((unsigned char)*c)) return 0;
    return 1;
}

static int tokens_match(char **tokens, int count, int at, const char *const *want,
                        int want_count) {
    if (at + want_count > count) return 0;
    for (int index = 0; index < want_count; index++)
        if (strcmp(tokens[at + index], want[index])) return 0;
    return 1;
}

/* Match complete AdaLN suffixes. A full weight (pi-H3) has no role. */
static h3_lora_role adaln_role(char **t, int n, int curve, int *unsupported) {
    /* Leave pi-H3 replacements to the overlay classifier. For a matched
     * module, unknown factor types (DoRA, diff_b, ...) must not disappear. */
    *unsupported = !(n == 1 && (!strcmp(t[0], "weight") || !strcmp(t[0], "bias")));
    if (n == 1 && !strcmp(t[0], "alpha")) return H3_LORA_ROLE_ALPHA;
    if (n < 2 || n > 4 ||
        (strcmp(t[0], "lora") && !(curve && !strcmp(t[0], "curve"))))
        return 0;
    if (n >= 3 && strcmp(t[n - 1], "weight")) return 0;
    if (n == 4 && strcmp(t[2], "default")) return 0;
    if (!strcmp(t[1], "a") || !strcmp(t[1], "down")) return H3_LORA_ROLE_A;
    if (!strcmp(t[1], "b") || !strcmp(t[1], "up")) return H3_LORA_ROLE_B;
    return 0;
}

/* Only strip established leading namespaces. Never match dwd_norm_out,
 * refiner blocks, or nested modules by substring. */
static int adaln_prefix(char **t, int n) {
    if (n >= 3 && !strcmp(t[0], "base") && !strcmp(t[1], "model") &&
        !strcmp(t[2], "model")) return 3;
    if (n >= 3 && !strcmp(t[0], "model") && !strcmp(t[1], "diffusion") &&
        !strcmp(t[2], "model")) return 3;
    if (n >= 2 && ((!strcmp(t[0], "diffusion") && !strcmp(t[1], "model")) ||
                   (!strcmp(t[0], "lora") && !strcmp(t[1], "unet")))) return 2;
    return 0;
}

/* '_' and '.' are both separators so kohya's flattened names
 * ("lora_unet_blocks_0_attn_qkv_proj") parse like dotted ones. */
static int parse_key(const char *name, h3_lora_key *key, int *unsupported) {
    *unsupported = 0;
    if (!name || !key) return 0;
    char buffer[256];
    size_t length = strlen(name);
    if (length >= sizeof(buffer)) return 0;
    for (size_t index = 0; index <= length; index++) {
        char c = (char)tolower((unsigned char)name[index]);
        buffer[index] = c == '_' ? '.' : c;
    }
    char *tokens[MAX_TOKENS];
    int count = 0;
    /* strtok_r, not strtok: adapters are parsed on several threads at once. */
    char *save = NULL;
    for (char *cursor = strtok_r(buffer, ".", &save); cursor && count < MAX_TOKENS;
         cursor = strtok_r(NULL, ".", &save))
        tokens[count++] = cursor;

    int blocks_at = -1;
    for (int index = 0; index + 1 < count; index++)
        if (!strcmp(tokens[index], "blocks") && is_number(tokens[index + 1])) {
            blocks_at = index;
            break;
        }
    int start = adaln_prefix(tokens, count);
    if (blocks_at < 0) {
        static const char *const norm[] = {"norm", "out", "linear"};
        static const char *const final[] = {"final", "layer", "adaln", "proj", "linear"};
        int at = start;
        if (at < count && !strcmp(tokens[at], "transformer")) at++;
        static const char *const table[] = {"adaln", "t", "table"};
        if (count == at + 3 && tokens_match(tokens, count, at, table, 3)) {
            *unsupported = 1;
            return 0;
        }
        static const char *const modulation[] = {
            "final", "layer", "adaln", "modulation", "1"
        };
        if (tokens_match(tokens, count, at, modulation, 5)) {
            /* Unverified modulation order. Never apply just the blocks. */
            *unsupported = 1;
            return 0;
        }
        int diffusers = tokens_match(tokens, count, at, norm, 3);
        if (!diffusers && !tokens_match(tokens, count, at, final, 5)) return 0;
        at += diffusers ? 3 : 5;
        h3_lora_role role = adaln_role(tokens + at, count - at, 0, unsupported);
        if (!role) return 0;
        *key = (h3_lora_key){.projection = H3_LORA_FINAL_ADALN, .role = role,
            .style = diffusers ? H3_LORA_STYLE_DIFFUSERS : H3_LORA_STYLE_NATIVE};
        return 1;
    }

    h3_lora_key result;
    memset(&result, 0, sizeof(result));
    result.style = H3_LORA_STYLE_NATIVE;
    for (int index = 0; index < blocks_at; index++) {
        if (!strcmp(tokens[index], "refiner")) result.refiner = 1;
        if (!strcmp(tokens[index], "diffusion")) result.style = H3_LORA_STYLE_COMFYUI;
        if (!strcmp(tokens[index], "unet")) result.style = H3_LORA_STYLE_KOHYA;
        if (!strcmp(tokens[index], "transformer") &&
            result.style == H3_LORA_STYLE_NATIVE)
            result.style = H3_LORA_STYLE_DIFFUSERS;
    }
    long block_id = strtol(tokens[blocks_at + 1], NULL, 10);
    if (block_id < 0 || block_id >= H3_LORA_DIT_BLOCKS) {
        static const char *const projection[] = {"adaln", "proj", "linear"};
        *unsupported = tokens_match(tokens, count, blocks_at + 2, projection, 3);
        return 0;
    }
    result.block = (int)block_id;
    if (result.refiner && result.block >= H3_LORA_REFINER_BLOCKS) return 0;

    static const char *const qkv[] = {"attn", "qkv", "proj"};
    static const char *const to_q[] = {"attn", "to", "q"};
    static const char *const to_k[] = {"attn", "to", "k"};
    static const char *const to_v[] = {"attn", "to", "v"};
    static const char *const out_proj[] = {"attn", "out", "proj"};
    static const char *const to_out[] = {"attn", "to", "out", "0"};
    static const char *const fc1[] = {"mlp", "fc1"};
    static const char *const fc2[] = {"mlp", "fc2"};
    static const char *const ff0[] = {"ff", "net", "0", "proj"};
    static const char *const ff2[] = {"ff", "net", "2"};
    static const char *const adaln[] = {"adaln", "proj", "linear"};
    static const struct {
        const char *const *tokens;
        int count;
        int projection;
        h3_lora_part part;
        int diffusers;
    } modules[] = {
        {qkv, 3, H3_LORA_QKV, H3_LORA_PART_ALL, 0},
        {to_q, 3, H3_LORA_QKV, H3_LORA_PART_Q, 1},
        {to_k, 3, H3_LORA_QKV, H3_LORA_PART_K, 1},
        {to_v, 3, H3_LORA_QKV, H3_LORA_PART_V, 1},
        {out_proj, 3, H3_LORA_OUT, H3_LORA_PART_ALL, 0},
        {to_out, 4, H3_LORA_OUT, H3_LORA_PART_ALL, 1},
        {fc1, 2, H3_LORA_FC1, H3_LORA_PART_ALL, 0},
        {fc2, 2, H3_LORA_FC2, H3_LORA_PART_ALL, 0},
        {ff0, 4, H3_LORA_FC1, H3_LORA_PART_FC1_VALUE_GATE, 1},
        {ff2, 3, H3_LORA_FC2, H3_LORA_PART_ALL, 1},
        {adaln, 3, H3_LORA_ADALN, H3_LORA_PART_ALL, 0},
    };
    int module_at = blocks_at + 2;
    int consumed = 0;
    for (size_t index = 0; index < sizeof(modules) / sizeof(*modules); index++) {
        if (!tokens_match(tokens, count, module_at, modules[index].tokens,
                          modules[index].count)) continue;
        result.projection = modules[index].projection;
        result.part = modules[index].part;
        if (modules[index].diffusers) result.style = H3_LORA_STYLE_DIFFUSERS;
        consumed = modules[index].count;
        break;
    }
    if (!consumed) return 0;
    /* The token refiner has no AdaLN curve. */
    if (result.projection == H3_LORA_ADALN && result.refiner) return 0;

    int suffix_at = module_at + consumed;
    if (result.projection == H3_LORA_ADALN) {
        if (start < count && !strcmp(tokens[start], "transformer")) start++;
        /* transformer.transformer_blocks.N in Open-H3 adapters */
        if (start < blocks_at && !strcmp(tokens[start], "transformer")) start++;
        if (start != blocks_at) return 0;
        result.role = adaln_role(tokens + suffix_at, count - suffix_at, 1,
                                 unsupported);
    } else if (suffix_at < count && !strcmp(tokens[count - 1], "alpha") &&
        suffix_at == count - 1) {
        result.role = H3_LORA_ROLE_ALPHA;
    } else {
        for (int index = suffix_at; index + 1 < count; index++) {
            if (strcmp(tokens[index], "lora")) continue;
            const char *which = tokens[index + 1];
            if (!strcmp(which, "a") || !strcmp(which, "down"))
                result.role = H3_LORA_ROLE_A;
            else if (!strcmp(which, "b") || !strcmp(which, "up"))
                result.role = H3_LORA_ROLE_B;
            break;
        }
    }
    if (!result.role) return 0;
    *key = result;
    return 1;
}

int h3_lora_parse_key(const char *name, h3_lora_key *key) {
    int unsupported;
    return parse_key(name, key, &unsupported);
}

/* --- engine layout ----------------------------------------------------- */

uint32_t h3_lora_group_count(int projection) {
    return projection == H3_LORA_QKV ? 3u : 1u;
}

uint32_t h3_lora_group_rows(int projection) {
    switch (projection) {
    case H3_LORA_QKV: return INNER;
    case H3_LORA_FC1: return 2u * FFN;
    default: return HIDDEN;
    }
}

uint32_t h3_lora_rows(int projection) {
    return h3_lora_group_rows(projection) * h3_lora_group_count(projection);
}

uint32_t h3_lora_columns(int projection) {
    switch (projection) {
    case H3_LORA_OUT: return INNER;
    case H3_LORA_FC2: return FFN;
    default: return HIDDEN;
    }
}

uint32_t h3_lora_engine_row(int projection, int group, uint32_t row) {
    if (projection != H3_LORA_QKV) return row;
    return (row / HEAD_DIM) * 3u * HEAD_DIM + (uint32_t)group * HEAD_DIM +
           row % HEAD_DIM;
}

/* --- adapter index ----------------------------------------------------- */

typedef struct {
    int a, b, alpha;   /* tensor indices, -1 when absent */
} module_slot;

typedef struct {
    h3_st_header header;
    int has_header;
    float strength;
    float metadata_alpha;   /* <= 0 when the file records none */
    module_slot main[H3_LORA_DIT_BLOCKS][H3_LORA_PROJECTIONS][PARTS];
    module_slot refiner[H3_LORA_REFINER_BLOCKS][H3_LORA_PROJECTIONS][PARTS];
    /* Slot 50 is reserved for final modulation, never a block. */
    module_slot adaln[H3_LORA_DIT_BLOCKS + 1];
    float dense_scale[H3_LORA_DIT_BLOCKS + 1];
    int dense_count;
    struct stat source;
    int unsupported;
    int style_counts[4];
} adapter_index;

static module_slot *slot_for(adapter_index *adapter, const h3_lora_key *key) {
    if (key->projection == H3_LORA_FINAL_ADALN)
        return &adapter->adaln[H3_LORA_DIT_BLOCKS];
    if (key->projection == H3_LORA_ADALN) return &adapter->adaln[key->block];
    return key->refiner ?
        &adapter->refiner[key->block][key->projection][key->part] :
        &adapter->main[key->block][key->projection][key->part];
}

static float metadata_alpha(const h3_st_header *header) {
    static const char *const keys[] = {"alpha", "lora_alpha", "ss_network_alpha"};
    for (size_t index = 0; index < sizeof(keys) / sizeof(*keys); index++) {
        const char *text = h3_st_metadata(header, keys[index]);
        if (!text) continue;
        char *end = NULL;
        float value = strtof(text, &end);
        if (end == text) continue;
        while (isspace((unsigned char)*end)) end++;
        if (!*end && isfinite(value) && value > 0.0f) return value;
    }
    return 0.0f;
}

static int index_adapter(const char *path, adapter_index *adapter,
                         char *error, size_t error_size) {
    memset(adapter, 0, sizeof(*adapter));
    memset(adapter->main, 0xff, sizeof(adapter->main));
    memset(adapter->refiner, 0xff, sizeof(adapter->refiner));
    memset(adapter->adaln, 0xff, sizeof(adapter->adaln));
    if (stat(path, &adapter->source) != 0) {
        fail(error, error_size, "cannot stat LoRA %s", path);
        return 0;
    }
    if (!h3_st_read_header(path, &adapter->header, error, error_size))
        return 0;
    adapter->has_header = 1;
    adapter->metadata_alpha = metadata_alpha(&adapter->header);
    for (size_t index = 0; index < adapter->header.tensor_count; index++) {
        h3_lora_key key;
        const char *name = adapter->header.tensors[index].name;
        int unsupported;
        if (!parse_key(name, &key, &unsupported)) {
            /* A pi-H3 overlay has complete modulation AND output heads.
             * A converted table-only adapter cannot use that route. */
            if (unsupported && !strcmp(name, "adaln_t_table") &&
                ((h3_st_find(&adapter->header, "final_layer.adaln_proj.linear.weight") &&
                  h3_st_find(&adapter->header, "final_layer.video_out.weight")) ||
                 (h3_st_find(&adapter->header, "norm_out.linear.weight") &&
                  h3_st_find(&adapter->header, "proj_out.weight"))))
                unsupported = 0;
            if (unsupported) {
                fail(error, error_size, "%s: unsupported AdaLN tensor %s", path, name);
                return 0;
            }
            adapter->unsupported++;
            continue;
        }
        adapter->style_counts[key.style]++;
        module_slot *slot = slot_for(adapter, &key);
        int *field = key.role == H3_LORA_ROLE_A ? &slot->a :
                     key.role == H3_LORA_ROLE_B ? &slot->b : &slot->alpha;
        if (key.projection >= H3_LORA_ADALN && *field >= 0) {
            fail(error, error_size, "%s: duplicate AdaLN tensor %s", path, name);
            return 0;
        }
        *field = (int)index;
    }
    return 1;
}

static void free_adapter(adapter_index *adapter) {
    if (adapter->has_header) h3_st_free_header(&adapter->header);
    adapter->has_header = 0;
}

static float half_to_float(uint16_t bits) {
    __fp16 value;
    memcpy(&value, &bits, sizeof(value));
    return (float)value;
}

static float bf16_to_float(uint16_t bits) {
    uint32_t wide = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &wide, sizeof(value));
    return value;
}

static uint16_t float_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

/* Reads any 16/32-bit float tensor as F32. */
static float *read_tensor_f32(const adapter_index *adapter,
                              const h3_st_tensor *tensor,
                              char *error, size_t error_size) {
    uint64_t elements = h3_st_tensor_elements(tensor);
    size_t item = h3_dtype_size(tensor->dtype);
    if (tensor->dtype != H3_DTYPE_F32 && tensor->dtype != H3_DTYPE_F16 &&
        tensor->dtype != H3_DTYPE_BF16) {
        fail(error, error_size, "LoRA tensor %s has unsupported dtype %s",
             tensor->name, h3_dtype_name(tensor->dtype));
        return NULL;
    }
    void *raw = malloc((size_t)elements * item);
    float *values = malloc((size_t)(elements ? elements : 1) * sizeof(float));
    if (!raw || !values) {
        free(raw); free(values);
        fail(error, error_size, "out of memory reading %s", tensor->name);
        return NULL;
    }
    if (!h3_st_read_data(&adapter->header, tensor, raw,
                         (size_t)elements * item, error, error_size)) {
        free(raw); free(values);
        return NULL;
    }
    for (uint64_t index = 0; index < elements; index++) {
        if (tensor->dtype == H3_DTYPE_F32)
            values[index] = ((const float *)raw)[index];
        else if (tensor->dtype == H3_DTYPE_F16)
            values[index] = half_to_float(((const uint16_t *)raw)[index]);
        else
            values[index] = bf16_to_float(((const uint16_t *)raw)[index]);
    }
    free(raw);
    return values;
}

static float *read_f32(const adapter_index *adapter, int tensor_index,
                       char *error, size_t error_size) {
    return read_tensor_f32(adapter, &adapter->header.tensors[tensor_index],
                           error, error_size);
}

#define ADALN_ROWS 96768u
#define ADALN_MAX_RANK 64u
#define FINAL_ROWS (2u * H3_DIT_HIDDEN)
_Static_assert(H3_DIT_BLOCKS == H3_LORA_DIT_BLOCKS, "AdaLN block count");
_Static_assert(ADALN_ROWS == H3_DIT_MODALITIES * H3_DIT_ADALN_SLOTS *
               H3_DIT_HIDDEN, "AdaLN output width");

static int factor_type(h3_dtype type) {
    return type == H3_DTYPE_BF16 || type == H3_DTYPE_F16 || type == H3_DTYPE_F32;
}

/* Shared by inspect and load. No A/B payload is read here. */
static int check_adaln(adapter_index *ad, h3_lora_info *info,
                       char *error, size_t error_size) {
    for (unsigned i = 0; i <= H3_LORA_DIT_BLOCKS; i++) {
        module_slot slot = ad->adaln[i];
        if (slot.a < 0 && slot.b < 0 && slot.alpha < 0) continue;
        if (slot.a < 0 || slot.b < 0) {
            fail(error, error_size, "%s: incomplete AdaLN pair at slot %u",
                 ad->header.path, i);
            return 0;
        }
        const h3_st_tensor *a = &ad->header.tensors[slot.a];
        const h3_st_tensor *b = &ad->header.tensors[slot.b];
        int final = i == H3_LORA_DIT_BLOCKS;
        int dense = a->shape[1] == H3_DIT_TIME_DIM;
        uint64_t r = a->shape[0];
        if (!factor_type(a->dtype) || !factor_type(b->dtype) ||
            a->ndim != 2 || b->ndim != 2 || r == 0 || r > 4096 ||
            b->shape[0] != (final ? FINAL_ROWS : ADALN_ROWS) || b->shape[1] != r ||
            (!dense && (final || !a->shape[1] || a->shape[1] > ADALN_MAX_RANK))) {
            fail(error, error_size, "%s: invalid AdaLN factors %s and %s",
                 ad->header.path, a->name, b->name);
            return 0;
        }
        if (slot.alpha >= 0) {
            const h3_st_tensor *alpha = &ad->header.tensors[slot.alpha];
            if (!factor_type(alpha->dtype) || h3_st_tensor_elements(alpha) != 1) {
                fail(error, error_size, "%s: invalid scalar %s", ad->header.path, alpha->name);
                return 0;
            }
        }
        if (info && !final) info->adaln_blocks++;
        if (!dense) continue;
        ad->dense_count++;
        if (info) {
            info->dense_adaln++;
            if (!info->rank_min || (int)r < info->rank_min) info->rank_min = (int)r;
            if ((int)r > info->rank_max) info->rank_max = (int)r;
            continue;
        }
        float alpha = ad->metadata_alpha;
        if (slot.alpha >= 0) {
            float *value = read_f32(ad, slot.alpha, error, error_size);
            if (!value) return 0;
            alpha = *value;
            free(value);
        } else if (alpha <= 0 && !h3_st_metadata(&ad->header, "alpha") &&
                   !h3_st_metadata(&ad->header, "lora_alpha") &&
                   !h3_st_metadata(&ad->header, "ss_network_alpha")) {
            alpha = (float)r;
        }
        float scale = ad->strength * (alpha / (float)r);
        if (!isfinite(alpha) || alpha <= 0 || !isfinite(scale)) {
            fail(error, error_size, "%s: invalid AdaLN alpha or strength for %s",
                 ad->header.path, a->name);
            return 0;
        }
        ad->dense_scale[i] = scale;
    }
    return 1;
}

/* --- inspection -------------------------------------------------------- */

static const char *style_name(int style) {
    switch (style) {
    case H3_LORA_STYLE_COMFYUI: return "comfyui";
    case H3_LORA_STYLE_DIFFUSERS: return "diffusers";
    case H3_LORA_STYLE_KOHYA: return "kohya";
    default: return "native";
    }
}

/* DMAD records its sampling as free text, e.g. "4 steps, video shift 12,
 * audio shift 2, re-noise step rule, 1344x768, ...". */
static void parse_sampling(const char *text, h3_lora_info *info) {
    if (!text) return;
    char lower[256];
    size_t length = 0;
    for (; text[length] && length + 1 < sizeof(lower); length++)
        lower[length] = (char)tolower((unsigned char)text[length]);
    lower[length] = '\0';
    if (strstr(lower, "re-noise") || strstr(lower, "renoise"))
        info->sampler = H3_SAMPLER_RENOISE;
    const char *shift = strstr(lower, "audio shift");
    if (shift) {
        float value = strtof(shift + strlen("audio shift"), NULL);
        if (value > 0.0f && value <= 100.0f) info->audio_sigma_shift = value;
    }
}

int h3_lora_inspect(const char *path, h3_lora_info *info, char *error,
                    size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!path || !info) {
        fail(error, error_size, "invalid LoRA inspection arguments");
        return 0;
    }
    memset(info, 0, sizeof(*info));
    adapter_index *adapter = malloc(sizeof(*adapter));
    if (!adapter) {
        fail(error, error_size, "out of memory inspecting %s", path);
        return 0;
    }
    if (!index_adapter(path, adapter, error, error_size)) {
        free_adapter(adapter);
        free(adapter);
        return 0;
    }
    info->unsupported = adapter->unsupported;
    int best = 0;
    for (int style = 1; style < 4; style++)
        if (adapter->style_counts[style] > adapter->style_counts[best]) best = style;
    snprintf(info->format, sizeof(info->format), "%s", style_name(best));
    static const char *const base_keys[] = {
        "base_model", "ss_base_model_version", "modelspec.architecture",
        "ss_sd_model_name"};
    for (size_t index = 0; index < sizeof(base_keys) / sizeof(*base_keys); index++) {
        const char *value = h3_st_metadata(&adapter->header, base_keys[index]);
        if (value) {
            snprintf(info->base_model, sizeof(info->base_model), "%s", value);
            break;
        }
    }
    parse_sampling(h3_st_metadata(&adapter->header, "sampling"), info);
    for (int refiner = 0; refiner < 2; refiner++) {
        int blocks = refiner ? H3_LORA_REFINER_BLOCKS : H3_LORA_DIT_BLOCKS;
        for (int block = 0; block < blocks; block++) {
            int touched = 0;
            for (int projection = 0; projection < H3_LORA_PROJECTIONS; projection++) {
                int matched = 0;
                for (int part = 0; part < PARTS; part++) {
                    module_slot slot = refiner ?
                        adapter->refiner[block][projection][part] :
                        adapter->main[block][projection][part];
                    if (slot.a < 0 || slot.b < 0) {
                        if (slot.a >= 0 || slot.b >= 0) info->unsupported++;
                        continue;
                    }
                    const h3_st_tensor *a = &adapter->header.tensors[slot.a];
                    int rank = a->ndim == 2 ? (int)a->shape[0] : 0;
                    if (!info->rank_min || rank < info->rank_min) info->rank_min = rank;
                    if (rank > info->rank_max) info->rank_max = rank;
                    matched = 1;
                }
                if (matched) {
                    info->projections++;
                    touched = 1;
                }
            }
            if (touched) {
                if (refiner) info->refiner_blocks++;
                else info->blocks++;
            }
        }
    }
    if (!check_adaln(adapter, info, error, error_size)) {
        free_adapter(adapter);
        free(adapter);
        return 0;
    }
    int has_dense = adapter->dense_count != 0;
    /* pi-H3: whole tensors under the checkpoint's own names (the single-file
     * ComfyUI layout) or under diffusers' (norm_out.*, proj_out.*,
     * transformer_blocks.N.ff.net.0.proj.weight, ...: h3_weights.c knows
     * them, and reads FC1's halves in the engine's order). */
    int replaces_final = 0, pixel_head = 0, diffusers_final = 0;
    for (size_t index = 0; index < adapter->header.tensor_count; index++) {
        const char *name = adapter->header.tensors[index].name;
        if (!strcmp(name, "final_layer.adaln_proj.linear.weight")) replaces_final = 1;
        if (!strcmp(name, "dwd_pixel_refiner.feature_expand.weight")) pixel_head = 1;
        if (!strcmp(name, "norm_out.linear.weight")) diffusers_final = 1;
        uint64_t bytes = adapter->header.tensors[index].data_end -
                         adapter->header.tensors[index].data_begin;
        unsigned block = 0;
        int end = 0;
        if (!strncmp(name, "dwd_", 4)) {
            info->pixel_head_bytes += bytes;
        } else if ((sscanf(name, "blocks.%u.%n", &block, &end) == 1 && end &&
                    (!strcmp(name + end, "attn.qkv_proj.weight") ||
                     !strcmp(name + end, "attn.out_proj.weight") ||
                     !strcmp(name + end, "mlp.fc1.weight") ||
                     !strcmp(name + end, "mlp.fc2.weight"))) ||
                   ((end = 0, sscanf(name, "transformer_blocks.%u.%n", &block,
                                     &end) == 1) && end &&
                    (!strcmp(name + end, "attn.to_out.0.weight") ||
                     !strcmp(name + end, "ff.net.0.proj.weight") ||
                     !strcmp(name + end, "ff.net.2.weight")))) {
            const h3_st_tensor *tensor = &adapter->header.tensors[index];
            uint64_t values = 1;
            for (int dimension = 0; dimension < tensor->ndim; dimension++)
                values *= tensor->shape[dimension];
            info->replaced_bytes += bytes;
            info->replaced_values += values;
        }
    }
    if (replaces_final || diffusers_final)
        info->pi_h3 = pixel_head ? H3_PI_H3_PIXELS : H3_PI_H3_LATENT;
    free_adapter(adapter);
    free(adapter);
    if (!info->projections && !has_dense) {
        fail(error, error_size,
             "%s has no LoRA factors for any MiniMax-H3 block projection",
             path);
        return 0;
    }
    return 1;
}

/* --- set --------------------------------------------------------------- */

typedef struct {
    uint32_t rank;
    h3_gpu_tensor *b;    /* BF16 [group_rows, rank], scale folded in */
    h3_gpu_tensor *at;   /* BF16 [columns, rank] = A transposed */
} group_factors;

typedef struct {
    group_factors groups[3];
} target_factors;

struct h3_lora_set {
    target_factors main[H3_LORA_DIT_BLOCKS][H3_LORA_PROJECTIONS];
    target_factors refiner[H3_LORA_REFINER_BLOCKS][H3_LORA_PROJECTIONS];
    h3_gpu_tensor *delta;
    size_t delta_elements;
    /* AdaLN curve-branch deltas, [ADALN_ROWS, adaln_rank] F32 per block. */
    float *adaln[H3_LORA_DIT_BLOCKS];
    uint32_t adaln_rank;
    /* Own the indices, not the factors, until the schedule is complete. */
    adapter_index *dense;
    size_t dense_sources;
};

static target_factors *target_for(h3_lora_set *set, int refiner,
                                  unsigned block, int projection) {
    if (projection < 0 || projection >= H3_LORA_PROJECTIONS) return NULL;
    if (refiner) return block < H3_LORA_REFINER_BLOCKS ?
        &set->refiner[block][projection] : NULL;
    return block < H3_LORA_DIT_BLOCKS ? &set->main[block][projection] : NULL;
}

/* Which group a part feeds and where its B rows for that group start. */
static int part_covers_group(int projection, h3_lora_part part, int group,
                             uint32_t *source_row_offset) {
    *source_row_offset = 0;
    if (projection != H3_LORA_QKV) return group == 0;
    if (part == H3_LORA_PART_ALL) {
        *source_row_offset = (uint32_t)group * INNER;
        return 1;
    }
    return (int)part - (int)H3_LORA_PART_Q == group;
}

static uint32_t part_rows(int projection, h3_lora_part part) {
    if (projection == H3_LORA_QKV && part != H3_LORA_PART_ALL) return INNER;
    return h3_lora_rows(projection);
}

typedef struct {
    float *a;           /* [rank, columns] */
    float *b;           /* [part_rows, rank] */
    uint32_t rank;
    float scale;
    h3_lora_part part;
} contribution;

static int load_contribution(const adapter_index *adapter, module_slot slot,
                             int projection, h3_lora_part part,
                             const char *path, contribution *out,
                             char *error, size_t error_size) {
    memset(out, 0, sizeof(*out));
    const h3_st_tensor *a = &adapter->header.tensors[slot.a];
    const h3_st_tensor *b = &adapter->header.tensors[slot.b];
    uint32_t columns = h3_lora_columns(projection);
    uint32_t rows = part_rows(projection, part);
    if (a->ndim != 2 || b->ndim != 2 || a->shape[1] != columns ||
        b->shape[0] != rows || b->shape[1] != a->shape[0] ||
        a->shape[0] == 0 || a->shape[0] > 4096) {
        fail(error, error_size,
             "%s: %s / %s have shapes incompatible with MiniMax-H3 "
             "([%u, rank] / [rank, %u] expected)", path, b->name, a->name,
             rows, columns);
        return 0;
    }
    out->rank = (uint32_t)a->shape[0];
    float alpha = adapter->metadata_alpha;
    if (slot.alpha >= 0) {
        float *value = read_f32(adapter, slot.alpha, error, error_size);
        if (!value) return 0;
        alpha = value[0];
        free(value);
    }
    out->scale = adapter->strength *
        (alpha > 0.0f ? alpha / (float)out->rank : 1.0f);
    out->part = part;
    out->a = read_f32(adapter, slot.a, error, error_size);
    out->b = out->a ? read_f32(adapter, slot.b, error, error_size) : NULL;
    if (!out->a || !out->b) {
        free(out->a); free(out->b);
        out->a = out->b = NULL;
        return 0;
    }
    return 1;
}

/* diffusers' [value; gate] FC1 lands on the engine's [gate; value] by
 * swapping halves; everything else is the group's slice of B. */
static uint32_t source_row(const contribution *part, uint32_t row,
                           uint32_t offset) {
    return part->part == H3_LORA_PART_FC1_VALUE_GATE ?
        (row + FFN) % (2u * FFN) : row + offset;
}

static int upload_group(h3_gpu *gpu, int projection, int group,
                        const contribution *parts, int part_count,
                        group_factors *out, char *error, size_t error_size) {
    uint32_t rows = h3_lora_group_rows(projection);
    uint32_t columns = h3_lora_columns(projection);
    /* Rank columns whose B slice is all zero for this group contribute
     * nothing - e.g. every ComfyUI conversion of a diffusers adapter stores
     * qkv_proj as a block-diagonal B, so two thirds of each q/k/v group's
     * rank would otherwise be multiplied through as zeros. */
    uint8_t *keep[H3_MAX_LORAS * 5] = {0};
    uint32_t rank = 0;
    int ok = 1;
    for (int index = 0; index < part_count && ok; index++) {
        const contribution *part = &parts[index];
        uint32_t offset;
        if (!part_covers_group(projection, part->part, group, &offset)) continue;
        keep[index] = calloc(part->rank, 1);
        if (!keep[index]) { ok = 0; break; }
        for (uint32_t row = 0; row < rows; row++) {
            const float *values = part->b +
                (size_t)source_row(part, row, offset) * part->rank;
            for (uint32_t k = 0; k < part->rank; k++)
                if (values[k] != 0.0f) keep[index][k] = 1;
        }
        for (uint32_t k = 0; k < part->rank; k++) rank += keep[index][k];
    }
    uint16_t *b = NULL, *at = NULL;
    if (ok && rank) {
        /* Zero columns up to a multiple of 32 let the delta matmul use the
         * M5 TensorOps tile kernel; they add nothing to the product. */
        rank = (rank + 31u) & ~31u;
        b = calloc((size_t)rows * rank, sizeof(*b));
        at = calloc((size_t)columns * rank, sizeof(*at));
        ok = b && at;
    }
    uint32_t base = 0;
    for (int index = 0; index < part_count && ok && rank; index++) {
        const contribution *part = &parts[index];
        uint32_t offset;
        if (!keep[index] ||
            !part_covers_group(projection, part->part, group, &offset)) continue;
        for (uint32_t k = 0; k < part->rank; k++) {
            if (!keep[index][k]) continue;
            for (uint32_t row = 0; row < rows; row++)
                b[(size_t)row * rank + base] = float_to_bf16(
                    part->b[(size_t)source_row(part, row, offset) * part->rank + k] *
                    part->scale);
            const float *a_row = part->a + (size_t)k * columns;
            for (uint32_t column = 0; column < columns; column++)
                at[(size_t)column * rank + base] = float_to_bf16(a_row[column]);
            base++;
        }
    }
    for (int index = 0; index < part_count; index++) free(keep[index]);
    if (!ok) {
        free(b); free(at);
        fail(error, error_size, "out of memory staging LoRA factors");
        return 0;
    }
    if (!rank) return 1;
    out->rank = rank;
    out->b = h3_gpu_tensor_from_bf16(gpu, b, (size_t)rows * rank);
    out->at = h3_gpu_tensor_from_bf16(gpu, at, (size_t)columns * rank);
    free(b); free(at);
    if (!out->b || !out->at) {
        fail(error, error_size, "cannot upload LoRA factors: %s",
             h3_gpu_error(gpu));
        return 0;
    }
    return 1;
}

static void free_target(target_factors *target) {
    for (int group = 0; group < 3; group++) {
        h3_gpu_tensor_free(target->groups[group].b);
        h3_gpu_tensor_free(target->groups[group].at);
        memset(&target->groups[group], 0, sizeof(target->groups[group]));
    }
}

void h3_lora_set_free(h3_lora_set *set) {
    if (!set) return;
    for (int block = 0; block < H3_LORA_DIT_BLOCKS; block++)
        for (int projection = 0; projection < H3_LORA_PROJECTIONS; projection++)
            free_target(&set->main[block][projection]);
    for (int block = 0; block < H3_LORA_REFINER_BLOCKS; block++)
        for (int projection = 0; projection < H3_LORA_PROJECTIONS; projection++)
            free_target(&set->refiner[block][projection]);
    h3_lora_release_dense(set);
    h3_gpu_tensor_free(set->delta);
    for (int block = 0; block < H3_LORA_DIT_BLOCKS; block++) free(set->adaln[block]);
    free(set);
}

const float *h3_lora_set_adaln_delta(const h3_lora_set *set, unsigned block,
                                     uint32_t *rank) {
    if (rank) *rank = set ? set->adaln_rank : 0;
    if (!set || block >= H3_LORA_DIT_BLOCKS) return NULL;
    return set->adaln[block];
}

int h3_lora_set_has_curve(const h3_lora_set *set) {
    if (!set) return 0;
    for (int block = 0; block < H3_LORA_DIT_BLOCKS; block++)
        if (set->adaln[block]) return 1;
    return 0;
}

int h3_lora_set_has_dense(const h3_lora_set *set) {
    return set && set->dense;
}

int h3_lora_set_has_adaln(const h3_lora_set *set) {
    return h3_lora_set_has_dense(set) || h3_lora_set_has_curve(set);
}

void h3_lora_release_dense(h3_lora_set *set) {
    if (!set) return;
    for (size_t i = 0; i < set->dense_sources; i++) free_adapter(&set->dense[i]);
    free(set->dense);
    set->dense = NULL;
    set->dense_sources = 0;
}

/* The file reader opens each tensor by path. Detect replacement or
 * modification between indexing and the last read of each factor pair. */
static int same_source(const adapter_index *ad) {
    struct stat st;
    return !stat(ad->header.path, &st) && st.st_dev == ad->source.st_dev &&
        st.st_ino == ad->source.st_ino && st.st_size == ad->source.st_size &&
        st.st_mtimespec.tv_sec == ad->source.st_mtimespec.tv_sec &&
        st.st_mtimespec.tv_nsec == ad->source.st_mtimespec.tv_nsec;
}

/* No [outputs,2688] expansion. First multiply by A, then read B in
 * bounded row ranges and accumulate in adapter order. */
int h3_lora_dense_delta(const h3_lora_set *set, unsigned target,
                        const float *silu, uint32_t time_rows, float **out,
                        char *error, size_t error_size) {
    if (!out) return 0;
    *out = NULL;
    if (target > H3_LORA_DIT_BLOCKS || !time_rows || time_rows > 2 * H3_MAX_STEPS + 2) {
        fail(error, error_size, "invalid dense AdaLN projection or row count");
        return 0;
    }
    if (!h3_lora_set_has_dense(set)) return 1;
    const int d = target == H3_LORA_DIT_BLOCKS ? (int)FINAL_ROWS : (int)ADALN_ROWS;
    const int n = (int)time_rows;
    const size_t elements = (size_t)n * d;
    float *sum = NULL, *hidden = NULL;
    for (size_t i = 0; i < set->dense_sources; i++) {
        const adapter_index *ad = &set->dense[i];
        const float scale = ad->dense_scale[target];
        if (!ad->has_header || scale == 0) continue;
        if (!silu || !same_source(ad)) {
            fail(error, error_size, "%s: missing time embedding or changed LoRA",
                 ad->header.path);
            goto failed;
        }
        module_slot slot = ad->adaln[target];
        const h3_st_tensor *b = &ad->header.tensors[slot.b];
        const int r = (int)b->shape[1];
        if (!sum) sum = calloc(elements, sizeof(float));
        hidden = malloc((size_t)n * r * sizeof(float));
        if (!sum || !hidden) {
            fail(error, error_size, "out of memory computing dense AdaLN");
            goto failed;
        }
        float *a = read_f32(ad, slot.a, error, error_size);
        if (!a) goto failed;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, r, H3_DIT_TIME_DIM,
                    1.0f, silu, H3_DIT_TIME_DIM, a, H3_DIT_TIME_DIM, 0.0f, hidden, r);
        free(a);

        const int tile = (16 * (int)ADALN_ROWS) / r;
        const size_t stride = (size_t)r * h3_dtype_size(b->dtype);
        for (int j = 0; j < d; j += tile) {
            const int width = d - j < tile ? d - j : tile;
            h3_st_tensor part = *b;
            part.shape[0] = (uint64_t)width;
            part.file_offset += (size_t)j * stride;
            part.data_begin += (size_t)j * stride;
            part.data_end = part.data_begin + (size_t)width * stride;
            float *slice = read_tensor_f32(ad, &part, error, error_size);
            if (!slice) goto failed;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, width, r,
                        scale, hidden, r, slice, r, 1.0f, sum + j, d);
            free(slice);
        }
        free(hidden);
        hidden = NULL;
        if (!same_source(ad)) {
            fail(error, error_size, "%s: LoRA changed during AdaLN load", ad->header.path);
            goto failed;
        }
    }
    for (size_t j = 0; sum && j < elements; j++) {
        if (!isfinite(sum[j])) {
            fail(error, error_size, "non-finite dense AdaLN at slot %u", target);
            goto failed;
        }
    }
    *out = sum;
    return 1;
failed:
    free(hidden);
    free(sum);
    return 0;
}

/* Sums strength * B @ A of every adapter's curve-branch factors for one
 * block into set->adaln[block] ([ADALN_ROWS, k] F32). */
static int load_adaln(h3_lora_set *set, adapter_index *adapters,
                      const h3_lora *loras, size_t count, int block,
                      char *error, size_t error_size) {
    const char *off = h3_option("H3_LORA_NO_ADALN");
    if (off && *off && strcmp(off, "0")) return 1;
    for (size_t index = 0; index < count; index++) {
        adapter_index *adapter = &adapters[index];
        module_slot slot = adapter->adaln[block];
        if (slot.a < 0 || slot.b < 0 || loras[index].strength == 0) continue;
        /* check_adaln has validated the pair and its dimensions. */
        const h3_st_tensor *a = &adapter->header.tensors[slot.a];
        if (a->shape[1] == H3_DIT_TIME_DIM) continue;
        uint32_t r = (uint32_t)a->shape[0], k = (uint32_t)a->shape[1];
        if (set->adaln_rank && set->adaln_rank != k) {
            fail(error, error_size, "%s: its AdaLN curve branch has a %u-dim "
                 "input, another adapter's has %u", loras[index].path, k,
                 set->adaln_rank);
            return 0;
        }
        set->adaln_rank = k;
        float alpha = adapter->metadata_alpha;
        if (slot.alpha >= 0) {
            float *value = read_f32(adapter, slot.alpha, error, error_size);
            if (!value) return 0;
            alpha = value[0];
            free(value);
        }
        float scale = loras[index].strength * (alpha > 0.0f ? alpha / (float)r : 1.0f);
        float *fa = read_f32(adapter, slot.a, error, error_size);
        float *fb = fa ? read_f32(adapter, slot.b, error, error_size) : NULL;
        if (!set->adaln[block])
            set->adaln[block] = calloc((size_t)ADALN_ROWS * k, sizeof(float));
        if (!fa || !fb || !set->adaln[block]) {
            free(fa); free(fb);
            if (!error || !*error)
                fail(error, error_size, "out of memory for an AdaLN curve branch");
            return 0;
        }
        float *delta = set->adaln[block];
        for (uint32_t row = 0; row < ADALN_ROWS; row++) {
            const float *brow = fb + (size_t)row * r;
            float *drow = delta + (size_t)row * k;
            for (uint32_t j = 0; j < r; j++) {
                float bj = brow[j] * scale;
                if (bj == 0.0f) continue;
                const float *arow = fa + (size_t)j * k;
                for (uint32_t c = 0; c < k; c++) drow[c] += bj * arow[c];
            }
        }
        free(fa); free(fb);
    }
    return 1;
}

h3_lora_set *h3_lora_set_load(h3_gpu *gpu, const h3_lora *loras,
                              size_t count, char *error, size_t error_size) {
    if (!gpu || (count && !loras) || count > H3_MAX_LORAS) {
        fail(error, error_size, "at most %d LoRA adapters are supported",
             H3_MAX_LORAS);
        return NULL;
    }
    h3_lora_set *set = calloc(1, sizeof(*set));
    adapter_index *adapters = calloc(count ? count : 1, sizeof(*adapters));
    if (!set || !adapters) {
        free(set); free(adapters);
        fail(error, error_size, "out of memory loading LoRA adapters");
        return NULL;
    }
    int ok = 1;
    for (size_t index = 0; index < count && ok; index++) {
        if (!loras[index].path || !*loras[index].path ||
            !isfinite(loras[index].strength)) {
            fail(error, error_size, "LoRA %zu has no path or a non-finite strength",
                 index + 1);
            ok = 0;
            break;
        }
        ok = index_adapter(loras[index].path, &adapters[index], error,
                           error_size);
        adapters[index].strength = loras[index].strength;
        if (ok) ok = check_adaln(&adapters[index], NULL, error, error_size);
        if (ok && adapters[index].unsupported)
            fprintf(stderr, "h3: LoRA %s: %d tensors outside the supported "
                    "block projections are ignored\n", loras[index].path,
                    adapters[index].unsupported);
    }

    contribution parts[H3_MAX_LORAS * PARTS];
    for (int refiner = 0; refiner < 2 && ok; refiner++) {
        int blocks = refiner ? H3_LORA_REFINER_BLOCKS : H3_LORA_DIT_BLOCKS;
        for (int block = 0; block < blocks && ok; block++)
            for (int projection = 0; projection < H3_LORA_PROJECTIONS && ok;
                 projection++) {
                int part_count = 0;
                for (size_t index = 0; index < count && ok; index++)
                    for (int part = 0; part < PARTS && ok; part++) {
                        module_slot slot = refiner ?
                            adapters[index].refiner[block][projection][part] :
                            adapters[index].main[block][projection][part];
                        if (slot.a < 0 || slot.b < 0) continue;
                        ok = load_contribution(
                            &adapters[index], slot, projection,
                            (h3_lora_part)part, loras[index].path,
                            &parts[part_count], error, error_size);
                        if (ok) part_count++;
                    }
                target_factors *target =
                    target_for(set, refiner, (unsigned)block, projection);
                for (uint32_t group = 0;
                     ok && group < h3_lora_group_count(projection); group++)
                    ok = upload_group(gpu, projection, (int)group, parts,
                                      part_count, &target->groups[group],
                                      error, error_size);
                for (int index = 0; index < part_count; index++) {
                    free(parts[index].a);
                    free(parts[index].b);
                }
                if (ok && part_count) {
                    size_t elements = (size_t)h3_lora_group_rows(projection) *
                                      h3_lora_columns(projection);
                    if (elements > set->delta_elements)
                        set->delta_elements = elements;
                }
            }
    }
    for (int block = 0; block < H3_LORA_DIT_BLOCKS && ok; block++)
        ok = load_adaln(set, adapters, loras, count, block, error, error_size);
    if (ok && h3_lora_set_has_curve(set)) {
        int blocks = 0;
        for (int block = 0; block < H3_LORA_DIT_BLOCKS; block++) blocks += set->adaln[block] != NULL;
        fprintf(stderr, "h3: LoRA AdaLN curve branches on %d blocks (%u-dim curve)\n",
                blocks, set->adaln_rank);
    }
    const char *off = h3_option("H3_LORA_NO_ADALN");
    int disabled = off && *off && strcmp(off, "0");
    for (size_t index = 0; index < count; index++) {
        if (ok && !disabled && adapters[index].dense_count && adapters[index].strength != 0) {
            set->dense = adapters;
            set->dense_sources = count;
            fprintf(stderr, "h3: dense AdaLN LoRA: %d blocks, final=%d\n",
                    adapters[index].dense_count - (adapters[index].adaln[H3_LORA_DIT_BLOCKS].a >= 0),
                    adapters[index].adaln[H3_LORA_DIT_BLOCKS].a >= 0);
        } else {
            free_adapter(&adapters[index]);
        }
    }
    if (!set->dense) free(adapters);
    if (ok && set->delta_elements) {
        set->delta = h3_gpu_tensor_new_bf16(gpu, set->delta_elements);
        if (!set->delta) {
            fail(error, error_size, "cannot allocate LoRA delta scratch: %s",
                 h3_gpu_error(gpu));
            ok = 0;
        }
    }
    if (!ok) {
        h3_lora_set_free(set);
        return NULL;
    }
    return set;
}

void h3_lora_set_release(h3_lora_set *set, int refiner, int projection) {
    if (!set) return;
    int blocks = refiner ? H3_LORA_REFINER_BLOCKS : H3_LORA_DIT_BLOCKS;
    for (int block = 0; block < blocks; block++) {
        target_factors *target =
            target_for(set, refiner, (unsigned)block, projection);
        if (target) free_target(target);
    }
}

int h3_lora_set_covers(const h3_lora_set *set, int refiner, unsigned block,
                       int projection) {
    if (!set) return 0;
    const target_factors *target =
        target_for((h3_lora_set *)set, refiner, block, projection);
    if (!target) return 0;
    for (int group = 0; group < 3; group++)
        if (target->groups[group].rank) return 1;
    return 0;
}

static int apply(h3_lora_set *set, h3_gpu *gpu, int refiner, unsigned block,
                 int projection, h3_gpu_tensor *weight, h3_gpu_tensor *scales) {
    target_factors *target = set ?
        target_for(set, refiner, block, projection) : NULL;
    if (!target) return 1;
    uint32_t rows = h3_lora_group_rows(projection);
    uint32_t columns = h3_lora_columns(projection);
    uint32_t interleaved = projection == H3_LORA_QKV;
    for (uint32_t group = 0; group < h3_lora_group_count(projection); group++) {
        group_factors *factors = &target->groups[group];
        if (!factors->rank) continue;
        if (!h3_gpu_lora_delta_bf16(gpu, set->delta, factors->b, factors->at,
                                    rows, factors->rank, columns)) return 0;
        /* Fixed per projection and block, so every step's patch of a
         * streamed block rounds identically. */
        uint32_t seed = ((uint32_t)refiner << 24) ^ (block << 8) ^
                        ((uint32_t)projection << 4) ^ group;
        int ok = scales ?
            h3_gpu_lora_add_int8(gpu, weight, scales, set->delta, rows,
                                 columns, interleaved, group, HEAD_DIM,
                                 seed) :
            h3_gpu_lora_add_rows_bf16(gpu, weight, set->delta, rows, columns,
                                      interleaved, group, HEAD_DIM, seed);
        if (!ok) return 0;
    }
    return 1;
}

int h3_lora_set_apply_bf16(h3_lora_set *set, h3_gpu *gpu, int refiner,
                           unsigned block, int projection,
                           h3_gpu_tensor *weight) {
    return apply(set, gpu, refiner, block, projection, weight, NULL);
}

int h3_lora_set_apply_int8(h3_lora_set *set, h3_gpu *gpu, int refiner,
                           unsigned block, int projection,
                           h3_gpu_tensor *weight, h3_gpu_tensor *scales) {
    return apply(set, gpu, refiner, block, projection, weight, scales);
}
