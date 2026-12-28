#include "h3_options.h"
#include "h3_weights.h"

#include "h3_quant.h"

#include <dirent.h>
#include <dispatch/dispatch.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

struct h3_weight_store {
    h3_st_header *headers;
    size_t count;
    /* Fused QKV weights stored as [all Q; all K; all V] (ComfyUI's layout,
     * and the quantized files made from its checkpoints) rather than the
     * released per-head [q; k; v]; loads reorder them. */
    int qkv_split;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static const h3_st_tensor *find_exact(const h3_weight_store *store,
                                      const char *name,
                                      const h3_st_header **header);

static int has_suffix(const char *name, const char *suffix) {
    size_t length = strlen(name), suffix_length = strlen(suffix);
    return length > suffix_length &&
           strcmp(name + length - suffix_length, suffix) == 0;
}

/* A component directory may hold safetensors shards and/or GGUF files
 * (h3_gguf.c); both read into the same tensor table. Not the hidden ones:
 * on a disk that keeps no extended attributes (exFAT, NTFS) macOS puts a
 * file's attributes in a "._name" companion beside it, which carries the
 * suffix and is no weight file. */
static int safetensors_name(const char *name) {
    return name[0] != '.' &&
           (has_suffix(name, ".safetensors") || has_suffix(name, ".gguf"));
}

static int compare_paths(const void *left, const void *right) {
    const char *const *a = left;
    const char *const *b = right;
    return strcmp(*a, *b);
}

static void free_paths(char **paths, size_t count) {
    if (!paths) return;
    for (size_t index = 0; index < count; index++) free(paths[index]);
    free(paths);
}

static h3_weight_store *open_paths(char **paths, size_t count,
                                   char *error, size_t error_size);

h3_weight_store *h3_weight_store_open(const char *directory,
                                      char *error, size_t error_size) {
    if (!directory || !*directory) {
        fail(error, error_size, "weight directory is required");
        return NULL;
    }
    DIR *stream = opendir(directory);
    if (!stream) {
        fail(error, error_size, "cannot open weight directory: %s", directory);
        return NULL;
    }
    char **paths = NULL;
    size_t count = 0;
    size_t capacity = 0;
    struct dirent *entry;
    while ((entry = readdir(stream)) != NULL) {
        if (!safetensors_name(entry->d_name)) continue;
        if (count == capacity) {
            size_t next = capacity ? capacity * 2 : 8;
            char **grown = realloc(paths, next * sizeof(*grown));
            if (!grown) {
                fail(error, error_size, "out of memory listing weight shards");
                closedir(stream);
                free_paths(paths, count);
                return NULL;
            }
            paths = grown;
            capacity = next;
        }
        size_t length = strlen(directory) + strlen(entry->d_name) + 2;
        paths[count] = malloc(length);
        if (!paths[count]) {
            fail(error, error_size, "out of memory resolving a weight shard");
            closedir(stream);
            free_paths(paths, count);
            return NULL;
        }
        snprintf(paths[count], length, "%s/%s", directory, entry->d_name);
        count++;
    }
    closedir(stream);
    if (!count) {
        fail(error, error_size, "no safetensors or GGUF files in %s", directory);
        free(paths);
        return NULL;
    }
    qsort(paths, count, sizeof(*paths), compare_paths);
    return open_paths(paths, count, error, error_size);
}

h3_weight_store *h3_weight_store_open_file(const char *path,
                                           char *error, size_t error_size) {
    if (!path || !*path) {
        fail(error, error_size, "a weight file is required");
        return NULL;
    }
    char **paths = malloc(sizeof(*paths));
    if (paths) paths[0] = strdup(path);
    if (!paths || !paths[0]) {
        fail(error, error_size, "out of memory opening %s", path);
        free(paths);
        return NULL;
    }
    return open_paths(paths, 1, error, error_size);
}

/* Takes ownership of paths. */
static h3_weight_store *open_paths(char **paths, size_t count,
                                   char *error, size_t error_size) {
    h3_weight_store *store = calloc(1, sizeof(*store));
    if (!store) {
        fail(error, error_size, "out of memory creating weight store");
        free_paths(paths, count);
        return NULL;
    }
    store->headers = calloc(count, sizeof(*store->headers));
    if (!store->headers) {
        fail(error, error_size, "out of memory allocating weight headers");
        free(store);
        free_paths(paths, count);
        return NULL;
    }
    store->count = count;
    for (size_t index = 0; index < count; index++) {
        char detail[384];
        int read = has_suffix(paths[index], ".gguf") ?
            h3_gguf_read_header(paths[index], &store->headers[index], detail,
                                sizeof(detail)) :
            h3_st_read_header(paths[index], &store->headers[index], detail,
                              sizeof(detail));
        if (!read) {
            fail(error, error_size, "%s", detail);
            free_paths(paths, count);
            h3_weight_store_free(store);
            return NULL;
        }
    }
    free_paths(paths, count);
    /* ComfyUI-derived checkpoints are recognizable by its curve-form AdaLN
     * (adaln_t_table, no time embedder), and every GGUF DiT is one (they
     * are made for ComfyUI-GGUF, dense AdaLN ones included), as is a DiT
     * with ComfyUI's quantization records (<layer>.comfy_quant - e.g.
     * HyperFlow's int8 file, which has a time embedder and no table);
     * H3_QKV_LAYOUT=split|interleaved overrides the guess. */
    int gguf = 0, comfy_quant = 0;
    for (size_t index = 0; index < count; index++) {
        const h3_st_header *header = &store->headers[index];
        if (has_suffix(header->path, ".gguf")) gguf = 1;
        /* So are a DiT ComfyUI saved under its model's prefix (whole BF16 /
         * FP16 checkpoints too: their QKV rows matched the int8 files of
         * the same models row for row) and one whose quantization records
         * are in the file's metadata instead of comfy_quant tensors. */
        if (header->name_prefix ||
            h3_st_metadata(header, "_quantization_metadata"))
            comfy_quant = 1;
        for (size_t t = 0; t < header->tensor_count && !comfy_quant; t++)
            comfy_quant = has_suffix(header->tensors[t].name, ".comfy_quant");
    }
    store->qkv_split = (find_exact(store, "adaln_t_table", NULL) &&
                        !find_exact(store, "time_embedder.proj_in.weight", NULL)) ||
                       ((gguf || comfy_quant) &&
                        find_exact(store, "video_patch_proj.weight", NULL));
    const char *layout = h3_option("H3_QKV_LAYOUT");
    if (layout && !strcmp(layout, "split")) store->qkv_split = 1;
    if (layout && !strcmp(layout, "interleaved")) store->qkv_split = 0;
    return store;
}

int h3_weight_qkv_reorder(const h3_weight_store *store, const char *name,
                          const h3_st_tensor *tensor, uint32_t *inner,
                          uint32_t *head_dim) {
    static const char suffix[] = "attn.qkv_proj.weight";
    if (!store || !store->qkv_split || !name || !tensor ||
        !has_suffix(name, suffix) || tensor->ndim != 2 ||
        tensor->shape[0] % (3 * H3_QKV_HEAD_DIM) || tensor->shape[0] > UINT32_MAX)
        return 0;
    if (inner) *inner = (uint32_t)(tensor->shape[0] / 3);
    if (head_dim) *head_dim = H3_QKV_HEAD_DIM;
    return 1;
}

void h3_weight_store_free(h3_weight_store *store) {
    if (!store) return;
    for (size_t index = 0; index < store->count; index++) {
        h3_st_free_header(&store->headers[index]);
    }
    free(store->headers);
    free(store);
}

size_t h3_weight_store_shards(const h3_weight_store *store) {
    return store ? store->count : 0;
}

static uint64_t fingerprint_fnv1a64(uint64_t hash, const void *data,
                                    size_t bytes) {
    const unsigned char *p = data;
    for (size_t i = 0; i < bytes; i++) {
        hash ^= p[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

static int64_t fingerprint_mtime(const char *path) {
    struct stat status;
    if (path && stat(path, &status) == 0) return (int64_t)status.st_mtime;
    return 0;
}

/* Marks bytes 8..15 of a path-independent fingerprint, so it can never
 * equal a legacy one (whose bytes 8..31 are all zero). */
static const char fingerprint_v2_tag[8] = "h3fp-v2";

void h3_weight_store_fingerprint(const h3_weight_store *store, uint8_t out[32]) {
    memset(out, 0, 32);
    if (!store) return;
    uint64_t hash = 1469598103934665603ull;
    for (size_t index = 0; index < store->count; index++) {
        const char *path = store->headers[index].path;
        const char *slash = path ? strrchr(path, '/') : NULL;
        const char *name = slash ? slash + 1 : (path ? path : "");
        uint64_t size = store->headers[index].file_size;
        int64_t mtime = fingerprint_mtime(path);
        /* The terminating NUL separates one name from the next field. */
        hash = fingerprint_fnv1a64(hash, name, strlen(name) + 1);
        hash = fingerprint_fnv1a64(hash, &size, sizeof(size));
        hash = fingerprint_fnv1a64(hash, &mtime, sizeof(mtime));
    }
    memcpy(out, &hash, sizeof(hash));
    memcpy(out + 8, fingerprint_v2_tag, sizeof(fingerprint_v2_tag));
}

void h3_weight_store_fingerprint_legacy(const h3_weight_store *store,
                                        uint8_t out[32]) {
    memset(out, 0, 32);
    if (!store) return;
    uint64_t hash = 1469598103934665603ull;
    for (size_t index = 0; index < store->count; index++) {
        const char *path = store->headers[index].path;
        uint64_t size = store->headers[index].file_size;
        int64_t mtime = fingerprint_mtime(path);
        hash = fingerprint_fnv1a64(hash, path, path ? strlen(path) : 0);
        hash = fingerprint_fnv1a64(hash, &size, sizeof(size));
        hash = fingerprint_fnv1a64(hash, &mtime, sizeof(mtime));
    }
    memcpy(out, &hash, sizeof(hash));
}

static const h3_st_tensor *find_exact(const h3_weight_store *store,
                                      const char *name,
                                      const h3_st_header **header) {
    for (size_t index = 0; index < store->count; index++) {
        const h3_st_tensor *tensor = h3_st_find(&store->headers[index], name);
        if (tensor) {
            if (header) *header = &store->headers[index];
            return tensor;
        }
    }
    return NULL;
}

/* The engine asks for the released checkpoints' names; quantized
 * re-publications of the same weights name them differently. Text encoder
 * (Qwen3-VL) per-layer tensors as llama.cpp writes them. */
static const struct { const char *hf, *gguf; } llama_layer_names[] = {
    {"input_layernorm.weight", "attn_norm.weight"},
    {"self_attn.q_proj.weight", "attn_q.weight"},
    {"self_attn.k_proj.weight", "attn_k.weight"},
    {"self_attn.v_proj.weight", "attn_v.weight"},
    {"self_attn.o_proj.weight", "attn_output.weight"},
    {"self_attn.q_norm.weight", "attn_q_norm.weight"},
    {"self_attn.k_norm.weight", "attn_k_norm.weight"},
    {"post_attention_layernorm.weight", "ffn_norm.weight"},
    {"mlp.gate_proj.weight", "ffn_gate.weight"},
    {"mlp.up_proj.weight", "ffn_up.weight"},
    {"mlp.down_proj.weight", "ffn_down.weight"},
};

/* Qwen3-VL vision tensors as llama.cpp's mmproj files name them; `rest` is
 * the name after "model.visual.". Deepstack mergers are numbered by the
 * vision layer they tap (8, 16, 24) instead of 0..2. The temporal patch
 * embedding is split into two tensors there (load_tensor reassembles it),
 * so it has no single alias. */
static int clip_name(const char *rest, char *out, size_t size) {
    static const struct { const char *hf, *clip; } block_names[] = {
        {"norm1.", "ln1."}, {"norm2.", "ln2."}, {"attn.qkv.", "attn_qkv."},
        {"attn.proj.", "attn_out."}, {"mlp.linear_fc1.", "ffn_up."},
        {"mlp.linear_fc2.", "ffn_down."},
    };
    static const struct { const char *hf, *clip; } merger_names[] = {
        {"norm.", "norm."}, {"linear_fc1.", "fc1."}, {"linear_fc2.", "fc2."},
    };
    static const int deepstack_layers[] = {8, 16, 24};
    int index = -1, used = 0;
    if (sscanf(rest, "blocks.%d.%n", &index, &used) == 1 && used > 0) {
        for (size_t i = 0; i < sizeof(block_names) / sizeof(*block_names); i++) {
            size_t length = strlen(block_names[i].hf);
            if (!strncmp(rest + used, block_names[i].hf, length)) {
                snprintf(out, size, "v.blk.%d.%s%s", index, block_names[i].clip,
                         rest + used + length);
                return 1;
            }
        }
        return 0;
    }
    if (sscanf(rest, "deepstack_merger_list.%d.%n", &index, &used) == 1 &&
        used > 0 && index >= 0 && index < 3) {
        for (size_t i = 0; i < sizeof(merger_names) / sizeof(*merger_names); i++) {
            size_t length = strlen(merger_names[i].hf);
            if (!strncmp(rest + used, merger_names[i].hf, length)) {
                snprintf(out, size, "v.deepstack.%d.%s%s",
                         deepstack_layers[index], merger_names[i].clip,
                         rest + used + length);
                return 1;
            }
        }
        return 0;
    }
    static const struct { const char *hf, *clip; } fixed[] = {
        {"merger.norm.weight", "v.post_ln.weight"},
        {"merger.norm.bias", "v.post_ln.bias"},
        {"merger.linear_fc1.weight", "mm.0.weight"},
        {"merger.linear_fc1.bias", "mm.0.bias"},
        {"merger.linear_fc2.weight", "mm.2.weight"},
        {"merger.linear_fc2.bias", "mm.2.bias"},
        {"pos_embed.weight", "v.position_embd.weight"},
        {"patch_embed.proj.bias", "v.patch_embd.bias"},
    };
    for (size_t i = 0; i < sizeof(fixed) / sizeof(*fixed); i++) {
        if (!strcmp(rest, fixed[i].hf)) {
            snprintf(out, size, "%s", fixed[i].clip);
            return 1;
        }
    }
    return 0;
}

/* Writes the n-th alternative spelling of name to out; 0 when there are
 * no more. */
static int alias_name(const char *name, int n, char *out, size_t size) {
    static const char text_prefix[] = "model.language_model.";
    static const char visual_prefix[] = "model.visual.";
    size_t text_length = sizeof(text_prefix) - 1;
    size_t visual_length = sizeof(visual_prefix) - 1;
    if (!strncmp(name, text_prefix, text_length)) {
        const char *rest = name + text_length;
        switch (n) {
        case 0: /* unsloth / transformers without the language_model level */
            snprintf(out, size, "model.%s", rest);
            return 1;
        case 1: /* mlx-vlm */
            snprintf(out, size, "language_model.model.%s", rest);
            return 1;
        case 2: { /* llama.cpp */
            int layer = -1, used = 0;
            if (!strcmp(rest, "embed_tokens.weight")) {
                snprintf(out, size, "token_embd.weight");
                return 1;
            }
            if (sscanf(rest, "layers.%d.%n", &layer, &used) == 1 && used > 0) {
                for (size_t i = 0; i < sizeof(llama_layer_names) /
                                       sizeof(*llama_layer_names); i++) {
                    if (!strcmp(rest + used, llama_layer_names[i].hf)) {
                        snprintf(out, size, "blk.%d.%s", layer,
                                 llama_layer_names[i].gguf);
                        return 1;
                    }
                }
            }
            out[0] = '\0';
            return 1; /* no llama.cpp spelling; try nothing for this n */
        }
        default:
            return 0;
        }
    }
    if (!strncmp(name, visual_prefix, visual_length)) {
        const char *rest = name + visual_length;
        switch (n) {
        case 0: snprintf(out, size, "visual.%s", rest); return 1;
        case 1: snprintf(out, size, "vision_tower.%s", rest); return 1;
        case 2: /* llama.cpp's mmproj (clip) file */
            if (!clip_name(rest, out, size)) out[0] = '\0';
            return 1;
        default: return 0;
        }
    }
    /* A pi-H3 adapter in the diffusers layout (Lakonik/pi-H3's
     * pi_h3_*_adapter folders): the AdaLN projections, the final layer and
     * the whole block projections it replaces, under diffusers' names. The
     * values are the same, in the same order - but for ff.net.0.proj, which
     * is [value; gate] where mlp.fc1 is [gate; value]: every read of it
     * swaps the halves (h3_weight_halves_swapped). */
    if (n == 0) {
        int block = -1, used = 0;
        if (sscanf(name, "blocks.%d.%n", &block, &used) == 1 && used > 0) {
            static const struct { const char *engine, *diffusers; } linear[] = {
                {"attn.out_proj.weight", "attn.to_out.0.weight"},
                {"mlp.fc1.weight", "ff.net.0.proj.weight"},
                {"mlp.fc2.weight", "ff.net.2.weight"},
            };
            if (!strncmp(name + used, "adaln_proj.", 11)) {
                snprintf(out, size, "transformer_blocks.%d.%s", block,
                         name + used);
                return 1;
            }
            for (size_t i = 0; i < sizeof(linear) / sizeof(*linear); i++)
                if (!strcmp(name + used, linear[i].engine)) {
                    snprintf(out, size, "transformer_blocks.%d.%s", block,
                             linear[i].diffusers);
                    return 1;
                }
        }
        static const struct { const char *engine, *diffusers; } final[] = {
            {"final_layer.adaln_proj.linear.", "norm_out.linear."},
            {"final_layer.norm.", "norm_out.norm."},
            {"final_layer.video_out.", "proj_out."},
            {"final_layer.audio_out.", "audio_proj_out."},
        };
        for (size_t i = 0; i < sizeof(final) / sizeof(*final); i++) {
            size_t length = strlen(final[i].engine);
            if (!strncmp(name, final[i].engine, length)) {
                snprintf(out, size, "%s%s", final[i].diffusers, name + length);
                return 1;
            }
        }
    }
    return 0;
}

size_t h3_weight_store_tensor_count(const h3_weight_store *store) {
    size_t count = 0;
    for (size_t index = 0; store && index < store->count; index++)
        count += store->headers[index].tensor_count;
    return count;
}

const h3_st_tensor *h3_weight_store_tensor(const h3_weight_store *store,
                                           size_t index,
                                           const h3_st_header **header) {
    for (size_t shard = 0; store && shard < store->count; shard++) {
        if (index < store->headers[shard].tensor_count) {
            if (header) *header = &store->headers[shard];
            return &store->headers[shard].tensors[index];
        }
        index -= store->headers[shard].tensor_count;
    }
    return NULL;
}

/* Whether `tensor`, found for the engine's `name`, is diffusers'
 * ff.net.0.proj standing for mlp.fc1 (alias_name): the same rows with the
 * two halves in the other order. */
int h3_weight_halves_swapped(const char *name, const h3_st_tensor *tensor) {
    static const char engine[] = "mlp.fc1.weight";
    static const char diffusers[] = "ff.net.0.proj.weight";
    if (!name || !tensor) return 0;
    size_t name_length = strlen(name), have = strlen(tensor->name);
    return name_length >= sizeof(engine) - 1 && have >= sizeof(diffusers) - 1 &&
        !strcmp(name + name_length - (sizeof(engine) - 1), engine) &&
        !strcmp(tensor->name + have - (sizeof(diffusers) - 1), diffusers);
}

const h3_st_tensor *h3_weight_find(const h3_weight_store *store,
                                   const char *name,
                                   const h3_st_header **header) {
    if (header) *header = NULL;
    if (!store || !name) return NULL;
    const h3_st_tensor *tensor = find_exact(store, name, header);
    char alias[256];
    for (int n = 0; !tensor && alias_name(name, n, alias, sizeof(alias)); n++)
        if (alias[0]) tensor = find_exact(store, alias, header);
    return tensor;
}

/* Reads a quantized payload's raw bytes and expands them on the GPU in a
 * command of its own. When the caller already has a command open, the
 * expansion runs on the CPU instead (h3_quant.c): freeing the raw buffer
 * discards its contents at once, which a not yet executed GPU expansion
 * in the caller's command would then read. */
static h3_gpu_tensor *expand_tensor(h3_gpu *gpu, const h3_st_header *header,
                                    const h3_st_tensor *tensor,
                                    h3_quant_type quant, size_t elements,
                                    h3_dtype dtype, uint32_t qkv_inner,
                                    uint32_t qkv_head_dim, int swap_halves,
                                    char *error, size_t error_size) {
    uint32_t columns = tensor->ndim == 2 ? (uint32_t)tensor->shape[1] : 0;
    uint32_t block_elements = h3_quant_block_elements(quant);
    uint32_t block_bytes = h3_quant_block_bytes(quant);
    uint64_t bytes = h3_quant_bytes(quant, elements);
    uint64_t blocks = block_elements ? elements / block_elements : 0;
    if (!bytes || bytes != tensor->data_end - tensor->data_begin ||
        blocks > UINT32_MAX) {
        fail(error, error_size, "weight %s: %s payload does not match its shape",
             tensor->name, h3_quant_name(quant));
        return NULL;
    }
    char detail[256] = "";
    /* The two halves of the rows change places as the payload is read: the
     * second half of the file first. Only for a payload of whole values. */
    size_t half = (size_t)bytes / 2;
    if (swap_halves && (block_elements != 1 || (bytes & 1) || half % block_bytes)) {
        fail(error, error_size, "weight %s: its halves cannot be swapped as %s",
             tensor->name, h3_quant_name(quant));
        return NULL;
    }
    if (h3_gpu_command_open(gpu)) {
        void *raw = malloc((size_t)bytes);
        float *values = malloc(elements * sizeof(*values));
        uint16_t *bf16 = dtype == H3_DTYPE_BF16 ?
            malloc(elements * sizeof(*bf16)) : NULL;
        int ok = raw && values && (dtype != H3_DTYPE_BF16 || bf16) &&
            h3_st_read_data(header, tensor, raw, (size_t)bytes, detail,
                            sizeof(detail));
        if (ok && swap_halves) {
            void *spare = malloc(half);
            ok = spare != NULL;
            if (ok) {
                memcpy(spare, raw, half);
                memcpy(raw, (char *)raw + half, half);
                memcpy((char *)raw + half, spare, half);
            }
            free(spare);
        }
        ok = ok && h3_quant_dequantize(quant, raw, elements, values);
        if (ok && qkv_inner) {
            /* Same reorder as the GPU path: [Q; K; V] -> per-head [q; k; v]. */
            float *ordered = malloc(elements * sizeof(*ordered));
            ok = ordered != NULL;
            for (size_t row = 0; ok && row < (size_t)3 * qkv_inner; row++) {
                size_t part = row / qkv_inner, within = row % qkv_inner;
                size_t head = within / qkv_head_dim, d = within % qkv_head_dim;
                size_t destination = head * 3 * qkv_head_dim + part * qkv_head_dim + d;
                memcpy(ordered + destination * columns, values + row * columns,
                       columns * sizeof(float));
            }
            free(values);
            values = ordered;
        }
        h3_gpu_tensor *result = NULL;
        if (ok && bf16) {
            for (size_t index = 0; index < elements; index++) {
                uint32_t bits;
                memcpy(&bits, &values[index], sizeof(bits));
                bits += 0x7fffu + ((bits >> 16) & 1u); /* round to nearest even */
                bf16[index] = (uint16_t)(bits >> 16);
            }
            result = h3_gpu_tensor_from_bf16(gpu, bf16, elements);
        } else if (ok) {
            result = h3_gpu_tensor_from_f32(gpu, values, elements);
        }
        free(raw);
        free(values);
        free(bf16);
        if (!result)
            fail(error, error_size, "cannot expand %s (%s): %s", tensor->name,
                 h3_quant_name(quant), detail[0] ? detail : "out of memory");
        return result;
    }
    h3_gpu_tensor *raw = h3_gpu_tensor_new_i8(gpu, (size_t)bytes);
    h3_gpu_tensor *result = dtype == H3_DTYPE_BF16 ?
        h3_gpu_tensor_new_bf16(gpu, elements) : h3_gpu_tensor_new_f32(gpu, elements);
    const size_t run_places[2] = {0, half}, run_bytes[2] = {half, half};
    const uint64_t run_offsets[2] = {tensor->file_offset + half,
                                     tensor->file_offset};
    int ok = raw && result &&
        (swap_halves ?
            h3_gpu_tensor_stream_file_runs_i8(raw, header->path, 2, run_places,
                                              run_offsets, run_bytes, detail,
                                              sizeof(detail)) :
            h3_gpu_tensor_read_file_i8(raw, header->path, tensor->file_offset,
                                       (size_t)bytes, detail, sizeof(detail))) &&
        h3_gpu_begin(gpu) &&
        h3_gpu_dequantize(gpu, result, raw, (uint32_t)quant, (uint32_t)blocks,
                          block_elements, block_bytes, columns, qkv_inner,
                          qkv_head_dim) &&
        h3_gpu_submit(gpu);
    h3_gpu_tensor_free(raw);
    if (!ok) {
        fail(error, error_size, "cannot expand %s (%s): %s", tensor->name,
             h3_quant_name(quant), detail[0] ? detail : h3_gpu_error(gpu));
        h3_gpu_tensor_free(result);
        return NULL;
    }
    return result;
}

/* llama.cpp's mmproj stores the [out, 3, 2, 16, 16] temporal patch
 * embedding as two [out, 3, 16, 16] tensors, one per frame of the pair
 * (v.patch_embd.weight and .weight.1). Reassembled on the CPU - 2 MB. */
static h3_gpu_tensor *load_split_patch_embed(const h3_weight_store *store,
                                             h3_gpu *gpu, int ndim,
                                             const uint64_t *shape,
                                             h3_dtype dtype, char *error,
                                             size_t error_size) {
    const h3_st_header *headers[2] = {NULL, NULL};
    const h3_st_tensor *parts[2] = {
        find_exact(store, "v.patch_embd.weight", &headers[0]),
        find_exact(store, "v.patch_embd.weight.1", &headers[1]),
    };
    if (!parts[0] || !parts[1] || ndim != 5 || shape[2] != 2) {
        fail(error, error_size,
             "required weight is absent: model.visual.patch_embed.proj.weight");
        return NULL;
    }
    size_t per_frame_inner = (size_t)(shape[3] * shape[4]);
    size_t channels = (size_t)(shape[0] * shape[1]);
    size_t half = channels * per_frame_inner, elements = 2 * half;
    float *frames[2] = {NULL, NULL};
    float *joined = malloc(elements * sizeof(float));
    int ok = joined != NULL;
    for (int t = 0; ok && t < 2; t++) {
        const h3_st_tensor *part = parts[t];
        h3_quant_type quant = part->quant ? (h3_quant_type)part->quant :
            part->dtype == H3_DTYPE_F32 ? H3_QUANT_F32 :
            part->dtype == H3_DTYPE_F16 ? H3_QUANT_F16 :
            part->dtype == H3_DTYPE_BF16 ? H3_QUANT_BF16 : H3_QUANT_NONE;
        uint64_t bytes = h3_quant_bytes(quant, half);
        void *raw = bytes && bytes == part->data_end - part->data_begin ?
            malloc((size_t)bytes) : NULL;
        frames[t] = malloc(half * sizeof(float));
        char detail[256];
        ok = raw && frames[t] && part->ndim == 4 && part->shape[0] == shape[0] &&
             part->shape[1] == shape[1] && part->shape[2] == shape[3] &&
             part->shape[3] == shape[4] &&
             h3_st_read_data(headers[t], part, raw, (size_t)bytes, detail,
                             sizeof(detail)) &&
             h3_quant_dequantize(quant, raw, half, frames[t]);
        free(raw);
    }
    for (size_t c = 0; ok && c < channels; c++)
        for (int t = 0; t < 2; t++)
            memcpy(joined + (c * 2 + (size_t)t) * per_frame_inner,
                   frames[t] + c * per_frame_inner,
                   per_frame_inner * sizeof(float));
    h3_gpu_tensor *result = NULL;
    if (ok && dtype == H3_DTYPE_F32) {
        result = h3_gpu_tensor_from_f32(gpu, joined, elements);
    } else if (ok) {
        uint16_t *bf16 = malloc(elements * sizeof(*bf16));
        for (size_t i = 0; bf16 && i < elements; i++) {
            uint32_t bits;
            memcpy(&bits, &joined[i], sizeof(bits));
            bits += 0x7fffu + ((bits >> 16) & 1u);
            bf16[i] = (uint16_t)(bits >> 16);
        }
        result = bf16 ? h3_gpu_tensor_from_bf16(gpu, bf16, elements) : NULL;
        free(bf16);
    }
    free(frames[0]);
    free(frames[1]);
    free(joined);
    if (!result)
        fail(error, error_size, "cannot reassemble the split patch embedding");
    return result;
}

/* --- ComfyUI int8 (+ ConvRot) linear weights -------------------------
 * A quantized layer in a ComfyUI checkpoint is three tensors: the I8
 * <layer>.weight, an F32 <layer>.weight_scale ([rows, 1], or one value)
 * and a U8 <layer>.comfy_quant holding JSON such as
 *   {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}
 * (h3_quant.h has the arithmetic). The engine restores the plain weight
 * on the CPU as it loads - a few hundred milliseconds a matrix - so every
 * resident path and the int8 cache build read these files as they read a
 * BF16 one. SSD streaming reads the int8 payload as it is and restores it
 * on the GPU (h3_gpu_comfy_int8_expand), with the same arithmetic. */

/* The restore's large scratch (a matrix at a time, up to hundreds of MB)
 * straight from the VM and back: malloc keeps freed blocks of that size
 * for reuse, and a model's worth of them added gigabytes to the peak. */
static void *scratch_alloc(size_t bytes) {
    if (!bytes) return NULL;
    void *memory = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANON, -1, 0);
    return memory == MAP_FAILED ? NULL : memory;
}

static void scratch_free(void *memory, size_t bytes) {
    if (memory) munmap(memory, bytes);
}

typedef struct {
    const int8_t *source;
    const float *scales;
    size_t scale_count, rows, rows_per_job;
    uint32_t columns, group, qkv_inner, qkv_head_dim;
    uint16_t *bf16; /* exactly one of bf16 / f32 is the output */
    float *f32;
    atomic_int failed;
} comfy_int8_job;

static void comfy_int8_rows(void *context, size_t job_index) {
    comfy_int8_job *job = context;
    size_t begin = job_index * job->rows_per_job;
    size_t end = begin + job->rows_per_job;
    if (end > job->rows) end = job->rows;
    size_t columns = job->columns;
    float *scratch = job->f32 ? NULL : malloc(columns * sizeof(*scratch));
    if (!job->f32 && !scratch) {
        atomic_store(&job->failed, 1);
        return;
    }
    for (size_t row = begin; row < end; row++) {
        size_t destination = row;
        if (job->qkv_inner) {
            /* [Q; K; V] -> per-head [q; k; v], as h3_gpu_dequantize does. */
            size_t part = row / job->qkv_inner, within = row % job->qkv_inner;
            size_t head = within / job->qkv_head_dim;
            destination = head * 3 * job->qkv_head_dim +
                          part * job->qkv_head_dim + within % job->qkv_head_dim;
        }
        float *out = job->f32 ? job->f32 + destination * columns : scratch;
        float scale = job->scales[job->scale_count == 1 ? 0 : row];
        if (!h3_comfy_int8_dequantize_row(job->source + row * columns, scale,
                                          job->columns, job->group, out)) {
            atomic_store(&job->failed, 1);
            break;
        }
        if (job->bf16) {
            uint16_t *bf16 = job->bf16 + destination * columns;
            for (size_t column = 0; column < columns; column++) {
                uint32_t bits;
                memcpy(&bits, &out[column], sizeof(bits));
                bits += 0x7fffu + ((bits >> 16) & 1u); /* round to nearest even */
                bf16[column] = (uint16_t)(bits >> 16);
            }
        }
    }
    free(scratch);
}

/* The <layer>.weight_scale / <layer>.comfy_quant companion of an I8
 * <layer>.weight, or NULL. */
static const h3_st_tensor *comfy_companion(const h3_weight_store *store,
                                           const h3_st_tensor *tensor,
                                           const char *suffix,
                                           const h3_st_header **header) {
    static const char weight[] = "weight";
    size_t length = strlen(tensor->name), tail = sizeof(weight) - 1;
    char name[256];
    if (length < tail || strcmp(tensor->name + length - tail, weight) ||
        length - tail + strlen(suffix) >= sizeof(name))
        return NULL;
    snprintf(name, sizeof(name), "%.*s%s", (int)(length - tail), tensor->name,
             suffix);
    return find_exact(store, name, header);
}

int h3_weight_is_comfy_int8(const h3_weight_store *store,
                            const h3_st_tensor *tensor) {
    return store && tensor && tensor->dtype == H3_DTYPE_I8 &&
           tensor->quant == H3_QUANT_NONE && tensor->ndim == 2 &&
           comfy_companion(store, tensor, "weight_scale", NULL) != NULL;
}

/* The shard that holds `tensor`. */
static const h3_st_header *header_of(const h3_weight_store *store,
                                     const h3_st_tensor *tensor) {
    for (size_t index = 0; store && index < store->count; index++) {
        const h3_st_header *header = &store->headers[index];
        if (tensor >= header->tensors &&
            tensor < header->tensors + header->tensor_count)
            return header;
    }
    return NULL;
}

/* Reads a ComfyUI int8 weight's ConvRot group (0: none) and its scales,
 * one per row (a single tensor-wide scale is repeated); the caller frees
 * *scales. */
static int comfy_int8_layout(const h3_weight_store *store,
                             const h3_st_tensor *tensor, uint32_t *group,
                             float **scales, char *error, size_t error_size) {
    const h3_st_header *scale_header = NULL, *quant_header = NULL;
    const h3_st_tensor *scale_tensor =
        comfy_companion(store, tensor, "weight_scale", &scale_header);
    const h3_st_tensor *quant_tensor =
        comfy_companion(store, tensor, "comfy_quant", &quant_header);
    uint64_t rows = tensor->shape[0], columns = tensor->shape[1];
    uint64_t scale_count = scale_tensor ? h3_st_tensor_elements(scale_tensor) : 0;
    uint64_t json_bytes = quant_tensor ?
        quant_tensor->data_end - quant_tensor->data_begin : 0;
    char json[1024] = "";
    char detail[256] = "";
    *group = 0;
    *scales = NULL;
    /* Without a comfy_quant tensor, the record may be in the metadata of
     * the weight's own file. */
    int from_metadata = !quant_tensor &&
        h3_st_comfy_quant(header_of(store, tensor), tensor->name, json,
                          sizeof(json));
    if (!scale_tensor || scale_tensor->dtype != H3_DTYPE_F32 ||
        (scale_count != rows && scale_count != 1) ||
        (!from_metadata && (!quant_tensor ||
                            quant_tensor->dtype != H3_DTYPE_U8 || !json_bytes ||
                            json_bytes >= sizeof(json))) ||
        !rows || !columns ||
        columns > UINT32_MAX || rows > UINT32_MAX ||
        rows > SIZE_MAX / columns / sizeof(float) ||
        tensor->data_end - tensor->data_begin != rows * columns) {
        fail(error, error_size,
             "weight %s is int8 without a usable weight_scale / comfy_quant",
             tensor->name);
        return 0;
    }
    if ((!from_metadata &&
         !h3_st_read_data(quant_header, quant_tensor, json, (size_t)json_bytes,
                          detail, sizeof(detail))) ||
        !h3_comfy_quant_parse(json, group) || (*group && columns % *group)) {
        fail(error, error_size, "weight %s: unsupported comfy_quant %s",
             tensor->name, detail[0] ? detail : json);
        return 0;
    }
    float *values = malloc((size_t)rows * sizeof(*values));
    if (!values || !h3_st_read_data(scale_header, scale_tensor, values,
                                    (size_t)scale_count * sizeof(*values),
                                    detail, sizeof(detail))) {
        fail(error, error_size, "cannot read the scales of %s: %s",
             tensor->name, values ? detail : "out of memory");
        free(values);
        return 0;
    }
    if (scale_count == 1)
        for (uint64_t row = 1; row < rows; row++) values[row] = values[0];
    *scales = values;
    return 1;
}

int h3_weight_comfy_int8_group(const h3_weight_store *store,
                               const h3_st_tensor *tensor, uint32_t *group) {
    *group = 0;
    if (!h3_weight_is_comfy_int8(store, tensor)) return 0;
    const h3_st_header *quant_header = NULL;
    const h3_st_tensor *quant_tensor =
        comfy_companion(store, tensor, "comfy_quant", &quant_header);
    char json[1024] = "";
    char detail[256];
    if (quant_tensor) {
        uint64_t bytes = quant_tensor->data_end - quant_tensor->data_begin;
        if (quant_tensor->dtype != H3_DTYPE_U8 || !bytes ||
            bytes >= sizeof(json) ||
            !h3_st_read_data(quant_header, quant_tensor, json, (size_t)bytes,
                             detail, sizeof(detail)))
            return 0;
    } else if (!h3_st_comfy_quant(header_of(store, tensor), tensor->name,
                                  json, sizeof(json))) {
        return 0;
    }
    return h3_comfy_quant_parse(json, group) &&
           (!*group || tensor->shape[1] % *group == 0);
}

int h3_weight_comfy_int8_scales(const h3_weight_store *store, h3_gpu *gpu,
                                const h3_st_tensor *tensor,
                                uint64_t row_begin, uint64_t row_count,
                                uint32_t *group, h3_gpu_tensor **scales,
                                char *error, size_t error_size) {
    float *values = NULL;
    uint32_t found = 0;
    if (!store || !gpu || !tensor || !group || !scales || !row_count ||
        !h3_weight_is_comfy_int8(store, tensor) ||
        row_begin > tensor->shape[0] ||
        row_count > tensor->shape[0] - row_begin) {
        fail(error, error_size, "invalid int8 scale request%s%s",
             tensor ? " for " : "", tensor ? tensor->name : "");
        return 0;
    }
    if (!comfy_int8_layout(store, tensor, &found, &values, error, error_size))
        return 0;
    *scales = h3_gpu_tensor_from_f32(gpu, values + row_begin,
                                     (size_t)row_count);
    free(values);
    if (!*scales) {
        fail(error, error_size, "cannot keep the scales of %s: %s",
             tensor->name, h3_gpu_error(gpu));
        return 0;
    }
    *group = found;
    return 1;
}

static h3_gpu_tensor *load_comfy_int8(const h3_weight_store *store,
                                      h3_gpu *gpu, const h3_st_header *header,
                                      const h3_st_tensor *tensor,
                                      h3_dtype dtype, uint32_t qkv_inner,
                                      uint32_t qkv_head_dim, char *error,
                                      size_t error_size) {
    uint64_t rows = tensor->shape[0], columns = tensor->shape[1];
    char detail[256] = "";
    uint32_t group = 0;
    float *scales = NULL;
    if (!comfy_int8_layout(store, tensor, &group, &scales, error, error_size))
        return NULL;
    size_t elements = (size_t)(rows * columns);
    int8_t *source = scratch_alloc(elements);
    comfy_int8_job job = {
        .source = source, .scales = scales, .scale_count = (size_t)rows,
        .rows = (size_t)rows, .rows_per_job = 64, .columns = (uint32_t)columns,
        .group = group, .qkv_inner = qkv_inner, .qkv_head_dim = qkv_head_dim,
    };
    if (dtype == H3_DTYPE_BF16) job.bf16 = scratch_alloc(elements * sizeof(*job.bf16));
    else job.f32 = scratch_alloc(elements * sizeof(*job.f32));
    atomic_init(&job.failed, 0);
    h3_gpu_tensor *result = NULL;
    int ok = source && (job.bf16 || job.f32) &&
        h3_st_read_data(header, tensor, source, elements, detail,
                        sizeof(detail));
    if (ok) {
        dispatch_apply_f((job.rows + job.rows_per_job - 1) / job.rows_per_job,
                         dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                         &job, comfy_int8_rows);
        ok = !atomic_load(&job.failed);
    }
    scratch_free(source, elements);
    free(scales);
    if (ok)
        result = job.bf16 ? h3_gpu_tensor_from_bf16(gpu, job.bf16, elements) :
                            h3_gpu_tensor_from_f32(gpu, job.f32, elements);
    scratch_free(job.bf16, job.bf16 ? elements * sizeof(*job.bf16) : 0);
    scratch_free(job.f32, job.f32 ? elements * sizeof(*job.f32) : 0);
    if (!result)
        fail(error, error_size, "cannot expand %s (int8%s): %s", tensor->name,
             group ? " ConvRot" : "",
             detail[0] ? detail : ok ? h3_gpu_error(gpu) : "out of memory");
    return result;
}

int h3_weight_comfy_int8_read_bf16(const h3_weight_store *store,
                                   const h3_st_header *header,
                                   const h3_st_tensor *tensor,
                                   uint16_t *destination, size_t count,
                                   char *error, size_t error_size) {
    if (!store || !header || !tensor || !destination ||
        !h3_weight_is_comfy_int8(store, tensor) ||
        tensor->shape[0] * tensor->shape[1] != count) {
        fail(error, error_size, "invalid int8 restore of %s",
             tensor ? tensor->name : "a weight");
        return 0;
    }
    uint32_t group = 0;
    float *scales = NULL;
    if (!comfy_int8_layout(store, tensor, &group, &scales, error, error_size))
        return 0;
    uint64_t rows = tensor->shape[0], columns = tensor->shape[1];
    int8_t *source = scratch_alloc(count);
    comfy_int8_job job = {
        .source = source, .scales = scales, .scale_count = (size_t)rows,
        .rows = (size_t)rows, .rows_per_job = 64, .columns = (uint32_t)columns,
        .group = group, .bf16 = destination,
    };
    atomic_init(&job.failed, 0);
    char detail[256] = "";
    int ok = source && h3_st_read_data(header, tensor, source, count, detail,
                                       sizeof(detail));
    if (ok) {
        dispatch_apply_f((job.rows + job.rows_per_job - 1) / job.rows_per_job,
                         dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                         &job, comfy_int8_rows);
        ok = !atomic_load(&job.failed);
    }
    scratch_free(source, count);
    free(scales);
    if (!ok)
        fail(error, error_size, "cannot expand %s (int8%s): %s", tensor->name,
             group ? " ConvRot" : "", detail[0] ? detail : "out of memory");
    return ok;
}

static h3_gpu_tensor *load_tensor(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape, h3_dtype dtype,
                                  char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor && !strcmp(name, "model.visual.patch_embed.proj.weight"))
        return load_split_patch_embed(store, gpu, ndim, shape, dtype, error,
                                      error_size);
    if (!tensor) {
        fail(error, error_size, "required weight is absent: %s", name);
        return NULL;
    }
    if (h3_weight_is_comfy_int8(store, tensor)) {
        if (ndim != 2 || tensor->shape[0] != shape[0] ||
            tensor->shape[1] != shape[1]) {
            fail(error, error_size, "weight %s shape mismatch", name);
            return NULL;
        }
        uint32_t inner = 0, head_dim = 0;
        h3_weight_qkv_reorder(store, name, tensor, &inner, &head_dim);
        return load_comfy_int8(store, gpu, header, tensor, dtype, inner,
                               head_dim, error, error_size);
    }
    /* A quantized (GGUF block or F16) payload is expanded on the GPU to
     * the dtype asked for. */
    h3_quant_type quant = (h3_quant_type)tensor->quant;
    /* Quantized and F16 payloads expand to the dtype asked for; F32 and BF16
     * convert into each other (GGUF files keep norms in F32 where the
     * released checkpoints have BF16). */
    if (quant == H3_QUANT_NONE && tensor->dtype != dtype &&
        (tensor->dtype == H3_DTYPE_F32 || tensor->dtype == H3_DTYPE_BF16))
        quant = tensor->dtype == H3_DTYPE_F32 ? H3_QUANT_F32 : H3_QUANT_BF16;
    /* An F16 safetensors file (ComfyUI's FP16 video VAE) expands the same
     * way as a GGUF F16 tensor. */
    if (quant == H3_QUANT_NONE && tensor->dtype == H3_DTYPE_F16 && dtype != H3_DTYPE_F16)
        quant = H3_QUANT_F16;
    int expand = tensor->dtype != dtype && quant != H3_QUANT_NONE;
    /* diffusers' ff.net.0.proj read as mlp.fc1: through the expansion, which
     * swaps the halves as it reads (a plain BF16/F32 tensor as a copy). */
    int swap_halves = h3_weight_halves_swapped(name, tensor);
    if (swap_halves && !expand && tensor->dtype == dtype &&
        (dtype == H3_DTYPE_BF16 || dtype == H3_DTYPE_F32)) {
        quant = dtype == H3_DTYPE_BF16 ? H3_QUANT_BF16 : H3_QUANT_F32;
        expand = 1;
    }
    uint32_t qkv_inner = 0, qkv_head_dim = 0;
    if (h3_weight_qkv_reorder(store, name, tensor, &qkv_inner, &qkv_head_dim) &&
        (expand || tensor->dtype == dtype)) {
        /* A plain BF16/F32 tensor goes through the expansion kernel as a
         * copy, just to reorder its rows. */
        if (!expand)
            quant = tensor->dtype == H3_DTYPE_BF16 ? H3_QUANT_BF16 : H3_QUANT_F32;
        expand = 1;
    }
    /* ComfyUI-derived files fold the vision patch embedding's [1152, 3, 2,
     * 16, 16] into [3456, 2, 16, 16]: the same values in the same order. */
    if (tensor->ndim != ndim && !strcmp(name, "model.visual.patch_embed.proj.weight")) {
        uint64_t have = 1, want = 1;
        for (int d = 0; d < tensor->ndim; d++) have *= tensor->shape[d];
        for (int d = 0; d < ndim; d++) want *= shape[d];
        if (have == want) {
            ndim = tensor->ndim;
            shape = tensor->shape;
        }
    }
    if ((tensor->dtype != dtype && !expand) || tensor->ndim != ndim) {
        fail(error, error_size, "weight %s has dtype/rank %s/%d, expected %s/%d",
             name, quant != H3_QUANT_NONE ? h3_quant_name(quant) :
             h3_dtype_name(tensor->dtype), tensor->ndim,
             h3_dtype_name(dtype), ndim);
        return NULL;
    }
    uint64_t elements = 1;
    for (int dimension = 0; dimension < ndim; dimension++) {
        if (tensor->shape[dimension] != shape[dimension]) {
            fail(error, error_size, "weight %s shape mismatch at dimension %d",
                 name, dimension);
            return NULL;
        }
        if (shape[dimension] && elements > UINT64_MAX / shape[dimension]) {
            fail(error, error_size, "weight %s shape overflows", name);
            return NULL;
        }
        elements *= shape[dimension];
    }
    if (elements > SIZE_MAX) {
        fail(error, error_size, "weight %s is too large for this process", name);
        return NULL;
    }
    if (swap_halves && !expand) {
        fail(error, error_size, "weight %s: its halves cannot be swapped as %s",
             name, h3_dtype_name(tensor->dtype));
        return NULL;
    }
    if (expand)
        return expand_tensor(gpu, header, tensor, quant, (size_t)elements,
                             dtype, qkv_inner, qkv_head_dim, swap_halves,
                             error, error_size);
    h3_gpu_tensor *result = dtype == H3_DTYPE_BF16 ?
        h3_gpu_tensor_load_bf16(gpu, header->path, tensor->file_offset,
                                (size_t)elements) :
        h3_gpu_tensor_load_f32(gpu, header->path, tensor->file_offset,
                               (size_t)elements);
    if (!result) {
        fail(error, error_size, "cannot load %s: %s", name, h3_gpu_error(gpu));
    }
    return result;
}

h3_gpu_tensor *h3_weight_load_bf16(const h3_weight_store *store, h3_gpu *gpu,
                                   const char *name, int ndim,
                                   const uint64_t *shape,
                                   char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_BF16,
                       error, error_size);
}

h3_gpu_tensor *h3_weight_load_f32(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape,
                                  char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_F32,
                       error, error_size);
}

/* --- extracting a tensor subset (h3.h) ------------------------------- */

#include "h3.h"

#include <errno.h>
#include <unistd.h>

int h3_extract_tensors(const char *component_dir, const char *prefix,
                       const char *output_path,
                       h3_progress_callback on_progress, void *callback_opaque,
                       char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!component_dir || !prefix || !*prefix || !output_path) {
        fail(error, error_size, "invalid extract arguments");
        return 0;
    }
    h3_weight_store *store = h3_weight_store_open(component_dir, error, error_size);
    if (!store) return 0;
    size_t total = h3_weight_store_tensor_count(store), kept = 0;
    uint64_t bytes_total = 0;
    size_t prefix_length = strlen(prefix);
    for (size_t i = 0; i < total; i++) {
        const h3_st_tensor *t = h3_weight_store_tensor(store, i, NULL);
        if (strncmp(t->name, prefix, prefix_length)) continue;
        if (t->dtype != H3_DTYPE_F32 && t->dtype != H3_DTYPE_F16 &&
            t->dtype != H3_DTYPE_BF16) {
            fail(error, error_size, "%s is quantized; only F32/F16/BF16 can be extracted",
                 t->name);
            h3_weight_store_free(store);
            return 0;
        }
        kept++;
        bytes_total += t->data_end - t->data_begin;
    }
    if (!kept) {
        fail(error, error_size, "no tensors named %s* in %s", prefix, component_dir);
        h3_weight_store_free(store);
        return 0;
    }
    /* Header JSON: each name with dtype, shape and its range. */
    size_t capacity = 4096 + kept * 256, used = 0;
    char *json = malloc(capacity);
    int ok = json != NULL;
    if (ok) used += (size_t)snprintf(json, capacity, "{\"__metadata__\":{\"format\":\"pt\"}");
    uint64_t offset = 0;
    for (size_t i = 0; ok && i < total; i++) {
        const h3_st_tensor *t = h3_weight_store_tensor(store, i, NULL);
        if (strncmp(t->name, prefix, prefix_length)) continue;
        uint64_t size = t->data_end - t->data_begin;
        char shape[160] = "";
        size_t shape_used = 0;
        for (int d = 0; d < t->ndim; d++)
            shape_used += (size_t)snprintf(shape + shape_used, sizeof(shape) - shape_used,
                                           "%s%llu", d ? "," : "",
                                           (unsigned long long)t->shape[d]);
        int written = snprintf(json + used, capacity - used,
            ",\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%llu,%llu]}",
            t->name, h3_dtype_name(t->dtype), shape, (unsigned long long)offset,
            (unsigned long long)(offset + size));
        ok = written > 0 && (size_t)written < capacity - used;
        used += ok ? (size_t)written : 0;
        offset += size;
    }
    if (ok) {
        json[used++] = '}';
        while (used % 8) json[used++] = ' ';
    }
    size_t partial_length = strlen(output_path) + sizeof(".partial");
    char *partial = malloc(partial_length);
    enum { BUFFER = 64 << 20 };
    uint8_t *buffer = malloc(BUFFER);
    FILE *out = NULL;
    ok = ok && partial && buffer;
    if (ok) {
        snprintf(partial, partial_length, "%s.partial", output_path);
        out = fopen(partial, "wb");
        ok = out != NULL;
    }
    uint64_t header_length = used;
    ok = ok && fwrite(&header_length, sizeof(header_length), 1, out) == 1 &&
         fwrite(json, 1, used, out) == used;
    uint64_t copied = 0;
    for (size_t i = 0; ok && i < total; i++) {
        const h3_st_header *header = NULL;
        const h3_st_tensor *t = h3_weight_store_tensor(store, i, &header);
        if (strncmp(t->name, prefix, prefix_length)) continue;
        uint64_t size = t->data_end - t->data_begin;
        FILE *in = fopen(header->path, "rb");
        ok = in && fseeko(in, (off_t)t->file_offset, SEEK_SET) == 0;
        for (uint64_t done = 0; ok && done < size;) {
            size_t chunk = size - done < BUFFER ? (size_t)(size - done) : BUFFER;
            ok = fread(buffer, 1, chunk, in) == chunk &&
                 fwrite(buffer, 1, chunk, out) == chunk;
            done += chunk;
        }
        if (in) fclose(in);
        copied += size;
        if (ok && on_progress &&
            on_progress("extract", (int)(copied >> 20), (int)(bytes_total >> 20),
                        callback_opaque)) {
            fail(error, error_size, "extraction cancelled");
            ok = 0;
        }
    }
    if (out && fclose(out) != 0) ok = 0;
    if (ok && rename(partial, output_path) != 0) ok = 0;
    if (!ok && error && error_size && !error[0])
        fail(error, error_size, "cannot write %s: %s", output_path, strerror(errno));
    if (!ok && partial) unlink(partial);
    free(partial);
    free(buffer);
    free(json);
    h3_weight_store_free(store);
    return ok;
}
