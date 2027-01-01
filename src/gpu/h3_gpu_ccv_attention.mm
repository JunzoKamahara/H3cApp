// Experimental, opt-in attention backend bridging to liuliu/ccv's Metal
// int8 NAX attention kernel (NAInt8AttentionKernel, via the public
// ccv_nnc_mfa_encode_attention C API). See docs/plans/SPEEDUP_ROADMAP.md item 5 and
// tools/ccv_eval/README.md for the numbers this was validated against and
// how to reproduce them.
//
// Only built and linked when the Makefile has CCV_DIR set (see Makefile) -
// every other binary that links libh3.a is completely unaffected, since
// h3_gpu_ccv_dense_attention_bf16 (h3_gpu.h/h3_gpu.m) already fails cleanly
// on its own when nothing registers a real implementation. Linking this
// file causes that registration to happen automatically, via the
// constructor at the bottom of this file - no other code needs to change
// to enable or disable this backend, only the build (see Makefile,
// CCV_DIR).
//
// Bridging note: metal-cpp's MTL::Device/MTL::Buffer/MTL::CommandBuffer are
// thin wrappers holding exactly the same pointer value as the underlying
// Objective-C id<MTLDevice>/id<MTLBuffer>/id<MTLCommandBuffer> object - this
// is metal-cpp's documented interop mechanism, not a private assumption
// made here. h3_gpu_raw_device()/h3_gpu_raw_buffer()/
// h3_gpu_raw_command_buffer() (h3_gpu.m) hand out that same pointer value
// as void*, unretained (the underlying h3_gpu/h3_gpu_tensor keeps it
// alive); casting it straight to the matching mtl_*_t* here is exactly
// that interop, not a new bridge.
#include "h3_options.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "h3_gpu.h"
#include "nnc/mfa/ccv_nnc_mfa.hpp"
#include "nnc/mfa/ccv_nnc_mfa_attention.hpp"

namespace {

struct ccv_attention_state {
    ccv_nnc_mfa_context_t *context = nullptr;
    void *device_key = nullptr;
    id<MTLBuffer> q_f16 = nil;
    id<MTLBuffer> k_f16 = nil;
    id<MTLBuffer> v_f16 = nil;
    id<MTLBuffer> out_f16 = nil;
    size_t capacity_elements = 0;
    /* SEE experiment (h3_see.h): per-layer position tiles, immutable once
     * made (keyed by their content's key), and the route counters. */
    NSMutableDictionary<NSNumber *, id<MTLBuffer>> *see_tiles = nil;
    id<MTLBuffer> see_counters = nil;
    void *see_counters_device = nullptr; /* made before ccv's first call */
    uint32_t see_counter_slots = 0, see_counter_heads = 0;
};

/* Single-generation, single-threaded assumption matches how h3_dit.c drives
 * one h3_gpu at a time - not safe to share across concurrent generations. */
ccv_attention_state g_state;

/* H3_CCV_MEMLOG=1: report the bridge's own FP16 scratch and ccv's internal
 * context scratch (int8 Q/K/V, scales, V means, L) whenever either grows,
 * with the device's total allocation for context. Diagnostics only. */
bool memlog_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char *value = h3_option("H3_CCV_MEMLOG");
        enabled = value && *value == '1';
    }
    return enabled;
}

double gib(size_t bytes) { return (double)bytes / (1024.0 * 1024.0 * 1024.0); }

bool ensure_scratch(id<MTLDevice> device, size_t elements) {
    if (elements <= g_state.capacity_elements && g_state.q_f16) return true;
    size_t bytes = elements * sizeof(uint16_t);
    MTLResourceOptions options = MTLResourceStorageModePrivate;
    g_state.q_f16 = [device newBufferWithLength:bytes options:options];
    g_state.k_f16 = [device newBufferWithLength:bytes options:options];
    g_state.v_f16 = [device newBufferWithLength:bytes options:options];
    g_state.out_f16 = [device newBufferWithLength:bytes options:options];
    if (!g_state.q_f16 || !g_state.k_f16 || !g_state.v_f16 || !g_state.out_f16) {
        g_state.capacity_elements = 0;
        return false;
    }
    g_state.capacity_elements = elements;
    if (memlog_enabled())
        fprintf(stderr, "[ccv-mem] bridge fp16 scratch: 4 x %zu B = %.3f GiB "
                "(elements=%zu), device allocated %.3f GiB\n", bytes,
                gib(4 * bytes), elements, gib([device currentAllocatedSize]));
    return true;
}

void memlog_after_encode(id<MTLDevice> device, uint32_t rows,
                         uint32_t heads, uint32_t head_dim, int head_major,
                         int quantized, int direct) {
    if (!memlog_enabled()) return;
    static int logged_shape = 0;
    static size_t logged_ccv_scratch = 0;
    if (!logged_shape) {
        if (direct)
            fprintf(stderr, "[ccv-mem] rows=%u heads=%u head_dim=%u "
                    "input=bf16 head-major passed directly (batch=%u, "
                    "Hq=Hk=1), output bf16 head-major, int8 path\n", rows,
                    heads, head_dim, heads);
        else
            fprintf(stderr, "[ccv-mem] rows=%u heads=%u head_dim=%u "
                    "input=bf16 %s-major -> fp16 row-major, %s\n", rows,
                    heads, head_dim, head_major ? "head" : "row",
                    quantized ? "int8 path" : "fp16 path");
        logged_shape = 1;
    }
    auto *context = (ccv::nnc::mfa::context *)g_state.context;
    size_t ccv_scratch = context->scratch ? context->scratch->length() : 0;
    if (ccv_scratch != logged_ccv_scratch) {
        size_t int8_qkv = 3 * (size_t)rows * heads * head_dim;
        fprintf(stderr, "[ccv-mem] ccv context scratch: %zu B = %.3f GiB "
                "(int8 Q/K/V alone %.3f GiB), device allocated %.3f GiB\n",
                ccv_scratch, gib(ccv_scratch),
                quantized ? gib(int8_qkv) : 0.0,
                gib([device currentAllocatedSize]));
        logged_ccv_scratch = ccv_scratch;
    }
}

/* Whether this machine can run the backend at all: ccv's context must
 * support the device and it must have neural matrix accelerators (M5). */
int ccv_attention_supported(void) {
    static int supported = -1;
    if (supported < 0) {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        ccv_nnc_mfa_context_t *context = device ?
            ccv_nnc_init_mfa_context((mtl_device_t *)(__bridge void *)device) :
            nullptr;
        supported = context && ccv_nnc_mfa_context_supported(context) &&
                    ccv_nnc_mfa_has_neural_accelerators(context);
        if (context) ccv_nnc_deinit_mfa_context(context);
    }
    return supported;
}

int ccv_dense_attention_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                             const h3_gpu_tensor *query,
                             const h3_gpu_tensor *key,
                             const h3_gpu_tensor *value, uint32_t rows,
                             uint32_t heads, uint32_t head_dim, float scale,
                             int quantized, int *head_major_output) {
    int want_head_major_output = head_major_output && *head_major_output;
    if (head_major_output) *head_major_output = 0;
    id<MTLDevice> device = (__bridge id<MTLDevice>)h3_gpu_raw_device(gpu);
    if (!device) {
        h3_gpu_report_error(gpu, "ccv backend: no Metal device");
        return 0;
    }
    /* Read this before anything else touches it - same requirement as the
     * debug capture hook in h3_dit.c, and for the same reason (this
     * engine's default int8 QKV path leaves query/key/value head-major for
     * the immediately-following attention call to consume). */
    int head_major = h3_gpu_head_major_sdpa_inputs(gpu);

    void *raw_command_buffer = h3_gpu_raw_command_buffer(gpu);
    if (!raw_command_buffer) return 0; // error already set

    if (g_state.device_key != (__bridge void *)device) {
        if (g_state.context) ccv_nnc_deinit_mfa_context(g_state.context);
        g_state.context = ccv_nnc_init_mfa_context(
            (mtl_device_t *)(__bridge void *)device);
        g_state.device_key = (__bridge void *)device;
        g_state.q_f16 = g_state.k_f16 = g_state.v_f16 = g_state.out_f16 = nil;
        g_state.capacity_elements = 0;
    }
    if (!g_state.context ||
        !ccv_nnc_mfa_context_supported(g_state.context) ||
        !ccv_nnc_mfa_has_neural_accelerators(g_state.context)) {
        h3_gpu_report_error(gpu, "ccv backend: context unsupported or this "
                            "device lacks neural matrix accelerators");
        return 0;
    }

    /* Direct path: when Q/K/V arrive head-major ([heads, rows, dim] BF16,
     * the default int8 QKV path's layout) and the caller asked for
     * head-major output, hand them to ccv's int8 kernel as-is - BF16 I/O,
     * described as batch = heads with Hq = Hk = 1 - instead of casting and
     * reordering into the FP16 row-major scratch. */
    if (quantized && head_major && want_head_major_output) {
        ccv_nnc_mfa_attention_params_t params = {};
        params.data_type = MTL::DataTypeBFloat;
        params.R = rows; params.C = rows; params.Hq = 1; params.Hk = 1;
        params.D = head_dim; params.output_rows = rows;
        params.K_trans = 1; // same as the validated row-major path below
        params.alpha = scale;
        params.use_neural_accelerators = 1;
        params.use_quantized_attention = 1;
        params.batched = 1;
        params.batch_dims_q[0] = heads;
        auto batch = ccv_nnc_start_command_batch_from_command_buffer(
            (mtl_command_buffer_t *)raw_command_buffer, /*commit_on_finish=*/0);
        mtl_buffer_t *tensors[10] = { // 10 slots: see the note below
            (mtl_buffer_t *)h3_gpu_raw_buffer(query),
            (mtl_buffer_t *)h3_gpu_raw_buffer(key),
            (mtl_buffer_t *)h3_gpu_raw_buffer(value),
            (mtl_buffer_t *)h3_gpu_raw_buffer(output),
        };
        size_t offsets[10] = {};
        ccv_nnc_mfa_encode_attention(g_state.context, params, batch, tensors,
                                    offsets);
        ccv_nnc_finish_command_batch(batch);
        memlog_after_encode(device, rows, heads, head_dim, head_major, 1, 1);
        *head_major_output = 1;
        h3_gpu_set_head_major_sdpa_inputs(gpu, 0);
        h3_gpu_note_ccv_attention_dispatch(gpu, 1);
        return 1;
    }

    size_t count = (size_t)rows * heads * head_dim;
    if (!ensure_scratch(device, count)) {
        h3_gpu_report_error(gpu, "ccv backend: scratch buffer allocation "
                            "failed");
        return 0;
    }

    if (!h3_gpu_ccv_cast_bf16_to_f16(gpu, (__bridge void *)g_state.q_f16,
                                    query, rows, heads, head_dim,
                                    head_major) ||
        !h3_gpu_ccv_cast_bf16_to_f16(gpu, (__bridge void *)g_state.k_f16,
                                    key, rows, heads, head_dim,
                                    head_major) ||
        !h3_gpu_ccv_cast_bf16_to_f16(gpu, (__bridge void *)g_state.v_f16,
                                    value, rows, heads, head_dim,
                                    head_major))
        return 0; // h3_gpu_ccv_cast_bf16_to_f16 already set the error

    ccv_nnc_mfa_attention_params_t params = {};
    params.data_type = MTL::DataTypeHalf;
    params.R = rows; params.C = rows; params.Hq = heads; params.Hk = heads;
    params.D = head_dim; params.output_rows = rows;
    /* K_trans=1 matches the exact configuration validated against this
     * engine's real production SDPA output in tools/ccv_eval/ (52-62 dB
     * PSNR across three real blocks) - do not change without re-running
     * that validation, since this parameter's effect on the quantized NAX
     * kernel path specifically was not independently confirmed (flipping
     * it made no measurable difference in that same validation, which is
     * itself worth re-checking before relying on it either way). */
    params.K_trans = 1;
    params.alpha = scale;
    params.use_neural_accelerators = 1;
    params.use_quantized_attention = quantized ? 1 : 0;
    /* FP32 softmax/accumulator intermediates instead of FP16. Does not
     * un-quantize the int8 kernel's P/V, so only meaningful with
     * quantized=0. */
    const char *upcast = h3_option("H3_CCV_UPCAST");
    params.upcast = upcast && *upcast == '1';

    auto command_buffer = (mtl_command_buffer_t *)raw_command_buffer;
    auto batch = ccv_nnc_start_command_batch_from_command_buffer(
        command_buffer, /*commit_on_finish=*/0);
    /* ccv_nnc_mfa_encode_attention reads a fixed 10-slot tensor/offset
     * array internally (matching every call site in ccv's own bin/mfa
     * tools) - only the first 4 slots (Q, K, V, O) are meaningful for this
     * plain dense/no-mask/no-bias configuration, but passing a
     * shorter array is undefined behavior (a real SIGBUS was hit and
     * root-caused here before this comment was added: a 4-element array
     * reads past its end as soon as ccv's code touches slot 4+). */
    mtl_buffer_t *tensors[10] = {
        (mtl_buffer_t *)(__bridge void *)g_state.q_f16,
        (mtl_buffer_t *)(__bridge void *)g_state.k_f16,
        (mtl_buffer_t *)(__bridge void *)g_state.v_f16,
        (mtl_buffer_t *)(__bridge void *)g_state.out_f16,
    };
    size_t offsets[10] = {};
    ccv_nnc_mfa_encode_attention(g_state.context, params, batch, tensors,
                                offsets);
    ccv_nnc_finish_command_batch(batch);

    memlog_after_encode(device, rows, heads, head_dim, head_major, quantized,
                        0);

    if (!h3_gpu_ccv_cast_f16_to_bf16(gpu, output,
                                    (__bridge void *)g_state.out_f16,
                                    (uint32_t)count))
        return 0;

    h3_gpu_set_head_major_sdpa_inputs(gpu, 0);
    h3_gpu_note_ccv_attention_dispatch(gpu, 0);
    return 1;
}

/* Experimental: ccv's int8 Sol attention (NAInt8SolAttentionKernel) on the
 * FP16 row-major bridge. B64 key blocks, Q64 query groups, local radius 1
 * (the configuration measured in tools/ccv_eval and docs/plans/PI_H3_PLAN.ja.md);
 * rows [0, exact_rows) are outside the approximation interval, so text,
 * conditions and audio stay exact as queries and as keys. */
static int sol_attention(h3_gpu *gpu, h3_gpu_tensor *output,
                         const h3_gpu_tensor *query,
                         const h3_gpu_tensor *key,
                         const h3_gpu_tensor *value, uint32_t rows,
                         uint32_t heads, uint32_t head_dim, float scale,
                         uint32_t exact_rows, float tau,
                         const h3_gpu_sol_experiment *experiment,
                         int *head_major_output) {
    int want_head_major_output = head_major_output && *head_major_output;
    if (head_major_output) *head_major_output = 0;
    id<MTLDevice> device = (__bridge id<MTLDevice>)h3_gpu_raw_device(gpu);
    if (!device) {
        h3_gpu_report_error(gpu, "ccv Sol: no Metal device");
        return 0;
    }
    if (head_dim != 128 || exact_rows > rows) {
        h3_gpu_report_error(gpu, "ccv Sol: needs head_dim 128 and "
                            "exact_rows <= rows");
        return 0;
    }
    int head_major = h3_gpu_head_major_sdpa_inputs(gpu);
    void *raw_command_buffer = h3_gpu_raw_command_buffer(gpu);
    if (!raw_command_buffer) return 0;
    if (g_state.device_key != (__bridge void *)device) {
        if (g_state.context) ccv_nnc_deinit_mfa_context(g_state.context);
        g_state.context = ccv_nnc_init_mfa_context(
            (mtl_device_t *)(__bridge void *)device);
        g_state.device_key = (__bridge void *)device;
        g_state.q_f16 = g_state.k_f16 = g_state.v_f16 = g_state.out_f16 = nil;
        g_state.capacity_elements = 0;
        g_state.see_tiles = nil;
        if (g_state.see_counters_device != (__bridge void *)device) {
            g_state.see_counters = nil;
            g_state.see_counter_slots = g_state.see_counter_heads = 0;
        }
    }
    if (!g_state.context ||
        !ccv_nnc_mfa_context_supported(g_state.context) ||
        !ccv_nnc_mfa_has_neural_accelerators(g_state.context)) {
        h3_gpu_report_error(gpu, "ccv Sol: context unsupported or this "
                            "device lacks neural matrix accelerators");
        return 0;
    }
    ccv_nnc_mfa_sol_attention_params_t params = {};
    params.T = rows;
    params.block_size = 64; params.query_block_size = 64;
    params.approximation_start = exact_rows;
    params.approximation_end = rows;
    params.scale = scale; params.tau = tau;
    params.local_block_radius = 1;
    params.use_neural_accelerators = 1;
    /* Sol Direct: head-major BF16 Q/K/V ([heads, rows, 128], the int8 QKV
     * path's layout) described as N = heads, H = 1, which is exactly
     * [N, T, H, 128] with H = 1; every Sol stage works per (n, h), so the
     * result is the same as the row-major call, written head-major, BF16
     * in and out (ccv-sol-bf16-io.patch). No FP16 copies.
     * bf16_io = 2 (default) rounds loads and stores through FP16 inside the
     * kernels, as the FP16 bridge's casts did, so the output is the bridge's
     * bit for bit; H3_SOL_DIRECT_ROUNDING=rne gives single BF16 rounding. */
    if (head_major && want_head_major_output) {
        const char *rounding = h3_option("H3_SOL_DIRECT_ROUNDING");
        params.N = heads; params.H = 1;
        params.bf16_io = rounding && strcmp(rounding, "rne") == 0 ? 1 : 2;
        auto batch = ccv_nnc_start_command_batch_from_command_buffer(
            (mtl_command_buffer_t *)raw_command_buffer, /*commit_on_finish=*/0);
        mtl_buffer_t *tensors[10] = {
            (mtl_buffer_t *)h3_gpu_raw_buffer(query),
            (mtl_buffer_t *)h3_gpu_raw_buffer(key),
            (mtl_buffer_t *)h3_gpu_raw_buffer(value),
            (mtl_buffer_t *)h3_gpu_raw_buffer(output),
        };
        size_t offsets[10] = {};
        if (experiment) {
            ccv_nnc_mfa_sol_attention_experiment_t x = {};
            x.head_tau = experiment->head_tau;
            x.head_group = experiment->head_group;
            x.lambda = experiment->lambda;
            x.tau_min = experiment->tau_min;
            x.tau_max = experiment->tau_max;
            for (int g = 0; g < 3; g++) x.group_offset[g] = experiment->offset[g];
            x.force_exact_head = experiment->force_exact_head;
            x.debug_head = -1;
            if (experiment->tiles) {
                uint32_t blocks = (rows + 63) / 64;
                if (experiment->tile_count != blocks || !experiment->head_group) {
                    ccv_nnc_finish_command_batch(batch);
                    char message[128];
                    snprintf(message, sizeof(message), "ccv Sol experiment: "
                             "%u tiles for %u key blocks",
                             experiment->tile_count, blocks);
                    h3_gpu_report_error(gpu, message);
                    return 0;
                }
                if (!g_state.see_tiles)
                    g_state.see_tiles = [NSMutableDictionary dictionary];
                NSNumber *name = @(experiment->tile_key);
                id<MTLBuffer> tiles = g_state.see_tiles[name];
                size_t bytes = (size_t)blocks * sizeof(ccv_nnc_mfa_sol_tile_t);
                if (!tiles || tiles.length != bytes) {
                    tiles = [device newBufferWithBytes:experiment->tiles
                                                length:bytes
                                               options:MTLResourceStorageModeShared];
                    if (!tiles) {
                        ccv_nnc_finish_command_batch(batch);
                        h3_gpu_report_error(gpu, "ccv Sol experiment: tile "
                                            "buffer allocation failed");
                        return 0;
                    }
                    g_state.see_tiles[name] = tiles;
                }
                x.position_tiles = (mtl_buffer_t *)(__bridge void *)tiles;
            }
            if (experiment->counter_slot >= 0) {
                if (!g_state.see_counters ||
                    (uint32_t)experiment->counter_slot >= g_state.see_counter_slots ||
                    heads != g_state.see_counter_heads) {
                    ccv_nnc_finish_command_batch(batch);
                    char message[128];
                    snprintf(message, sizeof(message), "ccv Sol experiment: "
                             "counter slot %d not allocated",
                             experiment->counter_slot);
                    h3_gpu_report_error(gpu, message);
                    return 0;
                }
                x.counters = (mtl_buffer_t *)(__bridge void *)g_state.see_counters;
                x.counters_offset = (uint64_t)experiment->counter_slot * heads * 16;
            }
            ccv_nnc_mfa_encode_sol_attention_experiment(
                g_state.context, params, &x, batch, tensors, offsets);
        } else {
            ccv_nnc_mfa_encode_sol_attention(g_state.context, params, batch,
                                             tensors, offsets);
        }
        ccv_nnc_finish_command_batch(batch);
        memlog_after_encode(device, rows, heads, head_dim, head_major, 1, 1);
        *head_major_output = 1;
        h3_gpu_set_head_major_sdpa_inputs(gpu, 0);
        h3_gpu_note_ccv_attention_dispatch(gpu, 1);
        return 1;
    }
    if (experiment) {
        h3_gpu_report_error(gpu, "ccv Sol experiment: needs Sol Direct "
                            "(head-major inputs and output; not with "
                            "H3_SOL_BRIDGE)");
        return 0;
    }
    size_t count = (size_t)rows * heads * head_dim;
    if (!ensure_scratch(device, count)) {
        h3_gpu_report_error(gpu, "ccv Sol: scratch buffer allocation failed");
        return 0;
    }
    if (!h3_gpu_ccv_cast_bf16_to_f16(gpu, (__bridge void *)g_state.q_f16,
                                    query, rows, heads, head_dim,
                                    head_major) ||
        !h3_gpu_ccv_cast_bf16_to_f16(gpu, (__bridge void *)g_state.k_f16,
                                    key, rows, heads, head_dim,
                                    head_major) ||
        !h3_gpu_ccv_cast_bf16_to_f16(gpu, (__bridge void *)g_state.v_f16,
                                    value, rows, heads, head_dim,
                                    head_major))
        return 0;

    params.N = 1; params.H = heads;
    auto batch = ccv_nnc_start_command_batch_from_command_buffer(
        (mtl_command_buffer_t *)raw_command_buffer, /*commit_on_finish=*/0);
    mtl_buffer_t *tensors[10] = {
        (mtl_buffer_t *)(__bridge void *)g_state.q_f16,
        (mtl_buffer_t *)(__bridge void *)g_state.k_f16,
        (mtl_buffer_t *)(__bridge void *)g_state.v_f16,
        (mtl_buffer_t *)(__bridge void *)g_state.out_f16,
    };
    size_t offsets[10] = {};
    ccv_nnc_mfa_encode_sol_attention(g_state.context, params, batch, tensors,
                                     offsets);
    ccv_nnc_finish_command_batch(batch);
    memlog_after_encode(device, rows, heads, head_dim, head_major, 1, 0);
    if (!h3_gpu_ccv_cast_f16_to_bf16(gpu, output,
                                    (__bridge void *)g_state.out_f16,
                                    (uint32_t)count))
        return 0;
    h3_gpu_set_head_major_sdpa_inputs(gpu, 0);
    h3_gpu_note_ccv_attention_dispatch(gpu, 0);
    return 1;
}

int ccv_sol_attention_bf16(h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *query,
                           const h3_gpu_tensor *key,
                           const h3_gpu_tensor *value, uint32_t rows,
                           uint32_t heads, uint32_t head_dim, float scale,
                           uint32_t exact_rows, float tau,
                           int *head_major_output) {
    return sol_attention(gpu, output, query, key, value, rows, heads,
                         head_dim, scale, exact_rows, tau, nullptr,
                         head_major_output);
}

int ccv_sol_attention_experiment_bf16(
    h3_gpu *gpu, h3_gpu_tensor *output, const h3_gpu_tensor *query,
    const h3_gpu_tensor *key, const h3_gpu_tensor *value, uint32_t rows,
    uint32_t heads, uint32_t head_dim, float scale, uint32_t exact_rows,
    const h3_gpu_sol_experiment *experiment, int *head_major_output) {
    if (!experiment || !experiment->head_tau || heads > 1024) {
        if (head_major_output) *head_major_output = 0;
        h3_gpu_report_error(gpu, "ccv Sol experiment: no head taus");
        return 0;
    }
    return sol_attention(gpu, output, query, key, value, rows, heads,
                         head_dim, scale, exact_rows, experiment->head_tau[0],
                         experiment, head_major_output);
}

int ccv_sol_counters(h3_gpu *gpu, uint32_t slots, uint32_t heads,
                     uint32_t *out, int reset) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)h3_gpu_raw_device(gpu);
    if (reset) {
        g_state.see_counters = nil;
        g_state.see_counter_slots = g_state.see_counter_heads = 0;
        if (!slots) return 1;
        size_t bytes = (size_t)slots * heads * 16;
        id<MTLBuffer> buffer = device ? [device newBufferWithLength:bytes
            options:MTLResourceStorageModeShared] : nil;
        if (!buffer) {
            h3_gpu_report_error(gpu, "ccv Sol route counters: allocation "
                                "failed");
            return 0;
        }
        memset(buffer.contents, 0, bytes);
        g_state.see_counters = buffer;
        g_state.see_counters_device = (__bridge void *)device;
        g_state.see_counter_slots = slots;
        g_state.see_counter_heads = heads;
        return 1;
    }
    if (!g_state.see_counters || slots != g_state.see_counter_slots ||
        heads != g_state.see_counter_heads || !out) {
        h3_gpu_report_error(gpu, "ccv Sol route counters: none of that size");
        return 0;
    }
    memcpy(out, g_state.see_counters.contents, (size_t)slots * heads * 16);
    return 1;
}

void ccv_release_scratch(h3_gpu *gpu) {
    g_state.see_tiles = nil;
    if (!g_state.q_f16 && !g_state.context) return;
    id<MTLDevice> device = (__bridge id<MTLDevice>)h3_gpu_raw_device(gpu);
    size_t before = device ? [device currentAllocatedSize] : 0;
    g_state.q_f16 = g_state.k_f16 = g_state.v_f16 = g_state.out_f16 = nil;
    g_state.capacity_elements = 0;
    if (g_state.context) {
        /* request_scratch() dereferences the current buffer, so shrink it
         * back to the 64 KiB ccv's context starts with instead of dropping
         * it; the context and its compiled kernels stay. */
        auto *context = (ccv::nnc::mfa::context *)g_state.context;
        if (context->scratch && context->scratch->length() > 65536) {
            auto *small = context->device->newBuffer(65536, MTL::ResourceStorageModePrivate);
            if (small) context->scratch = NS::TransferPtr(small);
        }
    }
    if (memlog_enabled() && device)
        fprintf(stderr, "[ccv-mem] released scratch after DiT: device "
                "allocated %.3f -> %.3f GiB\n", gib(before),
                gib([device currentAllocatedSize]));
}

} // namespace

/* Not a constructor: a static archive only links in a member that resolves
 * some other object's undefined symbol, so a self-registering constructor
 * with nothing else in this translation unit referenced would be invisible
 * to the linker and silently dropped. Instead, this file is kept OUT of
 * libh3.a entirely and linked as a loose object file whenever CCV_DIR is
 * set (see Makefile, Package.swift) - a loose .o on the link line is
 * always included, so this runs unconditionally in that build. */
__attribute__((constructor))
static void h3_gpu_ccv_attention_register(void) {
    h3_gpu_register_ccv_dense_attention(&ccv_dense_attention_bf16);
    h3_gpu_register_ccv_sol_attention(&ccv_sol_attention_bf16);
    h3_gpu_register_ccv_sol_experiment(&ccv_sol_attention_experiment_bf16,
                                       &ccv_sol_counters);
    h3_gpu_register_ccv_release_scratch(&ccv_release_scratch);
    h3_gpu_register_ccv_attention_supported(&ccv_attention_supported);
}
