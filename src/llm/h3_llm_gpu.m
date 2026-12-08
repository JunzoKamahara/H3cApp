#include "h3_llm_gpu.h"
#include "h3_gpu_private.h"

/* h3_gqa_causal_bf16 (src/gpu/h3_shaders_blocks.metal) with the keys and values
 * read from a cache and the query rows offset by `past`: the same scaled
 * query, the same reductions in the same order, the same rounding. */
static NSString *const kSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"inline float llm_bf16_to_f32(ushort value) { return as_type<float>(uint(value) << 16); }\n"
"inline ushort llm_f32_to_bf16(float value) {\n"
"    uint bits = as_type<uint>(value);\n"
"    bits += 0x7fffu + ((bits >> 16) & 1u);\n"
"    return ushort(bits >> 16);\n"
"}\n"
"struct llm_gqa_args { uint rows, past, query_heads, kv_heads, head_dim; float scale; };\n"
"kernel void h3_llm_gqa_cached_bf16(\n"
"        device const ushort *query [[buffer(0)]],\n"
"        device const ushort *key [[buffer(1)]],\n"
"        device const ushort *value [[buffer(2)]],\n"
"        device ushort *output [[buffer(3)]],\n"
"        constant llm_gqa_args &args [[buffer(4)]],\n"
"        threadgroup float *scores [[threadgroup(0)]],\n"
"        uint3 group [[threadgroup_position_in_grid]],\n"
"        uint3 thread_position [[thread_position_in_threadgroup]],\n"
"        uint3 threadgroup_size [[threads_per_threadgroup]]) {\n"
"    uint tid = thread_position.x;\n"
"    uint threads = threadgroup_size.x;\n"
"    uint query_row = group.x;\n"
"    uint query_head = group.y;\n"
"    if (query_row >= args.rows || query_head >= args.query_heads) return;\n"
"    uint kv_head = query_head / (args.query_heads / args.kv_heads);\n"
"    uint q_base = (query_row * args.query_heads + query_head) * args.head_dim;\n"
"    uint key_count = args.past + query_row + 1;\n"
"    threadgroup float reductions[128];\n"
"    threadgroup float shared_query[128];\n"
"    for (uint d = tid; d < args.head_dim; d += threads)\n"
"        shared_query[d] = llm_bf16_to_f32(llm_f32_to_bf16(\n"
"            llm_bf16_to_f32(query[q_base + d]) * args.scale));\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float local_max = -INFINITY;\n"
"    for (uint key_row = tid; key_row < key_count; key_row += threads) {\n"
"        uint k_base = (key_row * args.kv_heads + kv_head) * args.head_dim;\n"
"        float dot = 0.0f;\n"
"        for (uint d = 0; d < args.head_dim; d++)\n"
"            dot = fma(shared_query[d], llm_bf16_to_f32(key[k_base + d]), dot);\n"
"        scores[key_row] = dot;\n"
"        local_max = max(local_max, dot);\n"
"    }\n"
"    reductions[tid] = local_max;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint stride = threads / 2; stride; stride >>= 1) {\n"
"        if (tid < stride) reductions[tid] = max(reductions[tid], reductions[tid + stride]);\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    float maximum = reductions[0];\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float local_sum = 0.0f;\n"
"    for (uint key_row = tid; key_row < key_count; key_row += threads) {\n"
"        float probability = exp(scores[key_row] - maximum);\n"
"        scores[key_row] = probability;\n"
"        local_sum += probability;\n"
"    }\n"
"    reductions[tid] = local_sum;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint stride = threads / 2; stride; stride >>= 1) {\n"
"        if (tid < stride) reductions[tid] += reductions[tid + stride];\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    float inverse_sum = 1.0f / reductions[0];\n"
"    for (uint d = tid; d < args.head_dim; d += threads) {\n"
"        float sum = 0.0f;\n"
"        for (uint key_row = 0; key_row < key_count; key_row++) {\n"
"            uint v_index = (key_row * args.kv_heads + kv_head) * args.head_dim + d;\n"
"            sum = fma(scores[key_row] * inverse_sum, llm_bf16_to_f32(value[v_index]), sum);\n"
"        }\n"
"        output[q_base + d] = llm_f32_to_bf16(sum);\n"
"    }\n"
"}\n";

static NSString *const kSourceRows = @
"/* A few rows (decode: one) times a BF16 weight [output, input]: one SIMD\n"
" * group per output column, the lanes reading the weight row in order, F32\n"
" * sums, rounded to BF16 once. Up to 8 rows share each weight read. */\n"
"struct llm_rows_args { uint rows, input_dim, output_dim; };\n"
"kernel void h3_llm_linear_rows_bf16(\n"
"        device const ushort *input [[buffer(0)]],\n"
"        device const ushort *weight [[buffer(1)]],\n"
"        device ushort *output [[buffer(2)]],\n"
"        constant llm_rows_args &args [[buffer(3)]],\n"
"        uint group [[threadgroup_position_in_grid]],\n"
"        uint simd [[simdgroup_index_in_threadgroup]],\n"
"        uint simds [[simdgroups_per_threadgroup]],\n"
"        uint lane [[thread_index_in_simdgroup]]) {\n"
"    uint column = group * simds + simd;\n"
"    if (column >= args.output_dim) return;\n"
"    device const ushort4 *w = (device const ushort4 *)(weight + (ulong)column * args.input_dim);\n"
"    uint quads = args.input_dim / 4;\n"
"    float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};\n"
"    uint q = lane;\n"
"    for (; q + 96 < quads; q += 128) {\n"
"        float4 w0 = as_type<float4>(uint4(w[q]) << 16);\n"
"        float4 w1 = as_type<float4>(uint4(w[q + 32]) << 16);\n"
"        float4 w2 = as_type<float4>(uint4(w[q + 64]) << 16);\n"
"        float4 w3 = as_type<float4>(uint4(w[q + 96]) << 16);\n"
"        for (uint r = 0; r < args.rows; r++) {\n"
"            device const ushort4 *x = (device const ushort4 *)(input + (ulong)r * args.input_dim);\n"
"            sums[r] += dot(w0, as_type<float4>(uint4(x[q]) << 16)) +\n"
"                       dot(w1, as_type<float4>(uint4(x[q + 32]) << 16)) +\n"
"                       dot(w2, as_type<float4>(uint4(x[q + 64]) << 16)) +\n"
"                       dot(w3, as_type<float4>(uint4(x[q + 96]) << 16));\n"
"        }\n"
"    }\n"
"    for (; q < quads; q += 32) {\n"
"        float4 wv = as_type<float4>(uint4(w[q]) << 16);\n"
"        for (uint r = 0; r < args.rows; r++) {\n"
"            device const ushort4 *x = (device const ushort4 *)(input + (ulong)r * args.input_dim);\n"
"            sums[r] += dot(wv, as_type<float4>(uint4(x[q]) << 16));\n"
"        }\n"
"    }\n"
"    for (uint r = 0; r < args.rows; r++) {\n"
"        float total = simd_sum(sums[r]);\n"
"        if (lane == 0) output[(ulong)r * args.output_dim + column] = llm_f32_to_bf16(total);\n"
"    }\n"
"}\n";

/* Decode attention (one query row) split over key blocks, so a long context
 * keeps every GPU core busy: each threadgroup scores one block of keys for
 * one query head (a SIMD group per key, the lanes over the head's 128
 * values) and leaves its maximum, sum and weighted values; the second kernel
 * combines the blocks per head. The query is scaled and rounded as in the
 * other kernels; the sums run in another order. */
static NSString *const kSourceDecode = @
"struct llm_split_args { uint keys, query_heads, kv_heads, block, blocks; float scale; };\n"
"kernel void h3_llm_decode_partial(\n"
"        device const ushort *query [[buffer(0)]],\n"
"        device const ushort *key [[buffer(1)]],\n"
"        device const ushort *value [[buffer(2)]],\n"
"        device float *partial [[buffer(3)]],\n"
"        constant llm_split_args &args [[buffer(4)]],\n"
"        threadgroup float *scores [[threadgroup(0)]],\n"
"        uint2 group [[threadgroup_position_in_grid]],\n"
"        uint tid [[thread_index_in_threadgroup]],\n"
"        uint simd [[simdgroup_index_in_threadgroup]],\n"
"        uint lane [[thread_index_in_simdgroup]]) {\n"
"    uint block = group.x, head = group.y;\n"
"    uint kv = head / (args.query_heads / args.kv_heads);\n"
"    uint start = block * args.block;\n"
"    uint count = min(args.block, args.keys - start);\n"
"    threadgroup float4 q4[32];\n"
"    threadgroup float reduce[4];\n"
"    if (tid < 32) {\n"
"        ushort4 raw = ((device const ushort4 *)(query + head * 128))[tid];\n"
"        float4 v = as_type<float4>(uint4(raw) << 16) * args.scale;\n"
"        q4[tid] = float4(llm_bf16_to_f32(llm_f32_to_bf16(v.x)), llm_bf16_to_f32(llm_f32_to_bf16(v.y)),\n"
"                         llm_bf16_to_f32(llm_f32_to_bf16(v.z)), llm_bf16_to_f32(llm_f32_to_bf16(v.w)));\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint i = simd; i < count; i += 4) {\n"
"        device const ushort4 *k4 = (device const ushort4 *)(key + ((ulong)(start + i) * args.kv_heads + kv) * 128);\n"
"        float s = simd_sum(dot(q4[lane], as_type<float4>(uint4(k4[lane]) << 16)));\n"
"        if (lane == 0) scores[i] = s;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float m = -INFINITY;\n"
"    for (uint i = tid; i < count; i += 128) m = max(m, scores[i]);\n"
"    m = simd_max(m);\n"
"    if (lane == 0) reduce[simd] = m;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float maximum = max(max(reduce[0], reduce[1]), max(reduce[2], reduce[3]));\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float sum = 0.0f;\n"
"    for (uint i = tid; i < count; i += 128) { float p = exp(scores[i] - maximum); scores[i] = p; sum += p; }\n"
"    sum = simd_sum(sum);\n"
"    if (lane == 0) reduce[simd] = sum;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float total = reduce[0] + reduce[1] + reduce[2] + reduce[3];\n"
"    float acc = 0.0f;\n"
"    for (uint i = 0; i < count; i++)\n"
"        acc = fma(scores[i], llm_bf16_to_f32(value[((ulong)(start + i) * args.kv_heads + kv) * 128 + tid]), acc);\n"
"    device float *out = partial + ((ulong)head * args.blocks + block) * 130;\n"
"    out[tid] = acc;\n"
"    if (tid == 0) { out[128] = maximum; out[129] = total; }\n"
"}\n"
"kernel void h3_llm_decode_combine(\n"
"        device const float *partial [[buffer(0)]],\n"
"        device ushort *output [[buffer(1)]],\n"
"        constant llm_split_args &args [[buffer(2)]],\n"
"        uint head [[threadgroup_position_in_grid]],\n"
"        uint tid [[thread_index_in_threadgroup]]) {\n"
"    device const float *rows = partial + (ulong)head * args.blocks * 130;\n"
"    float maximum = -INFINITY;\n"
"    for (uint b = 0; b < args.blocks; b++) maximum = max(maximum, rows[b * 130 + 128]);\n"
"    float total = 0.0f, acc = 0.0f;\n"
"    for (uint b = 0; b < args.blocks; b++) {\n"
"        float weight = exp(rows[b * 130 + 128] - maximum);\n"
"        total = fma(rows[b * 130 + 129], weight, total);\n"
"        acc = fma(rows[b * 130 + tid], weight, acc);\n"
"    }\n"
"    output[head * 128 + tid] = llm_f32_to_bf16(acc / total);\n"
"}\n";

typedef struct {
    uint32_t rows, past, query_heads, kv_heads, head_dim;
    float scale;
} llm_gqa_args;

typedef struct { uint32_t rows, input_dim, output_dim; } llm_rows_args;

struct h3_llm_kernels {
    void *pipeline; /* id<MTLComputePipelineState>, retained */
    void *rows_pipeline;
    void *partial_pipeline, *combine_pipeline;
    uint32_t max_context;
};

static void fail(char *error, size_t error_size, NSString *message) {
    if (error && error_size)
        snprintf(error, error_size, "%s", message.UTF8String ? message.UTF8String : "GPU error");
}

h3_llm_kernels *h3_llm_kernels_create(h3_gpu *opaque, char *error,
                                      size_t error_size) {
    H3GPU *gpu = GPU(opaque);
    @autoreleasepool {
        NSError *problem = nil;
        id<MTLLibrary> library = [gpu.device newLibraryWithSource:[[kSource stringByAppendingString:kSourceRows] stringByAppendingString:kSourceDecode]
                                                           options:nil
                                                             error:&problem];
        id<MTLFunction> function = [library newFunctionWithName:
                                    @"h3_llm_gqa_cached_bf16"];
        id<MTLComputePipelineState> pipeline = function ?
            [gpu.device newComputePipelineStateWithFunction:function
                                                      error:&problem] : nil;
        id<MTLFunction> rows_function = [library newFunctionWithName:
                                         @"h3_llm_linear_rows_bf16"];
        id<MTLComputePipelineState> rows_pipeline = pipeline && rows_function ?
            [gpu.device newComputePipelineStateWithFunction:rows_function
                                                      error:&problem] : nil;
        id<MTLFunction> partial_function = [library newFunctionWithName:@"h3_llm_decode_partial"];
        id<MTLFunction> combine_function = [library newFunctionWithName:@"h3_llm_decode_combine"];
        id<MTLComputePipelineState> partial_pipeline = rows_pipeline && partial_function ?
            [gpu.device newComputePipelineStateWithFunction:partial_function error:&problem] : nil;
        id<MTLComputePipelineState> combine_pipeline = partial_pipeline && combine_function ?
            [gpu.device newComputePipelineStateWithFunction:combine_function error:&problem] : nil;
        if (!pipeline || !rows_pipeline || !combine_pipeline ||
            partial_pipeline.maxTotalThreadsPerThreadgroup < 128 ||
            combine_pipeline.maxTotalThreadsPerThreadgroup < 128) {
            fail(error, error_size, [NSString stringWithFormat:
                 @"cannot build the LLM attention kernel: %@",
                 problem ? problem.localizedDescription : @"unknown error"]);
            return NULL;
        }
        h3_llm_kernels *kernels = calloc(1, sizeof(*kernels));
        if (!kernels) return NULL;
        kernels->pipeline = (void *)CFBridgingRetain(pipeline);
        kernels->rows_pipeline = (void *)CFBridgingRetain(rows_pipeline);
        kernels->partial_pipeline = (void *)CFBridgingRetain(partial_pipeline);
        kernels->combine_pipeline = (void *)CFBridgingRetain(combine_pipeline);
        NSUInteger room = gpu.device.maxThreadgroupMemoryLength;
        NSUInteger fixed = pipeline.staticThreadgroupMemoryLength;
        kernels->max_context = room > fixed ?
            (uint32_t)((room - fixed) / sizeof(float)) : 0;
        return kernels;
    }
}

void h3_llm_kernels_free(h3_llm_kernels *kernels) {
    if (!kernels) return;
    if (kernels->pipeline) CFRelease(kernels->pipeline);
    if (kernels->rows_pipeline) CFRelease(kernels->rows_pipeline);
    if (kernels->partial_pipeline) CFRelease(kernels->partial_pipeline);
    if (kernels->combine_pipeline) CFRelease(kernels->combine_pipeline);
    free(kernels);
}

uint32_t h3_llm_max_context(const h3_llm_kernels *kernels) {
    return kernels ? kernels->max_context : 0;
}

int h3_llm_gqa_cached_bf16(h3_llm_kernels *kernels, h3_gpu *opaque,
                           h3_gpu_tensor *output, const h3_gpu_tensor *query,
                           const h3_gpu_tensor *key_cache,
                           const h3_gpu_tensor *value_cache,
                           uint32_t rows, uint32_t past,
                           uint32_t query_heads, uint32_t kv_heads,
                           uint32_t head_dim, float scale) {
    H3GPU *gpu = GPU(opaque);
    size_t query_count = (size_t)rows * query_heads * head_dim;
    size_t kv_count = (size_t)(past + rows) * kv_heads * head_dim;
    if (!kernels || !rows || !query_heads || !kv_heads || !head_dim ||
        query_heads % kv_heads || head_dim > 128 ||
        past + rows > kernels->max_context ||
        !h3_gpu_require_bf16(gpu, query, query_count, @"LLM GQA query") ||
        !h3_gpu_require_bf16(gpu, output, query_count, @"LLM GQA output") ||
        TENSOR(key_cache).dtype != H3_GPU_BF16 ||
        TENSOR(value_cache).dtype != H3_GPU_BF16 ||
        TENSOR(key_cache).elements < kv_count ||
        TENSOR(value_cache).elements < kv_count ||
        !h3_gpu_require_command(gpu)) {
        if (!gpu.lastError.length)
            h3_gpu_set_error(gpu, @"invalid LLM attention arguments");
        return 0;
    }
    id<MTLComputePipelineState> pipeline =
        (__bridge id<MTLComputePipelineState>)kernels->pipeline;
    NSUInteger maximum_threads = MIN((NSUInteger)128,
                                     pipeline.maxTotalThreadsPerThreadgroup);
    NSUInteger threads = 1;
    while (threads * 2 <= maximum_threads) threads *= 2;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(key_cache).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(value_cache).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:3];
        llm_gqa_args args = {rows, past, query_heads, kv_heads, head_dim, scale};
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        NSUInteger score_bytes = (NSUInteger)(past + rows) * sizeof(float);
        score_bytes = (score_bytes + 15) & ~(NSUInteger)15;
        [encoder setThreadgroupMemoryLength:score_bytes atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(rows, query_heads, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_llm_linear_rows_bf16(h3_llm_kernels *kernels, h3_gpu *opaque,
                            h3_gpu_tensor *output, const h3_gpu_tensor *input,
                            const h3_gpu_tensor *weight, uint32_t rows,
                            uint32_t input_dim, uint32_t output_dim) {
    H3GPU *gpu = GPU(opaque);
    if (!kernels || !rows || rows > H3_LLM_ROWS_MAX || input_dim % 4 ||
        !h3_gpu_require_bf16(gpu, input, (size_t)rows * input_dim, @"LLM rows input") ||
        !h3_gpu_require_bf16(gpu, weight, (size_t)input_dim * output_dim, @"LLM rows weight") ||
        !h3_gpu_require_bf16(gpu, output, (size_t)rows * output_dim, @"LLM rows output") ||
        !h3_gpu_require_command(gpu)) {
        if (!gpu.lastError.length)
            h3_gpu_set_error(gpu, @"invalid LLM linear arguments");
        return 0;
    }
    id<MTLComputePipelineState> pipeline =
        (__bridge id<MTLComputePipelineState>)kernels->rows_pipeline;
    NSUInteger simds = MIN((NSUInteger)8, pipeline.maxTotalThreadsPerThreadgroup / 32);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:TENSOR(input).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(weight).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:2];
        llm_rows_args args = {rows, input_dim, output_dim};
        [encoder setBytes:&args length:sizeof(args) atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake((output_dim + simds - 1) / simds, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(simds * 32, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches++;
    gpu.stats = stats;
    return 1;
}

int h3_llm_decode_attention_bf16(h3_llm_kernels *kernels, h3_gpu *opaque,
                                 h3_gpu_tensor *output, const h3_gpu_tensor *query,
                                 const h3_gpu_tensor *key_cache,
                                 const h3_gpu_tensor *value_cache,
                                 h3_gpu_tensor *scratch, uint32_t keys,
                                 uint32_t query_heads, uint32_t kv_heads,
                                 float scale) {
    H3GPU *gpu = GPU(opaque);
    uint32_t blocks = (keys + H3_LLM_DECODE_BLOCK - 1) / H3_LLM_DECODE_BLOCK;
    size_t kv_count = (size_t)keys * kv_heads * 128;
    if (!kernels || !keys || !kv_heads || query_heads % kv_heads ||
        !h3_gpu_require_bf16(gpu, query, (size_t)query_heads * 128, @"LLM decode query") ||
        !h3_gpu_require_bf16(gpu, output, (size_t)query_heads * 128, @"LLM decode output") ||
        TENSOR(key_cache).elements < kv_count || TENSOR(value_cache).elements < kv_count ||
        TENSOR(scratch).dtype != H3_GPU_F32 ||
        TENSOR(scratch).elements < (size_t)query_heads * blocks * 130 ||
        !h3_gpu_require_command(gpu)) {
        if (!gpu.lastError.length)
            h3_gpu_set_error(gpu, @"invalid LLM decode attention arguments");
        return 0;
    }
    struct { uint32_t keys, query_heads, kv_heads, block, blocks; float scale; } args =
        {keys, query_heads, kv_heads, H3_LLM_DECODE_BLOCK, blocks, scale};
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [gpu.command computeCommandEncoder];
        [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)kernels->partial_pipeline];
        [encoder setBuffer:TENSOR(query).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(key_cache).buffer offset:0 atIndex:1];
        [encoder setBuffer:TENSOR(value_cache).buffer offset:0 atIndex:2];
        [encoder setBuffer:TENSOR(scratch).buffer offset:0 atIndex:3];
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        [encoder setThreadgroupMemoryLength:H3_LLM_DECODE_BLOCK * sizeof(float) atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(blocks, query_heads, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)kernels->combine_pipeline];
        [encoder setBuffer:TENSOR(scratch).buffer offset:0 atIndex:0];
        [encoder setBuffer:TENSOR(output).buffer offset:0 atIndex:1];
        [encoder setBytes:&args length:sizeof(args) atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(query_heads, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder endEncoding];
    }
    h3_gpu_stats stats = gpu.stats;
    stats.direct_dispatches += 2;
    gpu.stats = stats;
    return 1;
}
