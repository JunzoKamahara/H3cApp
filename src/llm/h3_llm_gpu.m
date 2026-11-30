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

typedef struct {
    uint32_t rows, past, query_heads, kv_heads, head_dim;
    float scale;
} llm_gqa_args;

struct h3_llm_kernels {
    void *pipeline; /* id<MTLComputePipelineState>, retained */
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
        id<MTLLibrary> library = [gpu.device newLibraryWithSource:kSource
                                                           options:nil
                                                             error:&problem];
        id<MTLFunction> function = [library newFunctionWithName:
                                    @"h3_llm_gqa_cached_bf16"];
        id<MTLComputePipelineState> pipeline = function ?
            [gpu.device newComputePipelineStateWithFunction:function
                                                      error:&problem] : nil;
        if (!pipeline) {
            fail(error, error_size, [NSString stringWithFormat:
                 @"cannot build the LLM attention kernel: %@",
                 problem ? problem.localizedDescription : @"unknown error"]);
            return NULL;
        }
        h3_llm_kernels *kernels = calloc(1, sizeof(*kernels));
        if (!kernels) return NULL;
        kernels->pipeline = (void *)CFBridgingRetain(pipeline);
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
