#include "backend/backend.h"

#if defined(__APPLE__) && defined(ENG_ENABLE_METAL)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace eng {

namespace {

const char* kMatvecSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Q8_0Block {
    half scale;
    char qs[32];
};

struct Q4_0Block {
    half scale;
    uchar qs[16];
};

struct Q4_KBlock {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

struct Q6_KBlock {
    uchar ql[128];
    uchar qh[64];
    char scales[16];
    half d;
};

static inline void get_scale_min_k4(int j,
                                    device const uchar* q,
                                    thread uchar& d,
                                    thread uchar& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

kernel void matvec_f32(
    device const float* w   [[buffer(0)]],
    device const float* x   [[buffer(1)]],
    device float* out       [[buffer(2)]],
    constant uint& cols     [[buffer(3)]],
    constant uint& n_rows   [[buffer(4)]],
    uint gid                [[thread_position_in_grid]])
{
    if (gid >= n_rows) {
        return;
    }
    device const float* row = w + ulong(gid) * ulong(cols);
    float acc = 0.0f;
    for (uint c = 0; c < cols; ++c) {
        acc = fma(row[c], x[c], acc);
    }
    out[gid] = acc;
}

kernel void matvec_q8_0(
    device const Q8_0Block* w [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* out         [[buffer(2)]],
    constant uint& cols       [[buffer(3)]],
    constant uint& n_rows     [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid >= n_rows) {
        return;
    }
    const ulong n_blocks = ulong(cols) / 32ul;
    device const Q8_0Block* row = w + ulong(gid) * n_blocks;
    float acc = 0.0f;
    for (ulong b = 0; b < n_blocks; ++b) {
        const float s = float(row[b].scale);
        device const char* qs = row[b].qs;
        device const float* xb = x + b * 32ul;
        float sum = 0.0f;
        for (uint j = 0; j < 32u; ++j) {
            sum = fma(float(qs[j]), xb[j], sum);
        }
        acc = fma(s, sum, acc);
    }
    out[gid] = acc;
}

kernel void matvec_q4_0(
    device const Q4_0Block* w [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* out         [[buffer(2)]],
    constant uint& cols       [[buffer(3)]],
    constant uint& n_rows     [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid >= n_rows) {
        return;
    }
    const ulong n_blocks = ulong(cols) / 32ul;
    device const Q4_0Block* row = w + ulong(gid) * n_blocks;
    float acc = 0.0f;
    for (ulong b = 0; b < n_blocks; ++b) {
        const float s = float(row[b].scale);
        device const uchar* qs = row[b].qs;
        device const float* xb = x + b * 32ul;
        float sum = 0.0f;
        for (uint j = 0; j < 16u; ++j) {
            const uchar q = qs[j];
            const float v0 = float(int(q & 0x0Fu) - 8);
            const float v1 = float(int(q >> 4) - 8);
            sum = fma(v0, xb[j], sum);
            sum = fma(v1, xb[j + 16u], sum);
        }
        acc = fma(s, sum, acc);
    }
    out[gid] = acc;
}

kernel void matvec_q4_k(
    device const Q4_KBlock* w [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* out         [[buffer(2)]],
    constant uint& cols       [[buffer(3)]],
    constant uint& n_rows     [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid >= n_rows) {
        return;
    }
    const ulong n_blocks = ulong(cols) / 256ul;
    device const Q4_KBlock* row = w + ulong(gid) * n_blocks;
    float acc = 0.0f;
    for (ulong b = 0; b < n_blocks; ++b) {
        const float d = float(row[b].d);
        const float dmin = float(row[b].dmin);
        device const uchar* q = row[b].qs;
        device const float* xb = x + b * 256ul;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uchar sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, row[b].scales, sc1, m1);
            get_scale_min_k4(is + 1, row[b].scales, sc2, m2);
            const float d1 = d * float(sc1);
            const float min1 = dmin * float(m1);
            const float d2 = d * float(sc2);
            const float min2 = dmin * float(m2);
            for (int l = 0; l < 32; ++l) {
                const float w0 = fma(d1, float(q[l] & 0x0Fu), -min1);
                const float w1 = fma(d2, float(q[l] >> 4),    -min2);
                acc = fma(w0, xb[j + l],      acc);
                acc = fma(w1, xb[j + 32 + l], acc);
            }
            q += 32;
            is += 2;
        }
    }
    out[gid] = acc;
}

kernel void matvec_q6_k(
    device const Q6_KBlock* w [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* out         [[buffer(2)]],
    constant uint& cols       [[buffer(3)]],
    constant uint& n_rows     [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid >= n_rows) {
        return;
    }
    const ulong n_blocks = ulong(cols) / 256ul;
    device const Q6_KBlock* row = w + ulong(gid) * n_blocks;
    float acc = 0.0f;
    for (ulong b = 0; b < n_blocks; ++b) {
        const float d = float(row[b].d);
        device const uchar* ql = row[b].ql;
        device const uchar* qh = row[b].qh;
        device const char* sc = row[b].scales;
        device const float* xb = x + b * 256ul;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = int((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 0x03u) << 4)) - 32;
                const int q2 = int((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 0x03u) << 4)) - 32;
                const int q3 = int((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 0x03u) << 4)) - 32;
                const int q4 = int((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 0x03u) << 4)) - 32;
                acc = fma(d * float(sc[is + 0]) * float(q1), xb[n + l +  0], acc);
                acc = fma(d * float(sc[is + 2]) * float(q2), xb[n + l + 32], acc);
                acc = fma(d * float(sc[is + 4]) * float(q3), xb[n + l + 64], acc);
                acc = fma(d * float(sc[is + 6]) * float(q4), xb[n + l + 96], acc);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    out[gid] = acc;
}

kernel void rms_norm(
    device const float* in   [[buffer(0)]],
    device const float* w    [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    constant float& eps      [[buffer(4)]],
    uint tid                 [[thread_position_in_threadgroup]],
    uint tg_size             [[threads_per_threadgroup]])
{
    if (n == 0u) {
        return;
    }
    threadgroup float partial[256];
    float local_sum = 0.0f;
    for (uint i = tid; i < n; i += tg_size) {
        const float v = in[i];
        local_sum = fma(v, v, local_sum);
    }
    partial[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_rms = rsqrt(partial[0] / float(n) + eps);
    for (uint i = tid; i < n; i += tg_size) {
        out[i] = in[i] * inv_rms * w[i];
    }
}

kernel void silu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= n) {
        return;
    }
    const float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}
)MSL";

inline const BackendOps* fallback_backend() {
    const BackendOps* neon = neon_backend();
    return neon ? neon : scalar_backend();
}

id<MTLComputePipelineState> compile_pipeline(id<MTLDevice> device,
                                             id<MTLLibrary> lib,
                                             NSString* name,
                                             NSError** error) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        return nil;
    }
    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:fn error:error];
#if !__has_feature(objc_arc)
    [fn release];
#endif
    return pipeline;
}

struct MetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> matvec_f32_pipeline = nil;
    id<MTLComputePipelineState> matvec_q8_0_pipeline = nil;
    id<MTLComputePipelineState> matvec_q4_0_pipeline = nil;
    id<MTLComputePipelineState> matvec_q4_k_pipeline = nil;
    id<MTLComputePipelineState> matvec_q6_k_pipeline = nil;
    id<MTLComputePipelineState> rms_norm_pipeline = nil;
    id<MTLComputePipelineState> silu_mul_pipeline = nil;
    std::once_flag init_once;
    std::mutex cache_mu;
    std::unordered_map<const void*, id<MTLBuffer>> weight_cache;
    std::mutex scratch_mu;
    id<MTLBuffer> x_buf = nil;
    id<MTLBuffer> out_buf = nil;

    ~MetalContext() {
#if !__has_feature(objc_arc)
        {
            std::lock_guard<std::mutex> lock(cache_mu);
            for (auto& kv : weight_cache) {
                [kv.second release];
            }
            weight_cache.clear();
        }
        {
            std::lock_guard<std::mutex> lock(scratch_mu);
            [x_buf release];
            [out_buf release];
            x_buf = nil;
            out_buf = nil;
        }
        [matvec_f32_pipeline release];
        [matvec_q8_0_pipeline release];
        [matvec_q4_0_pipeline release];
        [matvec_q4_k_pipeline release];
        [matvec_q6_k_pipeline release];
        [rms_norm_pipeline release];
        [silu_mul_pipeline release];
        [queue release];
        [device release];
#endif
    }

    id<MTLBuffer> get_or_create_weight_buffer(const void* ptr, size_t bytes) {
        if (!ptr || bytes == 0 || !device) {
            return nil;
        }
        std::lock_guard<std::mutex> lock(cache_mu);
        auto it = weight_cache.find(ptr);
        if (it != weight_cache.end() && it->second != nil && it->second.length >= bytes) {
            return it->second;
        }
        id<MTLBuffer> buf = [device newBufferWithBytes:ptr
                                                length:bytes
                                               options:MTLResourceStorageModeShared];
        if (!buf) {
            return nil;
        }
        if (it != weight_cache.end()) {
#if !__has_feature(objc_arc)
            [it->second release];
#endif
            it->second = buf;
        } else {
            weight_cache.emplace(ptr, buf);
        }
        return buf;
    }

    bool ensure_scratch_locked(size_t x_bytes, size_t out_bytes) {
        if (!device) {
            return false;
        }
        if (!x_buf || x_buf.length < x_bytes) {
            id<MTLBuffer> new_x = [device newBufferWithLength:x_bytes
                                                      options:MTLResourceStorageModeShared];
            if (!new_x) {
                return false;
            }
#if !__has_feature(objc_arc)
            [x_buf release];
#endif
            x_buf = new_x;
        }
        if (!out_buf || out_buf.length < out_bytes) {
            id<MTLBuffer> new_out = [device newBufferWithLength:out_bytes
                                                        options:MTLResourceStorageModeShared];
            if (!new_out) {
                return false;
            }
#if !__has_feature(objc_arc)
            [out_buf release];
#endif
            out_buf = new_out;
        }
        return true;
    }

    bool ensure_ready() {
        std::call_once(init_once, [this]() {
            @autoreleasepool {
                device = MTLCreateSystemDefaultDevice();
                if (!device) {
                    return;
                }
                queue = [device newCommandQueue];
                if (!queue) {
                    return;
                }
                NSString* src = [NSString stringWithUTF8String:kMatvecSource];
                NSError* error = nil;
                id<MTLLibrary> lib = [device newLibraryWithSource:src
                                                          options:nil
                                                            error:&error];
                if (!lib) {
                    return;
                }
                matvec_f32_pipeline =
                    compile_pipeline(device, lib, @"matvec_f32", &error);
                matvec_q8_0_pipeline =
                    compile_pipeline(device, lib, @"matvec_q8_0", &error);
                matvec_q4_0_pipeline =
                    compile_pipeline(device, lib, @"matvec_q4_0", &error);
                matvec_q4_k_pipeline =
                    compile_pipeline(device, lib, @"matvec_q4_k", &error);
                matvec_q6_k_pipeline =
                    compile_pipeline(device, lib, @"matvec_q6_k", &error);
                rms_norm_pipeline =
                    compile_pipeline(device, lib, @"rms_norm", &error);
                silu_mul_pipeline =
                    compile_pipeline(device, lib, @"silu_mul", &error);
#if !__has_feature(objc_arc)
                [lib release];
#endif
            }
        });
        return device != nil &&
               queue != nil &&
               matvec_f32_pipeline != nil &&
               matvec_q8_0_pipeline != nil &&
               matvec_q4_0_pipeline != nil &&
               matvec_q4_k_pipeline != nil &&
               matvec_q6_k_pipeline != nil &&
               rms_norm_pipeline != nil &&
               silu_mul_pipeline != nil;
    }

    id<MTLComputePipelineState> pipeline_for(TensorType type) const {
        switch (type) {
            case TensorType::F32:  return matvec_f32_pipeline;
            case TensorType::Q8_0: return matvec_q8_0_pipeline;
            case TensorType::Q4_0: return matvec_q4_0_pipeline;
            case TensorType::Q4_K: return matvec_q4_k_pipeline;
            case TensorType::Q6_K: return matvec_q6_k_pipeline;
            default:               return nil;
        }
    }
};

MetalContext& metal_context() {
    static MetalContext ctx;
    return ctx;
}

int metal_supported() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        const int ok = (dev != nil) ? 1 : 0;
#if !__has_feature(objc_arc)
        [dev release];
#endif
        return ok;
    }
}

void metal_matmul(const Tensor* w, const void* x, float* out, int row0, int row1) {
    if (!w || !x || !out || row1 <= row0) {
        return;
    }

    bool supported_type = false;
    uint64_t block_align = 1;
    switch (w->type) {
        case TensorType::F32:
            supported_type = true;
            block_align = 1;
            break;
        case TensorType::Q8_0:
        case TensorType::Q4_0:
            supported_type = true;
            block_align = 32;
            break;
        case TensorType::Q4_K:
        case TensorType::Q6_K:
            supported_type = true;
            block_align = 256;
            break;
        default:
            break;
    }
    if (!supported_type) {
        fallback_backend()->matmul(w, x, out, row0, row1);
        return;
    }

    const uint64_t row_count_u64 = static_cast<uint64_t>(row1 - row0);
    if (row0 < 0 ||
        w->cols == 0 ||
        (w->cols % block_align) != 0 ||
        w->cols > std::numeric_limits<uint32_t>::max() ||
        row_count_u64 > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(row1) > w->rows) {
        fallback_backend()->matmul(w, x, out, row0, row1);
        return;
    }

    const size_t row_bytes = tensor_row_bytes(w->type, w->cols);
    if (row_bytes == 0 ||
        w->rows > std::numeric_limits<size_t>::max() / row_bytes ||
        row_count_u64 > std::numeric_limits<size_t>::max() / row_bytes ||
        w->cols > std::numeric_limits<size_t>::max() / sizeof(float) ||
        row_count_u64 > std::numeric_limits<size_t>::max() / sizeof(float)) {
        fallback_backend()->matmul(w, x, out, row0, row1);
        return;
    }

    MetalContext& ctx = metal_context();
    if (!ctx.ensure_ready()) {
        fallback_backend()->matmul(w, x, out, row0, row1);
        return;
    }

    id<MTLComputePipelineState> pipeline = ctx.pipeline_for(w->type);
    if (!pipeline) {
        fallback_backend()->matmul(w, x, out, row0, row1);
        return;
    }

    const uint32_t cols = static_cast<uint32_t>(w->cols);
    const uint32_t row_count = static_cast<uint32_t>(row_count_u64);
    const size_t w_total_bytes = static_cast<size_t>(w->rows) * row_bytes;
    const size_t w_offset = static_cast<size_t>(row0) * row_bytes;
    const size_t x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(row_count) * sizeof(float);

    id<MTLBuffer> w_buf = ctx.get_or_create_weight_buffer(w->data, w_total_bytes);
    if (!w_buf) {
        fallback_backend()->matmul(w, x, out, row0, row1);
        return;
    }

    bool completed = false;
    {
        std::lock_guard<std::mutex> lock(ctx.scratch_mu);
        if (ctx.ensure_scratch_locked(x_bytes, out_bytes)) {
            std::memcpy(ctx.x_buf.contents, x, x_bytes);
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;

                if (cmd && enc) {
                    [enc setComputePipelineState:pipeline];
                    [enc setBuffer:w_buf offset:static_cast<NSUInteger>(w_offset) atIndex:0];
                    [enc setBuffer:ctx.x_buf offset:0 atIndex:1];
                    [enc setBuffer:ctx.out_buf offset:0 atIndex:2];
                    [enc setBytes:&cols length:sizeof(cols) atIndex:3];
                    [enc setBytes:&row_count length:sizeof(row_count) atIndex:4];

                    const NSUInteger max_tg = pipeline.maxTotalThreadsPerThreadgroup;
                    const NSUInteger tg_width = (max_tg < 64) ? max_tg : 64;
                    const MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(row_count), 1, 1);
                    const MTLSize tg_size = MTLSizeMake(
                        (static_cast<NSUInteger>(row_count) < tg_width)
                            ? static_cast<NSUInteger>(row_count)
                            : tg_width,
                        1, 1);
                    [enc dispatchThreads:grid_size threadsPerThreadgroup:tg_size];
                    [enc endEncoding];

                    [cmd commit];
                    [cmd waitUntilCompleted];

                    if (cmd.status == MTLCommandBufferStatusCompleted) {
                        std::memcpy(out + row0, ctx.out_buf.contents, out_bytes);
                        completed = true;
                    }
                }
            }
        }
    }

    if (!completed) {
        fallback_backend()->matmul(w, x, out, row0, row1);
    }
}

void metal_attention(const AttnArgs* a, int head0, int head1) {
    fallback_backend()->attention(a, head0, head1);
}

constexpr int kMetalElementwiseThreshold = 256;

bool pack_two_input_sizes(int n, size_t& vec_bytes, size_t& second_offset, size_t& x_bytes) {
    if (n <= 0 ||
        static_cast<uint64_t>(n) > std::numeric_limits<uint32_t>::max() ||
        static_cast<size_t>(n) > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return false;
    }
    vec_bytes = static_cast<size_t>(n) * sizeof(float);
    if (vec_bytes > std::numeric_limits<size_t>::max() - 255u) {
        return false;
    }
    second_offset = (vec_bytes + 255u) & ~static_cast<size_t>(255u);
    if (second_offset > std::numeric_limits<size_t>::max() - vec_bytes) {
        return false;
    }
    x_bytes = second_offset + vec_bytes;
    return true;
}

void metal_rms_norm(const float* in, const float* w, float eps, float* out, int n) {
    if (!in || !w || !out || n <= 0) {
        return;
    }
    if (n < kMetalElementwiseThreshold) {
        fallback_backend()->rms_norm(in, w, eps, out, n);
        return;
    }

    size_t vec_bytes = 0;
    size_t second_offset = 0;
    size_t x_bytes = 0;
    if (!pack_two_input_sizes(n, vec_bytes, second_offset, x_bytes)) {
        fallback_backend()->rms_norm(in, w, eps, out, n);
        return;
    }

    MetalContext& ctx = metal_context();
    if (!ctx.ensure_ready() || !ctx.rms_norm_pipeline) {
        fallback_backend()->rms_norm(in, w, eps, out, n);
        return;
    }

    const uint32_t count = static_cast<uint32_t>(n);
    bool completed = false;
    {
        std::lock_guard<std::mutex> lock(ctx.scratch_mu);
        if (ctx.ensure_scratch_locked(x_bytes, vec_bytes)) {
            uint8_t* x_ptr = static_cast<uint8_t*>(ctx.x_buf.contents);
            std::memcpy(x_ptr, in, vec_bytes);
            std::memcpy(x_ptr + second_offset, w, vec_bytes);
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;

                if (cmd && enc) {
                    [enc setComputePipelineState:ctx.rms_norm_pipeline];
                    [enc setBuffer:ctx.x_buf offset:0 atIndex:0];
                    [enc setBuffer:ctx.x_buf
                            offset:static_cast<NSUInteger>(second_offset)
                           atIndex:1];
                    [enc setBuffer:ctx.out_buf offset:0 atIndex:2];
                    [enc setBytes:&count length:sizeof(count) atIndex:3];
                    [enc setBytes:&eps length:sizeof(eps) atIndex:4];

                    const NSUInteger max_tg =
                        ctx.rms_norm_pipeline.maxTotalThreadsPerThreadgroup;
                    NSUInteger tg_width = 256;
                    while (tg_width > max_tg && tg_width > 1) {
                        tg_width >>= 1;
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg_width, 1, 1)];
                    [enc endEncoding];

                    [cmd commit];
                    [cmd waitUntilCompleted];

                    if (cmd.status == MTLCommandBufferStatusCompleted) {
                        std::memcpy(out, ctx.out_buf.contents, vec_bytes);
                        completed = true;
                    }
                }
            }
        }
    }

    if (!completed) {
        fallback_backend()->rms_norm(in, w, eps, out, n);
    }
}

void metal_rope(float* x, int n_heads, int head_dim, int pos,
                const float* freqs, bool neox_pairing) {
    fallback_backend()->rope(x, n_heads, head_dim, pos, freqs, neox_pairing);
}

void metal_silu_mul(const float* gate, const float* up, float* out, int n) {
    if (!gate || !up || !out || n <= 0) {
        return;
    }
    if (n < kMetalElementwiseThreshold) {
        fallback_backend()->silu_mul(gate, up, out, n);
        return;
    }

    size_t vec_bytes = 0;
    size_t second_offset = 0;
    size_t x_bytes = 0;
    if (!pack_two_input_sizes(n, vec_bytes, second_offset, x_bytes)) {
        fallback_backend()->silu_mul(gate, up, out, n);
        return;
    }

    MetalContext& ctx = metal_context();
    if (!ctx.ensure_ready() || !ctx.silu_mul_pipeline) {
        fallback_backend()->silu_mul(gate, up, out, n);
        return;
    }

    const uint32_t count = static_cast<uint32_t>(n);
    bool completed = false;
    {
        std::lock_guard<std::mutex> lock(ctx.scratch_mu);
        if (ctx.ensure_scratch_locked(x_bytes, vec_bytes)) {
            uint8_t* x_ptr = static_cast<uint8_t*>(ctx.x_buf.contents);
            std::memcpy(x_ptr, gate, vec_bytes);
            std::memcpy(x_ptr + second_offset, up, vec_bytes);
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;

                if (cmd && enc) {
                    [enc setComputePipelineState:ctx.silu_mul_pipeline];
                    [enc setBuffer:ctx.x_buf offset:0 atIndex:0];
                    [enc setBuffer:ctx.x_buf
                            offset:static_cast<NSUInteger>(second_offset)
                           atIndex:1];
                    [enc setBuffer:ctx.out_buf offset:0 atIndex:2];
                    [enc setBytes:&count length:sizeof(count) atIndex:3];

                    const NSUInteger max_tg =
                        ctx.silu_mul_pipeline.maxTotalThreadsPerThreadgroup;
                    const NSUInteger tg_width = (max_tg < 64) ? max_tg : 64;
                    const MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(count), 1, 1);
                    const MTLSize tg_size = MTLSizeMake(
                        (static_cast<NSUInteger>(count) < tg_width)
                            ? static_cast<NSUInteger>(count)
                            : tg_width,
                        1, 1);
                    [enc dispatchThreads:grid_size threadsPerThreadgroup:tg_size];
                    [enc endEncoding];

                    [cmd commit];
                    [cmd waitUntilCompleted];

                    if (cmd.status == MTLCommandBufferStatusCompleted) {
                        std::memcpy(out, ctx.out_buf.contents, vec_bytes);
                        completed = true;
                    }
                }
            }
        }
    }

    if (!completed) {
        fallback_backend()->silu_mul(gate, up, out, n);
    }
}

void metal_quantize_q8(const float* x, Q8Act* out, uint64_t cols) {
    const BackendOps* fb = fallback_backend();
    if (fb->quantize_q8) {
        fb->quantize_q8(x, out, cols);
    }
}

void metal_matmul_q8(const Tensor* w, const Q8Act* x, float* out, int row0, int row1) {
    const BackendOps* fb = fallback_backend();
    if (fb->matmul_q8) {
        fb->matmul_q8(w, x, out, row0, row1);
    }
}

} // namespace

const BackendOps* metal_backend() {
    static const BackendOps ops = {
        "metal",
        metal_supported,
        metal_matmul,
        metal_attention,
        metal_rms_norm,
        metal_rope,
        metal_silu_mul,
        metal_quantize_q8,
        metal_matmul_q8,
    };
    return &ops;
}

} // namespace eng

#else

namespace eng {

const BackendOps* metal_backend() {
    return nullptr;
}

} // namespace eng

#endif // defined(__APPLE__) && defined(ENG_ENABLE_METAL)
