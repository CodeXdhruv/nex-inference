#include "backend/backend.h"

#if defined(__APPLE__) && defined(ENG_ENABLE_METAL)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>

namespace eng {

namespace {

const char* kMatvecF32Source = R"MSL(
#include <metal_stdlib>
using namespace metal;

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
)MSL";

inline const BackendOps* fallback_backend() {
    const BackendOps* neon = neon_backend();
    return neon ? neon : scalar_backend();
}

struct MetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> matvec_f32_pipeline = nil;
    std::once_flag init_once;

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
                NSString* src = [NSString stringWithUTF8String:kMatvecF32Source];
                NSError* error = nil;
                id<MTLLibrary> lib = [device newLibraryWithSource:src
                                                          options:nil
                                                            error:&error];
                if (!lib) {
                    return;
                }
                id<MTLFunction> fn = [lib newFunctionWithName:@"matvec_f32"];
                if (!fn) {
#if !__has_feature(objc_arc)
                    [lib release];
#endif
                    return;
                }
                matvec_f32_pipeline = [device newComputePipelineStateWithFunction:fn
                                                                            error:&error];
#if !__has_feature(objc_arc)
                [fn release];
                [lib release];
#endif
            }
        });
        return device != nil && queue != nil && matvec_f32_pipeline != nil;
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
    if (w->type != TensorType::F32) {
        fallback_backend()->matmul(w, x, out, row0, row1);
        return;
    }

    const uint64_t n_rows_u64 = static_cast<uint64_t>(row1 - row0);
    if (w->cols == 0 ||
        w->cols > std::numeric_limits<uint32_t>::max() ||
        n_rows_u64 > std::numeric_limits<uint32_t>::max()) {
        fallback_backend()->matmul(w, x, out, row0, row1);
        return;
    }

    MetalContext& ctx = metal_context();
    if (!ctx.ensure_ready()) {
        fallback_backend()->matmul(w, x, out, row0, row1);
        return;
    }

    const uint32_t cols = static_cast<uint32_t>(w->cols);
    const uint32_t n_rows = static_cast<uint32_t>(n_rows_u64);
    const size_t row_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(n_rows) * row_bytes;
    const size_t x_bytes = row_bytes;
    const size_t out_bytes = static_cast<size_t>(n_rows) * sizeof(float);

    const uint8_t* w_src = static_cast<const uint8_t*>(w->data) +
                           static_cast<size_t>(row0) * row_bytes;

    bool completed = false;
    @autoreleasepool {
        id<MTLBuffer> w_buf = [ctx.device newBufferWithBytes:w_src
                                                      length:w_bytes
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> x_buf = [ctx.device newBufferWithBytes:x
                                                      length:x_bytes
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_buf = [ctx.device newBufferWithLength:out_bytes
                                                        options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;

        if (w_buf && x_buf && out_buf && cmd && enc) {
            [enc setComputePipelineState:ctx.matvec_f32_pipeline];
            [enc setBuffer:w_buf offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:0 atIndex:1];
            [enc setBuffer:out_buf offset:0 atIndex:2];
            [enc setBytes:&cols length:sizeof(cols) atIndex:3];
            [enc setBytes:&n_rows length:sizeof(n_rows) atIndex:4];

            const NSUInteger max_tg = ctx.matvec_f32_pipeline.maxTotalThreadsPerThreadgroup;
            const NSUInteger tg_width = (max_tg < 64) ? max_tg : 64;
            const MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows), 1, 1);
            const MTLSize tg_size = MTLSizeMake(
                (static_cast<NSUInteger>(n_rows) < tg_width)
                    ? static_cast<NSUInteger>(n_rows)
                    : tg_width,
                1, 1);
            [enc dispatchThreads:grid_size threadsPerThreadgroup:tg_size];
            [enc endEncoding];

            [cmd commit];
            [cmd waitUntilCompleted];

            if (cmd.status == MTLCommandBufferStatusCompleted) {
                std::memcpy(out + row0, out_buf.contents, out_bytes);
                completed = true;
            }
        }

#if !__has_feature(objc_arc)
        [w_buf release];
        [x_buf release];
        [out_buf release];
#endif
    }

    if (!completed) {
        fallback_backend()->matmul(w, x, out, row0, row1);
    }
}

void metal_attention(const AttnArgs* a, int head0, int head1) {
    fallback_backend()->attention(a, head0, head1);
}

void metal_rms_norm(const float* in, const float* w, float eps, float* out, int n) {
    fallback_backend()->rms_norm(in, w, eps, out, n);
}

void metal_rope(float* x, int n_heads, int head_dim, int pos,
                const float* freqs, bool neox_pairing) {
    fallback_backend()->rope(x, n_heads, head_dim, pos, freqs, neox_pairing);
}

void metal_silu_mul(const float* gate, const float* up, float* out, int n) {
    fallback_backend()->silu_mul(gate, up, out, n);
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
