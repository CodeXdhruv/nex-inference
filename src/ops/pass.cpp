#include "ops/pass.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace eng {

namespace {

// Rows multiplied with the whole batch before moving on; they stay in the L1 cache meanwhile.
constexpr int kRowBlock = 16;

} // namespace

void apply_norm(const BackendOps& ops, const Norm& norm, const float* in, float* out) {
    if (!norm.center && norm.b == nullptr) {
        ops.rms_norm(in, norm.w, norm.eps, out, norm.n);
        return;
    }
    float mean = 0.0f;
    if (norm.center) {
        for (int i = 0; i < norm.n; ++i) {
            mean += in[i];
        }
        mean /= static_cast<float>(norm.n);
    }
    float sum = 0.0f;
    for (int i = 0; i < norm.n; ++i) {
        sum += (in[i] - mean) * (in[i] - mean);
    }
    const float inv = 1.0f / std::sqrt(sum / static_cast<float>(norm.n) + norm.eps);
    for (int i = 0; i < norm.n; ++i) {
        out[i] = (in[i] - mean) * inv * norm.w[i] + (norm.b != nullptr ? norm.b[i] : 0.0f);
    }
}

float softplus(float x) {
    return x > 0.0f ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
}

uint8_t* Pass::take(uint8_t* base, size_t size, size_t& used, size_t bytes) {
    uint8_t* p = base + used;
    used += scratch_bytes<uint8_t>(bytes);
    if (used > size) {
        std::abort(); // scratch() and forward() of a block disagree
    }
    return p;
}

void Pass::mul(const Weight& w, const Input& in, int tokens, int row0, int row1, float* out, size_t stride) const {
    const BackendOps& ops = *c_.ops;
    const size_t cols = static_cast<size_t>(in.cols);
    const size_t n = static_cast<size_t>(tokens);
    const bool int8 = takes_int8(w);
    if (int8 && ops.pack_bytes != nullptr && ops.pack_bytes(&w.t) != 0) {
        ops.matmul_packed(&w.t, c_.packed ? w.packed : nullptr, in.q, cols / 32, tokens, out, stride, row0, row1);
    } else if (is_float(w.t.type) && w.t.type != TensorType::F32 && ops.matmul_f16 != nullptr) {
        ops.matmul_f16(&w.t, in.f, cols, tokens, out, stride, row0, row1);
    } else {
        const int block = tokens == 1 ? row1 - row0 : kRowBlock;
        for (int r = row0; r < row1; r += block) {
            const int end = std::min(r + block, row1);
            for (size_t t = 0; t < n; ++t) {
                float* out_t = out + t * stride - row0; // kernels index the output by row number
                if (int8) {
                    ops.matmul_q8(&w.t, in.q + t * (cols / 32), out_t, r, end);
                } else {
                    ops.matmul(&w.t, in.f + t * cols, out_t, r, end);
                }
            }
        }
    }
    if (w.bias != nullptr) {
        for (size_t t = 0; t < n; ++t) {
            float* out_t = out + t * stride;
            for (int r = row0; r < row1; ++r) {
                out_t[r - row0] += w.bias[r];
            }
        }
    }
}

void Pass::project(std::initializer_list<Product> products, const Input& in) {
    const auto padded = [](const Product& p) { return *p.w ? (p.w->rows() + kRowAlign - 1) / kRowAlign * kRowAlign : 0; };
    int total = 0;
    for (const Product& p : products) {
        total += padded(p);
    }
    each(total, row_grain(in.cols), [&](int begin, int end) {
        int first = 0; // row number of the first row of p in the joint numbering
        for (const Product& p : products) {
            const int row0 = std::max(begin - first, 0);
            const int row1 = std::min(end - first, *p.w ? p.w->rows() : 0);
            if (row0 < row1) {
                mul(*p.w, in, row0, row1, p.out + row0, p.stride);
            }
            first += padded(p);
        }
    });
}

void Pass::emit(const Weight& w, const Input& in) {
    const size_t n_embd = static_cast<size_t>(c_.n_embd);
    emit_rows(row_grain(in.cols), [&](int row0, int row1, float* out) { mul(w, in, row0, row1, out + row0, n_embd); });
}

void Pass::add(const float* __restrict y, float* __restrict x, size_t n) const {
    const float by = c_.residual_scale; // local, or the compiler expects x to overlap them
    const float scale = scale_;
    const auto some = [&](size_t count) {
        for (size_t i = 0; i < count; ++i) {
            x[i] = (x[i] + by * y[i]) * scale;
        }
    };
    for (; n >= 8; n -= 8, x += 8, y += 8) { // with -O2 compilers only vectorize loops of known length
        some(8);
    }
    some(n);
}

void Pass::add_rows(int row0, int row1) {
    const size_t rows = static_cast<size_t>(row1 - row0);
    for (size_t t = 0; t < static_cast<size_t>(c_.n); ++t) {
        const size_t first = t * static_cast<size_t>(c_.n_embd) + static_cast<size_t>(row0);
        add(c_.branch + first, c_.x + first, rows);
    }
}

void Pass::emit(float* out) {
    const size_t n_embd = static_cast<size_t>(c_.n_embd);
    each(c_.n, grain(c_.n_embd), [&](int t0, int t1) {
        for (size_t t = static_cast<size_t>(t0); t < static_cast<size_t>(t1); ++t) {
            float* o = out + t * n_embd;
            if (*post_) {
                apply_norm(*c_.ops, *post_, o, o);
            }
            add(o, c_.x + t * n_embd, n_embd);
        }
    });
}

void Pass::keep_layer_input() {
    const size_t n_embd = static_cast<size_t>(c_.n_embd);
    each(c_.n, grain(c_.n_embd), [&](int t0, int t1) {
        std::copy(c_.x + static_cast<size_t>(t0) * n_embd, c_.x + static_cast<size_t>(t1) * n_embd,
                  c_.kept + static_cast<size_t>(t0) * n_embd);
    });
}

Input Pass::normalised(const Norm& norm, const float* x) {
    const size_t n_embd = static_cast<size_t>(c_.n_embd);
    const Input in{norm ? c_.h : x, c_.int8 ? c_.hq : nullptr, c_.n_embd};
    each(c_.n, grain(2 * c_.n_embd), [&](int t0, int t1) {
        for (size_t t = static_cast<size_t>(t0); t < static_cast<size_t>(t1); ++t) {
            if (norm) {
                apply_norm(*c_.ops, norm, x + t * n_embd, c_.h + t * n_embd);
            }
            if (c_.int8) {
                c_.ops->quantize_q8(in.f + t * n_embd, c_.hq + t * (n_embd / 32), n_embd);
            }
        }
    });
    return in;
}

} // namespace eng
