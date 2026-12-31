// AVX2 kernels against exact results: Q8_0, Q5_0 and Q4_0 products.
// Each kernel must also give the same bits however the work is cut.
#include "backend/backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

namespace {

using namespace eng;

std::mt19937 rng(7);

float uniform(float low, float high) {
    return std::uniform_real_distribution<float>(low, high)(rng);
}

enum class Fill { Random, Lowest, Highest, Mixed }; // Mixed: only extreme values

// Memory with a known pattern behind it, to notice kernels that write too far.
struct Guarded {
    std::vector<float> data;
    size_t size;
    explicit Guarded(size_t n) : data(n + 16, -12345.0f), size(n) {}
    float* get() { return data.data(); }
    void check() const {
        CHECK(std::all_of(data.begin() + static_cast<std::ptrdiff_t>(size), data.end(), [](float x) { return x == -12345.0f; }));
    }
};

std::vector<uint8_t> weights(TensorType type, uint64_t cols, uint64_t rows, Fill fill) {
    std::vector<uint8_t> w(tensor_total_bytes(type, cols, rows));
    const size_t block = type_info(static_cast<uint32_t>(type))->bytes;
    const bool q8 = type == TensorType::Q8_0;
    for (size_t i = 0; i < w.size(); ++i) {
        const uint8_t low = q8 ? 0x80 : 0x00;
        const uint8_t high = q8 ? 0x7F : 0xFF;
        const bool top = fill == Fill::Highest || (fill == Fill::Mixed && rng() % 2 == 0);
        w[i] = fill == Fill::Random ? static_cast<uint8_t>(rng()) : top ? high : low;
    }
    for (size_t b = 0; b < w.size(); b += block) {
        const uint16_t scale = f32_to_f16(uniform(-0.01f, 0.01f));
        std::memcpy(&w[b], &scale, sizeof(scale));
    }
    return w;
}

std::vector<Q8Act> inputs(uint64_t cols, int n, Fill fill) {
    std::vector<Q8Act> x(cols / 32 * static_cast<size_t>(n));
    for (Q8Act& a : x) {
        a.scale = uniform(0.0f, 0.1f);
        for (int8_t& q : a.qs) {
            const bool top = fill == Fill::Highest || (fill == Fill::Mixed && rng() % 2 == 0);
            q = static_cast<int8_t>(fill == Fill::Random ? static_cast<int>(rng() % 255) - 127 : top ? 127 : -127);
        }
    }
    return x;
}

bool same_bits(const float* a, const float* b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

void check_products(const BackendOps& ops, TensorType type, int cols, int rows, Fill w_fill, Fill x_fill) {
    constexpr int kTokens = 13;
    const size_t stride = static_cast<size_t>(rows) + 3;
    const size_t blocks = static_cast<size_t>(cols) / 32;
    const std::vector<uint8_t> data = weights(type, static_cast<uint64_t>(cols), static_cast<uint64_t>(rows), w_fill);
    const std::vector<Q8Act> x = inputs(static_cast<uint64_t>(cols), kTokens, x_fill);
    const Tensor w{data.data(), type, static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)};

    // The sum in double, and how large its terms are.
    std::vector<double> exact(stride * kTokens);
    std::vector<double> size(stride * kTokens);
    std::vector<float> row(static_cast<size_t>(cols));
    for (int r = 0; r < rows; ++r) {
        dequantize_row(type, w.row(static_cast<uint64_t>(r)), static_cast<uint64_t>(cols), row.data());
        for (size_t t = 0; t < kTokens; ++t) {
            for (size_t c = 0; c < row.size(); ++c) {
                const Q8Act& a = x[t * blocks + c / 32];
                const double term = static_cast<double>(row[c]) * a.scale * a.qs[c % 32];
                exact[t * stride + static_cast<size_t>(r)] += term;
                size[t * stride + static_cast<size_t>(r)] += std::fabs(term);
            }
        }
    }
    const auto check = [&](const float* out, int n) {
        for (size_t t = 0; t < static_cast<size_t>(n); ++t) {
            for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
                CHECK(std::fabs(out[t * stride + r] - exact[t * stride + r]) <= 1e-6 * size[t * stride + r]);
            }
        }
    };

    Guarded one(stride * kTokens);
    for (size_t t = 0; t < kTokens; ++t) {
        ops.matmul_q8(&w, x.data() + t * blocks, one.get() + t * stride, 0, rows);
    }
    check(one.get(), kTokens);

    const size_t bytes = ops.pack_bytes(&w);
    CHECK(bytes == (static_cast<size_t>(rows) + 7) / 8 * 8 * blocks * type_info(static_cast<uint32_t>(type))->bytes);
    std::vector<uint8_t> memory(bytes + 128, 0xAB);
    uint8_t* packed = memory.data() + (64 - reinterpret_cast<uintptr_t>(memory.data()) % 64);
    ops.pack(&w, packed);
    CHECK(std::all_of(packed + bytes, memory.data() + memory.size(), [](uint8_t b) { return b == 0xAB; }));

    for (size_t t = 0; t < kTokens; ++t) {
        ops.matmul_packed(&w, packed, x.data() + t * blocks, blocks, 1, one.get() + t * stride, stride, 0, rows);
    }
    one.check();
    check(one.get(), kTokens);
    for (int n = 2; n <= kTokens; ++n) {
        Guarded many(stride * static_cast<size_t>(n));
        for (int r = 0; r < rows; r += n % 2 == 0 ? 32 : 64) {
            const int end = std::min(rows, r + (n % 2 == 0 ? 32 : 64));
            ops.matmul_packed(&w, packed, x.data(), blocks, n, many.get() + r, stride, r, end);
        }
        many.check();
        for (size_t t = 0; t < static_cast<size_t>(n); ++t) {
            CHECK(same_bits(many.get() + t * stride, one.get() + t * stride, static_cast<size_t>(rows)));
            CHECK(many.get()[t * stride + static_cast<size_t>(rows)] == -12345.0f);
        }
    }
}

// The products rely on inputs in [-127, 127], also when the activations are no numbers at all.
void check_rounding(const BackendOps& ops) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    for (float odd : {0.0f, 1e-45f, 1e-39f, 1e-38f, 3.4e38f, inf, -inf, nan}) {
        std::vector<float> x(64);
        for (float& v : x) {
            v = uniform(-1.0f, 1.0f) * (odd < 1e-30f ? odd : 1.0f);
        }
        x[5] = odd;
        x[40] = -odd;
        Q8Act q[2];
        ops.quantize_q8(x.data(), q, x.size());
        for (const Q8Act& a : q) {
            CHECK(std::all_of(a.qs, a.qs + 32, [](int8_t v) { return v != -128; }));
        }
    }
}

} // namespace

int main() {
    const BackendOps* avx2 = avx2_backend();
    if (avx2 == nullptr || avx2->supported() == 0) {
        std::puts("test_plain_kernels: SKIPPED (no AVX2)");
        return 0;
    }
    for (TensorType type : {TensorType::Q8_0, TensorType::Q5_0, TensorType::Q4_0}) {
        for (int cols : {32, 96, 1056}) {
            for (int rows : {1, 8, 45, 70}) {
                check_products(*avx2, type, cols, rows, Fill::Random, Fill::Random);
            }
        }
        for (Fill w : {Fill::Lowest, Fill::Highest, Fill::Mixed}) {
            for (Fill x : {Fill::Lowest, Fill::Highest, Fill::Mixed}) {
                check_products(*avx2, type, 288, 33, w, x);
            }
        }
    }
    check_rounding(*avx2);
    std::puts("test_plain_kernels: PASS");
    return 0;
}
