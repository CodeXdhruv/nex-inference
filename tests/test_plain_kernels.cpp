// AVX2 kernels against exact or scalar results: Q8_0, Q5_0 and Q4_0 products, attention, softmax, GELU.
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
    for (size_t b = type == TensorType::Q6_K ? offsetof(Q6KBlock, d) : 0; b < w.size(); b += block) {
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

// Tensor::split must not change any product, and limits() must never be below one.
void check_limits(const BackendOps& ops, TensorType type, int cols, int rows, Fill w_fill, Fill x_fill, float odd_scale) {
    constexpr int kTokens = 13;
    constexpr float inf = std::numeric_limits<float>::infinity();
    const size_t n_rows = static_cast<size_t>(rows);
    const size_t stride = n_rows + 9;
    const size_t blocks = static_cast<size_t>(cols) / 32;
    std::vector<uint8_t> data = weights(type, static_cast<uint64_t>(cols), n_rows, w_fill);
    const bool q8 = type == TensorType::Q8_0;
    for (size_t b = 0; q8 && b < blocks * n_rows; ++b) { // files have no negative scales, except Q6_K
        data[b * sizeof(Q8Block) + 1] &= 0x7F;
    }
    const size_t odd_row = n_rows / 2;
    const bool no_limit = odd_scale != 0.0f && (q8 || !std::isfinite(odd_scale));
    if (odd_scale != 0.0f) {
        const uint16_t scale = f32_to_f16(odd_scale);
        const size_t middle = q8 ? (odd_row * blocks + blocks / 2) * sizeof(Q8Block)
                                 : (odd_row * (blocks / 8) + blocks / 16) * sizeof(Q6KBlock) + offsetof(Q6KBlock, d);
        std::memcpy(&data[middle], &scale, sizeof(scale));
    }
    std::vector<Q8Act> x = inputs(static_cast<uint64_t>(cols), kTokens, x_fill);
    for (size_t b = 0; b < x.size(); b += 3) { // a few values that are much larger than the rest, or all zero
        for (int i = 0; i < 32; ++i) {
            x[b].qs[i] = static_cast<int8_t>(b % 2 == 0 && i % 11 == 0 ? 127 : b % 5 == 0 ? 0 : x[b].qs[i] / 32);
        }
    }
    Tensor w{data.data(), type, static_cast<uint64_t>(cols), n_rows};
    const auto pack = [&](std::vector<uint8_t>& memory) {
        memory.assign(ops.pack_bytes(&w) + 128, 0xAB);
        uint8_t* p = memory.data() + (64 - reinterpret_cast<uintptr_t>(memory.data()) % 64);
        size_t done = 0;
        for (size_t r = 0; r < n_rows; r += 32) { // in parts, like the loader
            Tensor part = w;
            part.data = w.row(r);
            part.rows = std::min<size_t>(32, n_rows - r);
            ops.pack(&part, p + done);
            done += ops.pack_bytes(&part);
        }
        CHECK(done == ops.pack_bytes(&w));
        CHECK(std::all_of(p + ops.pack_bytes(&w), memory.data() + memory.size(), [](uint8_t b) { return b == 0xAB; }));
        return p;
    };
    std::vector<uint8_t> memory, memory_split;
    std::vector<float> exact(stride * kTokens), split(stride * kTokens);
    ops.matmul_packed(&w, pack(memory), x.data(), blocks, kTokens, exact.data(), stride, 0, rows);
    w.split = true;
    const uint8_t* packed = pack(memory_split);
    ops.matmul_packed(&w, packed, x.data(), blocks, kTokens, split.data(), stride, 0, rows);
    for (size_t t = 0; t < kTokens; ++t) {
        CHECK(same_bits(&exact[t * stride], &split[t * stride], n_rows));
    }
    for (int r = 0; r < rows; r += 8) { // one group and one token
        float some[8];
        const int end = std::min(rows, r + 8);
        ops.matmul_packed(&w, packed, x.data(), blocks, 1, some, 8, r, end);
        CHECK(same_bits(some, &exact[static_cast<size_t>(r)], static_cast<size_t>(end - r)));
    }

    std::vector<Slack> slack(x.size());
    for (size_t t = 0; t < kTokens; ++t) {
        ops.slack(&x[t * blocks], static_cast<uint64_t>(cols), &slack[t * blocks]);
    }
    std::vector<float> one(stride * kTokens, -12345.0f);
    for (size_t t = 0; t < kTokens; ++t) {
        ops.limits(&w, packed, &x[t * blocks], &slack[t * blocks], blocks, 1, &one[t * stride], stride, 0, rows);
    }
    for (int n = 1; n <= kTokens; ++n) {
        std::vector<float> many(stride * kTokens, -12345.0f);
        for (int r = 0; r < rows; r += 32) {
            ops.limits(&w, packed, x.data(), slack.data(), blocks, n, &many[static_cast<size_t>(r)], stride, r, std::min(rows, r + 32));
        }
        CHECK(same_bits(many.data(), one.data(), static_cast<size_t>(n) * stride));
    }
    double room = 0.0;
    double size = 0.0;
    for (size_t t = 0; t < kTokens; ++t) {
        for (size_t r = 0; r < stride; ++r) {
            const float limit = one[t * stride + r / 8 * 8];
            if (r >= n_rows || r % 8 != 0) {
                CHECK(one[t * stride + r] == -12345.0f);
            }
            if (r >= n_rows) {
                continue;
            }
            if (no_limit && r / 8 == odd_row / 8) {
                CHECK(limit == inf);
                continue;
            }
            CHECK(limit >= exact[t * stride + r]);
            room += limit - exact[t * stride + r];
            size += std::fabs(exact[t * stride + r]);
        }
    }
    CHECK(room <= 6.0 * size); // measured: 0.2 to 5. Limits that hold but are far too high would be useless.
}

// Inputs and weights that reach the bound behind limits(): 14 parts that are left out are as large as they can be, and
// 18 a third of that, each with the sign of its input. Any smaller limit would be wrong.
void check_closest_limit(const BackendOps& ops, TensorType type) {
    const bool q8 = type == TensorType::Q8_0;
    Q8Act x[8];
    Q8Block q8_row[8];
    Q6KBlock q6_row{};
    q6_row.d = f32_to_f16(0.01f);
    std::fill_n(q6_row.scales, 16, static_cast<int8_t>(50));
    const float most = q8 ? 7.5f * 0.5f : 1.5f * 50.0f * f16_to_f32(q6_row.d); // that can be left out of a weight
    double left_out = 0.0;
    for (int b = 0; b < 8; ++b) {
        x[b].scale = 0.25f;
        q8_row[b].scale = f32_to_f16(0.5f);
        for (int i = 0; i < 32; ++i) {
            const bool large = i < 14;
            const bool up = i % 3 == 0;
            x[b].qs[i] = static_cast<int8_t>((large ? 127 : 42) * (up ? 1 : -1));
            left_out += 0.25 * most * (large ? 127.0 : 42.0 / 3.0);
            q8_row[b].qs[i] = static_cast<int8_t>(i % 16 * 16 + (up ? (large ? 15 : 10) : (large ? 0 : 5)) - 128);
            const int v = i % 16 * 4 + (up ? (large ? 3 : 2) : (large ? 0 : 1));
            if (b < 4) q6_row.ql[b * 32 + i] = static_cast<uint8_t>(v % 16 * 0x11); // the same in every block
            if (b < 2) q6_row.qh[b * 32 + i] = static_cast<uint8_t>(v / 16 * 0x55);
        }
    }
    const Tensor w{q8 ? static_cast<const void*>(q8_row) : &q6_row, type, 256, 1, true};
    alignas(64) uint8_t packed[8 * (sizeof(float) + sizeof(q8_row))];
    CHECK(ops.pack_bytes(&w) <= sizeof(packed));
    ops.pack(&w, packed);
    Slack slack[8];
    ops.slack(x, 256, slack);
    float product = 0.0f;
    float limit[8];
    ops.matmul_packed(&w, packed, x, 8, 1, &product, 1, 0, 1);
    ops.limits(&w, packed, x, slack, 8, 1, limit, 8, 0, 1);
    CHECK(limit[0] >= product);
    CHECK(limit[0] - product <= 1e-3 * left_out);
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

void check_attention(const BackendOps& ops, KvType type, int dim) {
    constexpr int kRows = 150;
    constexpr int kQueries = 8;
    constexpr uint32_t kBase = 1000;
    const BackendOps& scalar = *scalar_backend();
    const size_t d = static_cast<size_t>(dim);
    const size_t stride = type == KvType::F16 ? 2 * d : type == KvType::F32 ? 4 * d : 4 + d;

    // Exactly as much memory as there are rows, so that a sanitizer sees reads past the end.
    std::vector<uint8_t> data(stride * kRows);
    std::vector<float> x(d);
    for (size_t r = 0; r < kRows; ++r) {
        for (float& v : x) {
            v = uniform(-2.0f, 2.0f);
        }
        std::vector<uint8_t> expected(stride);
        ops.kv_write(type, x.data(), dim, &data[r * stride]);
        scalar.kv_write(type, x.data(), dim, expected.data());
        CHECK(std::memcmp(expected.data(), &data[r * stride], stride) == 0);
    }
    const KvRows rows{type, dim, stride, kBase, data.data()};

    std::vector<float> q(d * kQueries);
    for (float& v : q) {
        v = uniform(-2.0f, 2.0f);
    }
    const auto run = [&](const BackendOps& o, int first, int count, std::vector<Guarded>& scores, std::vector<Guarded>& out) {
        KvQuery queries[kQueries];
        for (int i = 0; i < count; ++i) {
            const int k = first + i;
            const int from = k % 3 == 0 ? 0 : k * 5; // windows that begin and end at different rows
            const int n = k == 1 ? 1 : kRows - from - 9 * k;
            scores.emplace_back(static_cast<size_t>(n));
            out.emplace_back(d);
            queries[i] = {&q[static_cast<size_t>(k) * d], kBase + static_cast<uint32_t>(from), n, nullptr, nullptr};
        }
        for (int i = 0; i < count; ++i) {
            queries[i].scores = scores[scores.size() - static_cast<size_t>(count - i)].get();
            queries[i].out = out[out.size() - static_cast<size_t>(count - i)].get();
        }
        o.kv_score(&rows, queries, count, 0.3f);
        o.kv_mix(&rows, queries, count);
    };
    std::vector<Guarded> scores, out, scores1, out1, scores_ref, out_ref;
    run(ops, 0, kQueries, scores, out);
    run(scalar, 0, kQueries, scores_ref, out_ref);
    for (int i = 0; i < kQueries; ++i) {
        run(ops, i, 1, scores1, out1);
    }
    for (size_t i = 0; i < kQueries; ++i) {
        scores[i].check();
        out[i].check();
        CHECK(same_bits(scores[i].get(), scores1[i].get(), scores[i].size));
        CHECK(same_bits(out[i].get(), out1[i].get(), d));
        float sum = 0.0f;
        for (size_t k = 0; k < scores[i].size; ++k) {
            CHECK(std::fabs(scores[i].get()[k] - scores_ref[i].get()[k]) <= 1e-6f * static_cast<float>(dim));
            sum += std::fabs(scores_ref[i].get()[k]);
        }
        for (size_t k = 0; k < d; ++k) {
            CHECK(std::fabs(out[i].get()[k] - out_ref[i].get()[k]) <= 1e-5f * (1.0f + sum));
        }
    }
}

void check_softmax(const BackendOps& ops) {
    for (int n = 1; n < 2100; n = n < 20 ? n + 1 : n * 3) {
        for (float range : {0.0f, 1.0f, 30.0f, 300.0f}) {
            Guarded x(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                x.get()[i] = uniform(-range, range);
            }
            std::vector<float> expected(x.get(), x.get() + n);
            ops.softmax(x.get(), n);
            scalar_backend()->softmax(expected.data(), n);
            x.check();
            for (int i = 0; i < n; ++i) {
                CHECK(std::fabs(x.get()[i] - expected[static_cast<size_t>(i)]) <= 2e-6f * expected[static_cast<size_t>(i)] + 1e-9f);
            }
        }
    }
}

void check_gelu(const BackendOps& ops) {
    constexpr int n = 2003;
    std::vector<float> x(n), up(n);
    for (int i = 0; i < n; ++i) {
        x[static_cast<size_t>(i)] = i < 1900 ? static_cast<float>(i - 950) * 0.0137f : uniform(-1000.0f, 1000.0f);
        up[static_cast<size_t>(i)] = uniform(-2.0f, 2.0f);
    }
    Guarded plain(n), product(n);
    ops.gelu_mul(x.data(), nullptr, plain.get(), n);
    ops.gelu_mul(x.data(), up.data(), product.get(), n);
    plain.check();
    product.check();
    for (size_t i = 0; i < n; ++i) {
        const double v = x[i];
        const double gelu = 0.5 * v * (1.0 + std::tanh(std::sqrt(2.0 / 3.14159265358979) * (v + 0.044715 * v * v * v)));
        CHECK(std::fabs(plain.get()[i] - gelu) <= 1e-6 * (1.0 + std::fabs(gelu)));
        CHECK(std::fabs(product.get()[i] - gelu * up[i]) <= 1e-6 * (1.0 + std::fabs(gelu * up[i])));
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
    for (Fill w : {Fill::Random, Fill::Lowest, Fill::Highest, Fill::Mixed}) {
        for (Fill x : {Fill::Random, Fill::Lowest, Fill::Highest, Fill::Mixed}) {
            check_limits(*avx2, TensorType::Q8_0, 288, 45, w, x, 0.0f);
            check_limits(*avx2, TensorType::Q8_0, 1056, 33, w, x, 0.0f);
            check_limits(*avx2, TensorType::Q6_K, 256, 45, w, x, 0.0f);
            check_limits(*avx2, TensorType::Q6_K, 1280, 33, w, x, 0.0f);
        }
    }
    check_closest_limit(*avx2, TensorType::Q8_0);
    check_closest_limit(*avx2, TensorType::Q6_K);
    for (float odd : {-0.001f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        check_limits(*avx2, TensorType::Q8_0, 96, 71, Fill::Random, Fill::Random, odd);
        check_limits(*avx2, TensorType::Q6_K, 768, 71, Fill::Random, Fill::Random, odd);
    }
    for (KvType type : {KvType::F16, KvType::Q8, KvType::F32}) {
        for (int dim : {1, 8, 20, 64, 96, 256, 519}) {
            check_attention(*avx2, type, dim);
        }
    }
    check_softmax(*avx2);
    check_gelu(*avx2);
    std::puts("test_plain_kernels: PASS");
    return 0;
}
