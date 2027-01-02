// Repacked K-quants and batched F16 and BF16 products against plain sums in double precision.
#include "backend/backend.h"
#include "model/loader.h"
#include "tiny_model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

using namespace eng;

namespace {

std::mt19937 rng(7);

struct Matrix {
    std::vector<uint8_t> data;
    std::unique_ptr<uint8_t[]> memory;
    void* packed = nullptr;
    Tensor t;
};

size_t block_bytes(TensorType type) {
    return tensor_row_bytes(type, 256);
}

// Every byte comes from `byte`. Block i gets the half floats d and dmin, each plus i % 5 times `step`.
template <typename F>
Matrix make(const BackendOps& ops, TensorType type, uint64_t cols, uint64_t rows, float d, float dmin, float step, F byte) {
    Matrix m;
    m.data.resize(tensor_total_bytes(type, cols, rows));
    for (uint8_t& b : m.data) b = static_cast<uint8_t>(byte());
    for (size_t i = 0; i < m.data.size(); i += block_bytes(type)) {
        const float more = static_cast<float>(i / block_bytes(type) % 5) * step;
        const uint16_t v[2] = {f32_to_f16(d + more), f32_to_f16(dmin + more)};
        switch (type) {
        case TensorType::Q2_K: std::memcpy(&m.data[i + offsetof(Q2KBlock, d)], v, 4); break;
        case TensorType::Q3_K: std::memcpy(&m.data[i + offsetof(Q3KBlock, d)], v, 2); break;
        case TensorType::Q6_K: std::memcpy(&m.data[i + offsetof(Q6KBlock, d)], v, 2); break;
        default: std::memcpy(&m.data[i], v, 4);
        }
    }
    m.t = Tensor{m.data.data(), type, cols, rows};
    const size_t bytes = ops.pack_bytes(&m.t);
    CHECK(bytes >= m.data.size() && static_cast<double>(bytes) < 1.06 * static_cast<double>((rows + 7) / 8 * 8 * m.data.size() / rows));
    m.memory.reset(new uint8_t[bytes + 128]);
    std::memset(m.memory.get(), 0xA5, bytes + 128);
    m.packed = m.memory.get() + (64 - reinterpret_cast<uintptr_t>(m.memory.get()) % 64);
    ops.pack(&m.t, m.packed);
    CHECK(static_cast<uint8_t*>(m.packed)[bytes] == 0xA5); // nothing written behind the end
    alignas(64) static uint8_t again[1 << 17]; // every byte before it is set
    if (bytes <= sizeof(again)) {
        std::memset(again, 0x5A, bytes);
        ops.pack(&m.t, again);
        CHECK(std::memcmp(again, m.packed, bytes) == 0);
    }
    return m;
}

// Product of one row with one input, and the sum of the magnitudes of its terms.
double reference(const Tensor& w, uint64_t row, const Q8Act* x, double& magnitude) {
    std::vector<float> f(w.cols);
    dequantize_row(w.type, w.row(row), w.cols, f.data());
    double sum = 0.0;
    magnitude = 0.0;
    for (size_t i = 0; i < f.size(); ++i) {
        const double p = static_cast<double>(f[i]) * x[i / 32].scale * x[i / 32].qs[i % 32];
        sum += p;
        magnitude += std::fabs(p);
    }
    return sum;
}

void test_random(const BackendOps& ops, TensorType type, uint64_t cols, int rows, int n) {
    const Matrix m = make(ops, type, cols, static_cast<uint64_t>(rows), 0.013f, 0.021f, 0.004f, [] { return rng(); });
    const size_t stride = static_cast<size_t>(cols / 32) + 3; // inputs need not follow each other
    std::vector<Q8Act> x(stride * static_cast<size_t>(n));
    for (Q8Act& a : x) {
        a.scale = static_cast<float>(rng() % 1000) * 1e-3f; // sometimes 0
        for (int8_t& q : a.qs) q = static_cast<int8_t>(rng());
    }
    const size_t out_stride = static_cast<size_t>(rows) + 5;
    std::vector<float> out(out_stride * static_cast<size_t>(n), 77.0f);
    ops.matmul_packed(&m.t, m.packed, x.data(), stride, n, out.data(), out_stride, 0, rows);
    for (size_t t = 0; t < static_cast<size_t>(n); ++t) {
        for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
            double magnitude = 0.0;
            const double want = reference(m.t, r, &x[t * stride], magnitude);
            CHECK(std::fabs(want - out[t * out_stride + r]) <= 3e-7 * magnitude);
        }
        for (size_t r = static_cast<size_t>(rows); r < out_stride; ++r) CHECK(out[t * out_stride + r] == 77.0f);
    }

    // The same bits for each token alone, for a different batch, and for parts of the rows.
    for (int batch : {1, 3, 5}) {
        std::vector<float> again(out.size(), 77.0f);
        for (int t = 0; t < n; t += batch) {
            for (int r = 0; r < rows; r += 32) {
                ops.matmul_packed(&m.t, m.packed, &x[static_cast<size_t>(t) * stride], stride, std::min(batch, n - t),
                                  &again[static_cast<size_t>(t) * out_stride + static_cast<size_t>(r)], out_stride, r, std::min(r + 32, rows));
            }
        }
        CHECK(std::memcmp(again.data(), out.data(), out.size() * sizeof(float)) == 0);
    }

    // And without a repacked copy, for any rows.
    std::vector<float> again(out.size(), 77.0f);
    ops.matmul_packed(&m.t, nullptr, x.data(), stride, n, again.data(), out_stride, 0, rows);
    CHECK(std::memcmp(again.data(), out.data(), out.size() * sizeof(float)) == 0);
    const int half = rows / 2;
    ops.matmul_q8(&m.t, x.data(), again.data(), 0, half);
    ops.matmul_q8(&m.t, x.data(), again.data(), half, rows);
    CHECK(std::memcmp(again.data(), out.data(), out.size() * sizeof(float)) == 0);
}

// The largest sums that can occur. All of them are integers below 2^24 if only one block of 32 activations is
// not zero, so any overflow or rounding on the way shows.
void test_extremes(const BackendOps& ops, TensorType type) {
    constexpr int rows = 24; // the first 16 go through the kernel for tiles, the rest through the one for single tokens
    const int patterns[][2] = {{-128, -128}, {127, 127}, {-128, 127}, {127, -128}, {-127, -127}, {0, 127}};
    for (int bytes : {0x00, 0xFF, 0x0F, 0xF0, 0x7F, 0x80, 0x81}) {
        for (float dmin : {0.0f, 1.0f}) {
            Matrix m = make(ops, type, 512, rows, 1.0f, dmin, 0.0f, [&] { return bytes; });
            for (int scale : {127, -128, 63}) {
                if (type == TensorType::Q6_K) {
                    for (int b = 0; b < 2 * rows; ++b) {
                        Q6KBlock& block = reinterpret_cast<Q6KBlock*>(m.data.data())[b];
                        std::fill_n(block.scales, 16, static_cast<int8_t>(scale));
                        block.scales[b % 16] = static_cast<int8_t>(-1 - scale);
                    }
                    ops.pack(&m.t, m.packed);
                }
                for (const auto& p : patterns) {
                    for (int at = 0; at < 16; ++at) {
                        Q8Act x[4 * 16] = {};
                        for (int t = 0; t < 4; ++t) {
                            x[t * 16 + at].scale = 1.0f;
                            for (int i = 0; i < 32; ++i) x[t * 16 + at].qs[i] = static_cast<int8_t>(p[(t == 1 ? i : t == 2 ? i / 16 : 0) % 2]);
                        }
                        float out[4 * rows];
                        ops.matmul_packed(&m.t, m.packed, x, 16, 4, out, rows, 0, rows);
                        for (int t = 0; t < 4; ++t) {
                            for (int r = 0; r < rows; ++r) {
                                double magnitude = 0.0;
                                CHECK(out[t * rows + r] == reference(m.t, static_cast<uint64_t>(r), x + t * 16, magnitude));
                            }
                        }
                    }
                }
            }
        }
    }
}

void test_bf16_values() {
    const uint16_t w[] = {0x3F80, 0xC040, 0x0000, 0x8000, 0x7F80, 0x0001, 0x4049};
    float f[7];
    dequantize_row(TensorType::BF16, w, 7, f);
    CHECK(f[0] == 1.0f && f[1] == -3.0f && f[2] == 0.0f && std::signbit(f[3]) && std::isinf(f[4]) && f[5] == std::ldexp(1.0f, -133));
    CHECK(f[6] == 3.140625f && tensor_row_bytes(TensorType::BF16, 7) == 14);
}

void test_q5_k_values() {
    Q5KBlock b{};
    b.d = f32_to_f16(0.5f);
    b.dmin = f32_to_f16(2.0f);
    b.scales[2] = 3; // sub-block 2: scale 3, minimum 1
    b.scales[6] = 1;
    b.scales[9] = 0x21; // sub-block 5: scale 1, minimum 2
    b.qs[32 + 7] = 0xC9; // weight 7 of sub-blocks 2 (9) and 3 (12)
    b.qh[7] = 1 << 2;    // 16 more for sub-block 2
    b.qs[64 + 31] = 0xF0;
    b.qh[31] = 1 << 5;
    float f[256];
    dequantize_row(TensorType::Q5_K, &b, 256, f);
    CHECK(sizeof(b) == 176);
    CHECK(f[2 * 32 + 7] == 0.5f * 3 * 25 - 2.0f);
    CHECK(f[2 * 32 + 8] == -2.0f);
    CHECK(f[3 * 32 + 7] == 0.0f); // its scale is 0
    CHECK(f[5 * 32 + 31] == 0.5f * 31 - 4.0f);
}

void test_q2_k_and_q3_k_values() {
    Q2KBlock two{};
    two.d = f32_to_f16(0.5f);
    two.dmin = f32_to_f16(2.0f);
    two.scales[0] = 0x31;  // weights 0-15: scale 1, minimum 3
    two.scales[13] = 0x0F; // weights 208-223: scale 15, no minimum
    two.qs[3] = 0x02;
    two.qs[32 + 16 + 5] = 2 << 4 | 3 << 6; // weight 5 of the 16s from 208 and 240 on
    float f[256];
    dequantize_row(TensorType::Q2_K, &two, 256, f);
    CHECK(sizeof(two) == 84 && f[0] == -6.0f && f[3] == 0.5f * 2 - 6.0f && f[16] == 0.0f);
    CHECK(f[208 + 5] == 0.5f * 15 * 2 && f[240 + 5] == 0.0f); // the scale of the last is 0

    Q3KBlock three{};
    three.d = f32_to_f16(0.5f);
    three.scales[1] = 0x52;  // sub-block 1 has the lower bits 2, sub-block 9 has 5
    three.scales[9] = 0x31;  // and the upper bits of sub-blocks 1, 5, 9 and 13 are 1, 0, 3 and 0
    three.qs[16 + 4] = 0x03; // weight 20
    three.hmask[16 + 4] = 1 << 0 | 1 << 4;
    three.qs[32 + 16 + 4] = 0x01; // weight 148
    dequantize_row(TensorType::Q3_K, &three, 256, f);
    CHECK(sizeof(three) == 110 && f[0] == 0.5f * -32 * -4);
    CHECK(f[16] == 0.5f * (18 - 32) * -4 && f[20] == 0.5f * (18 - 32) * 3);
    CHECK(f[144] == 0.5f * (53 - 32) * -4 && f[148] == 0.5f * (53 - 32) * 1);
}

void test_f16(const BackendOps& ops, TensorType type) {
    constexpr int rows = 70;
    for (int cols : {5, 48, 61}) {
        const size_t stride = static_cast<size_t>(cols) + 2;
        constexpr int n = 7;
        std::normal_distribution<float> normal;
        std::vector<uint16_t> w(static_cast<size_t>(cols * rows));
        std::vector<float> x(stride * n);
        for (uint16_t& v : w) {
            const float f = normal(rng);
            if (type == TensorType::F16) {
                v = f32_to_f16(f);
            } else {
                std::memcpy(&v, reinterpret_cast<const char*>(&f) + 2, 2); // the upper half, on little-endian machines
            }
        }
        for (float& v : x) v = normal(rng);
        const Tensor t{w.data(), type, static_cast<uint64_t>(cols), rows};
        std::vector<float> out(n * rows);
        ops.matmul_f16(&t, x.data(), stride, n, out.data(), rows, 0, 32);
        ops.matmul_f16(&t, x.data(), stride, n, out.data() + 32, rows, 32, rows);
        for (int i = 0; i < n; ++i) {
            float one[rows];
            ops.matmul(&t, &x[static_cast<size_t>(i) * stride], one, 0, rows);
            CHECK(std::memcmp(one, &out[static_cast<size_t>(i * rows)], sizeof(one)) == 0);
            float plain[rows];
            scalar_backend()->matmul(&t, &x[static_cast<size_t>(i) * stride], plain, 0, rows);
            for (int r = 0; r < rows; ++r) CHECK(std::fabs(one[r] - plain[r]) < 1e-5f);
        }
    }
}

// What is repacked when memory is short.
void test_limit() {
    tiny::File f = tiny::base("llama", 1);
    f.random("blk.0.ffn_up_exps.weight", {64, 3 * 40}, 1.0f); // of 3 experts
    f.random("blk.0.ffn_up.weight", {64, 40}, 1.0f);
    platform::MappedFile file;
    GgufFile gguf;
    std::string err;
    CHECK(platform::map_file_readonly(f.write().c_str(), file, err) && parse_gguf(file.data, file.size, gguf, err));

    BackendOps ops = *scalar_backend();
    ops.pack_bytes = [](const Tensor* w) { return tensor_total_bytes(w->type, w->cols, w->rows); };
    ops.pack = [](const Tensor* w, void* to) { std::memcpy(to, w->data, tensor_total_bytes(w->type, w->cols, w->rows)); };
    constexpr uint64_t one = 64 * 40 * sizeof(float);
    struct Case {
        uint64_t limit;
        bool experts;
        bool want[4]; // the matrix that every token uses, and the experts
    };
    for (const Case& c : {Case{UINT64_MAX, true, {true, true, true, true}}, Case{UINT64_MAX, false, {true, false, false, false}},
                          Case{2 * one, true, {true, true, false, false}}, Case{one - 1, true, {false, false, false, false}}}) {
        PackedStore store;
        Loader loader(gguf, file.data, &ops, store, "llama.");
        loader.limit_packing(c.limit, c.experts);
        loader.enter_layer(0);
        Weight w[4] = {loader.weight("ffn_up", 64, 40)};
        for (uint64_t e = 0; e < 3; ++e) w[e + 1] = loader.weight("ffn_up_exps", 64, 3 * 40, e * 40, 40);
        CHECK(loader.ok());
        loader.pack_weights();
        for (int i = 0; i < 4; ++i) {
            CHECK((w[i].packed != nullptr) == c.want[i]);
            CHECK(w[i].packed == nullptr || std::memcmp(w[i].packed, w[i].t.data, one) == 0);
        }
    }
    CHECK(platform::available_memory() > 0);
}

} // namespace

int main() {
    test_bf16_values();
    test_q5_k_values();
    test_q2_k_and_q3_k_values();
    test_limit();
    const BackendOps* ops = avx2_backend();
    if (ops == nullptr || !ops->supported()) {
        std::puts("test_packed: SKIP (no AVX2)");
        return 0;
    }
    for (TensorType type : {TensorType::Q2_K, TensorType::Q3_K, TensorType::Q4_K, TensorType::Q5_K, TensorType::Q6_K}) {
        test_random(*ops, type, 256, 1, 1);
        test_random(*ops, type, 512, 67, 9);
        test_random(*ops, type, 2304, 40, 7);  // wider than one piece of columns, and three tokens are left over
        test_random(*ops, type, 768, 33, 37);  // more tokens than one turn
        test_extremes(*ops, type);
        const Tensor uneven{nullptr, type, 300, 8};
        CHECK(ops->pack_bytes(&uneven) == 0);
    }
    for (TensorType type : {TensorType::F32, TensorType::F16, TensorType::BF16}) { // no copy that nobody reads
        const Tensor floats{nullptr, type, 256, 64};
        CHECK(ops->pack_bytes(&floats) == 0);
    }
    test_f16(*ops, TensorType::F16);
    test_f16(*ops, TensorType::BF16);
    std::puts("test_packed: PASS");
    return 0;
}
