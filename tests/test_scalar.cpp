#include "backend/backend.h"
#include "runtime/sampler.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

static bool near(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol;
}

// Compares backend->matmul_q8 with scalar matmul on the same (dequantized) activations.
template <typename Block, typename SetScales>
static void check_matmul_q8(const eng::BackendOps* backend, eng::TensorType type,
                            size_t block_cols, SetScales set_scales) {
    constexpr size_t kRows = 7; // one 4-row tile plus a tail
    constexpr size_t kCols = 512;
    std::mt19937 rng(42);
    std::normal_distribution<float> normal(0.0f, 1.0f);

    std::vector<Block> blocks(kRows * kCols / block_cols);
    for (auto& blk : blocks) {
        auto* bytes = reinterpret_cast<uint8_t*>(&blk);
        for (size_t i = 0; i < sizeof(Block); ++i) bytes[i] = static_cast<uint8_t>(rng());
        set_scales(blk);
    }

    std::vector<float> x(kCols);
    for (float& v : x) v = normal(rng);
    std::vector<eng::Q8Act> x_q8(kCols / 32);
    backend->quantize_q8(x.data(), x_q8.data(), kCols);
    for (size_t i = 0; i < kCols; ++i) {
        x[i] = x_q8[i / 32].scale * static_cast<float>(x_q8[i / 32].qs[i % 32]);
    }

    const eng::Tensor w{blocks.data(), type, kCols, kRows};
    std::vector<float> expected(kRows), actual(kRows);
    eng::scalar_backend()->matmul(&w, x.data(), expected.data(), 0, kRows);
    for (int first : {0, 1, 3}) {
        backend->matmul_q8(&w, x_q8.data(), actual.data(), first, kRows);
        for (size_t r = static_cast<size_t>(first); r < kRows; ++r) {
            CHECK(near(expected[r], actual[r], 1e-3f * (1.0f + std::fabs(expected[r]))));
        }
    }
}

int main() {
    const auto* be = eng::scalar_backend();
    CHECK(be && be->supported());

    // 1. f16 <-> f32 round-trip
    for (float v : {0.0f, 1.0f, -1.0f, 0.5f, -3.25f, 16.0f}) {
        uint16_t h = eng::f32_to_f16(v);
        float r = eng::f16_to_f32(h);
        CHECK(near(v, r, 1e-3f));
    }

    // 2. tensor byte size overflow and alignment checks
    CHECK(eng::tensor_row_bytes(eng::TensorType::F32, 32) == 128);
    CHECK(eng::tensor_row_bytes(eng::TensorType::Q8_0, 32) == 34);
    CHECK(eng::tensor_row_bytes(eng::TensorType::Q4_0, 32) == 18);
    CHECK(eng::tensor_row_bytes(eng::TensorType::Q8_0, 31) == 0);
    CHECK(eng::tensor_row_bytes(eng::TensorType::Q4_0, 31) == 0);
    CHECK(eng::tensor_total_bytes(eng::TensorType::F32, UINT64_MAX, 2) == 0);

    // 3. F32 matmul
    {
        float w_data[6] = {1, 2, 3, 4, 5, 6}; // 2 rows x 3 cols
        float x[3] = {1, 0, -1};
        float out[2] = {0, 0};
        eng::Tensor w{w_data, eng::TensorType::F32, 3, 2};
        be->matmul(&w, x, out, 0, 2);
        CHECK(near(out[0], -2.0f));
        CHECK(near(out[1], -2.0f));
    }

    // 4. Q8_0 matmul (1 row x 32 cols)
    {
        eng::Q8Block blk{};
        blk.scale = eng::f32_to_f16(0.5f);
        for (int i = 0; i < 32; ++i) blk.qs[i] = 2; // dequant = 1.0f
        std::vector<float> x(32, 1.0f);
        float out = 0.0f;
        eng::Tensor w{&blk, eng::TensorType::Q8_0, 32, 1};
        be->matmul(&w, x.data(), &out, 0, 1);
        CHECK(near(out, 32.0f));
    }

    // 5. Q4_0 matmul (1 row x 32 cols)
    {
        eng::Q4Block blk{};
        blk.scale = eng::f32_to_f16(1.0f);
        // Low nibble = 9 (-> +1), high nibble = 10 (-> +2)
        for (int j = 0; j < 16; ++j) blk.qs[j] = static_cast<uint8_t>((10 << 4) | 9);
        std::vector<float> x(32, 1.0f);
        float out = 0.0f;
        eng::Tensor w{&blk, eng::TensorType::Q4_0, 32, 1};
        be->matmul(&w, x.data(), &out, 0, 1);
        CHECK(near(out, 16.0f * 1.0f + 16.0f * 2.0f));
    }

    // 6. RMSNorm
    {
        float in[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float wt[4] = {2.0f, 2.0f, 2.0f, 2.0f};
        float out[4] = {};
        be->rms_norm(in, wt, 0.0f, out, 4);
        for (int i = 0; i < 4; ++i) CHECK(near(out[i], 2.0f));
    }

    // 7. RoPE at pos=0 is identity (both pairings)
    {
        float freqs[2] = {1.0f, 0.1f};
        float x1[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float x2[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        be->rope(x1, 1, 4, 0, freqs, false);
        be->rope(x2, 1, 4, 0, freqs, true);
        for (int i = 0; i < 4; ++i) {
            CHECK(near(x1[i], static_cast<float>(i + 1)));
            CHECK(near(x2[i], static_cast<float>(i + 1)));
        }
    }

    // 8. SiLU mul
    {
        float gate[2] = {0.0f, 1.0f};
        float up[2] = {5.0f, 2.0f};
        float out[2] = {};
        be->silu_mul(gate, up, out, 2);
        CHECK(near(out[0], 0.0f));
        float expected = (1.0f / (1.0f + std::exp(-1.0f))) * 2.0f;
        CHECK(near(out[1], expected));
    }

    // 9. Sampler greedy & deterministic seeded sampling
    {
        float logits[4] = {-1.0f, 0.5f, 3.0f, 2.0f};
        eng::SamplerParams greedy{};
        greedy.temperature = 0.0f;
        eng::Sampler s_greedy(greedy);
        CHECK(s_greedy.sample(logits, 4) == 2);

        eng::SamplerParams seeded{};
        seeded.temperature = 0.8f;
        seeded.top_k = 3;
        seeded.top_p = 0.9f;
        seeded.seed = 12345;
        eng::Sampler a(seeded), b(seeded);
        for (int i = 0; i < 10; ++i) {
            CHECK(a.sample(logits, 4) == b.sample(logits, 4));
        }
    }

    // 10. NEON backend parity against scalar (when available)
    if (const auto* neon = eng::neon_backend(); neon != nullptr && neon->supported()) {
        // Odd-size F32 matmul
        float w_f32[2 * 7] = {1, -2, 3, -4, 5, -6, 7, -1, 0.5f, 2, 1.5f, -3, 4, -0.5f};
        float x_f32[7] = {0.5f, -1.0f, 2.0f, 0.25f, -0.75f, 1.5f, -2.0f};
        float out_s[2] = {}, out_n[2] = {};
        eng::Tensor wt_f32{w_f32, eng::TensorType::F32, 7, 2};
        be->matmul(&wt_f32, x_f32, out_s, 0, 2);
        neon->matmul(&wt_f32, x_f32, out_n, 0, 2);
        CHECK(near(out_s[0], out_n[0], 1e-3f));
        CHECK(near(out_s[1], out_n[1], 1e-3f));

        // Q8_0 matmul parity
        eng::Q8Block q8{};
        q8.scale = eng::f32_to_f16(0.25f);
        std::vector<float> x32(32);
        for (int i = 0; i < 32; ++i) {
            q8.qs[i] = static_cast<int8_t>(i - 16);
            x32[static_cast<size_t>(i)] = static_cast<float>(i % 5 - 2) * 0.5f;
        }
        float q8_s = 0.0f, q8_n = 0.0f;
        eng::Tensor wt_q8{&q8, eng::TensorType::Q8_0, 32, 1};
        be->matmul(&wt_q8, x32.data(), &q8_s, 0, 1);
        neon->matmul(&wt_q8, x32.data(), &q8_n, 0, 1);
        CHECK(near(q8_s, q8_n, 1e-3f));

        // Q4_0 matmul parity
        eng::Q4Block q4{};
        q4.scale = eng::f32_to_f16(0.5f);
        for (int j = 0; j < 16; ++j) {
            q4.qs[j] = static_cast<uint8_t>((((j + 3) & 0x0F) << 4) | ((15 - j) & 0x0F));
        }
        float q4_s = 0.0f, q4_n = 0.0f;
        eng::Tensor wt_q4{&q4, eng::TensorType::Q4_0, 32, 1};
        be->matmul(&wt_q4, x32.data(), &q4_s, 0, 1);
        neon->matmul(&wt_q4, x32.data(), &q4_n, 0, 1);
        CHECK(near(q4_s, q4_n, 1e-3f));

        // Odd-size RMSNorm parity
        float rm_in[5] = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f};
        float rm_w[5] = {0.5f, 1.0f, 1.5f, 2.0f, 0.25f};
        float rm_s[5] = {}, rm_n[5] = {};
        be->rms_norm(rm_in, rm_w, 1e-5f, rm_s, 5);
        neon->rms_norm(rm_in, rm_w, 1e-5f, rm_n, 5);
        for (int i = 0; i < 5; ++i) {
            CHECK(near(rm_s[i], rm_n[i], 1e-4f));
        }

        // Q8-activation dotprod parity for Q8_0 and Q4_0
        if (neon->quantize_q8 && neon->matmul_q8) {
            eng::Q8Act x_q8[1]{};
            neon->quantize_q8(x32.data(), x_q8, 32);
            float q8d = 0.0f, q4d = 0.0f;
            neon->matmul_q8(&wt_q8, x_q8, &q8d, 0, 1);
            neon->matmul_q8(&wt_q4, x_q8, &q4d, 0, 1);
            CHECK(near(q8_s, q8d, 0.1f));
            CHECK(near(q4_s, q4d, 0.2f));
        }
    }

    // 11. AVX2 backend parity against scalar (when available)
    if (const auto* avx2 = eng::avx2_backend(); avx2 != nullptr && avx2->supported()) {
        const uint16_t scale = eng::f32_to_f16(0.01f);
        check_matmul_q8<eng::Q8Block>(avx2, eng::TensorType::Q8_0, 32, [&](auto& b) { b.scale = scale; });
        check_matmul_q8<eng::Q4Block>(avx2, eng::TensorType::Q4_0, 32, [&](auto& b) { b.scale = scale; });
        check_matmul_q8<eng::Q4_1Block>(avx2, eng::TensorType::Q4_1, 32, [&](auto& b) { b.scale = b.min = scale; });
        check_matmul_q8<eng::Q5_0Block>(avx2, eng::TensorType::Q5_0, 32, [&](auto& b) { b.scale = scale; });
        check_matmul_q8<eng::Q4KBlock>(avx2, eng::TensorType::Q4_K, 256, [&](auto& b) { b.d = b.dmin = scale; });
        check_matmul_q8<eng::Q6KBlock>(avx2, eng::TensorType::Q6_K, 256, [&](auto& b) { b.d = scale; });

        // F16 weights, with a tail that does not fill a vector
        {
            std::vector<uint16_t> f16(2 * 37);
            std::vector<float> in(37);
            for (size_t i = 0; i < f16.size(); ++i) f16[i] = eng::f32_to_f16(0.37f * static_cast<float>(i % 11) - 1.5f);
            for (size_t i = 0; i < in.size(); ++i) in[i] = 0.25f * static_cast<float>(i % 7) - 0.6f;
            const eng::Tensor w{f16.data(), eng::TensorType::F16, 37, 2};
            float a[2] = {}, b[2] = {};
            be->matmul(&w, in.data(), a, 0, 2);
            avx2->matmul(&w, in.data(), b, 0, 2);
            CHECK(near(a[0], b[0]) && near(a[1], b[1]));
        }

        // SiLU over a full vector plus a tail, including saturating inputs
        const std::vector<float> gate = {-200.0f, -90.0f, -20.0f, -3.0f, -1.0f, -0.1f, 0.0f,
                                         0.1f, 1.0f, 3.0f, 20.0f, 90.0f, 200.0f};
        const std::vector<float> up(gate.size(), 1.5f);
        std::vector<float> silu_s(gate.size()), silu_a(gate.size());
        const int n = static_cast<int>(gate.size());
        be->silu_mul(gate.data(), up.data(), silu_s.data(), n);
        avx2->silu_mul(gate.data(), up.data(), silu_a.data(), n);
        for (size_t i = 0; i < gate.size(); ++i) {
            CHECK(near(silu_s[i], silu_a[i], 1e-5f * (1.0f + std::fabs(silu_s[i]))));
        }
    }

    // 12. RoPE rotates every head by the same angles
    for (bool neox : {false, true}) {
        const float freqs[2] = {1.0f, 0.1f};
        const float head[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float x[8] = {1.0f, 2.0f, 3.0f, 4.0f, 1.0f, 2.0f, 3.0f, 4.0f};
        be->rope(x, 2, 4, 7, freqs, neox);
        for (int i = 0; i < 2; ++i) {
            const int i0 = neox ? i : 2 * i;
            const int i1 = neox ? i + 2 : 2 * i + 1;
            const float c = std::cos(7.0f * freqs[i]);
            const float s = std::sin(7.0f * freqs[i]);
            for (int h = 0; h < 2; ++h) {
                CHECK(near(x[4 * h + i0], head[i0] * c - head[i1] * s));
                CHECK(near(x[4 * h + i1], head[i0] * s + head[i1] * c));
            }
        }
    }

    std::puts("test_scalar: PASS");
    return 0;
}
