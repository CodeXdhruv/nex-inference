#include "backend/backend.h"
#include "runtime/sampler.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

static bool near(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol;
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

    std::puts("test_scalar: PASS");
    return 0;
}
