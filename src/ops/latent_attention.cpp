// Multi-head latent attention: a token stores one short vector that all heads share, instead of a key and a value
// for each. The keys and values of a head are products of it with two small matrices.
//
// Nothing is unpacked here before it is needed. A score is q . (K c) = (K' q) . c, so each query is taken into the
// space of the stored vectors c, and the weighted sum of these is unpacked into the output of the head afterwards.
#include "model/layer.h"
#include "model/loader.h"
#include "ops/attention.h"
#include "ops/pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace eng {

namespace {

// Far above any real model; keeps products of sizes from overflowing before they are compared with tensors.
constexpr uint32_t kMaxSize = 1u << 16;

struct LatentAttention final : Mixer {
    // The query of a head has `fixed` values without positions, then `rot` with RoPE.
    Weight squeeze, q; // q reads the input, or the normalised output of squeeze if there is one
    Norm squeeze_norm;
    Weight pack; // [n_embd -> rank + rot]: what is stored, after a norm on the first and RoPE on the second part
    Norm pack_norm;
    std::vector<Weight> into; // [fixed -> rank] per head
    std::vector<Weight> back; // [rank -> value_dim] per head
    Weight out;

    size_t heads = 0;
    size_t fixed = 0;
    size_t rot = 0;
    size_t rank = 0;
    size_t value_dim = 0;
    float scale = 1.0f;
    float temperature = 0.0f; // as in Attention
    uint32_t temperature_ctx = 1;

    std::unique_ptr<LayerState> make_state(const Limits& limits) const override {
        return std::make_unique<KvState>(limits.ctx, 1, static_cast<uint32_t>(rank + rot), limits.kv, 0, limits.batch,
                                         WindowKind::Sliding, KvState::kNoValues);
    }
    Scratch scratch(const Limits& limits) const override;
    void forward(Pass& p, const Input& in, LayerState& state) const override;
};

Scratch LatentAttention::scratch(const Limits& limits) const {
    const size_t n = limits.batch;
    Scratch s;
    s.shared = scratch_bytes<float>(n * q.t.rows) + scratch_bytes<float>(n * (rank + rot)) + scratch_bytes<float>(n * out.t.cols) +
               scratch_bytes<Q8Act>(n * (out.t.cols / 32));
    if (squeeze) {
        s.shared += scratch_bytes<float>(n * squeeze.t.rows) + scratch_bytes<Q8Act>(n * (squeeze.t.rows / 32));
    }
    s.local = scratch_bytes<float>(n * fixed) + scratch_bytes<Q8Act>(n * (fixed / 32)) + scratch_bytes<float>(n * (rank + rot)) +
              scratch_bytes<float>(n * rank + rot) + scratch_bytes<Q8Act>(n * (rank / 32)) + scratch_bytes<float>(limits.ctx);
    return s;
}

void LatentAttention::forward(Pass& p, const Input& in, LayerState& state) const {
    KvState& kv = static_cast<KvState&>(state);
    const BackendOps& ops = p.ops();
    const int n = p.n();
    const size_t batch = static_cast<size_t>(n);
    const size_t stored = rank + rot;
    const size_t head = fixed + rot;
    const size_t od = out.t.cols;
    const size_t narrow = squeeze.t.rows;
    float* qs = p.shared<float>(batch * q.t.rows);
    float* cs = p.shared<float>(batch * stored);
    float* os = p.shared<float>(batch * od);
    Q8Act* oq = p.takes_int8(out) ? p.shared<Q8Act>(batch * (od / 32)) : nullptr;
    float* ss = squeeze ? p.shared<float>(batch * narrow) : nullptr;
    Q8Act* sq = squeeze && p.takes_int8(q) ? p.shared<Q8Act>(batch * (narrow / 32)) : nullptr;

    p.project({{squeeze ? &squeeze : &q, squeeze ? ss : qs, squeeze ? narrow : q.t.rows}, {&pack, cs, stored}}, in);
    const RopeAngles& angles = p.rope(0);
    const size_t half = static_cast<size_t>(angles.half);
    p.each(n, p.grain(8 * static_cast<int64_t>(stored + narrow)), [&](int t0, int t1) {
        for (size_t t = static_cast<size_t>(t0); t < static_cast<size_t>(t1); ++t) {
            float* c = cs + t * stored;
            apply_norm(ops, pack_norm, c, c);
            rotate(c + rank, angles.cos + t * half, angles.sin + t * half, angles.half, angles.pairs);
            kv.store(p.pos() + static_cast<uint32_t>(t), c, nullptr, ops);
            if (squeeze) {
                apply_norm(ops, squeeze_norm, ss + t * narrow, ss + t * narrow);
            }
            if (sq != nullptr) {
                ops.quantize_q8(ss + t * narrow, sq + t * (narrow / 32), narrow);
            }
        }
    });
    if (squeeze) {
        p.project({{&q, qs, q.t.rows}}, {ss, sq, squeeze.rows()});
    }

    // One item is one head of all tokens, from its queries to its output.
    float* xf = p.local<float>(batch * fixed);
    Q8Act* xq = p.local<Q8Act>(batch * (fixed / 32));
    float* query = p.local<float>(batch * stored);
    float* sum = p.local<float>(batch * rank + rot);
    Q8Act* sumq = p.local<Q8Act>(batch * (rank / 32));
    float* scores = p.local<float>(p.pos() + batch);
    const int64_t work = static_cast<int64_t>(batch) * static_cast<int64_t>(rank * (fixed + value_dim) + 2 * stored * (p.pos() + batch));
    p.each(static_cast<int>(heads), p.grain(work), [&](int h0, int h1) {
        for (size_t h = static_cast<size_t>(h0); h < static_cast<size_t>(h1); ++h) {
            for (size_t t = 0; t < batch; ++t) {
                const float* x = qs + t * q.t.rows + h * head;
                if (p.takes_int8(into[h])) {
                    ops.quantize_q8(x, xq + t * (fixed / 32), fixed);
                } else {
                    std::memcpy(xf + t * fixed, x, fixed * sizeof(float));
                }
            }
            p.mul(into[h], {xf, xq, static_cast<int>(fixed)}, 0, into[h].rows(), query, stored);
            for (size_t t = 0; t < batch; ++t) {
                const uint32_t pos = p.pos() + static_cast<uint32_t>(t);
                float* x = query + t * stored;
                std::memcpy(x + rank, qs + t * q.t.rows + h * head + fixed, rot * sizeof(float));
                rotate(x + rank, angles.cos + t * half, angles.sin + t * half, angles.half, angles.pairs);
                const float s = scale * (1.0f + temperature * std::log(1.0f + static_cast<float>(pos / temperature_ctx)));
                // `out` also receives the parts with positions, which nobody needs; the next token overwrites them.
                const KvQuery one{x, 0, static_cast<int>(pos + 1), scores, sum + t * rank};
                kv.score(ops, 0, &one, 1, s);
                softmax(ops, scores, one.n);
                kv.mix(ops, 0, &one, 1);
                if (p.takes_int8(back[h])) {
                    ops.quantize_q8(sum + t * rank, sumq + t * (rank / 32), rank);
                }
            }
            p.mul(back[h], {sum, sumq, static_cast<int>(rank)}, 0, back[h].rows(), os + h * value_dim, od);
        }
    });
    if (oq != nullptr) {
        p.each(n, p.grain(static_cast<int64_t>(od)), [&](int t0, int t1) {
            for (size_t t = static_cast<size_t>(t0); t < static_cast<size_t>(t1); ++t) {
                ops.quantize_q8(os + t * od, oq + t * (od / 32), od);
            }
        });
    }
    p.emit(out, {os, oq, out.cols()});
}

} // namespace

std::unique_ptr<Mixer> load_latent_attention(Loader& f, const Hparams& hp, uint32_t i) {
    auto a = std::make_unique<LatentAttention>();
    const uint64_t embd = hp.n_embd;
    const uint64_t heads = hp.n_heads[i];
    // Files whose head sizes are those of the stored vector give the real ones apart.
    uint32_t key = f.u32("attention.key_length_mla", hp.head_dim[0]);
    uint32_t value = f.u32("attention.value_length_mla", hp.value_dim[0]);
    const uint32_t rank = f.u32("attention.kv_lora_rank");
    const uint32_t rot = hp.rope[0].n_rot;
    if (key == rank + rot && value == rank) { // Ollama's converter has it the other way round
        key = hp.head_dim[0];
        value = hp.value_dim[0];
    }
    if (f.ok() && (key <= rot || key > kMaxSize || value == 0 || value > kMaxSize || rank == 0 || rank > kMaxSize)) {
        f.fail("invalid sizes for latent attention");
    }
    if (hp.has_rope[i] == 0 || hp.sliding[i] != 0) {
        f.fail("latent attention without positions or with a window is not supported");
    }
    if (!f.ok()) {
        return a;
    }
    const uint64_t fixed = key - rot;
    a->heads = heads;
    a->fixed = fixed;
    a->rot = rot;
    a->rank = rank;
    a->value_dim = value;
    if (f.has_tensor("attn_q_a.weight")) {
        const uint32_t narrow = f.u32("attention.q_lora_rank");
        if (narrow > kMaxSize) {
            f.fail("invalid attention.q_lora_rank");
            return a;
        }
        a->squeeze = f.weight("attn_q_a", embd, narrow);
        a->squeeze_norm = f.norm("attn_q_a_norm", narrow);
        a->q = f.weight("attn_q_b", narrow, heads * key);
    } else {
        a->q = f.weight("attn_q", embd, heads * key);
    }
    a->pack = f.weight("attn_kv_a_mqa", embd, rank + rot);
    a->pack_norm = f.norm("attn_kv_a_norm", rank);
    a->out = f.weight("attn_output", heads * value, embd);

    // Two layouts: one [fixed, rank, heads] and one [rank, value, heads], or for each head the rows that make its
    // keys and then those that make its values. The former are transposed here, which is done once and in floats.
    const bool split = f.has_tensor("attn_k_b.weight");
    const auto one_per_head = [&](const char* name, uint32_t rows) {
        if (f.has_tensor(name) && f.rows_in_file(name) != rows) {
            f.fail({name, " does not hold one matrix per head"});
        }
    };
    one_per_head("attn_k_b.weight", rank);
    one_per_head("attn_v_b.weight", value);
    a->into.reserve(heads);
    a->back.reserve(heads);
    for (uint64_t h = 0; h < heads && f.ok(); ++h) {
        if (split) {
            a->into.push_back(f.weight("attn_k_b", fixed, rank * heads, h * rank, rank));
            a->back.push_back(f.weight("attn_v_b", rank, value * heads, h * value, value));
        } else {
            const uint64_t both = fixed + value;
            Weight w;
            w.t = {f.transposed("attn_kv_b.weight", rank, both * heads, h * both, fixed), TensorType::F32, fixed, rank};
            a->into.push_back(w);
            a->back.push_back(f.weight("attn_kv_b", rank, both * heads, h * both + fixed, value));
        }
    }
    a->scale = hp.score_factor / std::sqrt(static_cast<float>(key));
    a->temperature = f.f32("attention.temperature_scale", 0.0f);
    if (a->temperature != 0.0f) {
        a->temperature_ctx = f.u32("attention.temperature_length");
        if (a->temperature_ctx == 0) {
            f.fail("invalid attention.temperature_length");
        }
    }
    return a;
}

} // namespace eng
