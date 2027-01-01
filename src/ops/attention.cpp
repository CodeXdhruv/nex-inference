#include "ops/attention.h"

#include "model/layer.h"
#include "model/loader.h"
#include "ops/pass.h"

#include <algorithm>
#include <cmath>

namespace eng {

namespace {

// Queries that read the keys of one head together, so that each key is converted only once.
constexpr int kQueries = 16;

} // namespace

void softmax(const BackendOps& ops, float* x, int n) {
    (ops.softmax != nullptr ? ops.softmax : scalar_backend()->softmax)(x, n);
}

std::unique_ptr<Mixer> load_attention(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i) {
    auto a = std::make_unique<Attention>();
    if (hp.n_kv_heads[i] == 0 || hp.n_heads[i] % hp.n_kv_heads[i] != 0) {
        f.fail("attention.head_count is not a multiple of attention.head_count_kv");
        return a;
    }
    const uint32_t kind = hp.sliding[i] != 0 ? 1 : 0;
    if (arch.gate_in_q && hp.value_dim[kind] != hp.head_dim[kind]) { // the gates of a head are as many as its queries
        f.fail("attention.key_length and value_length differ");
        return a;
    }
    const uint64_t embd = hp.n_embd;
    const uint64_t dim = hp.head_dim[kind];
    const uint64_t q_dim = hp.n_heads[i] * dim;
    const uint64_t k_dim = hp.n_kv_heads[i] * dim;
    const uint64_t v_dim = hp.n_kv_heads[i] * static_cast<uint64_t>(hp.value_dim[kind]);
    const uint64_t out_dim = hp.n_heads[i] * static_cast<uint64_t>(hp.value_dim[kind]);
    a->n_heads = static_cast<int>(hp.n_heads[i]);
    a->n_kv_heads = static_cast<int>(hp.n_kv_heads[i]);
    a->head_dim = static_cast<int>(dim);
    a->value_dim = static_cast<int>(hp.value_dim[kind]);

    a->gate_in_q = arch.gate_in_q;
    const bool own_kv = hp.kv_layer[i] == i;
    if (f.has_tensor("attn_qkv.weight") && !a->gate_in_q) {
        const uint64_t all = q_dim + k_dim + v_dim;
        a->q = f.weight("attn_qkv", embd, all, 0, q_dim);
        if (own_kv) {
            a->k = f.weight("attn_qkv", embd, all, q_dim, k_dim);
            a->v = f.weight("attn_qkv", embd, all, q_dim + k_dim, v_dim);
        }
    } else {
        a->q = f.weight("attn_q", embd, a->gate_in_q ? 2 * q_dim : q_dim);
        if (own_kv) {
            a->k = f.weight("attn_k", embd, k_dim);
            a->v = f.weight(arch.keys_as_values && !f.has_tensor("attn_v.weight") ? "attn_k" : "attn_v", embd, v_dim);
        } else { // may be there all the same
            f.tensor("attn_k.weight", embd, k_dim, Loader::Optional);
            f.tensor("attn_v.weight", embd, v_dim, Loader::Optional);
        }
    }
    a->out = f.weight(f.has_tensor("attn_out.weight") ? "attn_out" : "attn_output", out_dim, embd); // Ollama's gpt-oss
    if (arch.ignores_out_bias) {
        a->out.bias = nullptr;
    }

    const bool has_norm = arch.no_qk_norm_experts == 0 || arch.no_qk_norm_experts != f.u32("expert_count", 0);
    if (arch.qk_norm == QkNorm::UnitPost) {
        if (has_norm && hp.has_rope[i] != 0) {
            a->q_norm = a->k_norm = f.scaled_norm(nullptr, dim, 1.0f);
            a->norm_place = Attention::HeadNormAfterRope;
        }
    } else if (arch.qk_norm != QkNorm::None) {
        const bool full = arch.qk_norm == QkNorm::Full;
        const auto need = arch.qk_norm == QkNorm::HeadOptional ? Loader::Optional : Loader::Required;
        a->norm_per_head = !full && f.rows_in_file("attn_q_norm.weight") > 1;
        a->q_norm = f.norm("attn_q_norm", full ? q_dim : dim, need, a->norm_per_head ? hp.n_heads[i] : 1);
        a->k_norm = f.norm("attn_k_norm", full ? k_dim : dim, a->q_norm && own_kv ? Loader::Required : Loader::Optional,
                           a->norm_per_head ? hp.n_kv_heads[i] : 1);
        a->norm_place = full ? Attention::FullNorm
                             : arch.qk_norm == QkNorm::HeadPost ? Attention::HeadNormAfterRope : Attention::HeadNorm;
    }
    if (arch.norm_values) {
        a->v_norm = f.scaled_norm(nullptr, hp.value_dim[kind], 1.0f);
    }
    if (arch.gated) {
        const bool per_head = f.rows_in_file("attn_gate.weight") == hp.n_heads[i];
        a->gate = f.weight("attn_gate", embd, per_head ? hp.n_heads[i] : out_dim);
        a->softplus_gate = arch.softplus_gate;
    }
    a->sinks = f.floats(f.has_tensor("attn_sinks") ? "attn_sinks" : "attn_sinks.weight", hp.n_heads[i], arch.sinks ? Loader::Required : Loader::Optional);
    a->window = kind == 1 ? hp.window : 0;
    a->window_kind = arch.window_chunks ? WindowKind::Chunks : WindowKind::Sliding;
    a->rope = hp.has_rope[i] != 0 ? static_cast<int>(kind) : -1;
    a->scale = hp.score_scale != 0.0f ? hp.score_scale : 1.0f / std::sqrt(static_cast<float>(dim));
    a->score_cap = hp.score_cap;
    const float value_scale = f.f32("attention.value_scale", 1.0f);
    a->value_scale = value_scale != 0.0f ? value_scale : 1.0f;
    a->temperature = hp.temperature;
    a->temperature_ctx = hp.rope[0].original_ctx;
    if (arch.full_temperature && hp.has_rope[i] == 0) {
        a->temperature = 0.1f;
        a->temperature_ctx = hp.window;
        a->temperature_shift = 1;
    }
    return a;
}

std::unique_ptr<LayerState> Attention::make_state(const Limits& limits) const {
    return std::make_unique<KvState>(limits.ctx, static_cast<uint32_t>(n_kv_heads), static_cast<uint32_t>(head_dim),
                                     limits.kv, window, limits.batch, window_kind, static_cast<uint32_t>(value_dim));
}

Scratch Attention::scratch(const Limits& limits) const {
    const size_t n = limits.batch;
    const size_t q_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
    const size_t out_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(value_dim);
    const size_t k_dim = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
    const size_t v_dim = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(value_dim);
    Scratch s;
    s.shared = scratch_bytes<float>(n * q_dim) + 2 * scratch_bytes<float>(n * out_dim) + scratch_bytes<float>(n * k_dim) +
               scratch_bytes<float>(n * v_dim) + scratch_bytes<Q8Act>(n * (out_dim / 32));
    if (gate_in_q) {
        s.shared += scratch_bytes<float>(n * 2 * q_dim);
    }
    s.local = kQueries * scratch_bytes<float>(static_cast<size_t>(limits.ctx) + 1);
    return s;
}

void Attention::norm_heads(const BackendOps& ops, const Norm& norm, float* x, int heads, bool per_head) const {
    if (!norm) {
        return;
    }
    Norm one = norm;
    for (int h = 0; h < heads; ++h, x += norm.n) {
        apply_norm(ops, one, x, x);
        if (per_head) {
            one.w += norm.n;
        }
    }
}

// Norms and position of one token.
void Attention::place(Pass& p, uint32_t t, float* qt, float* kt, float* vt) const {
    const int kv_heads = k ? n_kv_heads : 0;
    const auto norm_qk = [&] {
        norm_heads(p.ops(), q_norm, qt, n_heads, norm_per_head);
        norm_heads(p.ops(), k_norm, kt, kv_heads, norm_per_head);
    };
    norm_heads(p.ops(), v_norm, vt, kv_heads, false);
    if (value_scale != 1.0f) {
        std::for_each(vt, vt + kv_heads * value_dim, [&](float& x) { x *= value_scale; });
    }
    if (norm_place == FullNorm) {
        if (q_norm) {
            apply_norm(p.ops(), q_norm, qt, qt);
            apply_norm(p.ops(), k_norm, kt, kt);
        }
    } else if (norm_place == HeadNorm) {
        norm_qk();
    }
    if (rope >= 0) {
        const RopeAngles& a = p.rope(rope);
        const size_t first = static_cast<size_t>(t) * static_cast<size_t>(a.half);
        for (int h = 0; h < n_heads + kv_heads; ++h) {
            float* x = h < n_heads ? qt + h * head_dim : kt + (h - n_heads) * head_dim;
            rotate(x, a.cos + first, a.sin + first, a.half, a.pairs);
        }
    }
    if (norm_place == HeadNormAfterRope) {
        norm_qk();
    }
    if (temperature != 0.0f) {
        const float s = 1.0f + temperature * std::log(1.0f + static_cast<float>((p.pos() + t + temperature_shift) / temperature_ctx));
        for (int i = 0; i < n_heads * head_dim; ++i) {
            qt[i] *= s;
        }
    }
}

// Scales the output of head h by its gate. `g` holds the gate inputs of one token.
void Attention::apply_gate(const float* g, int h, float* o) const {
    const bool one_per_head = gate.rows() == n_heads;
    for (int d = 0; d < value_dim; ++d) {
        const float x = g[one_per_head ? h : h * value_dim + d];
        o[d] *= softplus_gate ? softplus(x) : 1.0f / (1.0f + std::exp(-x));
    }
}

// out = softmax(q . keys) . values, for queries that share a head of the cache. With sinks, scores[n] holds
// the score of the extra key.
void Attention::attend(Pass& p, const KvState& kv, int kv_head, const KvQuery* queries, int count) const {
    const BackendOps& ops = p.ops();
    const uint32_t head = static_cast<uint32_t>(kv_head);
    if (kv.type() == KvType::F16 && ops.kv_score == nullptr && score_cap == 0.0f && sinks == nullptr && value_dim == head_dim) {
        // The backend has attention as one piece only.
        for (const KvQuery* q = queries; q != queries + count; ++q) {
            AttnArgs a{};
            a.q = q->q;
            a.k_cache = reinterpret_cast<const uint16_t*>(kv.k_row(head, q->first));
            a.v_cache = reinterpret_cast<const uint16_t*>(kv.v_row(head, q->first));
            a.out = q->out;
            a.scores = q->scores;
            a.n_heads = 1;
            a.n_kv_heads = 1;
            a.head_dim = head_dim;
            a.seq_len = q->n;
            a.max_ctx = q->n;
            a.scale = scale;
            ops.attention(&a, 0, 1);
        }
        return;
    }
    kv.score(ops, head, queries, count, scale);
    for (const KvQuery* q = queries; q != queries + count; ++q) {
        if (score_cap != 0.0f) {
            for (int i = 0; i < q->n; ++i) {
                q->scores[i] = score_cap * std::tanh(q->scores[i] / score_cap);
            }
        }
        softmax(ops, q->scores, sinks != nullptr ? q->n + 1 : q->n);
    }
    kv.mix(ops, head, queries, count);
}

void Attention::forward(Pass& p, const Input& in, LayerState& state) const {
    KvState& kv = static_cast<KvState&>(state);
    const int n = p.n();
    const int out_dim = n_heads * value_dim;
    const size_t qd = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
    const size_t od = static_cast<size_t>(out_dim);
    const size_t kd = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
    const size_t vd = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(value_dim);
    const size_t batch = static_cast<size_t>(n);
    float* qs = p.shared<float>(batch * qd);
    float* ks = p.shared<float>(batch * kd);
    float* vs = p.shared<float>(batch * vd);
    float* os = p.shared<float>(batch * od);
    float* gs = gate || gate_in_q ? p.shared<float>(batch * od) : nullptr;
    float* both = gate_in_q ? p.shared<float>(batch * 2 * qd) : nullptr;

    p.project({{&q, gate_in_q ? both : qs, q.t.rows}, {&k, ks, kd}, {&v, vs, vd}, {&gate, gs, gate.t.rows}}, in);
    p.each(n, p.grain(8 * static_cast<int64_t>(qd + kd)), [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const size_t i = static_cast<size_t>(t);
            for (size_t d = 0; gate_in_q && d < qd; d += static_cast<size_t>(head_dim)) {
                std::copy_n(both + 2 * (i * qd + d), head_dim, qs + i * qd + d);
                std::copy_n(both + 2 * (i * qd + d) + head_dim, head_dim, gs + i * qd + d);
            }
            place(p, static_cast<uint32_t>(t), qs + i * qd, ks + i * kd, vs + i * vd);
            if (k) {
                kv.store(p.pos() + static_cast<uint32_t>(t), ks + i * kd, vs + i * vd, p.ops());
            }
        }
    });

    Q8Act* hq = p.takes_int8(out) ? p.shared<Q8Act>(batch * (od / 32)) : nullptr;
    const bool whole_blocks = value_dim % 32 == 0; // a head can be rounded to int8 on its own
    const size_t max_keys = p.pos() + batch;
    float* scores[kQueries];
    for (float*& s : scores) {
        s = p.local<float>(max_keys + 1);
    }

    // One item is one head of a run of tokens. Neighbouring items often read the same keys.
    const int per_kv_head = n_heads / n_kv_heads;
    const int runs = std::min(n, (4 * p.threads() + n_heads - 1) / n_heads);
    const int64_t work = 2LL * (head_dim + value_dim) * static_cast<int64_t>(max_keys) * n / runs;
    p.each(n_heads * runs, p.grain(work), [&](int begin, int end) {
        KvQuery queries[kQueries];
        int count = 0;
        const auto finish = [&](int kv_head) {
            attend(p, kv, kv_head, queries, count);
            for (const KvQuery* o = queries; o != queries + count; ++o) {
                const size_t at = static_cast<size_t>(o->out - os);
                if (gs != nullptr) {
                    apply_gate(gs + at / od * (gate ? gate.t.rows : od), static_cast<int>(at % od) / value_dim, o->out);
                }
                if (hq != nullptr && whole_blocks) {
                    p.ops().quantize_q8(o->out, hq + at / 32, static_cast<uint64_t>(value_dim));
                }
            }
            count = 0;
        };
        for (int i = begin; i < end; ++i) {
            const int h = i / runs;
            const int kv_head = h / per_kv_head;
            const bool more = i + 1 < end && (i + 1) / runs / per_kv_head == kv_head;
            const int t1 = (i % runs + 1) * n / runs;
            for (int t = i % runs * n / runs; t < t1; ++t) {
                const float* query = qs + static_cast<size_t>(t) * qd + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
                const size_t at = static_cast<size_t>(t) * od + static_cast<size_t>(h) * static_cast<size_t>(value_dim);
                const uint32_t pos = p.pos() + static_cast<uint32_t>(t);
                const uint32_t first = kv.first_visible(pos);
                const int keys = static_cast<int>(pos + 1 - first);
                if (sinks != nullptr) {
                    scores[count][keys] = sinks[h];
                }
                queries[count] = {query, first, keys, scores[count], os + at};
                if (++count == kQueries || (t + 1 == t1 && !more)) {
                    finish(kv_head);
                }
            }
        }
    });
    if (hq != nullptr && !whole_blocks) {
        p.each(n, p.grain(out_dim), [&](int t0, int t1) {
            for (size_t t = static_cast<size_t>(t0); t < static_cast<size_t>(t1); ++t) {
                p.ops().quantize_q8(os + t * od, hq + t * (od / 32), od);
            }
        });
    }
    p.emit(out, {os, hq, out_dim});
}

} // namespace eng
