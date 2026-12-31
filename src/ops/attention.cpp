#include "ops/attention.h"

#include "model/layer.h"
#include "model/loader.h"
#include "ops/pass.h"

#include <algorithm>
#include <cmath>

namespace eng {

namespace {

void softmax(float* x, int n) {
    const float max = *std::max_element(x, x + n);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - max);
        sum += x[i];
    }
    const float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

// Queries that read the keys of one head together, so that each key is converted only once.
constexpr int kQueries = 8;

} // namespace

std::unique_ptr<Mixer> load_attention(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i) {
    auto a = std::make_unique<Attention>();
    if (hp.n_kv_heads[i] == 0 || hp.n_heads[i] % hp.n_kv_heads[i] != 0) {
        f.fail("attention.head_count is not a multiple of attention.head_count_kv");
        return a;
    }
    const uint32_t kind = hp.sliding[i] != 0 ? 1 : 0;
    const uint64_t embd = hp.n_embd;
    const uint64_t dim = hp.head_dim[kind];
    const uint64_t q_dim = hp.n_heads[i] * dim;
    const uint64_t kv_dim = hp.n_kv_heads[i] * dim;
    a->n_heads = static_cast<int>(hp.n_heads[i]);
    a->n_kv_heads = static_cast<int>(hp.n_kv_heads[i]);
    a->head_dim = static_cast<int>(dim);

    if (f.has_tensor("attn_qkv.weight")) {
        const uint64_t all = q_dim + 2 * kv_dim;
        a->q = f.weight("attn_qkv", embd, all, 0, q_dim);
        a->k = f.weight("attn_qkv", embd, all, q_dim, kv_dim);
        a->v = f.weight("attn_qkv", embd, all, q_dim + kv_dim, kv_dim);
    } else {
        a->q = f.weight("attn_q", embd, q_dim);
        a->k = f.weight("attn_k", embd, kv_dim);
        a->v = f.weight("attn_v", embd, kv_dim);
    }
    a->out = f.weight("attn_output", q_dim, embd);
    if (arch.ignores_out_bias) {
        a->out.bias = nullptr;
    }

    if (arch.qk_norm != QkNorm::None) {
        const bool full = arch.qk_norm == QkNorm::Full;
        const auto need = arch.qk_norm == QkNorm::HeadOptional ? Loader::Optional : Loader::Required;
        a->norm_per_head = !full && f.rows_in_file("attn_q_norm.weight") > 1;
        a->q_norm = f.norm("attn_q_norm", full ? q_dim : dim, need, a->norm_per_head ? hp.n_heads[i] : 1);
        a->k_norm = f.norm("attn_k_norm", full ? kv_dim : dim, a->q_norm ? Loader::Required : need,
                           a->norm_per_head ? hp.n_kv_heads[i] : 1);
        a->norm_place = full ? Attention::FullNorm
                             : arch.qk_norm == QkNorm::HeadPost ? Attention::HeadNormAfterRope : Attention::HeadNorm;
    }
    if (arch.gated) {
        const bool per_head = f.rows_in_file("attn_gate.weight") == hp.n_heads[i];
        a->gate = f.weight("attn_gate", embd, per_head ? hp.n_heads[i] : q_dim);
    }
    a->window = kind == 1 ? hp.window : 0;
    a->rope = hp.has_rope[i] != 0 ? static_cast<int>(kind) : -1;
    a->scale = hp.score_scale != 0.0f ? hp.score_scale : 1.0f / std::sqrt(static_cast<float>(dim));
    a->score_cap = hp.score_cap;
    a->temperature = hp.temperature;
    a->temperature_ctx = hp.rope[0].original_ctx;
    return a;
}

std::unique_ptr<LayerState> Attention::make_state(const Limits& limits) const {
    return std::make_unique<KvState>(limits.ctx, static_cast<uint32_t>(n_kv_heads), static_cast<uint32_t>(head_dim),
                                     limits.kv, window, limits.batch);
}

Scratch Attention::scratch(const Limits& limits) const {
    const size_t n = limits.batch;
    const size_t q_dim = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
    const size_t kv_dim = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
    Scratch s;
    s.shared = 3 * scratch_bytes<float>(n * q_dim) + 2 * scratch_bytes<float>(n * kv_dim) + scratch_bytes<Q8Act>(n * (q_dim / 32));
    s.local = kQueries * scratch_bytes<float>(limits.ctx);
    return s;
}

void Attention::norm_heads(const BackendOps& ops, const Norm& norm, float* x, int heads) const {
    if (!norm) {
        return;
    }
    Norm one = norm;
    for (int h = 0; h < heads; ++h, x += head_dim) {
        apply_norm(ops, one, x, x);
        if (norm_per_head) {
            one.w += head_dim;
        }
    }
}

// Q/K norm and position of one token.
void Attention::place(Pass& p, uint32_t t, float* qt, float* kt) const {
    if (norm_place == FullNorm) {
        if (q_norm) {
            apply_norm(p.ops(), q_norm, qt, qt);
            apply_norm(p.ops(), k_norm, kt, kt);
        }
    } else if (norm_place == HeadNorm) {
        norm_heads(p.ops(), q_norm, qt, n_heads);
        norm_heads(p.ops(), k_norm, kt, n_kv_heads);
    }
    if (rope >= 0) {
        const RopeAngles& a = p.rope(rope);
        const size_t first = static_cast<size_t>(t) * static_cast<size_t>(a.half);
        for (int h = 0; h < n_heads + n_kv_heads; ++h) {
            float* x = h < n_heads ? qt + h * head_dim : kt + (h - n_heads) * head_dim;
            rotate(x, a.cos + first, a.sin + first, a.half, a.pairs);
        }
    }
    if (norm_place == HeadNormAfterRope) {
        norm_heads(p.ops(), q_norm, qt, n_heads);
        norm_heads(p.ops(), k_norm, kt, n_kv_heads);
    }
    if (temperature != 0.0f) {
        const float s = 1.0f + temperature * std::log(1.0f + static_cast<float>((p.pos() + t) / temperature_ctx));
        for (int i = 0; i < n_heads * head_dim; ++i) {
            qt[i] *= s;
        }
    }
}

// Scales the output of head h by its gate. `g` holds the gate inputs of one token.
void Attention::apply_gate(const float* g, int h, float* o) const {
    const bool one_per_head = gate.rows() == n_heads;
    for (int d = 0; d < head_dim; ++d) {
        o[d] *= 1.0f / (1.0f + std::exp(-g[one_per_head ? h : h * head_dim + d]));
    }
}

// out = softmax(q . keys) . values, for queries that share a head of the cache.
void Attention::attend(Pass& p, const KvState& kv, int kv_head, const KvQuery* queries, int count) const {
    const BackendOps& ops = p.ops();
    const uint32_t head = static_cast<uint32_t>(kv_head);
    if (kv.type() == KvType::F16 && ops.kv_score == nullptr && score_cap == 0.0f) {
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
        softmax(q->scores, q->n);
    }
    kv.mix(ops, head, queries, count);
}

void Attention::forward(Pass& p, const Input& in, LayerState& state) const {
    KvState& kv = static_cast<KvState&>(state);
    const int n = p.n();
    const int q_dim = n_heads * head_dim;
    const size_t qd = static_cast<size_t>(q_dim);
    const size_t kd = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
    const size_t batch = static_cast<size_t>(n);
    float* qs = p.shared<float>(batch * qd);
    float* ks = p.shared<float>(batch * kd);
    float* vs = p.shared<float>(batch * kd);
    float* os = p.shared<float>(batch * qd);
    float* gs = gate ? p.shared<float>(batch * qd) : nullptr;

    if (gate) {
        p.project({{&q, qs, qd}, {&k, ks, kd}, {&v, vs, kd}, {&gate, gs, gate.t.rows}}, in);
    } else {
        p.project({{&q, qs, qd}, {&k, ks, kd}, {&v, vs, kd}}, in);
    }

    p.each(n, p.grain(8 * (q_dim + static_cast<int>(kd))), [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const size_t i = static_cast<size_t>(t);
            place(p, static_cast<uint32_t>(t), qs + i * qd, ks + i * kd);
            kv.store(p.pos() + static_cast<uint32_t>(t), ks + i * kd, vs + i * kd, p.ops());
        }
    });

    Q8Act* hq = p.takes_int8(out) ? p.shared<Q8Act>(batch * (qd / 32)) : nullptr;
    const bool whole_blocks = head_dim % 32 == 0; // a head can be rounded to int8 on its own
    const size_t max_keys = p.pos() + batch;
    float* scores[kQueries];
    for (float*& s : scores) {
        s = p.local<float>(max_keys);
    }

    // One item is one head of a run of tokens. Neighbouring items often read the same keys.
    const int per_kv_head = n_heads / n_kv_heads;
    const int runs = std::min(n, (4 * p.threads() + n_heads - 1) / n_heads);
    const int64_t work = 4LL * head_dim * static_cast<int64_t>(max_keys) * n / runs;
    p.each(n_heads * runs, p.grain(work), [&](int begin, int end) {
        KvQuery queries[kQueries];
        int count = 0;
        const auto finish = [&](int kv_head) {
            attend(p, kv, kv_head, queries, count);
            for (const KvQuery* o = queries; o != queries + count; ++o) {
                const size_t at = static_cast<size_t>(o->out - os);
                if (gate) {
                    apply_gate(gs + at / qd * gate.t.rows, static_cast<int>(at % qd) / head_dim, o->out);
                }
                if (hq != nullptr && whole_blocks) {
                    p.ops().quantize_q8(o->out, hq + at / 32, static_cast<uint64_t>(head_dim));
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
                const size_t at = static_cast<size_t>(t) * qd + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
                const uint32_t pos = p.pos() + static_cast<uint32_t>(t);
                const uint32_t first = kv.first_visible(pos);
                queries[count] = {qs + at, first, static_cast<int>(pos + 1 - first), scores[count], os + at};
                if (++count == kQueries || (t + 1 == t1 && !more)) {
                    finish(kv_head);
                }
            }
        }
    });
    if (hq != nullptr && !whole_blocks) {
        p.each(n, p.grain(q_dim), [&](int t0, int t1) {
            for (size_t t = static_cast<size_t>(t0); t < static_cast<size_t>(t1); ++t) {
                p.ops().quantize_q8(os + t * qd, hq + t * (qd / 32), qd);
            }
        });
    }
    p.emit(out, {os, hq, q_dim});
}

} // namespace eng
