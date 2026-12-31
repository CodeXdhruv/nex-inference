// Mixture of experts: a router picks a few of many small MLPs for each token and weighs their outputs.
//
// A batch is evaluated expert by expert rather than token by token, so the matrices of an expert are read once
// for all tokens that want it, and those of the others not at all. An MLP that every token goes through (the
// shared expert) is treated as one more expert.
#include "model/layer.h"
#include "model/loader.h"
#include "ops/mlp.h"
#include "ops/pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace eng {

namespace {

// Far above any real model; keeps products of sizes from overflowing before they are compared with tensors.
constexpr uint32_t kMaxExperts = 1u << 16;

struct Moe final : Ffn {
    // One token's use of one expert.
    struct Share {
        int token;
        float weight;
    };
    // All tokens of the batch that use an expert: `count` consecutive shares, sorted by token.
    struct Group {
        const Mlp* expert;
        int first;
        int count;
        size_t hidden; // where the hidden layer of the first share starts
    };

    Weight router;                 // [n_embd -> experts]
    const float* favour = nullptr; // [experts], added to the probabilities for the choice only
    std::vector<Mlp> experts;
    Mlp shared; // if shared.up
    Weight shared_gate;
    int n_used = 0;
    bool sigmoid = false;
    bool norm_weights = false;
    float weight_scale = 1.0f;

    size_t hidden_size(size_t n) const {
        return n * (static_cast<size_t>(n_used) * experts[0].down.t.cols + shared.down.t.cols * (shared.up ? 1 : 0));
    }
    Scratch scratch(const Limits& limits) const override;
    void forward(Pass& p, const Input& in) const override;

private:
    void choose(const float* logits, float* probs, int* picks, float* weights) const;
    int group(const int* picks, const float* weights, int n, Share* shares, Group* groups, int* counts) const;
};

// The n_used experts of one token, best first, and their weights.
void Moe::choose(const float* logits, float* probs, int* picks, float* weights) const {
    const int n = static_cast<int>(experts.size());
    const float max = *std::max_element(logits, logits + n);
    float sum = 0.0f;
    for (int e = 0; e < n; ++e) {
        probs[e] = sigmoid ? 1.0f / (1.0f + std::exp(-logits[e])) : std::exp(logits[e] - max);
        sum += probs[e];
    }
    const float inv = sigmoid ? 1.0f : 1.0f / sum;
    // Without a bias the logits give the same order, also where probabilities round to the same number.
    const auto score = [&](int e) { return favour != nullptr ? probs[e] * inv + favour[e] : logits[e]; };

    int found = 0;
    for (int e = 0; e < n; ++e) {
        const float s = score(e);
        if (found == n_used && !(s > score(picks[found - 1]))) {
            continue;
        }
        int at = found < n_used ? found++ : found - 1;
        for (; at > 0 && s > score(picks[at - 1]); --at) {
            picks[at] = picks[at - 1];
        }
        picks[at] = e;
    }

    float total = 0.0f;
    for (int i = 0; i < n_used; ++i) {
        weights[i] = probs[picks[i]] * inv;
        total += weights[i];
    }
    constexpr float kSmallest = 6.103515625e-5f; // as in llama.cpp: the smallest normal half float
    const float scale = weight_scale / (norm_weights ? std::max(total, kSmallest) : 1.0f);
    for (int i = 0; i < n_used; ++i) {
        weights[i] *= scale;
    }
}

// Sorts the choices of n tokens by expert. Returns the number of groups. `counts` has room for all experts.
int Moe::group(const int* picks, const float* weights, int n, Share* shares, Group* groups, int* counts) const {
    const int total = n * n_used;
    std::fill_n(counts, experts.size(), 0);
    for (int i = 0; i < total; ++i) {
        ++counts[picks[i]];
    }
    int n_groups = 0;
    int first = 0;
    for (size_t e = 0; e < experts.size(); ++e) {
        const int count = counts[e];
        if (count != 0) {
            groups[n_groups++] = {&experts[e], first, count, static_cast<size_t>(first) * experts[e].down.t.cols};
        }
        counts[e] = first; // where its next share goes
        first += count;
    }
    for (int i = 0; i < total; ++i) {
        shares[counts[picks[i]]++] = {i / n_used, weights[i]};
    }
    return n_groups;
}

// The inputs of the tokens of a group, one after the other: a part of `in`, or a copy in f and q.
Input gather(const Input& in, const Moe::Share* s, int count, float* f, Q8Act* q) {
    const size_t cols = static_cast<size_t>(in.cols);
    const size_t blocks = cols / 32;
    const size_t first = static_cast<size_t>(s[0].token);
    if (s[count - 1].token - s[0].token == count - 1) {
        return {in.f + first * cols, in.q != nullptr ? in.q + first * blocks : nullptr, in.cols};
    }
    for (size_t i = 0; i < static_cast<size_t>(count); ++i) {
        const size_t t = static_cast<size_t>(s[i].token);
        if (f != nullptr) {
            std::memcpy(f + i * cols, in.f + t * cols, cols * sizeof(float));
        }
        if (q != nullptr) {
            std::memcpy(q + i * blocks, in.q + t * blocks, blocks * sizeof(Q8Act));
        }
    }
    return {f, q, in.cols};
}

Scratch Moe::scratch(const Limits& limits) const {
    const size_t n = limits.batch;
    const size_t picked = n * static_cast<size_t>(n_used);
    const size_t cols = router.t.cols;
    Scratch s;
    s.shared = scratch_bytes<int>(picked) + scratch_bytes<float>(picked) + scratch_bytes<Share>(picked + n) +
               scratch_bytes<Group>(std::min(picked, experts.size()) + 1) + scratch_bytes<int>(experts.size()) +
               scratch_bytes<int>(1) + scratch_bytes<float>(hidden_size(n)) + scratch_bytes<Q8Act>(hidden_size(n) / 32);
    s.local = 2 * scratch_bytes<float>(experts.size()) + scratch_bytes<float>(n * cols) + scratch_bytes<Q8Act>(n * (cols / 32)) +
              scratch_bytes<float>(Mlp::work_size(n));
    return s;
}

void Moe::forward(Pass& p, const Input& in) const {
    const int n = p.n();
    const size_t batch = static_cast<size_t>(n);
    const size_t cols = static_cast<size_t>(in.cols);
    const size_t used = static_cast<size_t>(n_used);
    const size_t picked = batch * used;
    int* picks = p.shared<int>(picked);
    float* weights = p.shared<float>(picked);
    Share* shares = p.shared<Share>(picked + batch);
    Group* groups = p.shared<Group>(std::min(picked, experts.size()) + 1);
    int* counts = p.shared<int>(experts.size());
    int* n_groups = p.shared<int>(1);
    float* hf = p.shared<float>(hidden_size(batch));
    Q8Act* hq = p.shared<Q8Act>(hidden_size(batch) / 32);

    float* logits = p.local<float>(experts.size());
    float* probs = p.local<float>(experts.size());
    const auto route = [&](int t0, int t1) {
        for (size_t t = static_cast<size_t>(t0); t < static_cast<size_t>(t1); ++t) {
            const Input one{in.f + t * cols, in.q != nullptr ? in.q + t * (cols / 32) : nullptr, in.cols};
            p.mul(router, one, 1, 0, router.rows(), logits, 0);
            choose(logits, probs, picks + t * used, weights + t * used);
            if (shared.up) {
                Share& s = shares[picked + t];
                s = {static_cast<int>(t), 1.0f};
                if (shared_gate) {
                    p.mul(shared_gate, one, 1, 0, 1, &s.weight, 0);
                    s.weight = 1.0f / (1.0f + std::exp(-s.weight));
                }
            }
        }
    };
    const int grain = p.grain(static_cast<int64_t>(router.rows()) * in.cols);
    if (n > grain) {
        p.each(n, grain, route);
    }
    p.each(1, 1, [&](int, int) {
        if (n <= grain) {
            route(0, n);
        }
        int g = group(picks, weights, n, shares, groups, counts);
        if (shared.up) {
            groups[g++] = {&shared, static_cast<int>(picked), n, picked * experts[0].down.t.cols};
        }
        *n_groups = g;
    });

    // Every thread sees the finished groups: a step of one item ends with a barrier.
    const Group* end = groups + *n_groups;
    int rows = 0;
    int64_t hidden_work = 0;
    int64_t down_work = 0;
    for (const Group* g = groups; g != end; ++g) {
        const int width = (g->expert->up.rows() + kRowAlign - 1) / kRowAlign * kRowAlign;
        rows += width;
        hidden_work += static_cast<int64_t>(g->expert->hidden_work()) * g->count * width;
        down_work += static_cast<int64_t>(g->expert->down.cols()) * g->count;
    }

    // The hidden layers of all experts, their rows numbered as if they were one matrix.
    float* gf = p.local<float>(batch * cols);
    Q8Act* gq = p.local<Q8Act>(batch * (cols / 32));
    float* work = p.local<float>(Mlp::work_size(batch));
    p.each(rows, p.grain(hidden_work / rows * kRowAlign) * kRowAlign, [&](int begin, int finish) {
        int first = 0;
        for (const Group* g = groups; g != end && first < finish; ++g) {
            const Mlp& e = *g->expert;
            const int row0 = std::max(begin - first, 0);
            const int row1 = std::min(finish - first, e.up.rows());
            first += (e.up.rows() + kRowAlign - 1) / kRowAlign * kRowAlign;
            if (row0 < row1) {
                const bool int8 = p.takes_int8(e.up) && (!e.gate || p.takes_int8(e.gate));
                const bool floats = !p.takes_int8(e.up) || (e.gate && !p.takes_int8(e.gate));
                const Input x = gather(in, shares + g->first, g->count, floats ? gf : nullptr, int8 ? gq : nullptr);
                e.hidden(p, x, g->count, row0, row1, work, hf + g->hidden, hq + g->hidden / 32);
            }
        }
    });

    p.emit_rows(p.grain(down_work * kRowAlign) * kRowAlign, [&](int row0, int row1, float* out) {
        for (size_t t = 0; t < batch; ++t) {
            std::fill(out + t * cols + row0, out + t * cols + row1, 0.0f);
        }
        for (const Group* g = groups; g != end; ++g) {
            const Weight& down = g->expert->down;
            const Input x{hf + g->hidden, hq + g->hidden / 32, down.cols()};
            for (int row = row0; row < row1; row += kRowAlign) {
                const int m = std::min(kRowAlign, row1 - row);
                p.mul(down, x, g->count, row, row + m, work, kRowAlign);
                for (int i = 0; i < g->count; ++i) {
                    const Share& s = shares[g->first + i];
                    const float* y = work + i * kRowAlign;
                    float* o = out + static_cast<size_t>(s.token) * cols + row;
                    for (int r = 0; r < m; ++r) {
                        o[r] += s.weight * y[r];
                    }
                }
            }
        }
    });
}

} // namespace

std::unique_ptr<Ffn> load_moe(Loader& f, const Arch& arch, const Hparams& hp, uint32_t) {
    auto m = std::make_unique<Moe>();
    const uint64_t embd = hp.n_embd;
    const uint32_t count = f.u32("expert_count");
    const uint32_t used = f.u32("expert_used_count");
    if (f.ok() && (count == 0 || count > kMaxExperts || used == 0 || used > count)) {
        f.fail("invalid expert_count or expert_used_count");
    }
    m->n_used = static_cast<int>(used);
    m->router = f.weight("ffn_gate_inp", embd, count);
    m->favour = f.floats("exp_probs_b.bias", count, Loader::Optional);
    if (m->favour == nullptr) {
        m->favour = f.floats("exp_probs_b", count, Loader::Optional);
    }

    const uint32_t gating = f.u32("expert_gating_func", arch.gating == Gating::Softmax ? 1 : arch.gating == Gating::Sigmoid ? 2 : 0);
    if (gating != 1 && gating != 2) {
        f.fail(gating == 0 ? "missing metadata key: expert_gating_func" : "unsupported expert_gating_func");
    }
    m->sigmoid = gating == 2;
    m->norm_weights = f.flag("expert_weights_norm", arch.norm_expert_weights);
    const float scale = f.f32("expert_weights_scale", 0.0f);
    m->weight_scale = scale != 0.0f ? scale : 1.0f;
    if (f.u32("expert_group_count", 0) > 1) {
        f.fail("choosing experts by groups is not supported");
    }

    // [cols, rows, experts]; the gate and up matrices of an expert may be one, gate rows first.
    const bool fused = f.has_tensor("ffn_gate_up_exps.weight");
    const uint64_t ff = fused ? f.rows_in_file("ffn_gate_up_exps.weight") / 2 : f.rows_in_file("ffn_up_exps.weight");
    if (f.has_tensor("ffn_down_exps.weight") && f.rows_in_file("ffn_down_exps.weight") != embd) {
        f.fail("ffn_down_exps.weight does not hold one matrix per expert");
    }
    if (!f.ok()) {
        return m; // `count` sizes the list below
    }
    m->experts.resize(count);
    for (uint64_t e = 0; e < count && f.ok(); ++e) {
        Mlp& x = m->experts[e];
        x.activation = arch.activation;
        if (fused) {
            x.gate = f.weight("ffn_gate_up_exps", embd, 2 * ff * count, 2 * e * ff, ff);
            x.up = f.weight("ffn_gate_up_exps", embd, 2 * ff * count, (2 * e + 1) * ff, ff);
        } else {
            x.gate = f.weight("ffn_gate_exps", embd, ff * count, e * ff, ff);
            x.up = f.weight("ffn_up_exps", embd, ff * count, e * ff, ff);
        }
        x.down = f.weight("ffn_down_exps", ff, embd * count, e * embd, embd);
    }

    const bool given = f.has_tensor("ffn_down_shexp.weight");
    if (arch.shared_expert == SharedExpert::None || (arch.shared_expert == SharedExpert::Optional && !given)) {
        return m;
    }
    Mlp& s = m->shared;
    s.activation = arch.activation;
    if (f.has_tensor("ffn_gate_shexp.weight")) {
        const uint64_t width = f.rows_in_file("ffn_up_shexp.weight");
        s.gate = f.weight("ffn_gate_shexp", embd, width);
        s.up = f.weight("ffn_up_shexp", embd, width);
        s.down = f.weight("ffn_down_shexp", width, embd);
    } else {
        const uint64_t width = f.rows_in_file("ffn_up_shexp.weight") / 2;
        s.gate = f.weight("ffn_up_shexp", embd, 2 * width, 0, width);
        s.up = f.weight("ffn_up_shexp", embd, 2 * width, width, width);
        s.down = f.weight("ffn_down_shexp", width, embd);
    }
    if (arch.shared_expert == SharedExpert::Gated) {
        m->shared_gate = f.weight("ffn_gate_inp_shexp", embd, 1);
    }
    return m;
}

} // namespace eng
