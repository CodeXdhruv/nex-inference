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
#include <limits>
#include <vector>

namespace eng {

namespace {

// Far above any real model; keeps products of sizes from overflowing before they are compared with tensors.
constexpr uint32_t kMaxExperts = 1u << 16;
constexpr uint32_t kMaxGroups = 64; // they are compared pair by pair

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
    const float* favour = nullptr; // [experts], added to the probabilities (or logits) for the choice only
    bool favour_logits = false;
    std::vector<Mlp> experts;
    const float* output_scale = nullptr; // [experts]
    Mlp shared; // if shared.up
    Weight shared_gate;

    // If the experts have norms of their own, they and the router read the residual stream through them, and
    // `in` is for the shared expert alone.
    Norm router_norm, expert_norm;
    Norm expert_post, shared_post;
    bool early_router = false; // the router reads Pass::layer_input()

    int n_used = 0;
    int n_groups = 1;      // experts come in groups of equal size
    int n_groups_used = 1; // and are chosen from the best of them only
    bool sigmoid = false;
    bool norm_weights = false;
    bool weigh_input = false; // the weight of an expert multiplies its input
    float weight_scale = 1.0f;
    float shared_scale = 1.0f;

    size_t hidden_size(size_t n) const {
        return n * (static_cast<size_t>(n_used) * experts[0].down.t.cols + shared.down.t.cols * (shared.up ? 1 : 0));
    }
    Scratch scratch(const Limits& limits) const override;
    void forward(Pass& p, const Input& in) const override;

private:
    void choose(const float* logits, float* probs, float* scores, int* picks, float* weights) const;
    void keep_best_groups(float* scores) const;
    void add_down(const Pass& p, const Group& g, const Share* shares, int row0, int row1, const float* f, const Q8Act* q,
                  float* work, float* out) const;
    int group(const int* picks, const float* weights, int n, Share* shares, Group* groups, int* counts) const;
};

// Leaves only the experts of the best groups in the running. A group is as good as its two best experts together.
void Moe::keep_best_groups(float* scores) const {
    const int size = static_cast<int>(experts.size()) / n_groups;
    const auto strength = [&](int g) {
        float top[2] = {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        for (const float* s = scores + g * size; s != scores + (g + 1) * size; ++s) {
            top[1] = std::max(top[1], std::min(*s, top[0]));
            top[0] = std::max(top[0], *s);
        }
        return top[0] + top[1];
    };
    for (int g = 0; g < n_groups; ++g) {
        const float own = strength(g);
        int better = 0;
        for (int other = 0; other < n_groups; ++other) { // the best ones are always still there
            const float s = strength(other);
            better += s > own || (s == own && other < g);
        }
        if (better >= n_groups_used) {
            std::fill_n(scores + g * size, size, -std::numeric_limits<float>::infinity());
        }
    }
}

// The n_used experts of one token, best first, and their weights.
void Moe::choose(const float* logits, float* probs, float* scores, int* picks, float* weights) const {
    const int n = static_cast<int>(experts.size());
    const float max = *std::max_element(logits, logits + n);
    float sum = 0.0f;
    for (int e = 0; e < n; ++e) {
        probs[e] = sigmoid ? 1.0f / (1.0f + std::exp(-logits[e])) : std::exp(logits[e] - max);
        sum += probs[e];
    }
    const float inv = sigmoid ? 1.0f : 1.0f / sum;
    // Without a bias the logits give the same order, also where probabilities round to the same number. That is
    // not true of the sums that groups compete with.
    const bool by_logit = favour_logits || (favour == nullptr && n_groups == 1);
    for (int e = 0; e < n; ++e) {
        scores[e] = (by_logit ? logits[e] : probs[e] * inv) + (favour != nullptr ? favour[e] : 0.0f);
    }
    if (n_groups > 1) {
        keep_best_groups(scores);
    }

    int found = 0;
    for (int e = 0; e < n; ++e) {
        const float s = scores[e];
        if (found == n_used && !(s > scores[picks[found - 1]])) {
            continue;
        }
        int at = found < n_used ? found++ : found - 1;
        for (; at > 0 && s > scores[picks[at - 1]]; --at) {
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
        weights[i] *= scale * (output_scale != nullptr ? output_scale[picks[i]] : 1.0f);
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

// The inputs of the tokens of a group, one after the other: a part of `in`, or a copy in f and q, which can be weighed.
Input gather(const Input& in, const Moe::Share* s, int count, bool weigh, float* f, Q8Act* q) {
    const size_t cols = static_cast<size_t>(in.cols);
    const size_t blocks = cols / 32;
    const size_t first = static_cast<size_t>(s[0].token);
    if (!weigh && s[count - 1].token - s[0].token == count - 1) {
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
        if (weigh) {
            for (size_t c = 0; f != nullptr && c < cols; ++c) {
                f[i * cols + c] *= s[i].weight;
            }
            for (size_t b = 0; q != nullptr && b < blocks; ++b) {
                q[i * blocks + b].scale *= s[i].weight;
            }
        }
    }
    return {f, q, in.cols};
}

// Rows [row0, row1) of the output of one expert, weighed, are added to out [n][n_embd] for its tokens. f and q:
// the hidden layers of all experts.
void Moe::add_down(const Pass& p, const Group& g, const Share* shares, int row0, int row1, const float* f, const Q8Act* q,
                   float* work, float* out) const {
    const Weight& down = g.expert->down;
    const Input x{f + g.hidden, q + g.hidden / 32, down.cols()};
    for (int row = row0; row < row1; row += kRowAlign) {
        const int m = std::min(kRowAlign, row1 - row);
        p.mul(down, x, g.count, row, row + m, work, kRowAlign);
        for (int i = 0; i < g.count; ++i) {
            const Share& s = shares[g.first + i];
            const float* y = work + i * kRowAlign;
            float* o = out + static_cast<size_t>(s.token) * down.t.rows + row;
            const float weight = weigh_input ? 1.0f : s.weight;
            for (int r = 0; r < m; ++r) {
                o[r] += weight * y[r];
            }
        }
    }
}

Scratch Moe::scratch(const Limits& limits) const {
    const size_t n = limits.batch;
    const size_t picked = n * static_cast<size_t>(n_used);
    const size_t cols = router.t.cols;
    Scratch s;
    s.shared = scratch_bytes<int>(picked) + scratch_bytes<float>(picked) + scratch_bytes<Share>(picked + n) +
               scratch_bytes<Group>(std::min(picked, experts.size()) + 1) + scratch_bytes<int>(experts.size()) +
               scratch_bytes<int>(1) + scratch_bytes<float>(hidden_size(n)) + scratch_bytes<Q8Act>(hidden_size(n) / 32);
    s.local = 3 * scratch_bytes<float>(experts.size()) + scratch_bytes<float>(n * cols) + scratch_bytes<Q8Act>(n * (cols / 32)) +
              scratch_bytes<float>(Mlp::work_size(n));
    if (expert_norm) {
        s.shared += 3 * scratch_bytes<float>(n * cols) + scratch_bytes<Q8Act>(n * (cols / 32));
        s.local += scratch_bytes<float>(cols);
    }
    s.local += scratch_bytes<Q8Act>(cols / 32);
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

    // What the experts read, and the router for one token.
    Input expert_in = in;
    float* ef = nullptr;
    Q8Act* eq = nullptr;
    float* rf = nullptr;
    Q8Act* rq = p.local<Q8Act>(cols / 32);
    if (expert_norm) {
        ef = p.shared<float>(batch * cols);
        eq = in.q != nullptr ? p.shared<Q8Act>(batch * (cols / 32)) : nullptr;
        rf = p.local<float>(cols);
        expert_in = {ef, eq, in.cols};
    }

    float* logits = p.local<float>(experts.size());
    float* probs = p.local<float>(experts.size());
    float* scores = p.local<float>(experts.size());
    const auto route = [&](int t0, int t1) {
        for (size_t t = static_cast<size_t>(t0); t < static_cast<size_t>(t1); ++t) {
            Input one{in.f + t * cols, in.q != nullptr ? in.q + t * (cols / 32) : nullptr, in.cols};
            if (expert_norm) {
                const float* x = p.residual() + t * cols;
                apply_norm(p.ops(), expert_norm, x, ef + t * cols);
                apply_norm(p.ops(), router_norm, x, rf);
                if (in.q != nullptr) {
                    p.ops().quantize_q8(ef + t * cols, eq + t * (cols / 32), cols);
                }
                one.f = rf;
            } else if (early_router) {
                one.f = p.layer_input() + t * cols;
            }
            if (one.q != nullptr && (expert_norm || early_router)) {
                p.ops().quantize_q8(one.f, rq, cols);
                one.q = rq;
            }
            p.mul(router, one, 1, 0, router.rows(), logits, 0);
            choose(logits, probs, scores, picks + t * used, weights + t * used);
            if (shared.up) {
                Share& s = shares[picked + t];
                s = {static_cast<int>(t), shared_scale};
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
                const bool int8 = p.takes_int8(e.up) || (e.gate && p.takes_int8(e.gate)); // the two may have different types
                const bool floats = !p.takes_int8(e.up) || (e.gate && !p.takes_int8(e.gate));
                const bool own = g->expert != &shared;
                const Input x = gather(own ? expert_in : in, shares + g->first, g->count, weigh_input && own, floats ? gf : nullptr, int8 ? gq : nullptr);
                e.hidden(p, x, g->count, row0, row1, work, hf + g->hidden, hq + g->hidden / 32);
            }
        }
    });

    const int down_grain = p.grain(down_work * kRowAlign) * kRowAlign;
    const auto clear = [&](float* out, int row0, int row1) {
        for (size_t t = 0; t < batch; ++t) {
            std::fill(out + t * cols + row0, out + t * cols + row1, 0.0f);
        }
    };
    if (!expert_post) {
        p.emit_rows(down_grain, [&](int row0, int row1, float* out) {
            clear(out, row0, row1);
            for (const Group* g = groups; g != end; ++g) {
                add_down(p, *g, shares, row0, row1, hf, hq, work, out);
            }
        });
        return;
    }
    // The two sums are normalised before they are added.
    float* sum = p.shared<float>(batch * cols);
    float* beside = p.shared<float>(batch * cols);
    p.each(router.cols(), down_grain, [&](int row0, int row1) {
        clear(sum, row0, row1);
        clear(beside, row0, row1);
        for (const Group* g = groups; g != end; ++g) {
            add_down(p, *g, shares, row0, row1, hf, hq, work, g->expert == &shared ? beside : sum);
        }
    });
    p.each(n, p.grain(2 * in.cols), [&](int t0, int t1) {
        for (size_t t = static_cast<size_t>(t0) * cols; t < static_cast<size_t>(t1) * cols; t += cols) {
            apply_norm(p.ops(), expert_post, sum + t, sum + t);
            apply_norm(p.ops(), shared_post, beside + t, beside + t);
            for (size_t i = t; i < t + cols; ++i) {
                sum[i] += beside[i];
            }
        }
    });
    p.emit(sum);
}

} // namespace

std::unique_ptr<Ffn> load_moe(Loader& f, const Arch& arch, const Hparams& hp, uint32_t i) {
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

    const bool sigmoid = arch.gating == Gating::Sigmoid || arch.sigmoid_vocab == hp.n_vocab;
    const uint32_t gating = f.u32("expert_gating_func", sigmoid ? 2 : arch.gating == Gating::Softmax ? 1 : 0);
    if (gating != 1 && gating != 2) {
        f.fail(gating == 0 ? "missing metadata key: expert_gating_func" : "unsupported expert_gating_func");
    }
    m->sigmoid = gating == 2;
    m->favour_logits = arch.favour_logits;
    m->early_router = arch.early_router;
    m->weigh_input = arch.weigh_input;
    m->norm_weights = f.flag("expert_weights_norm", arch.norm_expert_weights);
    const float scale = f.f32("expert_weights_scale", 0.0f);
    m->weight_scale = scale != 0.0f ? scale : 1.0f;
    if (const uint32_t groups = f.u32("expert_group_count", 0); groups > 1) {
        const uint32_t best = f.u32("expert_group_used_count");
        if (f.ok() && (groups > kMaxGroups || count % groups != 0 || count == groups || best == 0 || best > groups || used > count / groups * best)) {
            f.fail("invalid expert_group_count or expert_group_used_count");
        }
        if (arch.favour_logits || arch.weigh_input) { // nobody knows what scores they would compare
            f.fail("choosing experts by groups is not supported for this architecture");
        }
        m->n_groups = static_cast<int>(groups);
        m->n_groups_used = static_cast<int>(best);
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
        x.load_shape(f, i, "swiglu_clamp_exp");
    }
    const char* scales = "ffn_gate_inp.per_expert_scale"; // in files of Ollama
    m->output_scale = f.floats(f.has_tensor(scales) ? scales : "ffn_down_exps.scale", count, Loader::Optional);
    if (m->output_scale != nullptr && m->experts[0].down.bias != nullptr) {
        f.fail("ffn_down_exps has a scale and a bias, which is not supported");
    }

    const bool given = f.has_tensor("ffn_down_shexp.weight");
    if (arch.shared_expert == SharedExpert::None || (arch.shared_expert == SharedExpert::Optional && !given)) {
        return m;
    }
    Mlp& s = m->shared;
    s.activation = arch.activation;
    if (arch.shared_expert == SharedExpert::Beside) {
        s.gate = f.weight("ffn_gate", embd, hp.n_ff[i]);
        s.up = f.weight("ffn_up", embd, hp.n_ff[i]);
        s.down = f.weight("ffn_down", hp.n_ff[i], embd);
        m->router_norm = f.scaled_norm(f.floats("ffn_gate_inp.scale", embd), embd, 1.0f / std::sqrt(static_cast<float>(embd)));
        m->expert_norm = f.norm("pre_ffw_norm_2", embd);
        m->expert_post = f.norm("post_ffw_norm_2", embd);
        m->shared_post = f.norm("post_ffw_norm_1", embd);
    } else if (f.has_tensor("ffn_gate_shexp.weight")) {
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
    s.load_shape(f, i, "swiglu_clamp_shexp");
    if (arch.shared_expert == SharedExpert::Averaged) {
        m->weight_scale *= 0.5f;
        m->shared_scale = 0.5f;
    }
    if (arch.shared_expert == SharedExpert::Gated) {
        m->shared_gate = f.weight("ffn_gate_inp_shexp", embd, 1);
    }
    return m;
}

} // namespace eng
