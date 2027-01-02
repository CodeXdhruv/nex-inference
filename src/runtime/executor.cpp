#include "runtime/executor.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace eng {

namespace {

constexpr uint32_t kDefaultCtx = 8192;
constexpr int kLimitRows = 8; // that share a limit, see BackendOps::limits

} // namespace

bool Executor::init(const Model& model, const ExecParams& params, std::string& err) {
    const Hparams& hp = model.hp;
    model_ = &model;
    params_ = params;
    params_.n_ctx = std::min(params.n_ctx != 0 ? params.n_ctx : kDefaultCtx, hp.max_ctx);
    params_.n_batch = std::clamp<uint32_t>(params.n_batch, 1, params_.n_ctx);
    if (params_.backend == nullptr) {
        params_.backend = model.backend;
    }
    const BackendOps& ops = *params_.backend;
    const size_t batch = params_.n_batch;
    const size_t n_embd = hp.n_embd;

    ctx_ = PassContext{};
    ctx_.ops = &ops;
    ctx_.n_embd = static_cast<int>(hp.n_embd);
    ctx_.min_work = params_.min_work;
    ctx_.int8 = !params_.float_input && ops.quantize_q8 != nullptr && ops.matmul_q8 != nullptr && n_embd % 32 == 0;
    ctx_.packed = &ops == model.backend;
    ctx_.residual_scale = hp.residual_scale;

    const Limits limits{params_.n_batch, params_.n_ctx, params_.kv, &ops};
    std::vector<std::unique_ptr<LayerState>> states;
    for (const Layer& l : model.layers) {
        if (l.state == states.size()) { // layers that share come last
            states.push_back(l.mixer->make_state(limits));
        }
        for (const Scratch& s : {l.mixer->scratch(limits), l.ffn->scratch(limits), l.extra ? l.extra->scratch(limits) : Scratch{}}) {
            ctx_.shared_size = std::max(ctx_.shared_size, s.shared);
            ctx_.local_size = std::max(ctx_.local_size, s.local);
        }
    }
    ctx_.local_size = std::max(ctx_.local_size, model.layer_inputs.scratch().local);
    const bool keeps = std::any_of(model.layers.begin(), model.layers.end(), [](const Layer& l) { return l.keep_input; });
    state_.init(std::move(states), params_.n_ctx);
    pool_ = std::make_unique<ThreadPool>(params_.n_threads);

    ropes_.clear();
    for (size_t i = 0; i < (hp.window != 0 ? 2u : 1u); ++i) { // see Hparams::rope
        const RopeSpec& r = hp.rope[i];
        ropes_.push_back({rope_frequencies(r, params_.n_ctx), r.magnitude, nullptr, nullptr});
    }

    // One block of memory, handed out from the front.
    const size_t row = scratch_bytes<float>(batch * n_embd);
    const size_t layer_inputs = scratch_bytes<float>(batch * model.layer_inputs.values());
    size_t total = (keeps ? 4 : 3) * row + layer_inputs + scratch_bytes<Q8Act>(batch * (n_embd / 32)) + ctx_.shared_size + pool_->size() * ctx_.local_size + 64;
    for (const Rope& r : ropes_) {
        total += 2 * scratch_bytes<float>(batch * r.freqs.size());
    }
    const Weight& out = model.output;
    const bool has_limits = out.t.split && out.packed != nullptr && out.bias == nullptr && ctx_.packed && ctx_.int8 &&
                            ops.limits != nullptr && hp.logit_scale > 0.0f;
    if (has_limits) {
        total += scratch_bytes<Slack>(batch * (n_embd / 32)) + scratch_bytes<float>(batch);
    }
    memory_.reset(new uint8_t[total]);
    uint8_t* p = memory_.get() + (64 - reinterpret_cast<uintptr_t>(memory_.get()) % 64) % 64;
    const auto take = [&](size_t bytes) {
        uint8_t* at = p;
        p += bytes;
        return at;
    };
    ctx_.x = reinterpret_cast<float*>(take(row));
    ctx_.h = reinterpret_cast<float*>(take(row));
    ctx_.branch = reinterpret_cast<float*>(take(row));
    ctx_.kept = keeps ? reinterpret_cast<float*>(take(row)) : nullptr;
    ctx_.hq = reinterpret_cast<Q8Act*>(take(scratch_bytes<Q8Act>(batch * (n_embd / 32))));
    ctx_.layer_inputs = reinterpret_cast<float*>(take(layer_inputs));
    ctx_.shared = take(ctx_.shared_size);
    ctx_.local = take(pool_->size() * ctx_.local_size);
    angles_.clear();
    for (size_t i = 0; i < ropes_.size(); ++i) {
        Rope& r = ropes_[i];
        const size_t bytes = scratch_bytes<float>(batch * r.freqs.size());
        r.cos = reinterpret_cast<float*>(take(bytes));
        r.sin = reinterpret_cast<float*>(take(bytes));
        angles_.push_back({r.cos, r.sin, static_cast<int>(r.freqs.size()), hp.rope[i].pairs});
    }
    ctx_.ropes = angles_.data();
    slack_ = has_limits ? reinterpret_cast<Slack*>(take(scratch_bytes<Slack>(batch * (n_embd / 32)))) : nullptr;
    floor_ = has_limits ? reinterpret_cast<float*>(take(scratch_bytes<float>(batch))) : nullptr;
    logits_.assign(hp.n_vocab, 0.0f);
    err.clear();
    return true;
}

bool Executor::eval(const uint32_t* tokens, size_t n, Logits want) {
    const size_t n_vocab = model_->hp.n_vocab;
    if (n == 0 || n > state_.max_ctx() - state_.pos() ||
        std::any_of(tokens, tokens + n, [&](uint32_t t) { return t >= n_vocab; })) {
        return false;
    }
    if (want == Logits::All && logits_.size() < n * n_vocab) {
        logits_.resize(n * n_vocab);
    }
    for (size_t i = 0; i < n;) {
        const size_t count = std::min<size_t>(params_.n_batch, n - i);
        const bool last = i + count == n;
        Batch b{tokens + i, static_cast<int>(count), logits_.data()};
        if (want == Logits::All) {
            b.first_logit = 0;
            b.logits += i * n_vocab;
        } else if (want == Logits::Last && last) {
            b.first_logit = static_cast<int>(count) - 1;
        }
        ctx_.n = static_cast<int>(count);
        ctx_.pos = state_.pos();
        state_.prepare(static_cast<uint32_t>(count));
        pool_->run([&](Worker& w) { run(w, b); });
        if (stop_) {
            // Keys and values after the current position do not matter; other layers have moved on.
            stop_ = false;
            if (!state_.keeps_all()) {
                state_.reset();
            }
            return false;
        }
        state_.advance(static_cast<uint32_t>(count));
        i += count;
    }
    return true;
}

void Executor::run(Worker& w, const Batch& b) {
    const Hparams& hp = model_->hp;
    const size_t n_embd = hp.n_embd;
    Pass p(ctx_, w);

    // Embeddings, and the angles that RoPE needs at these positions.
    p.each(p.n(), p.grain(8 * ctx_.n_embd), [&](int t0, int t1) {
        for (size_t t = static_cast<size_t>(t0); t < static_cast<size_t>(t1); ++t) {
            float* x = ctx_.x + t * n_embd;
            dequantize_row(model_->token_embd.type, model_->token_embd.row(b.tokens[t]), n_embd, x);
            for (size_t i = 0; i < n_embd; ++i) {
                x[i] *= hp.embed_scale;
            }
            if (const Tensor& e = model_->position_embd; e.data != nullptr) {
                float* row = ctx_.branch + t * n_embd; // not in use yet
                dequantize_row(e.type, e.row(ctx_.pos + t), n_embd, row);
                for (size_t i = 0; i < n_embd; ++i) {
                    x[i] += row[i];
                }
            }
            for (const Rope& r : ropes_) {
                const size_t half = r.freqs.size();
                for (size_t i = 0; i < half; ++i) {
                    const float angle = static_cast<float>(ctx_.pos + t) * r.freqs[i];
                    r.cos[t * half + i] = r.magnitude * std::cos(angle);
                    r.sin[t * half + i] = r.magnitude * std::sin(angle);
                }
            }
        }
    });

    const Norm none;
    if (model_->layer_inputs) {
        const Input x = p.normalised(none, ctx_.x);
        p.begin_block(none);
        model_->layer_inputs.run(p, b.tokens, x, ctx_.layer_inputs);
    }
    for (size_t i = 0; i < model_->layers.size(); ++i) {
        const Layer& l = model_->layers[i];
        if (interrupt_ != nullptr && p.n() > 1) { // one token is quick, but this step would cost it a barrier
            p.each(1, 1, [&](int, int) { stop_ = interrupt_->load(std::memory_order_relaxed); });
            if (stop_) {
                return;
            }
        }
        if (l.keep_input) {
            p.keep_layer_input();
        }
        Input in = p.normalised(l.mix_norm, ctx_.x);
        p.begin_block(l.mix_post);
        l.mixer->forward(p, in, state_.layer(l.state));
        if (!l.parallel) {
            in = p.normalised(l.ffn_norm, l.ffn_reads_input ? ctx_.kept : ctx_.x);
        }
        p.begin_block(l.ffn_post, l.extra ? 1.0f : l.out_scale);
        l.ffn->forward(p, in);
        if (l.extra) {
            in = p.normalised(none, ctx_.x);
            p.begin_block(l.extra_post, l.out_scale);
            l.extra->forward(p, in);
        }
    }

    if (b.first_logit == p.n()) {
        return;
    }
    // The output matrix is large, so it only sees the tokens whose logits are wanted.
    const size_t first = static_cast<size_t>(b.first_logit);
    PassContext rest = ctx_;
    rest.n -= b.first_logit;
    rest.x += first * n_embd;
    rest.h += first * n_embd;
    rest.hq += first * (n_embd / 32);
    Pass out(rest, w);
    const Input in = out.normalised(model_->output_norm, rest.x);
    const bool capped = logit_cap_ && hp.logit_cap != 0.0f; // can make different logits equal
    // With Q6_K, whole products of several tokens cost less than their limits, because the tokens share more work.
    const bool pays = rest.n < 4 || model_->output.t.type != TensorType::Q6_K;
    if (best_only_ && slack_ != nullptr && !capped && pays) {
        best_logits(out, in, b.logits);
        return;
    }
    out.each(model_->output.rows(), out.row_grain(in.cols), [&](int row0, int row1) {
        out.mul(model_->output, in, row0, row1, b.logits + row0, hp.n_vocab);
        for (size_t t = 0; t < static_cast<size_t>(rest.n); ++t) {
            finish_logits(b.logits + t * hp.n_vocab + row0, static_cast<size_t>(row1 - row0));
        }
    });
}

void Executor::finish_logits(float* logits, size_t n) const {
    const float scale = model_->hp.logit_scale;
    const float cap = logit_cap_ ? model_->hp.logit_cap : 0.0f;
    if (scale != 1.0f || cap != 0.0f) {
        for (float* l = logits; l != logits + n; ++l) {
            *l = cap != 0.0f ? cap * std::tanh(*l * scale / cap) : *l * scale;
        }
    }
}

// Exact products of one token with the rows that share a limit. Returns how many there are.
int Executor::group_logits(const Q8Act* x, int row, float* out) const {
    const Weight& w = model_->output;
    const int end = std::min(row + kLimitRows, w.rows());
    params_.backend->matmul_packed(&w.t, w.packed, x, 0, 1, out, 0, row, end);
    return end - row;
}

// The best logit among the groups with the highest limits.
float Executor::promising_logit(const Q8Act* x, const float* limits) const {
    int best[8]; // groups by falling limit
    int found = 0;
    for (int r = 0; r < model_->output.rows(); r += kLimitRows) {
        int i = found;
        for (; i > 0 && limits[r] > limits[best[i - 1]]; --i) {
            if (i < 8) {
                best[i] = best[i - 1];
            }
        }
        if (i < 8) {
            best[i] = r;
            found = std::min(found + 1, 8);
        }
    }
    float most = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < found; ++i) {
        float logits[kLimitRows];
        most = std::max(most, *std::max_element(logits, logits + group_logits(x, best[i], logits)));
    }
    return most;
}

// Reads the upper halves of all weights, which gives each group of rows a limit that its logits cannot exceed.
// Then a few promising groups are computed exactly, and after them only those whose limit is not below the
// best logit found so far. On generated text that is less than one group in a hundred.
void Executor::best_logits(Pass& p, const Input& in, float* logits) {
    const BackendOps& ops = p.ops();
    const Weight& w = model_->output;
    const size_t n_vocab = model_->hp.n_vocab;
    const size_t blocks = static_cast<size_t>(in.cols) / 32;
    p.each(p.n(), p.grain(16 * in.cols), [&](int t0, int t1) {
        for (size_t t = static_cast<size_t>(t0); t < static_cast<size_t>(t1); ++t) {
            ops.slack(in.q + t * blocks, static_cast<uint64_t>(in.cols), slack_ + t * blocks);
        }
    });
    p.each(w.rows(), p.row_grain(in.cols), [&](int row0, int row1) {
        ops.limits(&w.t, w.packed, in.q, slack_, blocks, p.n(), logits + row0, n_vocab, row0, row1);
    });
    p.each(p.n(), p.grain(w.rows()), [&](int t0, int t1) {
        for (size_t t = static_cast<size_t>(t0); t < static_cast<size_t>(t1); ++t) {
            floor_[t] = promising_logit(in.q + t * blocks, logits + t * n_vocab);
        }
    });
    p.each(w.rows(), 64 * kLimitRows, [&](int row0, int row1) {
        for (size_t t = 0; t < static_cast<size_t>(p.n()); ++t) {
            for (int r = row0; r < row1; r += kLimitRows) {
                float* l = logits + t * n_vocab + r;
                if (*l < floor_[t]) {
                    std::fill_n(l, std::min(kLimitRows, row1 - r), -std::numeric_limits<float>::infinity());
                } else {
                    finish_logits(l, static_cast<size_t>(group_logits(in.q + t * blocks, r, l)));
                }
            }
        }
    });
}

} // namespace eng
