// Gated delta net (Qwen3.5): linear attention whose memory is one matrix per head instead of all earlier keys
// and values. A token first corrects what the memory returns for its key, then reads it with its query. Queries,
// keys and values pass through a short convolution before. See DeltaArgs for the recurrence.
#include "model/layer.h"
#include "model/loader.h"
#include "ops/pass.h"
#include "runtime/history.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace eng {

namespace {

constexpr uint32_t kMaxTaps = 4096;
constexpr uint32_t kMaxDim = 1024; // a head keeps the square of it

struct GatedDelta final : Mixer {
    Weight qkv; // rows of all queries, then all keys, then all values
    Weight gate, alpha, beta, out;
    const float* alpha_bias = nullptr; // [n_values]
    const float* decay = nullptr;      // [n_values]
    Norm norm;                         // of the output of each head
    std::vector<float> taps;           // [n_taps][qkv rows], the one for the current token last
    std::vector<float> ones;           // [dim]
    std::vector<float> unit;           // [dim], weights that turn an RMS norm into an L2 norm
    int n_taps = 0;
    int dim = 0;      // of a head
    int n_keys = 0;   // heads of queries and keys
    int n_values = 0; // heads of values, which share key head h % n_keys

    size_t width() const { return qkv.t.rows; }

    std::unique_ptr<LayerState> make_state(const Limits& limits) const override;
    Scratch scratch(const Limits& limits) const override;
    void forward(Pass& p, const Input& in, LayerState& state) const override;
};

auto delta_kernel(const BackendOps& ops) {
    return ops.delta_rows != nullptr ? ops.delta_rows : scalar_backend()->delta_rows;
}

// The memory as it was before the last batch, and the updates of that batch, which are applied by the next one.
// So going back inside the last batch costs nothing, and going back further is impossible.
class DeltaState final : public LayerState {
public:
    DeltaState(const GatedDelta& g, const Limits& limits)
        : past(static_cast<uint32_t>(g.n_taps) - 1, 0, limits.batch, g.width()), dim(static_cast<size_t>(g.dim)),
          n_keys(static_cast<size_t>(g.n_keys)), n_values(static_cast<size_t>(g.n_values)),
          room(std::max(limits.batch, kSnapshotBack)), memory(n_values * dim * dim), k(n_keys * room * dim),
          d(n_values * room * dim), a(n_values * room), ops_(limits.ops) {}

    void reset() override {
        past.reset();
        std::memset(memory.get(), 0, n_values * dim * dim * sizeof(float));
        base_ = 0;
    }
    void prepare(uint32_t pos, uint32_t n) override {
        past.prepare(pos, n);
        pending = pos - base_;
        base_ = pos;
    }
    bool can_truncate(uint32_t, uint32_t n) const override { return n >= base_; }
    void truncate(uint32_t) override {}

    // Layout: the earliest token it can go back to, the memory before it, k, d and a of the tokens since, and
    // the history of the convolution.
    size_t snapshot_bytes(uint32_t pos) const override { return bytes(first(pos), pos); }
    void save(uint32_t pos, uint8_t* out) const override;
    bool restore(const uint8_t* in, size_t size, uint32_t pos, uint32_t n) override;

    // The next batch, which starts at base_, finds `pending` updates here. [heads][room][dim] and [heads][room]
    History past;
    size_t dim, n_keys, n_values, room;
    uint32_t pending = 0;
    FloatBuffer memory; // [n_values][dim][dim]
    FloatBuffer k, d, a;

private:
    uint32_t first(uint32_t pos) const { return std::max(base_, pos - std::min(pos, kSnapshotBack)); }
    size_t bytes(uint32_t from, uint32_t pos) const {
        return sizeof(from) + (n_values * dim * dim + (pos - from) * ((n_keys + n_values) * dim + n_values)) * sizeof(float) +
               past.bytes(from, pos);
    }
    // Calls fn(float*, count) for all updates [first, first + n), in the order of a snapshot.
    template <typename F>
    void each_update(size_t first, size_t n, F fn) const {
        for (size_t h = 0; h < n_keys; ++h) {
            fn(k.get() + (h * room + first) * dim, n * dim);
        }
        for (size_t h = 0; h < n_values; ++h) {
            fn(d.get() + (h * room + first) * dim, n * dim);
            fn(a.get() + h * room + first, n);
        }
    }

    const BackendOps* ops_;
    uint32_t base_ = 0; // `memory` has seen the tokens before this one
};

void DeltaState::save(uint32_t pos, uint8_t* out) const {
    const uint32_t from = first(pos);
    const auto put = [&](const void* data, size_t size) {
        std::memcpy(out, data, size);
        out += size;
    };
    put(&from, sizeof(from));
    std::vector<float> head(dim * dim);
    std::vector<float> scratch(4 * dim);
    for (size_t h = 0; h < n_values; ++h) {
        std::memcpy(head.data(), memory.get() + h * dim * dim, dim * dim * sizeof(float));
        DeltaArgs g;
        g.dim = static_cast<int>(dim);
        g.m = head.data();
        g.n_old = static_cast<int>(from - base_);
        g.old_k = k.get() + h % n_keys * room * dim;
        g.old_d = d.get() + h * room * dim;
        g.old_a = a.get() + h * room;
        g.scratch = scratch.data();
        delta_kernel(*ops_)(&g, 0, g.dim);
        put(head.data(), dim * dim * sizeof(float));
    }
    each_update(from - base_, pos - from, [&](const float* x, size_t count) { put(x, count * sizeof(float)); });
    past.save(from, pos, out);
}

bool DeltaState::restore(const uint8_t* in, size_t size, uint32_t pos, uint32_t n) {
    uint32_t from = 0;
    if (size < sizeof(from)) {
        return false;
    }
    std::memcpy(&from, in, sizeof(from));
    if (from > n || pos - from > room || size != bytes(from, pos)) {
        return false;
    }
    in += sizeof(from);
    const auto get = [&](float* x, size_t count) {
        std::memcpy(x, in, count * sizeof(float));
        in += count * sizeof(float);
    };
    get(memory.get(), n_values * dim * dim);
    each_update(0, pos - from, get);
    base_ = from;
    return past.restore(from, pos, in);
}

std::unique_ptr<LayerState> GatedDelta::make_state(const Limits& limits) const {
    return std::make_unique<DeltaState>(*this, limits);
}

Scratch GatedDelta::scratch(const Limits& limits) const {
    const size_t n = limits.batch;
    const size_t values = n * out.t.cols;
    Scratch s;
    s.shared = scratch_bytes<float>(n * width()) + 4 * scratch_bytes<float>(values) +
               2 * scratch_bytes<float>(n * static_cast<size_t>(n_values));
    s.local = scratch_bytes<float>(4 * static_cast<size_t>(dim) + n) + 2 * scratch_bytes<float>(n * static_cast<size_t>(n_values));
    return s;
}

void GatedDelta::forward(Pass& p, const Input& in, LayerState& state) const {
    const DeltaState& s = static_cast<DeltaState&>(state);
    const BackendOps& ops = p.ops();
    const auto conv = ops.conv_columns != nullptr ? ops.conv_columns : scalar_backend()->conv_columns;
    const size_t n = static_cast<size_t>(p.n());
    const size_t size = static_cast<size_t>(dim);
    const size_t head = n * size; // values of one head of the batch; heads lie one after the other
    const size_t inner = out.t.cols;
    const int heads = 2 * n_keys + n_values;

    float* q = p.shared<float>(n * width());
    float* k = q + static_cast<size_t>(n_keys) * head;
    float* v = k + static_cast<size_t>(n_keys) * head;
    float* z = p.shared<float>(n * inner);
    float* d = p.shared<float>(n * inner);
    float* y = p.shared<float>(n * inner);
    float* a = p.shared<float>(n * static_cast<size_t>(n_values)); // [n_values][n], like b
    float* b = p.shared<float>(n * static_cast<size_t>(n_values));
    float* tmp = p.local<float>(4 * size + n);
    float* as = p.local<float>(n * static_cast<size_t>(n_values));
    float* bs = p.local<float>(n * static_cast<size_t>(n_values));

    // Projections. One item is a head of q, k or v up to its norm, or of the gate; the last one is alpha and beta.
    p.each(heads + n_values + 1, p.grain(static_cast<int64_t>(in.cols) * dim * p.n()), [&](int begin, int end) {
        for (int i = begin; i < end; ++i) {
            const int row = i * dim;
            if (i < heads) {
                float* x = q + static_cast<size_t>(i) * head;
                p.mul(qkv, in, row, row + dim, s.past.row(p.pos()) + row, width());
                conv(s.past.row(p.pos(), 1 - n_taps) + row, taps.data() + row, width(), n_taps, p.n(), dim, x, size);
                for (size_t t = 0; t < n; ++t, x += size) {
                    ops.silu_mul(x, ones.data(), x, dim);
                    if (i < 2 * n_keys) {
                        ops.rms_norm(x, unit.data(), norm.eps / static_cast<float>(dim), x, dim);
                    }
                }
            } else if (i < heads + n_values) {
                const int h = i - heads;
                p.mul(gate, in, h * dim, (h + 1) * dim, z + static_cast<size_t>(h) * head, size);
            } else {
                p.mul(alpha, in, 0, n_values, as, static_cast<size_t>(n_values));
                p.mul(beta, in, 0, n_values, bs, static_cast<size_t>(n_values));
                for (size_t t = 0; t < n; ++t) {
                    for (size_t h = 0; h < static_cast<size_t>(n_values); ++h) {
                        const size_t from = t * static_cast<size_t>(n_values) + h;
                        const float rate = as[from] + alpha_bias[h];
                        const float softplus = rate > 20.0f ? rate : std::log1p(std::exp(rate));
                        a[h * n + t] = std::exp(softplus * decay[h]);
                        b[h * n + t] = 1.0f / (1.0f + std::exp(-bs[from]));
                    }
                }
            }
        }
    });

    // The recurrence. Rows of the memory do not see each other, so each piece takes some through all tokens.
    const int pieces = dim / kRowAlign;
    p.each(n_values * pieces, p.grain(3LL * kRowAlign * dim * (p.n() + static_cast<int>(s.pending))), [&](int begin, int end) {
        while (begin < end) {
            const int h = begin / pieces;
            const int stop = std::min(end, (h + 1) * pieces);
            const size_t vh = static_cast<size_t>(h);
            const size_t kh = static_cast<size_t>(h % n_keys);
            DeltaArgs g;
            g.dim = dim;
            g.m = s.memory.get() + vh * size * size;
            g.n_old = static_cast<int>(s.pending);
            g.old_k = s.k.get() + kh * s.room * size;
            g.old_d = s.d.get() + vh * s.room * size;
            g.old_a = s.a.get() + vh * s.room;
            g.n = p.n();
            g.k = k + kh * head;
            g.q = q + kh * head;
            g.v = v + vh * head;
            g.a = a + vh * n;
            g.b = b + vh * n;
            g.d = d + vh * head;
            g.out = y + vh * head;
            g.scratch = tmp;
            delta_kernel(ops)(&g, (begin - h * pieces) * kRowAlign, (stop - h * pieces) * kRowAlign);
            begin = stop;
        }
    });

    // Norm and gate of each head. The updates are kept for the next batch.
    const bool int8 = p.takes_int8(out);
    float* of = int8 ? nullptr : p.shared<float>(n * inner);
    Q8Act* oq = int8 ? p.shared<Q8Act>(n * (inner / 32)) : nullptr;
    p.each(n_values, p.grain(8 * static_cast<int64_t>(head)), [&](int begin, int end) {
        for (size_t h = static_cast<size_t>(begin); h < static_cast<size_t>(end); ++h) {
            for (size_t t = 0; t < n; ++t) {
                float* x = y + h * head + t * size;
                float* o = int8 ? x : of + t * inner + h * size;
                ops.rms_norm(x, norm.w, norm.eps, x, dim);
                ops.silu_mul(z + h * head + t * size, x, o, dim);
                if (int8) {
                    ops.quantize_q8(o, oq + (t * inner + h * size) / 32, size);
                }
            }
            if (h < s.n_keys) {
                std::memcpy(s.k.get() + h * s.room * size, k + h * head, head * sizeof(float));
            }
            std::memcpy(s.d.get() + h * s.room * size, d + h * head, head * sizeof(float));
            std::memcpy(s.a.get() + h * s.room, a + h * n, n * sizeof(float));
        }
    });
    p.emit(out, {of, oq, out.cols()});
}

} // namespace

std::unique_ptr<Mixer> load_gated_delta(Loader& f, const Arch&, const Hparams& hp, uint32_t) {
    auto m = std::make_unique<GatedDelta>();
    const uint32_t taps = f.u32("ssm.conv_kernel");
    const uint32_t dim = f.u32("ssm.state_size");
    const uint32_t keys = f.u32("ssm.group_count");
    const uint32_t values = f.u32("ssm.time_step_rank");
    const uint64_t inner = static_cast<uint64_t>(values) * dim;
    if (f.ok() && (taps == 0 || taps > kMaxTaps || dim == 0 || dim > kMaxDim || dim % kRowAlign != 0 || keys == 0 ||
                   values == 0 || values % keys != 0 || f.u32("ssm.inner_size") != inner)) {
        f.fail("invalid or unsupported sizes of a gated delta net (ssm.*)");
    }
    if (!f.ok()) {
        return m;
    }
    m->n_taps = static_cast<int>(taps);
    m->dim = static_cast<int>(dim);
    m->n_keys = static_cast<int>(keys);
    m->n_values = static_cast<int>(values);
    const uint64_t width = 2 * static_cast<uint64_t>(keys) * dim + inner;
    m->qkv = f.weight("attn_qkv", hp.n_embd, width);
    m->gate = f.weight("attn_gate", hp.n_embd, inner);
    m->alpha = f.weight("ssm_alpha", hp.n_embd, values);
    m->beta = f.weight("ssm_beta", hp.n_embd, values);
    m->out = f.weight("ssm_out", inner, hp.n_embd);
    m->alpha_bias = f.floats("ssm_dt.bias", values);
    m->decay = f.floats("ssm_a", values);
    m->norm = f.norm("ssm_norm", dim);
    m->taps = f.columns("ssm_conv1d.weight", taps, width);
    m->ones.assign(dim, 1.0f);
    m->unit.assign(dim, 1.0f / std::sqrt(static_cast<float>(dim)));
    return m;
}

} // namespace eng
