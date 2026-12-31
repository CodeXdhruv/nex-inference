// Gated short convolution (LFM2, LFM3): out(c * conv(b * x)), where b, c and x are projections of the input and
// conv filters every channel over the last few tokens.
#include "model/layer.h"
#include "model/loader.h"
#include "ops/pass.h"
#include "runtime/history.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace eng {

namespace {

constexpr uint32_t kMaxTaps = 4096;

// The last values of b * x. Always goes back by at least one batch.
class ShortConvState final : public LayerState {
public:
    ShortConvState(uint32_t taps, uint32_t batch, size_t width) : past(taps - 1, batch, batch, width) {}

    void reset() override { past.reset(); }
    void prepare(uint32_t pos, uint32_t n) override { past.prepare(pos, n); }
    bool can_truncate(uint32_t, uint32_t n) const override { return n >= past.base(); }
    void truncate(uint32_t) override {}

    // Layout: the earliest token it can go back to, then the rows.
    size_t snapshot_bytes(uint32_t pos) const override { return sizeof(uint32_t) + past.bytes(first(pos), pos); }
    void save(uint32_t pos, uint8_t* out) const override {
        const uint32_t from = first(pos);
        std::memcpy(out, &from, sizeof(from));
        past.save(from, pos, out + sizeof(from));
    }
    bool restore(const uint8_t* in, size_t size, uint32_t pos, uint32_t n) override {
        uint32_t from = 0;
        if (size < sizeof(from)) {
            return false;
        }
        std::memcpy(&from, in, sizeof(from));
        return from <= n && size - sizeof(from) == past.bytes(from, pos) && past.restore(from, pos, in + sizeof(from));
    }

    History past;

private:
    uint32_t first(uint32_t pos) const { return std::max(past.base(), pos - std::min(pos, kSnapshotBack)); }
};

struct ShortConv final : Mixer {
    Weight b, c, x, out;
    std::vector<float> taps; // [n_taps][n_embd], the one for the current token last
    uint32_t n_taps = 0;

    std::unique_ptr<LayerState> make_state(const Limits& limits) const override {
        return std::make_unique<ShortConvState>(n_taps, limits.batch, x.t.rows);
    }
    Scratch scratch(const Limits& limits) const override {
        Scratch s;
        s.shared = scratch_bytes<float>(limits.batch * out.t.cols); // int8 needs less
        s.local = 3 * scratch_bytes<float>(static_cast<size_t>(limits.batch) * kRowAlign);
        return s;
    }
    void forward(Pass& p, const Input& in, LayerState& state) const override;
};

void ShortConv::forward(Pass& p, const Input& in, LayerState& state) const {
    const History& past = static_cast<ShortConvState&>(state).past;
    const auto conv = p.ops().conv_columns != nullptr ? p.ops().conv_columns : scalar_backend()->conv_columns;
    const size_t n = static_cast<size_t>(p.n());
    const size_t width = out.t.cols;
    const bool int8 = p.takes_int8(out);
    float* yf = int8 ? nullptr : p.shared<float>(n * width);
    Q8Act* yq = int8 ? p.shared<Q8Act>(n * (width / 32)) : nullptr;

    // Channels do not see each other, so a few of them go all the way at once.
    constexpr size_t stride = kRowAlign;
    float* bs = p.local<float>(n * stride);
    float* cs = p.local<float>(n * stride);
    float* xs = p.local<float>(n * stride);
    p.each(out.cols(), p.row_grain(3 * in.cols), [&](int begin, int end) {
        for (int row = begin; row < end; row += kRowAlign) {
            const int m = std::min(kRowAlign, end - row);
            p.mul(b, in, row, row + m, bs, stride);
            p.mul(c, in, row, row + m, cs, stride);
            p.mul(x, in, row, row + m, xs, stride);
            for (size_t t = 0; t < n; ++t) {
                float* now = past.row(p.pos(), static_cast<int64_t>(t)) + row;
                for (int i = 0; i < m; ++i) {
                    now[i] = bs[t * stride + static_cast<size_t>(i)] * xs[t * stride + static_cast<size_t>(i)];
                }
            }
            conv(past.row(p.pos(), 1 - static_cast<int64_t>(n_taps)) + row, taps.data() + row, width,
                 static_cast<int>(n_taps), p.n(), m, xs, stride);
            for (size_t t = 0; t < n; ++t) {
                float* y = xs + t * stride;
                for (int i = 0; i < m; ++i) {
                    y[i] *= cs[t * stride + static_cast<size_t>(i)];
                }
                if (int8) {
                    p.ops().quantize_q8(y, yq + (t * width + static_cast<size_t>(row)) / 32, static_cast<uint64_t>(m));
                } else {
                    std::memcpy(yf + t * width + row, y, static_cast<size_t>(m) * sizeof(float));
                }
            }
        }
    });
    p.emit(out, {yf, yq, out.cols()});
}

} // namespace

std::unique_ptr<Mixer> load_short_conv(Loader& f, const Arch&, const Hparams& hp, uint32_t) {
    auto m = std::make_unique<ShortConv>();
    const uint64_t embd = hp.n_embd;
    m->n_taps = f.u32("shortconv.l_cache");
    if (f.ok() && (m->n_taps == 0 || m->n_taps > kMaxTaps)) {
        f.fail("invalid shortconv.l_cache");
    }
    m->b = f.weight("shortconv.in_proj", embd, 3 * embd, 0, embd);
    m->c = f.weight("shortconv.in_proj", embd, 3 * embd, embd, embd);
    m->x = f.weight("shortconv.in_proj", embd, 3 * embd, 2 * embd, embd);
    m->out = f.weight("shortconv.out_proj", embd, embd);
    m->taps = f.columns("shortconv.conv.weight", m->n_taps, embd);
    return m;
}

} // namespace eng
