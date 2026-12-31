#pragma once

#include "backend/backend.h"
#include "runtime/state.h"

#include <cstdlib>

namespace eng {

enum class WindowKind : uint8_t {
    Sliding, // a token sees itself and window - 1 before it
    Chunks,  // a token sees what came before it in its run of `window` tokens
};

// Keys and values of one attention layer. Each head has its own run of consecutive rows, one per token,
// so attention reads memory in order.
//
// A sliding window layer keeps rows [base, base + capacity) with room for two windows. When they are full
// the rows still needed move to the front, which costs about one row copy per token and keeps every
// window in one piece. It can always go back by at least `batch` tokens.
class KvState final : public LayerState {
public:
    // window 0: every earlier token stays visible. batch: most tokens evaluated at once. value_dim 0: as head_dim.
    static constexpr uint32_t kNoValues = UINT32_MAX; // as value_dim: only keys are stored, and mix() sums them
    KvState(uint32_t max_ctx, uint32_t n_heads, uint32_t head_dim, KvType type, uint32_t window = 0, uint32_t batch = 1,
            WindowKind kind = WindowKind::Sliding, uint32_t value_dim = 0);

    // First position that a token at `pos` can see.
    uint32_t first_visible(uint32_t pos) const {
        if (window_ == 0 || pos < window_) {
            return 0;
        }
        return kind_ == WindowKind::Chunks ? pos / window_ * window_ : pos + 1 - window_;
    }

    // k is [n_heads][head_dim], v is [n_heads][value_dim] and not used without values.
    void store(uint32_t pos, const float* k, const float* v, const BackendOps& ops = *scalar_backend());
    void load(uint32_t pos, float* k, float* v) const;

    // See BackendOps::kv_score and kv_mix.
    void score(const BackendOps& ops, uint32_t head, const KvQuery* queries, int count, float scale) const;
    void mix(const BackendOps& ops, uint32_t head, const KvQuery* queries, int count) const;

    KvType type() const { return type_; }
    const uint8_t* k_row(uint32_t head, uint32_t pos) const { return k_.row(at(head, pos)); }
    const uint8_t* v_row(uint32_t head, uint32_t pos) const { return v_.row(at(head, pos)); }

    void reset() override { base_ = 0; }
    void prepare(uint32_t pos, uint32_t n) override;
    bool can_truncate(uint32_t pos, uint32_t n) const override;
    void truncate(uint32_t) override {}
    bool keeps_all() const override { return window_ == 0; }
    size_t snapshot_bytes(uint32_t pos) const override;
    void save(uint32_t pos, uint8_t* out) const override;
    bool restore(const uint8_t* in, size_t size, uint32_t pos, uint32_t n) override;

private:
    struct Free {
        void operator()(uint8_t* p) const { std::free(p); }
    };
    // Keys or values: one row per head and token.
    struct Table {
        uint32_t dim = 0;
        size_t row_bytes = 0;
        std::unique_ptr<uint8_t, Free> data;

        uint8_t* row(size_t i) const { return data.get() + i * row_bytes; }
    };

    size_t at(uint32_t head, uint32_t pos) const { return static_cast<size_t>(head) * capacity_ + (pos - base_); }
    Table make_table(uint32_t dim) const;
    KvRows rows(const Table& t, uint32_t head) const {
        return {type_, static_cast<int>(t.dim), t.row_bytes, base_, t.row(at(head, base_))};
    }

    KvType type_;
    uint32_t n_heads_;
    uint32_t window_;
    WindowKind kind_;
    uint32_t batch_;
    uint32_t capacity_;  // rows per head
    uint32_t base_ = 0;  // position of the first row held
    Table k_;
    Table v_;
};

} // namespace eng
