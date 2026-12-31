#pragma once

#include "backend/backend.h"
#include "runtime/state.h"

#include <cstdlib>

namespace eng {

// Keys and values of one attention layer. Each head has its own run of consecutive rows, one per token,
// so attention reads memory in order.
//
// A sliding window layer keeps rows [base, base + capacity) with room for two windows. When they are full
// the rows still needed move to the front, which costs about one row copy per token and keeps every
// window in one piece. It can always go back by at least `batch` tokens.
class KvState final : public LayerState {
public:
    // window 0: every earlier token stays visible. batch: most tokens evaluated at once.
    KvState(uint32_t max_ctx, uint32_t n_heads, uint32_t head_dim, KvType type, uint32_t window = 0, uint32_t batch = 1);

    // First position that a token at `pos` can see.
    uint32_t first_visible(uint32_t pos) const {
        return window_ != 0 && pos >= window_ ? pos + 1 - window_ : 0;
    }

    // k and v are [n_heads][head_dim].
    void store(uint32_t pos, const float* k, const float* v, const BackendOps& ops = *scalar_backend());
    void load(uint32_t pos, float* k, float* v) const;

    // See BackendOps::kv_score and kv_mix.
    void score(const BackendOps& ops, uint32_t head, const KvQuery* queries, int count, float scale) const;
    void mix(const BackendOps& ops, uint32_t head, const KvQuery* queries, int count) const;

    KvType type() const { return type_; }
    const uint8_t* k_row(uint32_t head, uint32_t pos) const { return k_.get() + offset(head, pos); }
    const uint8_t* v_row(uint32_t head, uint32_t pos) const { return v_.get() + offset(head, pos); }

    void reset() override { base_ = 0; }
    void prepare(uint32_t pos, uint32_t n) override;
    bool can_truncate(uint32_t pos, uint32_t n) const override;
    void truncate(uint32_t) override {}
    size_t snapshot_bytes(uint32_t pos) const override;
    void save(uint32_t pos, uint8_t* out) const override;
    bool restore(const uint8_t* in, size_t size, uint32_t pos, uint32_t n) override;

private:
    struct Free {
        void operator()(uint8_t* p) const { std::free(p); }
    };
    using Buffer = std::unique_ptr<uint8_t, Free>;

    size_t offset(uint32_t head, uint32_t pos) const {
        return (static_cast<size_t>(head) * capacity_ + (pos - base_)) * row_bytes_;
    }
    KvRows rows(const Buffer& b, uint32_t head) const {
        return {type_, static_cast<int>(head_dim_), row_bytes_, base_, b.get() + offset(head, base_)};
    }

    KvType type_;
    uint32_t n_heads_;
    uint32_t head_dim_;
    uint32_t window_;
    uint32_t batch_;
    uint32_t capacity_;  // rows per head
    uint32_t base_ = 0;  // position of the first row held
    size_t row_bytes_;   // one head of one token
    Buffer k_;
    Buffer v_;
};

} // namespace eng
