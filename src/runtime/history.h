// State shared by the layers that are not attention: the last inputs of a causal convolution.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>

namespace eng {

// How many tokens a snapshot of a convolution or a recurrence can be taken back, if the state itself could go
// that far. Enough to cut off the opening of an answer that a chat template adds to a prompt.
constexpr uint32_t kSnapshotBack = 8;

// Zeros, aligned to 64 bytes. Memory is only used once it is written.
class FloatBuffer {
public:
    explicit FloatBuffer(size_t count);
    float* get() const { return data_; }

private:
    struct Free {
        void operator()(void* p) const { std::free(p); }
    };
    std::unique_ptr<void, Free> block_;
    float* data_;
};

// One row of `width` floats per token, in order and in one piece. The `before` rows in front of every token
// it can go back to are there too; those in front of the sequence are zero.
class History {
public:
    // Can always go back by `back` tokens from the start of the last batch.
    History(uint32_t before, uint32_t back, uint32_t batch, size_t width);

    // Row `offset` places from the token at `pos`; offset >= -before.
    float* row(uint32_t pos, int64_t offset = 0) const {
        return rows_.get() + static_cast<size_t>(static_cast<int64_t>(before_ + (pos - base_)) + offset) * width_;
    }
    uint32_t base() const { return base_; } // the earliest token it can go back to

    void reset();
    void prepare(uint32_t pos, uint32_t n); // makes room for tokens [pos, pos + n)

    // A copy of what tokens [from, pos] need, for from >= base().
    size_t bytes(uint32_t from, uint32_t pos) const { return (before_ + static_cast<size_t>(pos - from)) * width_ * sizeof(float); }
    void save(uint32_t from, uint32_t pos, uint8_t* out) const;
    // `in` must have bytes(from, pos) bytes. Returns false if there is no room for so many tokens.
    bool restore(uint32_t from, uint32_t pos, const uint8_t* in);

private:
    uint32_t before_;
    uint32_t back_;
    uint32_t capacity_; // tokens, not counting the rows before the first
    size_t width_;
    uint32_t base_ = 0;
    FloatBuffer rows_;
};

} // namespace eng
