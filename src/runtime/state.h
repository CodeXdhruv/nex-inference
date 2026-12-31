// What a sequence leaves behind in each layer: keys and values, convolution history, recurrent memory.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace eng {

// State of one layer after `pos` tokens. The position itself is kept once, in State.
class LayerState {
public:
    virtual ~LayerState() = default;

    // Back to an empty sequence.
    virtual void reset() = 0;

    // Called by one thread before tokens [pos, pos + n) are evaluated.
    virtual void prepare(uint32_t pos, uint32_t n) {
        (void)pos;
        (void)n;
    }

    // Goes back from `pos` to n < pos tokens. can_truncate says whether that is possible; a recurrent
    // layer usually cannot.
    virtual bool can_truncate(uint32_t pos, uint32_t n) const = 0;
    virtual void truncate(uint32_t n) = 0;

    // Whether truncate and restore work for every n, always.
    virtual bool keeps_all() const { return false; }

    // A snapshot of `pos` tokens. restore() rebuilds the state after n <= pos of them and returns false,
    // with the state unspecified, if it cannot. `size` comes from outside and must be checked.
    virtual size_t snapshot_bytes(uint32_t pos) const = 0;
    virtual void save(uint32_t pos, uint8_t* out) const = 0;
    virtual bool restore(const uint8_t* in, size_t size, uint32_t pos, uint32_t n) = 0;
};

// All layers of one sequence.
class State {
public:
    void init(std::vector<std::unique_ptr<LayerState>> layers, uint32_t max_ctx);

    uint32_t pos() const { return pos_; }
    uint32_t max_ctx() const { return max_ctx_; }
    LayerState& layer(size_t i) { return *layers_[i]; }

    void reset();
    void prepare(uint32_t n);                // before evaluating n more tokens
    void advance(uint32_t n) { pos_ += n; }  // after it

    // Forgets every token from position n on. Returns false and changes nothing if a layer cannot go back.
    bool truncate(uint32_t n);
    bool can_truncate(uint32_t n) const;
    bool keeps_all() const; // see LayerState

    // Snapshot of the whole sequence.
    size_t snapshot_bytes() const;
    void save(std::vector<uint8_t>& out) const;
    // Rebuilds the state after the first n of the `saved` tokens of a snapshot. The snapshot may come
    // from a file. Returns false and leaves an empty sequence if it does not fit or a layer cannot stop at n.
    bool restore(const std::vector<uint8_t>& in, uint32_t saved, uint32_t n);

private:
    std::vector<std::unique_ptr<LayerState>> layers_;
    uint32_t pos_ = 0;
    uint32_t max_ctx_ = 0;
};

} // namespace eng
