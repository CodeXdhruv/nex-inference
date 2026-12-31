#include "runtime/state.h"

#include <algorithm>
#include <cstring>

namespace eng {

void State::init(std::vector<std::unique_ptr<LayerState>> layers, uint32_t max_ctx) {
    layers_ = std::move(layers);
    max_ctx_ = max_ctx;
    pos_ = 0;
}

void State::reset() {
    for (auto& l : layers_) {
        l->reset();
    }
    pos_ = 0;
}

void State::prepare(uint32_t n) {
    for (auto& l : layers_) {
        l->prepare(pos_, n);
    }
}

bool State::can_truncate(uint32_t n) const {
    return n == pos_ || (n < pos_ && std::all_of(layers_.begin(), layers_.end(),
                                                 [&](const auto& l) { return l->can_truncate(pos_, n); }));
}

bool State::keeps_all() const {
    return std::all_of(layers_.begin(), layers_.end(), [](const auto& l) { return l->keeps_all(); });
}

bool State::truncate(uint32_t n) {
    if (n == pos_ || !can_truncate(n)) {
        return n == pos_;
    }
    for (auto& l : layers_) {
        l->truncate(n);
    }
    pos_ = n;
    return true;
}

size_t State::snapshot_bytes() const {
    size_t total = 0;
    for (const auto& l : layers_) {
        total += sizeof(uint64_t) + l->snapshot_bytes(pos_);
    }
    return total;
}

void State::save(std::vector<uint8_t>& out) const {
    out.resize(snapshot_bytes());
    uint8_t* p = out.data();
    for (const auto& l : layers_) {
        const uint64_t size = l->snapshot_bytes(pos_);
        std::memcpy(p, &size, sizeof(size));
        l->save(pos_, p + sizeof(size));
        p += sizeof(size) + size;
    }
}

bool State::restore(const std::vector<uint8_t>& in, uint32_t saved, uint32_t n) {
    reset();
    if (n > saved || saved > max_ctx_) {
        return false;
    }
    const uint8_t* p = in.data();
    size_t left = in.size();
    for (auto& l : layers_) {
        uint64_t size = 0;
        if (left < sizeof(size)) {
            reset();
            return false;
        }
        std::memcpy(&size, p, sizeof(size));
        p += sizeof(size);
        left -= sizeof(size);
        if (size > left || !l->restore(p, static_cast<size_t>(size), saved, n)) {
            reset();
            return false;
        }
        p += size;
        left -= static_cast<size_t>(size);
    }
    if (left != 0) { // made by a model with more layers
        reset();
        return false;
    }
    pos_ = n;
    return true;
}

} // namespace eng
