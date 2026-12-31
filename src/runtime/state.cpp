#include "runtime/state.h"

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

bool State::truncate(uint32_t n) {
    if (n >= pos_) {
        return n == pos_;
    }
    for (const auto& l : layers_) {
        if (!l->can_truncate(pos_, n)) {
            return false;
        }
    }
    for (auto& l : layers_) {
        l->truncate(n);
    }
    pos_ = n;
    return true;
}

void State::save(std::vector<uint8_t>& out) const {
    size_t total = 0;
    for (const auto& l : layers_) {
        total += sizeof(uint64_t) + l->snapshot_bytes(pos_);
    }
    out.resize(total);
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
    pos_ = n;
    return true;
}

} // namespace eng
