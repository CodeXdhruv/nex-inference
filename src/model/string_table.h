// Many short strings in one block of memory, numbered in the order in which they were added, with a hash index.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace eng {

inline void prefetch(const void* p) {
#if defined(__GNUC__)
    __builtin_prefetch(p);
#else
    (void)p;
#endif
}

class StringTable {
public:
    static constexpr uint32_t kNone = UINT32_MAX;
    static constexpr size_t kMaxCount = (size_t{1} << 21) - 1; // ids share a word with a piece of the hash
    static constexpr size_t kMaxProbes = 2048; // many times what the longest search in a full table of ordinary strings takes

    void reserve(size_t count, size_t bytes) {
        text_.reserve(bytes);
        end_.reserve(count);
        size_t slots = 16;
        while (slots < count + count / 2) {
            slots *= 2;
        }
        rebuild(slots);
    }

    size_t size() const { return end_.size(); }
    // Whether searches became slow, which only happens to strings that were chosen for it.
    bool crowded() const { return crowded_; }

    std::string_view operator[](uint32_t id) const {
        const uint32_t begin = id == 0 ? 0 : end_[id - 1];
        return {text_.data() + begin, end_[id] - begin};
    }

    static uint64_t hash(std::string_view s) {
        constexpr uint64_t kMul = 0x9E3779B97F4A7C15u;
        uint64_t h = s.size() * kMul;
        const char* p = s.data();
        size_t n = s.size();
        for (; n >= 8; n -= 8, p += 8) {
            uint64_t word;
            std::memcpy(&word, p, 8);
            h = (h ^ word) * kMul;
            h ^= h >> 32;
        }
        uint64_t rest = 0;
        for (size_t i = 0; i < n; ++i) {
            rest = rest << 8 | static_cast<uint8_t>(p[i]);
        }
        h = (h ^ rest) * kMul;
        return h ^ h >> 29;
    }

    uint32_t find(std::string_view s) const { return find(s, hash(s)); }
    uint32_t find(std::string_view s, uint64_t h) const { return slots_.empty() ? kNone : id_of(slots_[slot(s, h)]); }

    // Fetches what find() will read. Building a vocabulary is mostly waiting for memory, so it pays to do each
    // stage (0, 1, 2) for a whole block of strings before the next one.
    void prefetch(uint64_t h, int stage) const {
        const uint32_t* place = &slots_[h & (slots_.size() - 1)];
        if (stage == 0) {
            eng::prefetch(place);
        } else if (const uint32_t id = id_of(*place); id != kNone) {
            eng::prefetch(stage == 1 ? static_cast<const void*>(&end_[id]) : text_.data() + end_[id]);
        }
    }

    // The caller keeps the count below kMaxCount and the text below 4 GB. Of equal strings, find() returns the last.
    uint32_t add(std::string_view s) {
        const auto id = static_cast<uint32_t>(end_.size());
        text_.append(s);
        end_.push_back(static_cast<uint32_t>(text_.size()));
        if (slots_.size() < end_.size() + end_.size() / 4) {
            rebuild(slots_.empty() ? 16 : slots_.size() * 2);
        } else {
            insert(id);
        }
        return id;
    }

private:
    static uint32_t id_of(uint32_t slot) { return slot == kNone ? kNone : slot & kMaxCount; }

    // Where s is, or the free place where it belongs. A slot is the id and, above it, 11 bits of the hash.
    size_t slot(std::string_view s, uint64_t h) const {
        const size_t mask = slots_.size() - 1;
        const auto tag = static_cast<uint32_t>(h >> 53);
        for (size_t i = h & mask;; i = (i + 1) & mask) {
            const uint32_t v = slots_[i];
            if (v == kNone || (v >> 21 == tag && (*this)[v & kMaxCount] == s)) {
                return i;
            }
        }
    }
    void insert(uint32_t id) {
        const std::string_view s = (*this)[id];
        const uint64_t h = hash(s);
        const size_t at = slot(s, h);
        crowded_ = crowded_ || ((at - static_cast<size_t>(h)) & (slots_.size() - 1)) > kMaxProbes;
        slots_[at] = static_cast<uint32_t>(h >> 53) << 21 | id;
    }
    void rebuild(size_t slots) {
        slots_.assign(slots, kNone);
        for (uint32_t id = 0; id < end_.size(); ++id) {
            insert(id);
        }
    }

    std::string text_;
    std::vector<uint32_t> end_;
    std::vector<uint32_t> slots_; // power of two, never full
    bool crowded_ = false;
};

} // namespace eng
