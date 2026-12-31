#include "runtime/prefix_cache.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>

namespace eng {

namespace {

struct FileHeader {
    char magic[8];
    uint64_t key;
    uint64_t checksum; // of everything after the header
    uint64_t size;     // bytes after the header
};
constexpr char kMagic[8] = {'N', 'E', 'X', 'C', 'A', 'C', 'H', '3'};

struct Close {
    void operator()(std::FILE* f) const { std::fclose(f); }
};
using File = std::unique_ptr<std::FILE, Close>;

} // namespace

uint64_t checksum(uint64_t h, const void* data, size_t size) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; i += 8) {
        uint64_t word = 0;
        std::memcpy(&word, p + i, std::min<size_t>(8, size - i));
        h = (h ^ word) * 0x9e3779b97f4a7c15ULL;
        h ^= h >> 32;
    }
    return h;
}

size_t common_prefix(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, size_t limit) {
    limit = std::min({limit, a.size(), b.size()});
    const auto end = a.begin() + static_cast<std::ptrdiff_t>(limit);
    return static_cast<size_t>(std::mismatch(a.begin(), end, b.begin()).first - a.begin());
}

void PrefixCache::set_limit(size_t max_bytes) {
    max_bytes_ = max_bytes;
    while (bytes_ > max_bytes_) {
        bytes_ -= entries_.back().bytes();
        entries_.pop_back();
    }
}

size_t PrefixCache::usable(const Entry& e, const std::vector<uint32_t>& text, size_t limit) const {
    const size_t n = common_prefix(e.tokens, text, limit);
    return cut_ || n == e.tokens.size() ? n : 0;
}

void PrefixCache::put(const std::vector<uint32_t>& tokens, const State& state) {
    const size_t bytes = tokens.size() * sizeof(uint32_t) + state.snapshot_bytes();
    if (tokens.empty() || tokens.size() != state.pos() || bytes > max_bytes_) {
        return;
    }
    for (auto e = entries_.begin(); e != entries_.end();) {
        const size_t n = common_prefix(e->tokens, tokens, tokens.size());
        if (n == tokens.size() && (cut_ || n == e->tokens.size())) {
            entries_.splice(entries_.begin(), entries_, e); // knows all of it already
            return;
        }
        if (cut_ && n == e->tokens.size()) { // the new entry replaces it
            bytes_ -= e->bytes();
            e = entries_.erase(e);
        } else {
            ++e;
        }
    }
    Entry e;
    e.tokens = tokens;
    state.save(e.state);
    entries_.push_front(std::move(e));
    bytes_ += entries_.front().bytes();
    set_limit(max_bytes_);
}

size_t PrefixCache::find(const std::vector<uint32_t>& text, size_t limit) {
    size_t most = 0;
    auto best = entries_.end();
    for (auto e = entries_.begin(); e != entries_.end(); ++e) {
        const size_t n = usable(*e, text, limit);
        if (n > most) {
            most = n;
            best = e;
        }
    }
    if (most != 0) {
        entries_.splice(entries_.begin(), entries_, best);
    }
    return most;
}

size_t PrefixCache::restore(const std::vector<uint32_t>& text, size_t limit, State& state) {
    const size_t n = find(text, limit);
    if (n != 0) {
        const Entry& e = entries_.front();
        if (state.restore(e.state, static_cast<uint32_t>(e.tokens.size()), static_cast<uint32_t>(n))) {
            return n;
        }
        bytes_ -= e.bytes(); // from a file, and not what it says
        entries_.pop_front();
    }
    state.reset();
    return 0;
}

// The header, then for every entry: number of tokens, bytes of state (both 64 bit), tokens, state.
bool PrefixCache::save_file(const char* path, uint64_t key) const {
    FileHeader h{};
    std::memcpy(h.magic, kMagic, sizeof(kMagic));
    h.key = key;
    const std::string partial = std::string(path) + ".part";
    File f(std::fopen(partial.c_str(), "wb"));
    std::error_code ignored; // somebody's conversations: not for everyone
    std::filesystem::permissions(partial, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write, ignored);
    bool ok = f != nullptr && std::fwrite(&h, sizeof(h), 1, f.get()) == 1;
    const auto write = [&](const void* data, size_t size) {
        ok = ok && std::fwrite(data, 1, size, f.get()) == size;
        h.checksum = checksum(h.checksum, data, size);
        h.size += size;
    };
    for (const Entry& e : entries_) {
        const uint64_t sizes[2] = {e.tokens.size(), e.state.size()};
        write(sizes, sizeof(sizes));
        write(e.tokens.data(), e.tokens.size() * sizeof(uint32_t));
        write(e.state.data(), e.state.size());
    }
    ok = ok && std::fseek(f.get(), 0, SEEK_SET) == 0 && std::fwrite(&h, sizeof(h), 1, f.get()) == 1;
    ok = f != nullptr && std::fclose(f.release()) == 0 && ok;
    // The old file stays until the new one is complete.
    if (!ok || std::rename(partial.c_str(), path) != 0) {
        std::remove(partial.c_str());
        return false;
    }
    return true;
}

bool PrefixCache::load_file(const char* path, uint64_t key, uint32_t n_vocab) {
    const File f(std::fopen(path, "rb"));
    FileHeader h;
    if (!f || std::fread(&h, sizeof(h), 1, f.get()) != 1 || std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0 || h.key != key) {
        return false;
    }
    uint64_t sum = 0;
    uint64_t left = h.size;
    size_t total = 0;
    std::list<Entry> entries;
    const auto read = [&](void* data, size_t size) {
        if (size > left || std::fread(data, 1, size, f.get()) != size) {
            return false;
        }
        sum = checksum(sum, data, size);
        left -= size;
        return true;
    };
    while (left != 0) {
        // The sizes are compared with the budget before anything is allocated.
        uint64_t sizes[2];
        if (!read(sizes, sizeof(sizes)) || sizes[0] == 0 || sizes[0] > max_bytes_ / sizeof(uint32_t) || sizes[1] > max_bytes_ ||
            sizes[0] * sizeof(uint32_t) + sizes[1] > std::min<uint64_t>(left, max_bytes_ - total)) {
            return false;
        }
        Entry e;
        e.tokens.resize(static_cast<size_t>(sizes[0]));
        e.state.resize(static_cast<size_t>(sizes[1]));
        if (!read(e.tokens.data(), e.tokens.size() * sizeof(uint32_t)) || !read(e.state.data(), e.state.size()) ||
            std::any_of(e.tokens.begin(), e.tokens.end(), [&](uint32_t t) { return t >= n_vocab; })) {
            return false;
        }
        total += e.bytes();
        entries.push_back(std::move(e));
    }
    if (sum != h.checksum) {
        return false;
    }
    entries_.swap(entries);
    bytes_ = total;
    return true;
}

} // namespace eng
