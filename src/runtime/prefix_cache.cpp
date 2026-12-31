#include "runtime/prefix_cache.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

namespace eng {

namespace {

constexpr char kCacheMagic[4] = {'N', 'E', 'X', 'K'};
constexpr uint32_t kCacheVersion = 2;

template <typename T>
bool write_val(std::ofstream& out, const T& val) {
    out.write(reinterpret_cast<const char*>(&val), static_cast<std::streamsize>(sizeof(T)));
    return static_cast<bool>(out);
}

template <typename T>
bool write_vec(std::ofstream& out, const std::vector<T>& vec) {
    const uint64_t len = static_cast<uint64_t>(vec.size());
    if (!write_val(out, len)) {
        return false;
    }
    if (!vec.empty()) {
        out.write(reinterpret_cast<const char*>(vec.data()),
                  static_cast<std::streamsize>(vec.size() * sizeof(T)));
    }
    return static_cast<bool>(out);
}

template <typename T>
bool read_val(std::ifstream& in, T& val) {
    in.read(reinterpret_cast<char*>(&val), static_cast<std::streamsize>(sizeof(T)));
    return static_cast<bool>(in);
}

// Reads a length and that many values. The length is checked against the rest of the file before allocating.
template <typename T>
bool read_vec(std::ifstream& in, std::vector<T>& out) {
    uint64_t len = 0;
    if (!read_val(in, len)) {
        return false;
    }
    const std::streampos here = in.tellg();
    in.seekg(0, std::ios::end);
    const std::streamoff left = in.tellg() - here;
    in.seekg(here);
    if (!in || left < 0 || len > static_cast<uint64_t>(left) / sizeof(T)) {
        return false;
    }
    out.resize(static_cast<size_t>(len));
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(T)));
    return static_cast<bool>(in);
}

} // namespace

void PrefixCache::save(uint64_t model_key, uint32_t n_ctx, const std::vector<uint32_t>& tokens, const State& state,
                       const float* logits, size_t n_logits) {
    if (tokens.empty() || tokens.size() != state.pos()) {
        clear();
        return;
    }
    model_key_ = model_key;
    n_ctx_ = n_ctx;
    tokens_ = tokens;
    state.save(snapshot_);
    last_logits_.assign(logits, logits + n_logits);
}

size_t PrefixCache::match_prefix(uint64_t model_key, uint32_t n_ctx,
                                 const std::vector<uint32_t>& prompt_tokens) const {
    if (model_key != model_key_ || n_ctx != n_ctx_ ||
        tokens_.empty() || prompt_tokens.empty()) {
        return 0;
    }

    const size_t limit = std::min(tokens_.size(), prompt_tokens.size());
    size_t matched = 0;
    while (matched < limit && tokens_[matched] == prompt_tokens[matched]) {
        ++matched;
    }
    return matched;
}

bool PrefixCache::restore(size_t prefix_len, State& state, std::vector<float>& logits) const {
    if (prefix_len == 0 || prefix_len > tokens_.size() ||
        !state.restore(snapshot_, static_cast<uint32_t>(tokens_.size()), static_cast<uint32_t>(prefix_len))) {
        return false;
    }
    if (prefix_len == tokens_.size()) {
        logits = last_logits_;
    }
    return true;
}

bool PrefixCache::save_to_file(const char* path) const {
    if (path == nullptr || path[0] == '\0' || tokens_.empty()) {
        return false;
    }

    const std::string tmp_path = std::string(path) + ".tmp";
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) {
            return false;
        }

        out.write(kCacheMagic, sizeof(kCacheMagic));
        const bool ok =
            static_cast<bool>(out) &&
            write_val(out, kCacheVersion) &&
            write_val(out, model_key_) &&
            write_val(out, n_ctx_) &&
            write_vec(out, tokens_) &&
            write_vec(out, snapshot_) &&
            write_vec(out, last_logits_);

        out.flush();
        const bool stream_ok = ok && static_cast<bool>(out);
        out.close();
        if (!stream_ok || out.fail()) {
            std::remove(tmp_path.c_str());
            return false;
        }
    }

    if (std::rename(tmp_path.c_str(), path) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }

    return true;
}

bool PrefixCache::load_from_file(const char* path, uint64_t expected_model_key, uint32_t expected_n_ctx) {
    if (path == nullptr || path[0] == '\0') {
        return false;
    }

    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return false;
    }

    char magic[4] = {};
    uint32_t version = 0;
    uint64_t model_key = 0;
    uint32_t n_ctx = 0;

    in.read(magic, sizeof(magic));
    if (!in ||
        std::memcmp(magic, kCacheMagic, sizeof(kCacheMagic)) != 0 ||
        !read_val(in, version) || version != kCacheVersion ||
        !read_val(in, model_key) || model_key != expected_model_key ||
        !read_val(in, n_ctx) || n_ctx != expected_n_ctx) {
        return false;
    }

    // What the state layers make of the snapshot is checked when it is restored.
    std::vector<uint32_t> tokens;
    std::vector<uint8_t> snapshot;
    std::vector<float> logits;
    if (!read_vec(in, tokens) || tokens.empty() || tokens.size() > n_ctx || !read_vec(in, snapshot) ||
        !read_vec(in, logits)) {
        return false;
    }

    model_key_ = model_key;
    n_ctx_ = n_ctx;
    tokens_.swap(tokens);
    snapshot_.swap(snapshot);
    last_logits_.swap(logits);
    return true;
}

void PrefixCache::clear() {
    model_key_ = 0;
    n_ctx_ = 0;
    tokens_.clear();
    snapshot_.clear();
    last_logits_.clear();
}

} // namespace eng
