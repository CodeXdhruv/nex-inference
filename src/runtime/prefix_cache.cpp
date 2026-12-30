#include "runtime/prefix_cache.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>

namespace eng {

namespace {

constexpr char kCacheMagic[4] = {'N', 'E', 'X', 'K'};
constexpr uint32_t kCacheVersion = 1;

bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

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

template <typename T>
bool read_vec_payload(std::ifstream& in, uint64_t len, std::vector<T>& out) {
    uint64_t bytes = 0;
    if (!checked_mul(len, static_cast<uint64_t>(sizeof(T)), bytes)) {
        return false;
    }
    if (len > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        bytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        return false;
    }
    out.resize(static_cast<size_t>(len));
    if (bytes > 0) {
        in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    }
    return static_cast<bool>(in);
}

} // namespace

void PrefixCache::save(uint64_t model_key, uint32_t n_ctx,
                       const std::vector<uint32_t>& tokens,
                       const KvCache& kv,
                       const std::vector<float>& logits) {
    const uint32_t n_layers = kv.n_layers();
    const uint32_t n_kv_heads = kv.n_kv_heads();
    const uint32_t head_dim = kv.head_dim();

    if (tokens.empty() || tokens.size() > kv.max_ctx() ||
        n_layers == 0 || n_kv_heads == 0 || head_dim == 0) {
        clear();
        return;
    }

    model_key_ = model_key;
    n_ctx_ = n_ctx;
    n_layers_ = n_layers;
    n_kv_heads_ = n_kv_heads;
    head_dim_ = head_dim;
    tokens_ = tokens;

    const size_t row_len = static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    const size_t layer_elems = tokens_.size() * row_len;
    const size_t total_elems = static_cast<size_t>(n_layers_) * layer_elems;

    k_data_.resize(total_elems);
    v_data_.resize(total_elems);

    for (uint32_t l = 0; l < n_layers_; ++l) {
        const size_t dst_offset = static_cast<size_t>(l) * layer_elems;
        std::memcpy(k_data_.data() + dst_offset, kv.k_layer(l), layer_elems * sizeof(uint16_t));
        std::memcpy(v_data_.data() + dst_offset, kv.v_layer(l), layer_elems * sizeof(uint16_t));
    }

    last_logits_ = logits;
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

bool PrefixCache::restore(size_t prefix_len, KvCache& kv, std::vector<float>& logits) const {
    if (prefix_len == 0 || tokens_.empty() ||
        prefix_len > tokens_.size() || prefix_len > kv.max_ctx()) {
        return false;
    }

    if (kv.n_layers() != n_layers_ ||
        kv.n_kv_heads() != n_kv_heads_ ||
        kv.head_dim() != head_dim_) {
        return false;
    }

    const size_t row_len = static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_);
    const size_t layer_elems = tokens_.size() * row_len;
    const size_t copy_elems = prefix_len * row_len;
    const size_t required = static_cast<size_t>(n_layers_) * layer_elems;

    if (k_data_.size() < required || v_data_.size() < required) {
        return false;
    }

    for (uint32_t l = 0; l < n_layers_; ++l) {
        const size_t src_offset = static_cast<size_t>(l) * layer_elems;
        std::memcpy(kv.k_layer(l), k_data_.data() + src_offset, copy_elems * sizeof(uint16_t));
        std::memcpy(kv.v_layer(l), v_data_.data() + src_offset, copy_elems * sizeof(uint16_t));
    }

    kv.set_pos(static_cast<uint32_t>(prefix_len));

    if (prefix_len == tokens_.size() && !last_logits_.empty()) {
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
            write_val(out, n_layers_) &&
            write_val(out, n_kv_heads_) &&
            write_val(out, head_dim_) &&
            write_vec(out, tokens_) &&
            write_vec(out, k_data_) &&
            write_vec(out, v_data_) &&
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
    uint32_t n_layers = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;

    in.read(magic, sizeof(magic));
    if (!in ||
        std::memcmp(magic, kCacheMagic, sizeof(kCacheMagic)) != 0 ||
        !read_val(in, version) || version != kCacheVersion ||
        !read_val(in, model_key) || model_key != expected_model_key ||
        !read_val(in, n_ctx) || n_ctx != expected_n_ctx ||
        !read_val(in, n_layers) || n_layers == 0 ||
        !read_val(in, n_kv_heads) || n_kv_heads == 0 ||
        !read_val(in, head_dim) || head_dim == 0) {
        return false;
    }

    uint64_t n_tokens = 0;
    if (!read_val(in, n_tokens) || n_tokens == 0 || n_tokens > n_ctx) {
        return false;
    }

    uint64_t expected_kv = 0;
    if (!checked_mul(n_layers, n_tokens, expected_kv) ||
        !checked_mul(expected_kv, n_kv_heads, expected_kv) ||
        !checked_mul(expected_kv, head_dim, expected_kv)) {
        return false;
    }

    std::vector<uint32_t> tokens;
    if (!read_vec_payload(in, n_tokens, tokens)) {
        return false;
    }

    uint64_t k_len = 0;
    if (!read_val(in, k_len) || k_len != expected_kv) {
        return false;
    }
    std::vector<uint16_t> k_data;
    if (!read_vec_payload(in, k_len, k_data)) {
        return false;
    }

    uint64_t v_len = 0;
    if (!read_val(in, v_len) || v_len != k_len) {
        return false;
    }
    std::vector<uint16_t> v_data;
    if (!read_vec_payload(in, v_len, v_data)) {
        return false;
    }

    uint64_t logits_len = 0;
    if (!read_val(in, logits_len)) {
        return false;
    }
    std::vector<float> last_logits;
    if (!read_vec_payload(in, logits_len, last_logits)) {
        return false;
    }

    model_key_ = model_key;
    n_ctx_ = n_ctx;
    n_layers_ = n_layers;
    n_kv_heads_ = n_kv_heads;
    head_dim_ = head_dim;
    tokens_.swap(tokens);
    k_data_.swap(k_data);
    v_data_.swap(v_data);
    last_logits_.swap(last_logits);
    return true;
}

void PrefixCache::clear() {
    model_key_ = 0;
    n_ctx_ = 0;
    n_layers_ = 0;
    n_kv_heads_ = 0;
    head_dim_ = 0;
    tokens_.clear();
    k_data_.clear();
    v_data_.clear();
    last_logits_.clear();
}

} // namespace eng
