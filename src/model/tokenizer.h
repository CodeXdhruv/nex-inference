#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace eng {

struct GgufFile;

class Tokenizer {
public:
    bool load_from_gguf(const GgufFile& gguf, std::string& err);

    // Build directly for unit testing.
    void init_vocab(std::vector<std::string> tokens,
                    std::vector<std::pair<std::string, std::string>> merges,
                    uint32_t bos_id = UINT32_MAX,
                    uint32_t eos_id = UINT32_MAX,
                    std::string pre = "default",
                    bool is_spm = false,
                    std::vector<float> scores = {});

    std::vector<uint32_t> encode(const std::string& text, bool add_bos = false) const;
    std::string decode_token(uint32_t id) const;
    std::string decode(const std::vector<uint32_t>& ids) const;

    uint32_t vocab_size() const { return static_cast<uint32_t>(tokens_.size()); }
    uint32_t bos_id() const { return bos_id_; }
    uint32_t eos_id() const { return eos_id_; }
    const std::string& pre_type() const { return pre_type_; }
    bool is_spm() const { return is_spm_; }
    bool add_bos() const { return add_bos_; } // whether a prompt starts with the BOS token
    bool is_end(uint32_t id) const;           // whether the token ends an answer

private:
    std::vector<std::string> tokens_;
    std::vector<float> scores_;
    std::unordered_map<std::string, uint32_t> token_to_id_;
    std::unordered_map<std::string, uint32_t> merge_rank_;
    std::string pre_type_;
    bool is_spm_ = false;
    bool add_bos_ = false;
    uint32_t bos_id_ = UINT32_MAX;
    uint32_t eos_id_ = UINT32_MAX;
};

} // namespace eng
