// Text to token ids and back, with the same results as llama.cpp for the tokenizers "gpt2" (byte-level BPE),
// "gemma4" (BPE on UTF-8) and "llama" (SentencePiece with scores).
#pragma once

#include "model/special_tokens.h"
#include "model/string_table.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace eng {

struct GgufFile;
struct PreType;

// What a file says about its tokenizer. The strings are only read while a Tokenizer is built.
struct TokenizerData {
    static constexpr uint32_t kNone = StringTable::kNone;
    enum Role { Eot, Eom, FimPrefix, FimSuffix, FimMiddle, FimPad, FimRepo, FimSeparator, RoleCount };

    std::string model = "gpt2";
    std::string pre;       // name of the splitting rule, only for gpt2
    std::string file_name; // general.name
    const std::vector<std::string_view>* tokens = nullptr;
    const std::vector<std::string_view>* merges = nullptr; // "left right", best first
    std::vector<int32_t> types;                            // of GGUF; empty: all are normal
    std::vector<float> scores;                             // only for llama; empty: all are zero
    uint32_t bos = kNone;
    uint32_t eos = kNone;
    uint32_t unknown = kNone;
    std::array<uint32_t, RoleCount> roles; // kNone: look for a token with a known name
    int add_bos = -1;                      // -1: what is usual for this tokenizer
    int add_eos = -1;
    int add_space_prefix = -1;
    bool mark_start = false; // BPE on UTF-8 only: the text starts with U+2581

    TokenizerData() { roles.fill(kNone); }
};

class Tokenizer {
public:
    static constexpr uint32_t kNone = StringTable::kNone;

    bool load_from_gguf(const GgufFile& gguf, std::string& err);
    bool build(const TokenizerData& data, std::string& err);

    // Shortcut for tests: every token is a normal one and SentencePiece adds no space at the start.
    void init_vocab(std::vector<std::string> tokens,
                    std::vector<std::pair<std::string, std::string>> merges,
                    uint32_t bos_id = kNone,
                    uint32_t eos_id = kNone,
                    std::string pre = "default",
                    bool is_spm = false,
                    std::vector<float> scores = {});

    // With parse_special, control tokens written out in the text become those tokens: right for a filled in chat
    // template, wrong for text that somebody else wrote. User defined tokens are recognized in both cases.
    std::vector<uint32_t> encode(std::string_view text, bool add_bos = false, bool parse_special = true) const;

    // Unused and unknown ids are empty. The text of one token may be a part of a character.
    // Control tokens are written out only if `special` is true.
    std::string decode_token(uint32_t id, bool special = true) const;
    std::string decode(const std::vector<uint32_t>& ids, bool special = true) const;

    uint32_t vocab_size() const { return static_cast<uint32_t>(attrs_.size()); }
    uint32_t find(std::string_view text) const; // the token spelled like this in the file, or kNone
    bool is_control(uint32_t id) const { return id < attrs_.size() && (attrs_[id] & (kControl | kUnknown)) != 0; }
    uint32_t bos_id() const { return bos_id_; }
    uint32_t eos_id() const { return eos_id_; }
    const std::string& pre_type() const { return pre_name_; }
    bool is_spm() const { return kind_ == Kind::SentencePiece; }
    bool add_bos() const { return add_bos_; } // whether a prompt starts with the BOS token
    bool add_eos() const { return add_eos_; } // whether a text ends with the EOS token; encode() leaves it to the caller
    bool is_end(uint32_t id) const;           // whether the token ends an answer

private:
    enum class Kind : uint8_t { Bytes, Utf8, SentencePiece };
    struct Encoder;

    bool set_merges(const std::vector<std::string_view>& merges, std::string& err);
    void set_roles(const TokenizerData& data);
    void set_strip(const TokenizerData& data);
    uint32_t rank_of(uint32_t left, uint32_t right) const;

    Kind kind_ = Kind::Bytes;
    const PreType* pre_ = nullptr;
    std::string pre_name_;
    StringTable strings_;           // the vocabulary, then parts of merges that are no tokens
    std::vector<uint8_t> attrs_;    // TokenAttr, one per token
    std::vector<uint64_t> pairs_;   // hash table of the merges
    std::vector<uint32_t> merged_;  // by rank: the string that the merge makes
    std::vector<uint32_t> order_;   // SentencePiece: by token, lower is merged first
    std::vector<uint32_t> chars_;   // BPE: strings of the characters below U+0800
    std::array<uint32_t, 256> byte_tokens_{}; // for bytes of characters that are not in the vocabulary
    SpecialTokens specials_;
    std::vector<uint32_t> end_ids_;
    uint32_t bos_id_ = kNone;
    uint32_t eos_id_ = kNone;
    bool add_bos_ = false;
    bool add_eos_ = false;
    bool add_space_prefix_ = false;
    bool mark_start_ = false;
};

} // namespace eng
