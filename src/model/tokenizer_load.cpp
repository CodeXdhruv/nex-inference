// Building a Tokenizer. The rules for special tokens follow llama.cpp's llama_vocab::impl::load, whose lists of
// names make up for files that do not say which tokens end an answer.
#include "model/gguf.h"
#include "model/pretokenizer.h"
#include "model/tokenizer.h"
#include "model/unicode.h"

#include <algorithm>
#include <cstring>

namespace eng {

namespace {

constexpr uint32_t kNone = Tokenizer::kNone;

// Calls f for every word of a list separated by spaces.
template <typename F>
void for_words(std::string_view list, F&& f) {
    while (!list.empty()) {
        const std::string_view word = list.substr(0, list.find(' '));
        f(word);
        list.remove_prefix(std::min(list.size(), word.size() + 1));
    }
}

struct RoleInfo {
    const char* key;
    const char* old_key;
    const char* names; // tokens that have this role if the file does not name one
    bool ends;         // the token ends an answer
};

constexpr RoleInfo kRoles[TokenizerData::RoleCount] = {
    {"eot_token_id", nullptr,
     "<|eot_id|> <|im_end|> <|end|> <end_of_turn> <|endoftext|> <|end_of_text|> <EOT> _<EOT> [EOT] <｜end▁of▁sentence｜> <end_of_utterance>", true},
    {"eom_token_id", nullptr, "<|eom_id|>", true},
    {"fim_pre_token_id", "prefix_token_id",
     "<|fim_prefix|> <fim-prefix> <fim_prefix> <｜fim▁begin｜> <PRE> ▁<PRE> <|code_prefix|> <|prefix|> <|plamo:fim_prefix|>", false},
    {"fim_suf_token_id", "suffix_token_id",
     "<|fim_suffix|> <fim-suffix> <fim_suffix> <｜fim▁hole｜> <SUF> ▁<SUF> <|code_suffix|> <|suffix|> <|plamo:fim_suffix|>", false},
    {"fim_mid_token_id", "middle_token_id",
     "<|fim_middle|> <fim-middle> <fim_middle> <｜fim▁end｜> <MID> ▁<MID> <|code_middle|> <|middle|> <|plamo:fim_middle|>", false},
    {"fim_pad_token_id", nullptr, "<|fim_pad|> <fim-pad> <fim_pad> <PAD> [PAD]", true},
    {"fim_rep_token_id", nullptr, "<|fim_repo|> <|repo_name|> <fim-repo> <REPO> <reponame>", true},
    {"fim_sep_token_id", nullptr, "<|file_sep|> <|plamo:file_separator|>", true},
};

// These end an answer in every model that has them.
constexpr char kEndNames[] =
    "<|eot_id|> <|eot|> <|im_end|> <|end|> <|return|> <|call|> <|flush|> <|calls|> <end_of_turn> <|endoftext|> </s> <|eom_id|> <EOT> _<EOT> [EOT] [EOS] "
    "<|end_of_text|> <end_of_utterance> <eos> <turn|> <|tool_response> <｜end▁of▁sentence｜> [e~[ <|ifm|im_end|>";

std::string_view until_nul(std::string_view s) {
    return s.substr(0, s.find('\0'));
}

} // namespace

bool Tokenizer::build(const TokenizerData& data, std::string& err) {
    *this = Tokenizer();
    if (data.model == "llama") {
        kind_ = Kind::SentencePiece;
        pre_name_ = "default";
    } else if (data.model == "gpt2" || data.model == "gemma4") {
        pre_name_ = data.model == "gemma4" ? "gemma4" : data.pre.empty() ? "default" : data.pre;
        pre_ = find_pre_type(pre_name_);
        if (pre_ == nullptr) {
            err = "unsupported pre-tokenizer (tokenizer.ggml.pre): " + pre_name_;
            return false;
        }
        kind_ = (pre_->flags & PreType::Utf8) != 0 ? Kind::Utf8 : Kind::Bytes;
    } else {
        err = "unsupported tokenizer (tokenizer.ggml.model): " + data.model;
        return false;
    }

    const size_t n = data.tokens == nullptr ? 0 : data.tokens->size();
    if (n == 0 || (!data.types.empty() && data.types.size() < n) || (!data.scores.empty() && data.scores.size() < n)) {
        err = "the vocabulary is empty or its types or scores are incomplete";
        return false;
    }
    uint64_t bytes = 0;
    for (const std::string_view token : *data.tokens) {
        bytes += token.size() + 16;
    }
    const uint64_t token_bytes = bytes - 16 * n;
    if (data.merges != nullptr) {
        for (const std::string_view merge : *data.merges) {
            bytes += 2 * merge.size();
        }
    }
    if (n >= StringTable::kMaxCount || bytes >= UINT32_MAX) {
        err = "the vocabulary is too large";
        return false;
    }

    strings_.reserve(n, token_bytes);
    attrs_.resize(n);
    for (uint32_t id = 0; id < n; ++id) {
        const std::string_view text = until_nul((*data.tokens)[id]);
        strings_.add(text.empty() ? "[EMPTY_" + std::to_string(id) + "]" : text);
        static constexpr uint8_t kAttrs[] = {0, kNormal, kUnknown, kControl, kUserDefined, 0, kByte}; // by type of GGUF
        const int32_t type = data.types.empty() ? 1 : data.types[id];
        attrs_[id] = type >= 0 && type < 7 ? kAttrs[type] : 0;
    }

    if (kind_ == Kind::SentencePiece) {
        order_.resize(n);
        for (size_t id = 0; id < n && !data.scores.empty(); ++id) {
            // The bits of a float, changed so that a higher score is a lower number.
            const float score = data.scores[id] + 0.0f; // no -0
            uint32_t bits = 0;
            std::memcpy(&bits, &score, sizeof(bits));
            order_[id] = std::min((bits & 0x80000000u) != 0 ? bits : ~bits & 0x7FFFFFFFu, kNone - 1);
        }
    } else {
        if (data.merges == nullptr && (pre_->flags & PreType::NoMerges) == 0) {
            err = "missing tokenizer.ggml.merges";
            return false;
        }
        if (data.merges != nullptr && !set_merges(*data.merges, err)) {
            return false;
        }
        chars_.resize(0x800);
        for (uint32_t code = 0; code < chars_.size(); ++code) {
            std::string s;
            append_utf8(s, code);
            chars_[code] = strings_.find(s);
        }
    }
    for (uint32_t b = 0; b < 256; ++b) {
        static constexpr char kHex[] = "0123456789ABCDEF";
        const char raw = static_cast<char>(b);
        const char hex[] = {'<', '0', 'x', kHex[b >> 4], kHex[b & 15], '>'};
        uint32_t id = kind_ == Kind::Bytes ? kNone : find({hex, 6});
        if (id == kNone && kind_ != Kind::Utf8) {
            id = find({&raw, 1});
        }
        byte_tokens_[b] = id;
    }

    set_roles(data);
    set_strip(data);
    specials_.init(strings_, attrs_);
    return true;
}

void Tokenizer::set_roles(const TokenizerData& data) {
    const auto valid = [&](uint32_t id) { return id < attrs_.size() ? id : kNone; };
    const auto end = [&](uint32_t id) {
        if (id != kNone && !is_end(id)) {
            end_ids_.push_back(id);
        }
    };

    // Only SentencePiece has customary ids. llama.cpp falls back to 11 for BPE, which is an ordinary word there.
    const bool spm = kind_ == Kind::SentencePiece;
    bos_id_ = valid(data.bos != kNone ? data.bos : spm ? 1 : kNone);
    eos_id_ = valid(data.eos != kNone ? data.eos : spm ? 2 : kNone);
    if (const uint32_t unknown = valid(data.unknown != kNone ? data.unknown : 0); spm) {
        std::replace(byte_tokens_.begin(), byte_tokens_.end(), kNone, unknown);
    }
    add_bos_ = data.add_bos >= 0 ? data.add_bos != 0 : spm || (pre_->flags & PreType::AddBos) != 0;
    add_bos_ = (add_bos_ || (!spm && (pre_->flags & PreType::AlwaysBos) != 0)) && bos_id_ != kNone;
    add_eos_ = data.add_eos > 0 && eos_id_ != kNone;
    add_space_prefix_ = spm && data.add_space_prefix != 0;
    mark_start_ = !spm && data.mark_start;

    for (int r = 0; r < TokenizerData::RoleCount; ++r) {
        uint32_t id = valid(data.roles[static_cast<size_t>(r)]);
        if (id == kNone) {
            // llama.cpp takes the first one in the order of a hash table, which tends to be the last in the vocabulary.
            for_words(kRoles[r].names, [&](std::string_view name) {
                if (const uint32_t other = find(name); other != kNone && (id == kNone || other > id)) {
                    id = other;
                }
            });
            if (id != kNone) {
                attrs_[id] |= kControl;
            }
        }
        if (kRoles[r].ends) {
            end(id);
        }
    }
    const auto end_name = [&](std::string_view name) {
        if (const uint32_t id = find(name); id != kNone) {
            attrs_[id] |= kControl;
            end(id);
        }
    };
    for_words(kEndNames, end_name);
    if (pre_name_ == "flint") {
        for_words("<|user|> <|observation|>", end_name);
    }
    end(eos_id_);

    // Tokens that would be wrong in the lists above for some models.
    for_words("<|channel|> <|message|> <|start|> <|constrain|>", [&](std::string_view name) {
        if (const uint32_t id = find(name); id != kNone) {
            attrs_[id] = kUserDefined;
        }
    });
    const auto ends = [&](std::string_view name) { return is_end(find(name)); };
    const auto not_end = [&](std::string_view name, TokenAttr attr) {
        const uint32_t id = find(name);
        end_ids_.erase(std::remove(end_ids_.begin(), end_ids_.end(), id), end_ids_.end());
        attrs_[id] = attr;
    };
    const bool calls = ends("<|call|>") || ends("<|calls|>");
    if (ends("<|end|>") && calls && (ends("<|return|>") || ends("<|flush|>"))) {
        not_end("<|end|>", kUserDefined);
    }
    if (ends("</s>") && (ends("<|tool_response>") || ends("<|plamo:eos|>") || find("<rfl:parameter name=\"") != kNone)) {
        not_end("</s>", kNormal);
    }
}

// Files do not say which special tokens take the white space around them.
void Tokenizer::set_strip(const TokenizerData& data) {
    std::string name = data.file_name;
    for (char& c : name) {
        c = static_cast<char>(c >= 'A' && c <= 'Z' ? c + 32 : c);
    }
    const auto set = [&](std::string_view token, uint8_t attr, bool on) {
        if (const uint32_t id = find(token); id != kNone) {
            attrs_[id] = static_cast<uint8_t>(on ? attrs_[id] | attr : attrs_[id] & ~attr);
        }
    };
    if (data.pre == "jina-v2-de" || data.pre == "jina-v2-es" || data.pre == "jina-v2-code") {
        set("<mask>", kStripLeft, true);
    } else if (name.find("phi-3") != name.npos || name.find("phi3") != name.npos) {
        for (uint8_t& attr : attrs_) {
            attr |= (attr & (kControl | kUserDefined | kUnknown)) != 0 ? kStripRight : 0;
        }
        for_words("<unk> <s> <|endoftext|>", [&](std::string_view token) { set(token, kStripRight, false); });
    } else if (name.find("modern-bert") != name.npos) {
        set("[MASK]", kStripLeft, true);
    }
}

bool Tokenizer::load_from_gguf(const GgufFile& gguf, std::string& err) {
    TokenizerData d;
    const auto key = [](const char* name) { return std::string("tokenizer.ggml.") + name; };
    const auto bad = [&](const char* name) {
        err = "missing or invalid " + key(name);
        return false;
    };
    // Readers of one value each. Missing is fine, another type is not.
    const auto text = [&](const std::string& name, std::string& out) {
        const GgufValue* v = gguf.get_kv(name);
        return v == nullptr || v->as_str(out);
    };
    const auto flag = [&](const char* name, int& out) {
        const GgufValue* v = gguf.get_kv(key(name));
        const bool* b = v == nullptr ? nullptr : std::get_if<bool>(&v->data);
        out = b == nullptr ? out : *b;
        return v == nullptr || b != nullptr;
    };
    const auto array = [&](const char* name, std::initializer_list<GgufType> types) {
        const GgufValue* v = gguf.get_kv(key(name));
        const GgufArray* a = v == nullptr ? nullptr : std::get_if<GgufArray>(&v->data);
        return a != nullptr && std::find(types.begin(), types.end(), a->elem_type) != types.end() ? a : nullptr;
    };
    const auto has = [&](const char* name) { return gguf.get_kv(key(name)) != nullptr; };

    d.model.clear();
    std::string scheme;
    if (!text(key("model"), d.model) || d.model.empty()) {
        return bad("model");
    }
    if (!text(key("pre"), d.pre)) {
        return bad("pre");
    }
    if (!text(key("metaspace.prepend_scheme"), scheme)) {
        return bad("metaspace.prepend_scheme");
    }
    text("general.name", d.file_name);
    d.mark_start = scheme == "first";
    if (!d.mark_start && !scheme.empty() && scheme != "never" && (scheme != "always" || d.model != "llama")) {
        err = "unsupported " + key("metaspace.prepend_scheme") + ": " + scheme;
        return false;
    }
    for (const auto& [name, out] : {std::pair<const char*, int*>{"add_bos_token", &d.add_bos}, {"add_eos_token", &d.add_eos}, {"add_space_prefix", &d.add_space_prefix}}) {
        if (!flag(name, *out)) {
            return bad(name);
        }
    }

    const GgufArray* tokens = array("tokens", {GgufType::String});
    if (tokens == nullptr) {
        return bad("tokens");
    }
    d.tokens = &tokens->strings;
    if (const GgufArray* a = array("merges", {GgufType::String}); a != nullptr) {
        d.merges = &a->strings;
    } else if (has("merges")) {
        return bad("merges");
    }
    if (const GgufArray* a = array("token_type", {GgufType::I32, GgufType::U32}); a != nullptr) {
        d.types.resize(a->raw.size() / sizeof(int32_t));
        std::copy_n(a->raw.data(), d.types.size() * sizeof(int32_t), reinterpret_cast<uint8_t*>(d.types.data()));
    } else if (has("token_type")) {
        return bad("token_type");
    }
    if (const GgufArray* a = array("scores", {GgufType::F32, GgufType::I32}); a != nullptr) {
        d.scores.resize(a->raw.size() / sizeof(float));
        std::copy_n(a->raw.data(), d.scores.size() * sizeof(float), reinterpret_cast<uint8_t*>(d.scores.data()));
        for (float& score : d.scores) {
            if (int32_t i = 0; a->elem_type == GgufType::I32) {
                std::memcpy(&i, &score, sizeof(i));
                score = static_cast<float>(i);
            }
        }
    } else if (has("scores")) {
        return bad("scores");
    }
    if ((has("token_type") && d.types.empty()) || (has("scores") && d.scores.empty())) {
        return bad("token_type or scores");
    }

    const auto id = [&](const char* name, uint32_t& out) {
        const GgufValue* v = name == nullptr ? nullptr : gguf.get_kv(key(name));
        uint32_t x = 0;
        if (v != nullptr && v->as_u32(x) && x < d.tokens->size()) {
            out = x;
            return true;
        }
        return v == nullptr;
    };
    if (!id("bos_token_id", d.bos) || !id("eos_token_id", d.eos)) {
        err = "tokenizer.ggml.bos_token_id or eos_token_id is not in the vocabulary";
        return false;
    }
    id("unknown_token_id", d.unknown); // the others are ignored if they are wrong
    for (size_t r = 0; r < d.roles.size(); ++r) {
        id(kRoles[r].key, d.roles[r]);
        id(kRoles[r].old_key, d.roles[r]);
    }
    return build(d, err);
}

void Tokenizer::init_vocab(std::vector<std::string> tokens, std::vector<std::pair<std::string, std::string>> merges, uint32_t bos_id, uint32_t eos_id, std::string pre,
                           bool is_spm, std::vector<float> scores) {
    TokenizerData d;
    d.model = is_spm ? "llama" : "gpt2";
    d.pre = std::move(pre);
    const std::vector<std::string_view> token_views(tokens.begin(), tokens.end());
    std::vector<std::string> lines;
    for (const auto& [left, right] : merges) {
        lines.push_back(left + " " + right);
    }
    const std::vector<std::string_view> merge_views(lines.begin(), lines.end());
    d.tokens = &token_views;
    d.merges = &merge_views;
    for (const std::string& token : tokens) {
        d.types.push_back(is_spm && token.size() == 6 && token.compare(0, 3, "<0x") == 0 ? 6 : 1);
    }
    d.scores = std::move(scores);
    d.bos = bos_id;
    d.eos = eos_id;
    d.add_space_prefix = 0;
    std::string err;
    build(d, err);
}

} // namespace eng
