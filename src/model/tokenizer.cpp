#include "tokenizer.h"

#include "gguf.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace eng {

namespace {

std::string make_merge_key(const std::string& a, const std::string& b) {
    std::string key;
    key.reserve(a.size() + 1 + b.size());
    key.append(a);
    key.push_back('\0');
    key.append(b);
    return key;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool decode_utf8(const std::string& s, size_t& pos, uint32_t& cp) {
    if (pos >= s.size()) {
        return false;
    }
    const auto b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80) {
        cp = b0;
        ++pos;
        return true;
    }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        const auto b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0) != 0x80) {
            return false;
        }
        cp = ((static_cast<uint32_t>(b0 & 0x1F) << 6) |
              static_cast<uint32_t>(b1 & 0x3F));
        pos += 2;
        return cp >= 0x80;
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        const auto b1 = static_cast<uint8_t>(s[pos + 1]);
        const auto b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) {
            return false;
        }
        cp = ((static_cast<uint32_t>(b0 & 0x0F) << 12) |
              (static_cast<uint32_t>(b1 & 0x3F) << 6) |
              static_cast<uint32_t>(b2 & 0x3F));
        pos += 3;
        return cp >= 0x800;
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        const auto b1 = static_cast<uint8_t>(s[pos + 1]);
        const auto b2 = static_cast<uint8_t>(s[pos + 2]);
        const auto b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) {
            return false;
        }
        cp = ((static_cast<uint32_t>(b0 & 0x07) << 18) |
              (static_cast<uint32_t>(b1 & 0x3F) << 12) |
              (static_cast<uint32_t>(b2 & 0x3F) << 6) |
              static_cast<uint32_t>(b3 & 0x3F));
        pos += 4;
        return cp >= 0x10000 && cp <= 0x10FFFF;
    }
    return false;
}

struct ByteTables {
    std::array<std::string, 256> byte_to_utf8;
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    ByteTables() {
        cp_to_byte.reserve(256);
        uint32_t next_cp = 256;
        for (int i = 0; i < 256; ++i) {
            const bool direct = (i >= 33 && i <= 126) ||
                                (i >= 161 && i <= 172) ||
                                (i >= 174 && i <= 255);
            const uint32_t cp = direct ? static_cast<uint32_t>(i) : next_cp++;
            append_utf8(byte_to_utf8[static_cast<size_t>(i)], cp);
            cp_to_byte[cp] = static_cast<uint8_t>(i);
        }
    }
};

const ByteTables& get_byte_tables() {
    static const ByteTables tables;
    return tables;
}

bool is_newline(uint8_t c) {
    return c == '\n' || c == '\r';
}

bool is_horiz_space(uint8_t c) {
    return c == ' ' || c == '\t';
}

bool is_ascii_digit(uint8_t c) {
    return c >= '0' && c <= '9';
}

bool is_word_byte(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
}

// Simple regex-free pre-tokenizer approximating GPT-2 splitting.
// Every byte of input is emitted in exactly one piece, in order.
std::vector<std::string> pre_tokenize(const std::string& text) {
    std::vector<std::string> pieces;
    const size_t n = text.size();
    size_t i = 0;

    while (i < n) {
        const auto c = static_cast<uint8_t>(text[i]);

        if (is_newline(c)) {
            const size_t start = i;
            while (i < n && is_newline(static_cast<uint8_t>(text[i]))) {
                ++i;
            }
            pieces.push_back(text.substr(start, i - start));
            continue;
        }

        size_t start = i;
        if (is_horiz_space(c)) {
            size_t ws_end = i;
            while (ws_end < n && is_horiz_space(static_cast<uint8_t>(text[ws_end]))) {
                ++ws_end;
            }
            if (ws_end == n || is_newline(static_cast<uint8_t>(text[ws_end]))) {
                pieces.push_back(text.substr(start, ws_end - start));
                i = ws_end;
                continue;
            }
            if (ws_end - start > 1) {
                pieces.push_back(text.substr(start, ws_end - start - 1));
                start = ws_end - 1;
            }
            i = ws_end;
        }

        const auto next = static_cast<uint8_t>(text[i]);
        if (is_word_byte(next)) {
            while (i < n && is_word_byte(static_cast<uint8_t>(text[i]))) {
                ++i;
            }
        } else if (is_ascii_digit(next)) {
            while (i < n && is_ascii_digit(static_cast<uint8_t>(text[i]))) {
                ++i;
            }
        } else {
            while (i < n) {
                const auto p = static_cast<uint8_t>(text[i]);
                if (is_newline(p) || is_horiz_space(p) || is_word_byte(p) || is_ascii_digit(p)) {
                    break;
                }
                ++i;
            }
        }
        pieces.push_back(text.substr(start, i - start));
    }

    return pieces;
}

std::vector<std::string> bpe_merge(
    std::vector<std::string> symbols,
    const std::unordered_map<std::string, uint32_t>& merge_rank) {
    if (symbols.size() <= 1 || merge_rank.empty()) {
        return symbols;
    }

    while (symbols.size() > 1) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_idx = 0;

        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            const auto it = merge_rank.find(make_merge_key(symbols[i], symbols[i + 1]));
            if (it != merge_rank.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }

        if (best_rank == UINT32_MAX) {
            break;
        }

        symbols[best_idx] += symbols[best_idx + 1];
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    return symbols;
}

bool map_all_tokens(const std::vector<std::string>& symbols,
                    const std::unordered_map<std::string, uint32_t>& token_to_id,
                    std::vector<uint32_t>& out_ids) {
    out_ids.clear();
    out_ids.reserve(symbols.size());
    for (const auto& sym : symbols) {
        const auto it = token_to_id.find(sym);
        if (it == token_to_id.end()) {
            return false;
        }
        out_ids.push_back(it->second);
    }
    return true;
}

constexpr const char* kSpmSpace = "\xE2\x96\x81";
constexpr size_t kSpmSpaceLen = 3;

int hex_digit(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    return -1;
}

std::string format_byte_token(uint8_t b) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string tok = "<0x00>";
    tok[3] = kHex[b >> 4];
    tok[4] = kHex[b & 0x0F];
    return tok;
}

bool parse_byte_token(const std::string& tok, uint8_t& out) {
    if (tok.size() != 6 || tok[0] != '<' || tok[1] != '0' || tok[2] != 'x' || tok[5] != '>') {
        return false;
    }
    const int hi = hex_digit(tok[3]);
    const int lo = hex_digit(tok[4]);
    if (hi < 0 || lo < 0) {
        return false;
    }
    out = static_cast<uint8_t>((hi << 4) | lo);
    return true;
}

void encode_spm_segment(const std::string& segment,
                        const std::unordered_map<std::string, uint32_t>& token_to_id,
                        const std::vector<float>& scores,
                        std::vector<uint32_t>& ids) {
    if (segment.empty()) {
        return;
    }

    // Replace ASCII spaces with SentencePiece marker (U+2581).
    std::string norm;
    norm.reserve(segment.size() + 8);
    for (char c : segment) {
        if (c == ' ') {
            norm.append(kSpmSpace, kSpmSpaceLen);
        } else {
            norm.push_back(c);
        }
    }

    // Split into initial UTF-8 codepoints, falling back to <0xXX> byte tokens.
    std::vector<std::string> syms;
    syms.reserve(norm.size());
    size_t pos = 0;
    while (pos < norm.size()) {
        const size_t start = pos;
        uint32_t cp = 0;
        if (decode_utf8(norm, pos, cp)) {
            std::string unit = norm.substr(start, pos - start);
            if (token_to_id.find(unit) != token_to_id.end()) {
                syms.push_back(std::move(unit));
            } else {
                for (size_t k = start; k < pos; ++k) {
                    syms.push_back(format_byte_token(static_cast<uint8_t>(norm[k])));
                }
            }
        } else {
            syms.push_back(format_byte_token(static_cast<uint8_t>(norm[pos])));
            ++pos;
        }
    }

    // Greedily merge adjacent pairs by highest merged token score.
    std::string candidate;
    while (syms.size() > 1) {
        bool found = false;
        float best_score = -std::numeric_limits<float>::infinity();
        size_t best_idx = 0;

        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            candidate.assign(syms[i]);
            candidate.append(syms[i + 1]);
            const auto it = token_to_id.find(candidate);
            if (it != token_to_id.end()) {
                const float sc = (it->second < scores.size()) ? scores[it->second] : 0.0f;
                if (!found || sc > best_score) {
                    found = true;
                    best_score = sc;
                    best_idx = i;
                }
            }
        }

        if (!found) {
            break;
        }

        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    for (const auto& sym : syms) {
        const auto it = token_to_id.find(sym);
        if (it != token_to_id.end()) {
            ids.push_back(it->second);
        }
    }
}

} // namespace

bool Tokenizer::load_from_gguf(const GgufFile& gguf, std::string& err) {
    const GgufValue* model_val = gguf.get_kv("tokenizer.ggml.model");
    std::string model;
    if (model_val == nullptr || !model_val->as_str(model)) {
        err = "Missing or invalid tokenizer.ggml.model";
        return false;
    }
    const bool is_spm = (model == "llama");
    if (model != "gpt2" && !is_spm) {
        err = "Unsupported tokenizer.ggml.model: " + model;
        return false;
    }

    std::string pre = "default";
    if (const GgufValue* pre_val = gguf.get_kv("tokenizer.ggml.pre")) {
        if (!pre_val->as_str(pre)) {
            err = "Invalid tokenizer.ggml.pre";
            return false;
        }
    }

    const GgufValue* tokens_val = gguf.get_kv("tokenizer.ggml.tokens");
    if (tokens_val == nullptr || tokens_val->type != GgufType::Array) {
        err = "Missing or invalid tokenizer.ggml.tokens";
        return false;
    }
    const auto& tokens_arr = std::get<GgufArray>(tokens_val->data);
    if (tokens_arr.elem_type != GgufType::String || tokens_arr.strings.empty()) {
        err = "tokenizer.ggml.tokens must be a non-empty string array";
        return false;
    }

    std::vector<std::pair<std::string, std::string>> merges;
    if (const GgufValue* merges_val = gguf.get_kv("tokenizer.ggml.merges")) {
        if (merges_val->type != GgufType::Array) {
            err = "Invalid tokenizer.ggml.merges";
            return false;
        }
        const auto& merges_arr = std::get<GgufArray>(merges_val->data);
        if (merges_arr.elem_type != GgufType::String) {
            err = "tokenizer.ggml.merges must be a string array";
            return false;
        }
        merges.reserve(merges_arr.strings.size());
        for (const std::string_view entry : merges_arr.strings) {
            const size_t sp = entry.find(' ');
            if (sp == std::string::npos) {
                err = "Invalid merge entry (missing space): " + std::string(entry);
                return false;
            }
            merges.emplace_back(entry.substr(0, sp), entry.substr(sp + 1));
        }
    }

    uint32_t bos_id = UINT32_MAX;
    if (const GgufValue* bos_val = gguf.get_kv("tokenizer.ggml.bos_token_id")) {
        if (!bos_val->as_u32(bos_id)) {
            err = "Invalid tokenizer.ggml.bos_token_id";
            return false;
        }
    }

    uint32_t eos_id = UINT32_MAX;
    if (const GgufValue* eos_val = gguf.get_kv("tokenizer.ggml.eos_token_id")) {
        if (!eos_val->as_u32(eos_id)) {
            err = "Invalid tokenizer.ggml.eos_token_id";
            return false;
        }
    }

    for (uint32_t* id : {&bos_id, &eos_id}) {
        if (*id != UINT32_MAX && *id >= tokens_arr.strings.size()) {
            err = "tokenizer.ggml.bos_token_id or eos_token_id is not in the vocabulary";
            return false;
        }
    }
    add_bos_ = false;
    if (const GgufValue* add_val = gguf.get_kv("tokenizer.ggml.add_bos_token")) {
        if (add_val->type != GgufType::Bool) {
            err = "Invalid tokenizer.ggml.add_bos_token";
            return false;
        }
        add_bos_ = std::get<bool>(add_val->data);
    }

    std::vector<float> scores;
    if (is_spm) {
        if (const GgufValue* scores_val = gguf.get_kv("tokenizer.ggml.scores")) {
            if (scores_val->type != GgufType::Array) {
                err = "Invalid tokenizer.ggml.scores";
                return false;
            }
            const auto& scores_arr = std::get<GgufArray>(scores_val->data);
            if (scores_arr.elem_type != GgufType::F32) {
                err = "tokenizer.ggml.scores must be an F32 array";
                return false;
            }
            if (scores_arr.count != tokens_arr.strings.size() ||
                scores_arr.raw.size() < scores_arr.count * sizeof(float)) {
                err = "tokenizer.ggml.scores length mismatch with tokens";
                return false;
            }
            scores.resize(static_cast<size_t>(scores_arr.count));
            std::memcpy(scores.data(), scores_arr.raw.data(), scores.size() * sizeof(float));
        } else {
            scores.assign(tokens_arr.strings.size(), 0.0f);
        }
    }

    init_vocab({tokens_arr.strings.begin(), tokens_arr.strings.end()}, std::move(merges), bos_id, eos_id, std::move(pre),
               is_spm, std::move(scores));
    return true;
}

void Tokenizer::init_vocab(std::vector<std::string> tokens,
                           std::vector<std::pair<std::string, std::string>> merges,
                           uint32_t bos_id,
                           uint32_t eos_id,
                           std::string pre,
                           bool is_spm,
                           std::vector<float> scores) {
    tokens_ = std::move(tokens);

    token_to_id_.clear();
    token_to_id_.reserve(tokens_.size());
    for (size_t i = 0; i < tokens_.size(); ++i) {
        token_to_id_.emplace(tokens_[i], static_cast<uint32_t>(i));
    }

    merge_rank_.clear();
    merge_rank_.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); ++i) {
        merge_rank_.emplace(make_merge_key(merges[i].first, merges[i].second),
                            static_cast<uint32_t>(i));
    }

    bos_id_ = bos_id;
    eos_id_ = eos_id;
    pre_type_ = std::move(pre);
    is_spm_ = is_spm;
    scores_ = std::move(scores);
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<uint32_t> ids;
    if (add_bos && bos_id_ != UINT32_MAX) {
        ids.push_back(bos_id_);
    }
    if (text.empty()) {
        return ids;
    }

    if (is_spm_) {
        static constexpr std::array<const char*, 2> kFixedSpecials = {
            "<start_of_turn>",
            "<end_of_turn>",
        };

        size_t cursor = 0;
        while (cursor < text.size()) {
            size_t best_pos = std::string::npos;
            size_t best_len = 0;
            uint32_t best_id = 0;

            for (const char* sp : kFixedSpecials) {
                const auto sp_it = token_to_id_.find(sp);
                if (sp_it == token_to_id_.end()) {
                    continue;
                }
                const size_t pos = text.find(sp, cursor);
                if (pos != std::string::npos && pos < best_pos) {
                    best_pos = pos;
                    best_len = std::strlen(sp);
                    best_id = sp_it->second;
                }
            }

            size_t search = cursor;
            while (search < text.size() && (best_pos == std::string::npos || search < best_pos)) {
                const size_t open = text.find("<|", search);
                if (open == std::string::npos || (best_pos != std::string::npos && open >= best_pos)) {
                    break;
                }
                const size_t close = text.find("|>", open + 2);
                if (close == std::string::npos) {
                    break;
                }
                const size_t len = (close + 2) - open;
                const auto sp_it = token_to_id_.find(text.substr(open, len));
                if (sp_it != token_to_id_.end()) {
                    best_pos = open;
                    best_len = len;
                    best_id = sp_it->second;
                    break;
                }
                search = open + 2;
            }

            if (best_pos == std::string::npos) {
                encode_spm_segment(text.substr(cursor), token_to_id_, scores_, ids);
                break;
            }

            encode_spm_segment(text.substr(cursor, best_pos - cursor), token_to_id_, scores_, ids);
            ids.push_back(best_id);
            cursor = best_pos + best_len;
        }

        return ids;
    }

    const ByteTables& tables = get_byte_tables();
    std::vector<uint32_t> piece_ids;

    auto encode_segment = [&](const std::string& segment) {
        if (segment.empty()) {
            return;
        }
        const std::vector<std::string> pieces = pre_tokenize(segment);
        for (const auto& piece : pieces) {
            std::vector<std::string> gpt2_syms;
            gpt2_syms.reserve(piece.size());
            for (char ch : piece) {
                gpt2_syms.push_back(tables.byte_to_utf8[static_cast<uint8_t>(ch)]);
            }

            const std::vector<std::string> merged_gpt2 = bpe_merge(std::move(gpt2_syms), merge_rank_);
            if (map_all_tokens(merged_gpt2, token_to_id_, piece_ids)) {
                ids.insert(ids.end(), piece_ids.begin(), piece_ids.end());
                continue;
            }

            // Graceful fallback for plain UTF-8 vocabs (e.g., simple unit tests).
            const auto direct_it = token_to_id_.find(piece);
            if (direct_it != token_to_id_.end()) {
                ids.push_back(direct_it->second);
                continue;
            }

            std::vector<std::string> raw_syms;
            raw_syms.reserve(piece.size());
            for (char ch : piece) {
                raw_syms.emplace_back(1, ch);
            }
            const std::vector<std::string> merged_raw = bpe_merge(std::move(raw_syms), merge_rank_);
            for (const auto& sym : merged_raw) {
                const auto it = token_to_id_.find(sym);
                if (it != token_to_id_.end()) {
                    ids.push_back(it->second);
                }
            }
        }
    };

    // Match special tokens like <|im_start|>, <|im_end|>, <|endoftext|> directly.
    size_t cursor = 0;
    while (cursor < text.size()) {
        const size_t open = text.find("<|", cursor);
        if (open == std::string::npos) {
            encode_segment(text.substr(cursor));
            break;
        }
        const size_t close = text.find("|>", open + 2);
        if (close == std::string::npos) {
            encode_segment(text.substr(cursor));
            break;
        }
        const std::string candidate = text.substr(open, (close + 2) - open);
        const auto sp_it = token_to_id_.find(candidate);
        if (sp_it != token_to_id_.end()) {
            encode_segment(text.substr(cursor, open - cursor));
            ids.push_back(sp_it->second);
            cursor = close + 2;
        } else {
            encode_segment(text.substr(cursor, (open + 2) - cursor));
            cursor = open + 2;
        }
    }

    return ids;
}

std::string Tokenizer::decode_token(uint32_t id) const {
    if (id >= tokens_.size()) {
        return {};
    }

    const std::string& tok = tokens_[id];
    if (is_spm_) {
        uint8_t byte_val = 0;
        if (parse_byte_token(tok, byte_val)) {
            return std::string(1, static_cast<char>(byte_val));
        }
        std::string decoded;
        decoded.reserve(tok.size());
        size_t pos = 0;
        while (pos < tok.size()) {
            const size_t hit = tok.find(kSpmSpace, pos, kSpmSpaceLen);
            if (hit == std::string::npos) {
                decoded.append(tok, pos, tok.size() - pos);
                break;
            }
            decoded.append(tok, pos, hit - pos);
            decoded.push_back(' ');
            pos = hit + kSpmSpaceLen;
        }
        return decoded;
    }

    const ByteTables& tables = get_byte_tables();

    std::string decoded;
    decoded.reserve(tok.size());

    size_t pos = 0;
    while (pos < tok.size()) {
        uint32_t cp = 0;
        if (!decode_utf8(tok, pos, cp)) {
            return tok;
        }
        const auto it = tables.cp_to_byte.find(cp);
        if (it == tables.cp_to_byte.end()) {
            return tok;
        }
        decoded.push_back(static_cast<char>(it->second));
    }

    return decoded;
}

bool Tokenizer::is_end(uint32_t id) const {
    if (id == eos_id_) {
        return true;
    }
    const std::string piece = decode_token(id);
    return piece == "<end_of_turn>" || piece == "<|im_end|>" || piece == "<|eot_id|>" || piece == "<|endoftext|>";
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids) const {
    std::string out;
    for (uint32_t id : ids) {
        out += decode_token(id);
    }
    return out;
}

} // namespace eng
