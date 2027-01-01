#include "model/tokenizer.h"

#include "model/pretokenizer.h"
#include "model/unicode.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <functional>

namespace eng {

namespace {

constexpr std::string_view kMetaSpace = "\xE2\x96\x81"; // U+2581, a space in SentencePiece vocabularies

// An entry of Tokenizer::pairs_ is the ids of both parts, 21 bits each, and the rank of their merge.
constexpr int kRankBits = 22;
constexpr uint64_t kRankMask = (uint64_t{1} << kRankBits) - 1;

constexpr uint64_t pair_key(uint32_t left, uint32_t right) {
    return static_cast<uint64_t>(left) << 21 | right;
}

constexpr uint64_t pair_hash(uint64_t key) {
    key *= 0x9E3779B97F4A7C15u;
    return key ^ key >> 32;
}

// GPT-2's alphabet: every byte has a printable character.
constexpr uint32_t char_of_byte(uint8_t b) {
    return b < 33 ? 256u + b : b >= 127 && b < 161 ? 162u + b : b == 173 ? 323u : b;
}

// The byte, or -1 if the character is not in the alphabet.
int byte_of_char(uint32_t code) {
    const uint32_t b = code < 256 ? code : code < 289 ? code - 256 : code < 323 ? code - 162 : 173;
    return code < 324 && char_of_byte(static_cast<uint8_t>(b)) == code ? static_cast<int>(b) : -1;
}

std::string replace_all(std::string_view s, std::string_view from, std::string_view to) {
    std::string out;
    out.reserve(s.size() + s.size() / 2);
    for (size_t at; (at = s.find(from)) != s.npos; s.remove_prefix(at + from.size())) {
        out.append(s, 0, at).append(to);
    }
    return out.append(s);
}

} // namespace

uint32_t Tokenizer::find(std::string_view text) const {
    const uint32_t id = strings_.find(text);
    return id < attrs_.size() ? id : kNone;
}

// Here and not with the rest of the loading code because it takes most of the time and is worth optimizing for speed.
bool Tokenizer::set_merges(const std::vector<std::string_view>& merges, std::string& err) {
    if (merges.size() >= kRankMask) {
        err = "too many merges";
        return false;
    }
    size_t slots = 16;
    while (slots < merges.size() + merges.size() / 2) {
        slots *= 2;
    }
    pairs_.assign(slots, UINT64_MAX);
    merged_.assign(merges.size(), kNone);

    // Left part, right part and result of a merge.
    struct Line {
        std::array<std::string_view, 3> text;
        std::array<uint64_t, 3> hash;
        std::array<uint32_t, 3> id;
        std::string whole;
        bool used;
    };
    std::array<Line, 32> block;
    for (size_t first = 0; first < merges.size(); first += block.size()) {
        const size_t n = std::min(block.size(), merges.size() - first);
        if (strings_.size() + 3 * n >= StringTable::kMaxCount) {
            err = "the vocabulary is too large";
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            Line& line = block[i];
            const std::string_view merge = merges[first + i].substr(0, merges[first + i].find('\0'));
            const size_t space = merge.find(' ', 1);
            line.used = space != merge.npos && space + 1 != merge.size(); // otherwise it can never apply
            if (line.used) {
                line.text = {merge.substr(0, space), merge.substr(space + 1), {}};
                line.whole.assign(line.text[0]).append(line.text[1]);
                line.text[2] = line.whole;
                for (size_t k = 0; k < 3; ++k) {
                    line.hash[k] = StringTable::hash(line.text[k]);
                }
            }
        }
        for (int stage = 0; stage < 3; ++stage) {
            for (size_t i = 0; i < n; ++i) {
                for (size_t k = 0; k < 3 && block[i].used; ++k) {
                    strings_.prefetch(block[i].hash[k], stage);
                }
            }
        }
        for (size_t i = 0; i < n; ++i) {
            Line& line = block[i];
            for (size_t k = 0; k < 3 && line.used; ++k) {
                line.id[k] = strings_.find(line.text[k], line.hash[k]);
                if (line.id[k] == kNone) {
                    line.id[k] = strings_.add(line.text[k]);
                }
            }
            if (line.used) {
                prefetch(&pairs_[pair_hash(pair_key(line.id[0], line.id[1])) & (slots - 1)]);
            }
        }
        bool crowded = strings_.crowded();
        for (size_t i = 0; i < n; ++i) {
            const Line& line = block[i];
            if (!line.used) {
                continue;
            }
            merged_[first + i] = line.id[2];
            const uint64_t key = pair_key(line.id[0], line.id[1]);
            const size_t first_at = pair_hash(key) & (slots - 1);
            size_t at = first_at;
            while (pairs_[at] != UINT64_MAX && pairs_[at] >> kRankBits != key) {
                at = (at + 1) & (slots - 1);
            }
            crowded = crowded || ((at - first_at) & (slots - 1)) > StringTable::kMaxProbes;
            if (pairs_[at] == UINT64_MAX) { // of equal merges the first one counts
                pairs_[at] = key << kRankBits | (first + i);
            }
        }
        if (crowded) {
            err = "too many merges have the same hash";
            return false;
        }
    }
    return true;
}

uint32_t Tokenizer::rank_of(uint32_t left, uint32_t right) const {
    if (pairs_.empty() || left == kNone || right == kNone) {
        return kNone;
    }
    const uint64_t key = pair_key(left, right);
    const size_t mask = pairs_.size() - 1;
    for (size_t i = pair_hash(key) & mask;; i = (i + 1) & mask) {
        if (pairs_[i] >> kRankBits == key) {
            return static_cast<uint32_t>(pairs_[i] & kRankMask);
        }
        if (pairs_[i] == UINT64_MAX) {
            return kNone;
        }
    }
}

// Working memory for one call of encode().
struct Tokenizer::Encoder {
    // A part of the text. Neighbours are merged until no pair of them has a rank.
    struct Symbol {
        uint32_t begin;
        uint32_t size;
        uint32_t id;
        uint32_t prev;
        uint32_t next;
        uint32_t rank;   // of the merge with the next one, kNone if there is none
        uint32_t merged; // what that merge makes
    };

    const Tokenizer& t;
    std::vector<uint32_t>& ids;
    std::vector<Symbol> symbols;
    std::vector<uint64_t> queue; // rank << 32 | symbol, so the best rank comes first and then the leftmost place
    std::vector<Char> chars;
    std::vector<uint32_t> ends;
    std::string word;

    // Cuts `text` into characters.
    void start(std::string_view text) {
        symbols.clear();
        for (size_t i = 0; i < text.size();) {
            const size_t n = std::min(utf8_length(text[i]), text.size() - i);
            const auto at = static_cast<uint32_t>(symbols.size());
            uint32_t id = kNone;
            if (t.kind_ != Kind::SentencePiece) {
                const auto b = static_cast<uint8_t>(text[i]);
                id = n == 1 ? t.chars_[b & 0x7F] : n == 2 ? t.chars_[(b & 0x1Fu) << 6 | (static_cast<uint8_t>(text[i + 1]) & 0x3Fu)] : t.strings_.find(text.substr(i, n));
            }
            symbols.push_back({static_cast<uint32_t>(i), static_cast<uint32_t>(n), id, at - 1, at + 1, kNone, kNone});
            i += n;
        }
        symbols.back().next = kNone;
    }

    // Looks up the merge of a symbol with the next one.
    bool rate(std::string_view text, Symbol& a) const {
        a.rank = kNone;
        if (a.next == kNone) {
            return false;
        }
        const Symbol& b = symbols[a.next];
        if (t.kind_ == Kind::SentencePiece) {
            a.merged = t.find(text.substr(a.begin, a.size + b.size));
            a.rank = a.merged == kNone ? kNone : t.order_[a.merged];
        } else {
            a.rank = t.rank_of(a.id, b.id);
            a.merged = a.rank == kNone ? kNone : t.merged_[a.rank];
        }
        return a.rank != kNone;
    }

    void merge(std::string_view text) {
        queue.clear();
        for (uint32_t i = 0; i < symbols.size(); ++i) {
            if (rate(text, symbols[i])) {
                queue.push_back(static_cast<uint64_t>(symbols[i].rank) << 32 | i);
            }
        }
        std::make_heap(queue.begin(), queue.end(), std::greater<>());
        while (!queue.empty()) {
            const uint64_t best = queue.front();
            std::pop_heap(queue.begin(), queue.end(), std::greater<>());
            queue.pop_back();
            const auto i = static_cast<uint32_t>(best);
            Symbol& a = symbols[i];
            if (a.rank != best >> 32) {
                continue; // one of the two has changed since
            }
            Symbol& b = symbols[a.next];
            a.id = a.merged;
            a.size += b.size;
            a.next = b.next;
            b.rank = kNone;
            if (a.next != kNone) {
                symbols[a.next].prev = i;
            }
            for (const uint32_t changed : {i, a.prev}) {
                if (changed != kNone && rate(text, symbols[changed])) {
                    queue.push_back(static_cast<uint64_t>(symbols[changed].rank) << 32 | changed);
                    std::push_heap(queue.begin(), queue.end(), std::greater<>());
                }
            }
        }
    }

    void encode_word(std::string_view text) {
        start(text);
        merge(text);
        for (uint32_t i = 0; i != kNone; i = symbols[i].next) {
            const Symbol& s = symbols[i];
            const std::string_view part = text.substr(s.begin, s.size);
            const uint32_t id = t.kind_ == Kind::SentencePiece && s.id == kNone ? t.find(part) : s.id;
            if (id < t.attrs_.size()) {
                ids.push_back(id);
                continue;
            }
            for (const char c : part) {
                if (const uint32_t byte = t.byte_tokens_[static_cast<uint8_t>(c)]; byte != kNone) {
                    ids.push_back(byte);
                }
            }
        }
    }

    // BPE: splits the text into words first.
    void encode_words(std::string_view text) {
        chars.clear();
        read_utf8(text, chars);
        split_words(*t.pre_, chars, ends);
        uint32_t begin = 0;
        for (const uint32_t end : ends) {
            word.clear();
            for (; begin < end; ++begin) {
                const uint32_t code = code_of(chars[begin]);
                const size_t before = word.size();
                append_utf8(word, code);
                if (t.kind_ == Kind::Bytes && (code < 33 || code > 126)) {
                    char bytes[4];
                    const size_t n = word.copy(bytes, 4, before);
                    word.resize(before);
                    for (size_t i = 0; i < n; ++i) {
                        append_utf8(word, char_of_byte(static_cast<uint8_t>(bytes[i])));
                    }
                }
            }
            if ((t.pre_->flags & PreType::WholeWords) != 0 || ((t.pre_->flags & PreType::NewlineRuns) != 0 && word[0] == '\n')) {
                if (const uint32_t id = t.find(word); id != kNone) {
                    ids.push_back(id);
                    continue;
                }
            }
            encode_word(word);
        }
    }
};

std::vector<uint32_t> Tokenizer::encode(std::string_view text, bool add_bos, bool parse_special) const {
    std::vector<uint32_t> ids;
    if (add_bos && bos_id_ != kNone) {
        ids.push_back(bos_id_);
    }
    if (attrs_.empty() || text.size() >= UINT32_MAX / 3) { // a space becomes three bytes
        return ids;
    }
    Encoder encoder{*this, ids, {}, {}, {}, {}, {}};
    bool start = true;         // of the text
    bool after_special = true; // or at the start
    for (const SpecialTokens::Part& part : specials_.split(strings_, attrs_, text, parse_special)) {
        if (part.id != kNone) {
            ids.push_back(part.id);
        } else {
            const std::string_view raw = text.substr(part.begin, part.end - part.begin);
            std::string marked = kind_ == Kind::Bytes ? std::string(raw) : replace_all(raw, " ", kMetaSpace);
            if ((add_space_prefix_ && after_special) || (mark_start_ && start && marked.compare(0, kMetaSpace.size(), kMetaSpace) != 0)) {
                marked.insert(0, kMetaSpace);
            }
            if (kind_ == Kind::SentencePiece) {
                encoder.encode_word(marked);
            } else {
                encoder.encode_words(marked);
            }
        }
        start = false;
        after_special = part.id != kNone;
    }
    return ids;
}

std::string Tokenizer::decode_token(uint32_t id, bool special) const {
    if (id >= attrs_.size()) {
        return {};
    }
    const std::string_view text = strings_[id];
    if (is_control(id)) {
        return std::string(special ? text : std::string_view());
    }
    if ((attrs_[id] & kUserDefined) != 0) {
        return std::string(text);
    }
    if ((attrs_[id] & kByte) != 0) {
        return std::string(1, static_cast<char>(std::strtol(std::string(text.substr(std::min<size_t>(3, text.size()), 2)).c_str(), nullptr, 16)));
    }
    if ((attrs_[id] & kNormal) == 0) {
        return {};
    }
    if (kind_ != Kind::Bytes) {
        return replace_all(text, kMetaSpace, " ");
    }
    std::vector<Char> chars;
    read_utf8(text, chars);
    std::string out;
    for (const Char c : chars) {
        if (const int byte = byte_of_char(code_of(c)); byte >= 0) {
            out.push_back(static_cast<char>(byte));
            continue;
        }
        std::string utf8; // what llama.cpp shows for a token that is not made of the alphabet
        append_utf8(utf8, code_of(c));
        out += "[UNK_BYTE_0x";
        for (const char b : utf8) {
            out += "0123456789abcdef"[static_cast<uint8_t>(b) >> 4];
            out += "0123456789abcdef"[b & 15];
        }
        out.append(text.size() <= 256 ? text : std::string_view()).append("]"); // once for each character
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids, bool special) const {
    std::string out;
    for (const uint32_t id : ids) {
        out += decode_token(id, special);
    }
    return out;
}

bool Tokenizer::is_end(uint32_t id) const {
    return std::find(end_ids_.begin(), end_ids_.end(), id) != end_ids_.end();
}

} // namespace eng
