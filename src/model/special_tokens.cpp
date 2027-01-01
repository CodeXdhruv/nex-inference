#include "model/special_tokens.h"

#include <algorithm>
#include <functional>
#include <numeric>

namespace eng {

namespace {

constexpr uint32_t kNone = StringTable::kNone;
constexpr size_t kMaxLength = 512; // longer ones are not looked for: every place of a text may be compared with one

bool is_ascii_space(char c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}

} // namespace

void SpecialTokens::init(const StringTable& strings, const std::vector<uint8_t>& attrs) {
    tokens_.clear();
    for (uint32_t id = 0; id < attrs.size(); ++id) {
        if ((attrs[id] & (kControl | kUserDefined | kUnknown)) != 0 && strings[id].size() <= kMaxLength) {
            tokens_.push_back({id, kNone});
        }
    }
    // Not stable, like llama.cpp: the order of overlapping tokens of the same length is up to the standard library.
    std::sort(tokens_.begin(), tokens_.end(), [&](const Token& a, const Token& b) { return strings[a.id].size() > strings[b.id].size(); });

    by_text_.resize(tokens_.size());
    std::iota(by_text_.begin(), by_text_.end(), 0u);
    const auto text = [&](uint32_t i) { return strings[tokens_[i].id]; };
    std::sort(by_text_.begin(), by_text_.end(), [&](uint32_t a, uint32_t b) { return text(a) < text(b); });

    first_.fill(0);
    std::vector<uint32_t> prefixes; // of the current token, among those before it
    for (const uint32_t i : by_text_) {
        const std::string_view s = text(i);
        ++first_[static_cast<uint8_t>(s[0]) + 1];
        while (!prefixes.empty() && s.substr(0, text(prefixes.back()).size()) != text(prefixes.back())) {
            prefixes.pop_back();
        }
        tokens_[i].shorter = prefixes.empty() ? kNone : prefixes.back();
        prefixes.push_back(i);
    }
    std::partial_sum(first_.begin(), first_.end(), first_.begin());
}

std::vector<SpecialTokens::Part> SpecialTokens::split(const StringTable& strings, const std::vector<uint8_t>& attrs, std::string_view text, bool all) const {
    const auto n = static_cast<uint32_t>(text.size());
    const auto size = [&](uint32_t i) { return static_cast<uint32_t>(strings[tokens_[i].id].size()); };
    // The token itself or the longest prefix that may be used and has at most `room` bytes.
    const auto fit = [&](uint32_t i, uint32_t room) {
        while (i != kNone && (size(i) > room || !(all || (attrs[tokens_[i].id] & (kControl | kUnknown)) == 0))) {
            i = tokens_[i].shorter;
        }
        return i;
    };

    // The longest token at every place, as index << 32 | place: the smallest one is the next to be cut out.
    std::vector<uint64_t> found;
    for (uint32_t pos = 0; pos < n; ++pos) {
        uint32_t lo = first_[static_cast<uint8_t>(text[pos])];
        uint32_t hi = first_[static_cast<uint8_t>(text[pos]) + 1];
        uint32_t best = kNone;
        for (uint32_t depth = 1; lo < hi; ++depth) {
            while (lo < hi && size(by_text_[lo]) == depth) {
                best = by_text_[lo++];
            }
            if (lo == hi || pos + depth == n) {
                break;
            }
            const auto next = static_cast<uint8_t>(text[pos + depth]);
            const auto byte = [&](uint32_t i) { return static_cast<uint8_t>(strings[tokens_[i].id][depth]); };
            if (byte(by_text_[lo]) == next && byte(by_text_[hi - 1]) == next) {
                continue; // and so do all between them
            }
            const auto begin = by_text_.begin();
            const auto from = std::lower_bound(begin + lo, begin + hi, next, [&](uint32_t i, uint8_t b) { return byte(i) < b; });
            const auto to = std::upper_bound(from, begin + hi, next, [&](uint8_t b, uint32_t i) { return b < byte(i); });
            lo = static_cast<uint32_t>(from - begin);
            hi = static_cast<uint32_t>(to - begin);
        }
        best = fit(best, n);
        if (best != kNone) {
            found.push_back(static_cast<uint64_t>(best) << 32 | pos);
        }
    }

    std::vector<Part> tokens;
    std::vector<char> taken(found.empty() ? 0 : n, 0);
    std::make_heap(found.begin(), found.end(), std::greater<>());
    while (!found.empty()) {
        std::pop_heap(found.begin(), found.end(), std::greater<>());
        const auto i = static_cast<uint32_t>(found.back() >> 32);
        const auto pos = static_cast<uint32_t>(found.back());
        found.pop_back();
        const uint32_t len = size(i);
        if (const void* hit = std::memchr(&taken[pos], 1, len); hit != nullptr) {
            const uint32_t other = fit(i, static_cast<uint32_t>(static_cast<const char*>(hit) - &taken[pos]));
            if (other != kNone) {
                found.push_back(static_cast<uint64_t>(other) << 32 | pos);
                std::push_heap(found.begin(), found.end(), std::greater<>());
            }
            continue;
        }
        const uint32_t id = tokens_[i].id;
        uint32_t begin = pos;
        uint32_t end = pos + len;
        while ((attrs[id] & kStripLeft) != 0 && begin > 0 && taken[begin - 1] == 0 && is_ascii_space(text[begin - 1])) {
            --begin;
        }
        while ((attrs[id] & kStripRight) != 0 && end < n && taken[end] == 0 && is_ascii_space(text[end])) {
            ++end;
        }
        std::memset(&taken[begin], 1, end - begin);
        tokens.push_back({begin, end, id});
    }
    std::sort(tokens.begin(), tokens.end(), [](const Part& a, const Part& b) { return a.begin < b.begin; });

    std::vector<Part> parts;
    uint32_t done = 0;
    for (const Part& token : tokens) {
        if (token.begin > done) {
            parts.push_back({done, token.begin, kNone});
        }
        parts.push_back(token);
        done = token.end;
    }
    if (done < n) {
        parts.push_back({done, n, kNone});
    }
    return parts;
}

} // namespace eng
