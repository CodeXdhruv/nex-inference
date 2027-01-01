// The rules are published as regular expressions. Most models use one of a few and change a detail, so there is one
// matcher for expressions of that shape (WordRule), one for "a run of these characters" (RunRule), and four steps
// of their own. The expressions are the ones llama.cpp uses, which are not always those of the original tokenizer.
#include "model/pretokenizer.h"

#include <algorithm>

namespace eng {

namespace {

constexpr bool is(Char c, Char classes) {
    return (c & classes) != 0;
}

constexpr bool in_range(uint32_t code, uint32_t first, uint32_t last) {
    return code - first <= last - first;
}

constexpr bool is_line_break(Char c) {
    return code_of(c) == '\n' || code_of(c) == '\r';
}

constexpr bool is_ascii_letter(Char c) {
    return in_range(code_of(c) | 0x20, 'a', 'z');
}

constexpr bool is_ascii_digit(Char c) {
    return in_range(code_of(c), '0', '9');
}

bool is_han(Char c) {
    static constexpr uint32_t kRanges[][2] = {{0x3400, 0x4DBF}, {0x4E00, 0x9FFF}, {0xF900, 0xFAFF}, {0x20000, 0x2A6DF}, {0x2A700, 0x2EBEF}, {0x2F800, 0x2FA1F}};
    return std::any_of(std::begin(kRanges), std::end(kRanges), [&](const auto& r) { return in_range(code_of(c), r[0], r[1]); });
}

// The alternatives of a word expression, tried in this order:
//   's|'t|'re|'ve|'m|'ll|'d     |  prefix?letters+  |  number{1,digits}  |   ?punct+[\r\n]*  |  \s*[\r\n]+  |  \s+(?!\S)  |  \s+
struct WordRule {
    enum Flag : uint32_t {
        // 's|'t|'re|...
        Contraction = 1,          // a word of its own
        LowerCase = 2,            // only in lower case
        LongS = 4,                // U+017F counts as an s
        Suffix = 8,               // part of the word before it
        // letters
        SpacePrefix = 16,         // the optional prefix of letters is a space, not [^\r\n\p{L}\p{N}], and numbers have it too
        Joiners = 32,             // U+200C and U+200D are letters
        Cased = 64,               // upper case, then lower case: "camelCase" is cut before the C
        Phrases = 128,            // letters continue over single spaces
        Han = 256,                // Han characters are not letters but runs of their own
        AsciiWords = 512,         // first of all [ASCII punctuation][A-Za-z]+, and the prefix is [^\r\n\p{L}\p{P}\p{S}]
        // after punctuation
        TailBreaks = 1024,        // [\r\n]*
        TailSlash = 2048,         // [\r\n/]*
        TailOne = 4096,           // [\r\n/]?
        // white space
        Breaks = 8192,            // \s*[\r\n]+
        OneBreak = 16384,         // [\r\n]
        Halves = 32768,           // \s{512}(?!\S)|\s{256}(?!\S)|...|\s{4}(?!\S)|\s{1,2}(?!\S)|\s
    };
    uint32_t flags;
    Char letters;
    Char punct;
    uint32_t digits;
};

constexpr Char kNotWord = kOther | kMark | kPunct | kSymbol;
constexpr uint32_t kLlama = WordRule::Contraction | WordRule::TailBreaks | WordRule::Breaks;
constexpr uint32_t kGpt4 = WordRule::Suffix | WordRule::TailSlash | WordRule::Breaks;

enum Step : uint8_t {
    End,
    // word rules
    Gpt2, Llama3, Qwen2, Qwen35, K2Horizon, MiniCpm5, Jais2, SeedCoder, Ufakzeka, ExaoneMoe, Kimi, Tekken, Gpt4o, Youtu, TinyAya, Flint, DeepSeek3, Spark,
    // runs
    Digit, Digits3, DigitRun, AsciiDigits3, LineBreak, Cjk, CjkWide, Asian, Letters, Puncts, SignsDefault, SignsFalcon, CasedLetters, WidePuncts, NoSentence,
    Hangul, CjkPuncts, Bopomofo,
    // others
    Lines, LastSpace, Thousands, AsciiThousands,
};

constexpr WordRule kWordRules[] = {
    /* Gpt2 */ {WordRule::Contraction | WordRule::LowerCase | WordRule::SpacePrefix, kLetter, kNotWord, UINT32_MAX},
    /* Llama3 */ {kLlama, kLetter, kNotWord, 3},
    /* Qwen2 */ {kLlama, kLetter, kNotWord, 1},
    /* Qwen35 */ {kLlama, kLetter | kMark, kNotWord & ~kMark, 1},
    /* K2Horizon */ {kLlama | WordRule::LongS | WordRule::Joiners, kLetter | kMark, kNotWord, 3},
    /* MiniCpm5 */ {kLlama, kLetter, kNotWord, UINT32_MAX},
    /* Jais2 */ {kLlama | WordRule::Halves, kLetter, kNotWord, 3},
    /* SeedCoder */ {WordRule::Contraction | WordRule::Breaks, kLetter, kNotWord, 1},
    /* Ufakzeka */ {WordRule::TailBreaks | WordRule::Breaks, kLetter, kNotWord, 1},
    /* ExaoneMoe */ {WordRule::Contraction | WordRule::Phrases | WordRule::TailOne | WordRule::Breaks, kLetter, kNotWord, 1},
    /* Kimi */ {WordRule::Suffix | WordRule::Han | WordRule::TailBreaks | WordRule::Breaks, kLetter, kNotWord, 3},
    /* Tekken */ {WordRule::Cased | WordRule::TailSlash | WordRule::Breaks, kLetter | kMark, kNotWord, 1},
    /* Gpt4o */ {kGpt4 | WordRule::Cased, kLetter | kMark, kNotWord, 3},
    /* Youtu */ {kGpt4, kLetter | kMark, kNotWord, 1},
    /* TinyAya */ {kGpt4, kLetter | kMark, kNotWord, 3},
    /* Flint */ {WordRule::Suffix | WordRule::TailBreaks | WordRule::Breaks, kLetter | kMark, kPunct | kSymbol, 0},
    /* DeepSeek3 */ {WordRule::AsciiWords | WordRule::TailBreaks | WordRule::Breaks, kLetter | kMark, kPunct | kSymbol, 0},
    /* Spark */ {WordRule::AsciiWords | WordRule::OneBreak, kLetter | kMark, kPunct | kSymbol, 0},
};

// [set]{min,max}, optionally with one more character before it. A set is some classes and some ranges, or all but those.
struct RunRule {
    enum Prefix : uint8_t { None, Space, AnySpace };
    Char classes;
    const char32_t* ranges; // first and last of each, in ascending order
    uint32_t max = UINT32_MAX;
    uint32_t min = 1;
    Prefix prefix = None;
    bool all_but = false;
};

// Lu, Ll and Lt of an older Unicode version, as DeepSeek lists them.
constexpr char32_t kCased[] =
    U"AZaz\u00B5\u00B5\u00C0\u00D6\u00D8\u00F6\u00F8\u01BA\u01BC\u01BF\u01C4\u0293\u0295\u02AF\u0370\u0373\u0376\u0377\u037B\u037D\u037F\u037F"
    U"\u0386\u0386\u0388\u038A\u038C\u038C\u038E\u03A1\u03A3\u03F5\u03F7\u0481\u048A\u052F\u0531\u0556\u10A0\u10C5\u13A0\u13F5\u13F8\u13FD"
    U"\u1C90\u1CBA\u1CBD\u1CBF\u1D00\u1D2B\u1D6B\u1D77\u1D79\u1D9A\u1E00\u1F15\u1F18\u1F1D\u1F20\u1F45\u1F48\u1F4D\u1F50\u1F57\u1F59\u1F59"
    U"\u1F5B\u1F5B\u1F5D\u1F5D\u1F5F\u1F7D\u1F80\u1FB4\u1FB6\u1FBC\u1FBE\u1FBE\u1FC2\u1FC4\u1FC6\u1FCC\u1FD0\u1FD3\u1FD6\u1FDB\u1FE0\u1FEC"
    U"\u1FF2\u1FF4\u1FF6\u1FFC\u2102\u2102\u2107\u2107\u210A\u2113\u2115\u2115\u2119\u211D\u2124\u2124\u2126\u2126\u2128\u2128\u212A\u212D"
    U"\u212F\u2134\u2139\u2139\u213C\u213F\u2145\u2149\u214E\u214E\u2183\u2184\u2C00\u2C7B\u2C7E\u2CE4\u2CEB\u2CEE\u2CF2\u2CF3\uA640\uA66D"
    U"\uA680\uA69B\uA722\uA76F\uA771\uA787\uA78B\uA78E\uAB70\uABBF\uFB00\uFB06\uFB13\uFB17\uFF21\uFF3A\uFF41\uFF5A\U00010400\U0001044F"
    U"\U000104B0\U000104D3\U000104D8\U000104FB\U00010C80\U00010CB2\U00010CC0\U00010CF2\U000118A0\U000118DF\U0001E900\U0001E943";

const RunRule kRunRules[] = {
    /* Digit */ {kNumber, U"", 1},
    /* Digits3 */ {kNumber, U"", 3},
    /* DigitRun */ {kNumber, U""},
    /* AsciiDigits3 */ {0, U"09", 3, 3},
    /* LineBreak */ {0, U"\n\n\r\r", 1},
    /* Cjk */ {0, U"\u3040\u30FF\u4E00\u9FA5"},
    /* CjkWide */ {0, U"\u0800\u9FA5\uAC00\uD7FF"},
    /* Asian */ {0, U"\u0E40\u0EFF\u1000\u109F\u1100\u11FF\u1780\u17FF\u2F00\u2FDF\u3040\u30FF\u3400\u4DBF\u4E00\uFAFF\uFF65\uFF9F"},
    /* Letters */ {kLetter, U"", UINT32_MAX, 1, RunRule::AnySpace},
    /* Puncts */ {kPunct, U"", UINT32_MAX, 1, RunRule::AnySpace},
    /* SignsDefault */ {kPunct, U"$$++<>^^||~~"},
    /* SignsFalcon */ {kPunct, U"$$++<>^^``||~~"},
    /* CasedLetters */ {0, kCased, UINT32_MAX, 1, RunRule::AnySpace},
    /* WidePuncts */ {0, U"!/:~\u2018\u201F\u3001\u3002\uFF01\uFF0F\uFF1A\uFF5E", UINT32_MAX, 1, RunRule::AnySpace},
    /* NoSentence */ {kSpace, U"!!(),,..??||\u060C\u060C\u06D4\u06D4\u0964\u0964\u2026\u2026\u3001\u3002\uFF0C\uFF0C", UINT32_MAX, 1, RunRule::Space, true},
    /* Hangul */ {0, U"\u3131\u318E\uAC00\uD7A3"},
    /* CjkPuncts */ {0, U"\u2014\u2014\u2018\u2019\u201C\u201D\u2026\u2026\u3001\u303F\uFE30\uFE4F\uFF01\uFF01\uFF0C\uFF0C\uFF1A\uFF1B"},
    /* Bopomofo */ {0, U"\u3105\u312F"},
};

constexpr PreType kPreTypes[] = {
    {"default", 0, {SignsDefault, Gpt2, DigitRun, AsciiDigits3}},
    {"llama3 llama-v3 llama-bpe falcon3 falcon-h1 midm-2.0 jina-v5-nano lfm2", PreType::AddBos | PreType::WholeWords, {Llama3}},
    {"dbrx smaug-bpe chatglm-bpe", 0, {Llama3}},
    {"glm4 glm5", PreType::WholeWords, {Llama3}},
    {"qwen2 deepseek-r1-qwen kormo f2llmv2 megrez stablelm2 hunyuan solar-open grok-2 bailingmoe bailingmoe2 llada-moe", 0, {Qwen2}},
    {"qwen35", 0, {Qwen35}},
    {"gpt-2 phi-2 jina-es jina-de gigachat jina-v2-es jina-v2-de a.x-4.0 mellum modern-bert jina-v1-en jina-v2-code roberta-bpe mpt olmo jais trillion "
     "granite-docling exaone4", 0, {Gpt2}},
    {"starcoder refact command-r smollm codeshell exaone minerva-7b mellum2", 0, {Digit, Gpt2}},
    {"tekken pixtral", PreType::AddBos | PreType::WholeWords, {Tekken}},
    {"gpt-4o llama4 kanana2 talkie minimax-m2", 0, {Gpt4o}},
    {"granite-embed-multi-97m", PreType::WholeWords, {Gpt4o}},
    {"deepseek-v3 hunyuan-dense joyai-llm hy_v4", 0, {Digits3, Cjk, DeepSeek3}},
    {"deepseek-llm", 0, {LineBreak, CasedLetters, WidePuncts, LastSpace, CjkWide, DigitRun}},
    {"deepseek-coder", 0, {LineBreak, Letters, Puncts, CjkWide, Digit}},
    {"spark2_5", 0, {Digits3, Cjk, Spark, Digit}},
    {"flint", 0, {Digits3, Cjk, Flint}},
    {"youtu", PreType::WholeWords, {Hangul, CjkPuncts, Bopomofo, Cjk, Youtu}},
    {"falcon", 0, {SignsFalcon, Gpt2, AsciiDigits3}},
    {"jais-2", 0, {Jais2}},
    {"seed-coder", 0, {SeedCoder}},
    {"ufakzeka", 0, {Ufakzeka}},
    {"exaone-moe", 0, {ExaoneMoe}},
    {"kimi-k2", PreType::NoMerges, {Kimi}},
    {"afmoe", 0, {Thousands, Asian, DeepSeek3}},
    {"tiny_aya cohere2moe", 0, {Thousands, TinyAya}},
    {"superbpe", 0, {DigitRun, AsciiThousands}},
    {"minicpm5", PreType::WholeWords, {Digits3, MiniCpm5}},
    {"k2-horizon", 0, {K2Horizon}},
    {"laguna", 0, {Lines, Qwen2}},
    {"poro-chat bloom gpt3-finnish", 0, {NoSentence}},
    {"viking", 0, {NoSentence, Digit}},
    {"gemma4 granite-embed-multi-311m", PreType::AlwaysBos | PreType::Utf8 | PreType::NewlineRuns, {Lines}},
    {"sarvam-moe domyn-small", PreType::Utf8, {Lines}},
};

// Matches rules at one position of a piece of text. The end of the piece is the end of the world: look-ahead sees 0, a Char of no class.
struct Matcher {
    const Char* end;
    mutable const Char* blank_end = nullptr; // of a run without line breaks that is being cut into parts, see space()

    Char at(const Char* p) const { return p < end ? *p : 0; }

    const Char* skip(const Char* p, Char classes) const {
        while (is(at(p), classes)) {
            ++p;
        }
        return p;
    }

    // Length of 's, 't, 're, 've, 'm, 'll or 'd, or 0.
    size_t contraction(uint32_t flags, const Char* p) const {
        if (code_of(at(p)) != '\'') {
            return 0;
        }
        const uint32_t fold = (flags & WordRule::LowerCase) != 0 ? 0 : 0x20; // maps no other character to these letters
        uint32_t a = code_of(at(p + 1)) | fold;
        const uint32_t b = code_of(at(p + 2)) | fold;
        if ((flags & WordRule::LongS) != 0 && code_of(at(p + 1)) == 0x17F) {
            a = 's';
        }
        if (a == 's' || a == 't' || a == 'm' || a == 'd') {
            return 2;
        }
        return ((a == 'r' || a == 'v') && b == 'e') || (a == 'l' && b == 'l') ? 3 : 0;
    }

    // End of the letters that start at p.
    const Char* letters(const WordRule& r, const Char* p) const {
        if ((r.flags & WordRule::Phrases) != 0) { // (?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+
            while (is(at(p), kLetter)) {
                p = skip(p + 1, kMark);
                p += code_of(at(p)) == ' ' && is(at(p + 1), kLetter);
            }
            return p;
        }
        for (;; ++p) {
            const Char c = at(p);
            const bool joiner = (r.flags & WordRule::Joiners) != 0 && in_range(code_of(c), 0x200C, 0x200D);
            if (!(is(c, r.letters) || joiner) || ((r.flags & WordRule::Han) != 0 && is_han(c))) {
                return p;
            }
        }
    }

    // U*W+ or, with `upper`, U+W*. U are the letters except a-z and W those except A-Z, so most letters are both.
    const Char* cased_letters(const WordRule& r, const Char* p, bool upper) const {
        const auto run = [&](const Char* q, uint32_t except) {
            while (is(at(q), r.letters) && !in_range(code_of(at(q)), except, except + 25)) {
                ++q;
            }
            return q;
        };
        const Char* u = run(p, 'a');
        const Char* w = run(u, 'A');
        if (upper) {
            return u > p ? w : p;
        }
        if (w == u) { // U* has to give back letters until one of them is in W
            while (w > p && in_range(code_of(w[-1]), 'A', 'Z')) {
                --w;
            }
        }
        return w;
    }

    size_t space(const WordRule& r, const Char* p) const {
        if ((r.flags & WordRule::OneBreak) != 0 && is_line_break(*p)) {
            return 1;
        }
        const bool known = blank_end != nullptr && p < blank_end;
        const Char* q = known ? blank_end : skip(p, kSpace);
        if ((r.flags & WordRule::Breaks) != 0 && !known) {
            for (const Char* b = q; b > p; --b) {
                if (is_line_break(b[-1])) {
                    return static_cast<size_t>(b - p);
                }
            }
        }
        // The last space stays with the word that follows.
        const size_t n = static_cast<size_t>(q - p) - (q < end && q > p + 1 ? 1 : 0);
        if ((r.flags & WordRule::Halves) != 0 && n > 2) {
            blank_end = q;
            size_t part = 512;
            while (part > n) {
                part /= 2;
            }
            return part;
        }
        return n;
    }

    // Length of the match at p, or 0.
    size_t word(const WordRule& r, const Char* p) const {
        const auto length = [&](const Char* q) { return static_cast<size_t>(q - p); };
        const Char c = *p;
        if ((r.flags & WordRule::Contraction) != 0) {
            if (const size_t n = contraction(r.flags, p); n != 0) {
                return n;
            }
        }
        if ((r.flags & WordRule::Han) != 0 && is_han(c)) {
            const Char* q = p + 1;
            while (is_han(at(q))) {
                ++q;
            }
            return length(q);
        }
        if ((r.flags & WordRule::AsciiWords) != 0 && code_of(c) < 128 && is(c, kPunct | kSymbol) && is_ascii_letter(at(p + 1))) {
            const Char* q = p + 1;
            while (is_ascii_letter(at(q))) {
                ++q;
            }
            return length(q);
        }

        const bool space_only = (r.flags & WordRule::SpacePrefix) != 0;
        const bool space = code_of(c) == ' ';
        const Char no_prefix = (r.flags & WordRule::AsciiWords) != 0 ? kLetter | kPunct | kSymbol : kLetter | kNumber;
        const Char* starts[2] = {p + 1, p}; // with and without prefix
        const int first = (space_only ? space : !is_line_break(c) && !is(c, no_prefix)) ? 0 : 1;
        const bool cased = (r.flags & WordRule::Cased) != 0;
        for (int upper = 0; upper <= cased; ++upper) {
            for (int i = first; i < 2; ++i) {
                const Char* q = cased ? cased_letters(r, starts[i], upper != 0) : letters(r, starts[i]);
                if (q > starts[i]) {
                    return length(q) + ((r.flags & WordRule::Suffix) != 0 ? contraction(r.flags, q) : 0);
                }
            }
        }

        const Char* q = p + (space_only && space);
        if (r.digits != 0 && is(at(q), kNumber)) {
            const Char* digits = q;
            while (is(at(q), kNumber) && static_cast<size_t>(q - digits) < r.digits) {
                ++q;
            }
            return length(q);
        }

        q = p + space;
        if (is(at(q), r.punct)) {
            q = skip(q, r.punct);
            if ((r.flags & WordRule::TailOne) != 0) {
                return length(q) + (is_line_break(at(q)) || code_of(at(q)) == '/');
            }
            while (((r.flags & (WordRule::TailBreaks | WordRule::TailSlash)) != 0 && is_line_break(at(q))) ||
                   ((r.flags & WordRule::TailSlash) != 0 && code_of(at(q)) == '/')) {
                ++q;
            }
            return length(q);
        }
        return is(c, kSpace) ? this->space(r, p) : 0;
    }

    static bool in_set(const RunRule& r, Char c) {
        bool in = is(c, r.classes);
        if (!is(c, kSpace) || code_of(c) < 128) { // no range means the wide spaces inside it
            for (const char32_t* p = r.ranges; !in && *p != 0 && *p <= code_of(c); p += 2) {
                in = code_of(c) <= p[1];
            }
        }
        return in != r.all_but;
    }

    size_t run(const RunRule& r, const Char* p) const {
        const bool prefix = r.prefix == RunRule::AnySpace ? is(*p, kSpace) : r.prefix == RunRule::Space && code_of(*p) == ' ';
        const Char* first = p + prefix;
        const Char* q = first;
        while (q < end && in_set(r, *q) && static_cast<size_t>(q - first) < r.max) {
            ++q;
        }
        return static_cast<size_t>(q - first) < r.min ? 0 : static_cast<size_t>(q - p);
    }
};

// Applies one step to the piece [begin, end) of text and writes the ends of what it becomes.
void split_piece(uint8_t step, const Char* text, uint32_t begin, uint32_t end, std::vector<uint32_t>& ends) {
    const Matcher m{text + end};
    uint32_t done = begin; // everything before is written
    const auto cut = [&](uint32_t at) {
        if (at > done) {
            ends.push_back(at);
            done = at;
        }
    };
    uint32_t pos = begin;
    if (step == Thousands || step == AsciiThousands) {
        // Groups of three, counted from the right. Thousands leaves the first group with what is before the number.
        while (pos < end) {
            uint32_t n = 0;
            while (pos < end && (step == Thousands ? is(text[pos], kNumber) : is_ascii_digit(text[pos]))) {
                ++pos;
                ++n;
            }
            for (uint32_t left = n / 3 * 3; left != 0; left -= 3) {
                if (left != n || step == AsciiThousands) {
                    cut(pos - left);
                }
            }
            if (n == 0) {
                ++pos;
            } else if (step == Thousands) {
                cut(pos);
            }
        }
    } else if (step == Lines) {
        for (; pos < end; ++pos) {
            if (pos > begin && (code_of(text[pos]) == '\n') != (code_of(text[pos - 1]) == '\n')) {
                cut(pos);
            }
        }
    } else if (step == LastSpace) {
        pos = end;
        while (pos > begin && is(text[pos - 1], kSpace)) {
            --pos;
        }
        cut(pos);
    } else {
        // Characters that nothing matches stay together.
        while (pos < end) {
            const size_t n = step < Digit ? m.word(kWordRules[step - Gpt2], text + pos) : m.run(kRunRules[step - Digit], text + pos);
            if (n != 0) {
                cut(pos);
                cut(pos + static_cast<uint32_t>(n));
            }
            pos += n != 0 ? static_cast<uint32_t>(n) : 1;
        }
    }
    cut(end);
}

} // namespace

const PreType* find_pre_type(std::string_view name) {
    if (name.empty()) {
        name = "default";
    }
    for (const PreType& type : kPreTypes) {
        std::string_view names = type.names;
        while (!names.empty()) {
            const std::string_view one = names.substr(0, names.find(' '));
            if (one == name) {
                return &type;
            }
            names.remove_prefix(std::min(names.size(), one.size() + 1));
        }
    }
    return nullptr;
}

void split_words(const PreType& type, const std::vector<Char>& text, std::vector<uint32_t>& ends) {
    ends.assign(text.empty() ? 0 : 1, static_cast<uint32_t>(text.size()));
    std::vector<uint32_t> before;
    for (const uint8_t* step = type.steps; step < std::end(type.steps) && *step != End; ++step) {
        before.swap(ends);
        ends.clear();
        ends.reserve(before.size() + text.size() / 6);
        uint32_t begin = 0;
        for (const uint32_t end : before) {
            split_piece(*step, text.data(), begin, end, ends);
            begin = end;
        }
    }
}

} // namespace eng
