#include "text/json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace eng::text {

namespace {

constexpr int kMaxDepth = 100;

struct Parser {
    Arena& arena;
    std::string_view s;
    size_t pos = 0;

    [[noreturn]] void fail(const char* what) const {
        text::fail({what, " at byte ", std::to_string(pos)});
    }
    char peek() const { return pos < s.size() ? s[pos] : '\0'; }
    void skip_space() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) {
            ++pos;
        }
    }
    bool skip(char c) {
        skip_space();
        const bool found = peek() == c && pos < s.size();
        pos += found ? 1 : 0;
        return found;
    }

    uint32_t hex4() {
        uint32_t c = 0;
        for (int i = 0; i < 4; ++i, ++pos) {
            const char h = peek();
            const int digit = h >= '0' && h <= '9' ? h - '0' : (h | 32) >= 'a' && (h | 32) <= 'f' ? (h | 32) - 'a' + 10 : -1;
            if (digit < 0) {
                fail("bad \\u escape");
            }
            c = c * 16 + static_cast<uint32_t>(digit);
        }
        return c;
    }

    // `pos` is after the first quote.
    std::string_view string() {
        const size_t begin = pos;
        bool plain = true;
        for (;; ++pos) {
            if (pos >= s.size()) {
                fail("unterminated string");
            }
            const auto c = static_cast<uint8_t>(s[pos]);
            if (c == '"') {
                break;
            }
            if (c < 0x20) {
                fail("control character in a string");
            }
            if (c == '\\') {
                ++pos;
            }
            plain = plain && c != '\\' && c < 0x80;
        }
        const size_t end = pos;
        if (plain) {
            ++pos;
            return s.substr(begin, end - begin);
        }
        std::string text;
        text.reserve(end - begin);
        for (pos = begin; pos < end;) {
            if (s[pos] != '\\') {
                bool valid = true;
                const uint32_t c = decode(s, pos, &valid);
                append_utf8(text, valid ? c : 0xFFFD);
                continue;
            }
            const char e = s[pos + 1];
            pos += 2;
            if (e == 'u') {
                uint32_t c = hex4();
                if (c >= 0xD800 && c < 0xDC00 && s.substr(pos, 2) == "\\u") {
                    const size_t back = pos;
                    pos += 2;
                    const uint32_t low = hex4();
                    if (low >= 0xDC00 && low < 0xE000) {
                        c = 0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00);
                    } else {
                        pos = back;
                    }
                }
                append_utf8(text, c >= 0xD800 && c < 0xE000 ? 0xFFFD : c);
                continue;
            }
            constexpr std::string_view from = "\"\\/bfnrt";
            constexpr std::string_view to = "\"\\/\b\f\n\r\t";
            const size_t i = from.find(e);
            if (i == from.npos) {
                fail("bad escape");
            }
            text += to[i];
        }
        ++pos;
        return arena.copy(text);
    }

    Value number() {
        const size_t begin = pos;
        const auto digits = [&] {
            const size_t first = pos;
            while (peek() >= '0' && peek() <= '9') {
                ++pos;
            }
            if (pos == first) {
                fail("bad value");
            }
        };
        pos += peek() == '-' ? 1 : 0;
        if (peek() == '0') {
            ++pos;
        } else {
            digits();
        }
        bool whole = true;
        if (peek() == '.') {
            ++pos;
            digits();
            whole = false;
        }
        if ((peek() | 32) == 'e') {
            ++pos;
            pos += peek() == '-' || peek() == '+' ? 1 : 0;
            digits();
            whole = false;
        }
        const std::string text(s.substr(begin, pos - begin));
        if (whole && text.size() < 19) {
            return Value::integer(std::strtoll(text.c_str(), nullptr, 10));
        }
        const double v = std::strtod(text.c_str(), nullptr);
        if (!std::isfinite(v)) {
            fail("number too large");
        }
        return Value::number(v);
    }

    Value value(int depth) {
        if (depth > kMaxDepth) {
            fail("nested too deeply");
        }
        skip_space();
        const char c = peek();
        if (c == '"') {
            ++pos;
            return Value::string(string());
        }
        if (c == '[' || c == '{') {
            const bool dict = c == '{';
            const char close = dict ? '}' : ']';
            ++pos;
            Value v = make_list(arena, dict ? Type::Dict : Type::List);
            if (skip(close)) {
                return v;
            }
            do {
                if (dict) {
                    if (!skip('"')) {
                        fail("expected a key");
                    }
                    push(arena, *v.list, Value::string(string()));
                    if (!skip(':')) {
                        fail("expected ':'");
                    }
                }
                push(arena, *v.list, value(depth + 1));
            } while (skip(','));
            if (!skip(close)) {
                fail(dict ? "expected ',' or '}'" : "expected ',' or ']'");
            }
            return v;
        }
        const auto word = [&](std::string_view w) {
            const bool found = s.substr(pos, w.size()) == w;
            pos += found ? w.size() : 0;
            return found;
        };
        if (word("true")) {
            return Value::boolean(true);
        }
        if (word("false")) {
            return Value::boolean(false);
        }
        return word("null") ? Value::none() : number();
    }
};

struct Writer {
    std::string& out;
    const JsonStyle& style;
    size_t limit;

    void line(int depth) {
        if (style.indent >= 0) {
            out += '\n';
            out.append(static_cast<size_t>(style.indent) * static_cast<size_t>(depth), ' ');
        }
    }

    // Python prefers single quotes.
    void repr(std::string_view s) {
        const char quote = s.find('\'') != s.npos && s.find('"') == s.npos ? '"' : '\'';
        out += quote;
        for (const char c : s) {
            const char* escape = c == '\n' ? "\\n" : c == '\r' ? "\\r" : c == '\t' ? "\\t" : c == '\\' ? "\\\\" : nullptr;
            if (escape != nullptr) {
                out += escape;
                continue;
            }
            if (c == quote) {
                out += '\\';
            }
            out += c;
        }
        out += quote;
    }

    void write(const Value& v, int depth) {
        if (out.size() > limit || v.str().size() > limit - out.size()) {
            text::fail("output too long");
        }
        if (depth > kMaxDepth) {
            text::fail("nested too deeply");
        }
        switch (v.type) {
            case Type::None: out += style.python ? "None" : "null"; return;
            case Type::Bool: out += v.i != 0 ? (style.python ? "True" : "true") : (style.python ? "False" : "false"); return;
            case Type::Int: out += std::to_string(v.i); return;
            case Type::Float: out += number_text(v.f); return;
            case Type::String:
                if (style.python) {
                    repr(v.str());
                } else {
                    write_quoted(out, v.str(), style.ascii);
                }
                return;
            case Type::List:
            case Type::Dict:
            case Type::Namespace: break;
            default:
                if (!style.python) {
                    text::fail("value has no JSON form");
                }
                out += v.type == Type::Undefined ? "Undefined" : "<object>";
                return;
        }
        const uint32_t step = v.type == Type::List ? 1 : 2;
        const uint32_t n = v.list->size;
        std::vector<uint32_t> order;
        if (style.sort && step == 2) {
            order = sorted_order(v.list->at, n / 2, 2, false);
        }
        out += step == 1 ? '[' : '{';
        for (uint32_t entry = 0; entry < n / step; ++entry) {
            const uint32_t i = (order.empty() ? entry : order[entry]) * step;
            if (entry != 0) {
                out += style.item;
            }
            line(depth + 1);
            if (step == 2) {
                const Value& key = v.list->at[i];
                if (style.python || key.is(Type::String)) {
                    write(key, depth + 1);
                } else {
                    std::string text;
                    Writer{text, style, limit}.write(key, depth + 1);
                    write_quoted(out, text);
                }
                out += style.key;
            }
            write(v.list->at[i + step - 1], depth + 1);
        }
        if (n != 0) {
            line(depth);
        }
        out += step == 1 ? ']' : '}';
    }
};

} // namespace

bool parse_json(Arena& arena, std::string_view json, Value& out, std::string& err) {
    try {
        Parser p{arena, json};
        out = p.value(0);
        p.skip_space();
        if (p.pos != json.size()) {
            p.fail("unexpected text");
        }
        return true;
    } catch (const Error& e) {
        err = e.message;
        return false;
    }
}

void write_quoted(std::string& out, std::string_view s, bool ascii) {
    const auto escape = [&](uint32_t c) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c & 0xFFFF));
        out += buf;
    };
    out += '"';
    for (size_t pos = 0; pos < s.size();) {
        bool valid = true;
        const uint32_t c = decode(s, pos, &valid);
        constexpr std::string_view special = "\"\\\b\f\n\r\t";
        if (!valid) {
            out += "\xEF\xBF\xBD";
        } else if (const size_t i = c < 128 ? special.find(static_cast<char>(c)) : special.npos; i != special.npos) {
            out += '\\';
            out += "\"\\bfnrt"[i];
        } else if (c < 0x20 || (ascii && c >= 0x7F && c < 0x10000)) {
            escape(c);
        } else if (ascii && c >= 0x10000) {
            escape(0xD800 + ((c - 0x10000) >> 10));
            escape(0xDC00 + ((c - 0x10000) & 0x3FF));
        } else {
            append_utf8(out, c);
        }
    }
    out += '"';
}

void write_json(std::string& out, const Value& v, const JsonStyle& style, size_t limit) {
    Writer{out, style, limit}.write(v, 0);
}

std::string number_text(double v) {
    if (!std::isfinite(v)) {
        return std::isnan(v) ? "nan" : v < 0 ? "-inf" : "inf";
    }
    char buf[48];
    int digits = 0;
    do {
        std::snprintf(buf, sizeof(buf), "%.*e", digits, v);
    } while (std::strtod(buf, nullptr) != v && ++digits < 17);
    const int exponent = std::atoi(std::strchr(buf, 'e') + 1);
    if (exponent >= -4 && exponent < 16) {
        std::snprintf(buf, sizeof(buf), "%.*f", std::max(digits - exponent, 1), v);
    }
    return buf;
}

} // namespace eng::text
