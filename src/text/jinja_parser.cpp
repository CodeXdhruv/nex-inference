#include "text/jinja_parser.h"

#include <cstdlib>
#include <initializer_list>
#include <new>
#include <vector>

namespace eng::text {

namespace {

enum class Kind : uint8_t { Text, TagBegin, TagEnd, PrintBegin, PrintEnd, Name, String, Number, Symbol, End };

struct Token {
    Kind kind;
    uint32_t pos;
    std::string_view text;
    Value value{};
};

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

bool is_word(char c) {
    return is_digit(c) || ((c | 32) >= 'a' && (c | 32) <= 'z') || c == '_';
}

class Lexer {
public:
    Lexer(Arena& arena, std::string_view s, uint32_t& pos) : arena_(arena), s_(s), at_(pos) {}

    std::vector<Token> run() {
        size_t p = 0;
        bool line_start = true;
        while (p < s_.size()) {
            size_t tag = s_.find('{', p);
            while (tag != s_.npos && peek(tag + 1) != '{' && peek(tag + 1) != '%' && peek(tag + 1) != '#') {
                tag = s_.find('{', tag + 1);
            }
            std::string_view text = s_.substr(p, tag == s_.npos ? tag : tag - p);
            if (tag == s_.npos) {
                add(Kind::Text, p, text);
                break;
            }
            const char kind = s_[tag + 1];
            const char sign = peek(tag + 2);
            const size_t begin = tag + (sign == '-' || sign == '+' ? 3 : 2);
            if (sign == '-') {
                text = strip(text, false, true);
            } else if (sign != '+' && kind != '{') {
                // A tag with nothing but blanks before it on its line takes them away.
                const size_t line = text.rfind('\n') + 1; // 0 if there is none
                if ((line != 0 || line_start) && text.find_first_not_of(" \t", line) == text.npos) {
                    text = text.substr(0, line);
                }
            }
            if (!text.empty()) {
                add(Kind::Text, p, text);
            }
            at_ = static_cast<uint32_t>(tag);
            p = kind == '#' ? comment(begin) : inside(tag, begin, kind);
            line_start = s_[p - 1] == '\n';
        }
        add(Kind::End, s_.size(), {});
        return std::move(tokens_);
    }

private:
    char peek(size_t p) const { return p < s_.size() ? s_[p] : '\0'; }

    void add(Kind kind, size_t pos, std::string_view text, Value value = {}) {
        tokens_.push_back({kind, static_cast<uint32_t>(pos), text, value});
    }

    // The end of a tag, and the white space after it that goes with it.
    size_t after(size_t p, char sign, bool print) const {
        if (sign == '-') {
            while (p < s_.size()) {
                size_t next = p;
                if (!is_space(decode(s_, next))) {
                    break;
                }
                p = next;
            }
        } else if (sign != '+' && !print && peek(p) == '\n') {
            ++p;
        }
        return p;
    }

    size_t comment(size_t p) const {
        const size_t end = s_.find("#}", p);
        if (end == s_.npos) {
            fail("comment without end");
        }
        return after(end + 2, end > p ? s_[end - 1] : '\0', false);
    }

    size_t inside(size_t tag, size_t p, char kind) {
        const bool print = kind == '{';
        const std::string_view close = print ? "}}" : "%}";
        add(print ? Kind::PrintBegin : Kind::TagBegin, tag, {});
        int open = 0;
        for (;;) {
            while (peek(p) == ' ' || (peek(p) >= '\t' && peek(p) <= '\r')) {
                ++p;
            }
            at_ = static_cast<uint32_t>(p);
            if (p >= s_.size()) {
                fail("tag without end");
            }
            const char c = s_[p];
            if (open == 0) {
                const char sign = c == '-' || (c == '+' && !print) ? c : '\0';
                const size_t end = p + (sign != '\0' ? 1 : 0);
                if (s_.substr(end, 2) == close) {
                    add(print ? Kind::PrintEnd : Kind::TagEnd, p, {});
                    return after(end + 2, sign, print);
                }
            }
            if (c == '"' || c == '\'') {
                p = string(p);
            } else if (is_digit(c)) {
                p = number(p);
            } else if (is_word(c)) {
                size_t end = p;
                while (is_word(peek(end))) {
                    ++end;
                }
                add(Kind::Name, p, s_.substr(p, end - p));
                p = end;
            } else {
                const std::string_view two = s_.substr(p, 2);
                const size_t n = two == "==" || two == "!=" || two == "<=" || two == ">=" || two == "//" ? 2 : 1;
                if (n == 1 && std::string_view("+-*/%~<>=.,:|()[]{}").find(c) == s_.npos) {
                    fail("unexpected character");
                }
                open += c == '(' || c == '[' || c == '{' ? 1 : (c == ')' || c == ']' || c == '}') && open > 0 ? -1 : 0;
                add(Kind::Symbol, p, s_.substr(p, n));
                p += n;
            }
        }
    }

    size_t number(size_t p) {
        size_t end = p;
        bool whole = true;
        const auto digits = [&] {
            while (is_digit(peek(end))) {
                ++end;
            }
        };
        digits();
        if (peek(end) == '.' && is_digit(peek(end + 1))) {
            whole = false;
            ++end;
            digits();
        }
        const std::string text(s_.substr(p, end - p));
        if (is_word(peek(end)) || (whole && text.size() > 18)) {
            fail("unsupported number");
        }
        add(Kind::Number, p, s_.substr(p, end - p),
            whole ? Value::integer(std::strtoll(text.c_str(), nullptr, 10))
                  : Value::number(std::strtod(text.c_str(), nullptr)));
        return end;
    }

    size_t string(size_t p) {
        const char quote = s_[p];
        const size_t begin = p + 1;
        size_t end = begin;
        bool plain = true;
        while (end < s_.size() && s_[end] != quote) {
            plain = plain && s_[end] != '\\';
            end += s_[end] == '\\' ? 2 : 1;
        }
        if (end >= s_.size()) {
            fail("string without end");
        }
        const std::string_view raw = s_.substr(begin, end - begin);
        add(Kind::String, p, plain ? raw : unescape(raw));
        return end + 1;
    }

    std::string_view unescape(std::string_view raw) {
        std::string text;
        text.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            if (raw[i] != '\\') {
                text += raw[i];
                continue;
            }
            const char e = raw[++i];
            constexpr std::string_view from = "\\'\"abfnrtv0";
            constexpr std::string_view to = {"\\'\"\a\b\f\n\r\t\v\0", 11};
            if (const size_t k = from.find(e); k != from.npos) {
                text += to[k];
            } else if (const size_t n = e == 'x' ? 2 : e == 'u' ? 4 : e == 'U' ? 8 : 0; n != 0) {
                const std::string hex(raw.substr(i + 1, n));
                char* stop = nullptr;
                const unsigned long c = std::strtoul(hex.c_str(), &stop, 16);
                if (hex.size() != n || *stop != '\0' || !is_word(hex[0]) || c > 0x10FFFF || (c >= 0xD800 && c < 0xE000)) {
                    fail("bad escape in a string");
                }
                append_utf8(text, static_cast<uint32_t>(c));
                i += n;
            } else if (e != '\n') { // a line break after \ is left out
                text += '\\';
                text += e;
            }
        }
        return arena_.copy(text);
    }

    Arena& arena_;
    std::string_view s_;
    uint32_t& at_;
    std::vector<Token> tokens_;
};

struct Nesting {
    int& depth;
    explicit Nesting(int& d) : depth(d) {
        if (++depth > 100) {
            fail("nested too deeply");
        }
    }
    ~Nesting() { --depth; }
    Nesting(const Nesting&) = delete;
    Nesting& operator=(const Nesting&) = delete;
};

class Parser {
public:
    Parser(Arena& arena, std::vector<Token> tokens, uint32_t& pos) : arena_(arena), tokens_(std::move(tokens)), at_(pos) {}

    // Up to a tag whose name is in `ends`; the name is consumed and stored in end_.
    Nodes statements(std::initializer_list<std::string_view> ends) {
        const Nesting nesting(depth_);
        std::vector<Node*> body;
        for (;;) {
            const Token& t = next();
            if (t.kind == Kind::Text) {
                body.push_back(make(Op::Text));
                body.back()->name = t.text;
            } else if (t.kind == Kind::PrintBegin) {
                body.push_back(make(Op::Print, tuple()));
                expect(Kind::PrintEnd, "expected '}}'");
            } else if (t.kind == Kind::TagBegin) {
                const std::string_view name = expect(Kind::Name, "expected the name of a tag").text;
                for (const std::string_view end : ends) {
                    if (name == end) {
                        end_ = name;
                        return nodes(body);
                    }
                }
                body.push_back(statement(name));
            } else if (ends.size() != 0) {
                fail({"expected '", *(ends.end() - 1), "'"});
            } else {
                return nodes(body);
            }
        }
    }

private:
    // Tokens.
    const Token& peek() {
        at_ = tokens_[i_].pos;
        return tokens_[i_];
    }
    const Token& next() {
        const Token& t = peek();
        i_ += t.kind != Kind::End ? 1 : 0;
        return t;
    }
    const Token& expect(Kind kind, const char* message) {
        if (peek().kind != kind) {
            fail(message);
        }
        return next();
    }
    bool at(Kind kind, std::string_view text) { return peek().kind == kind && peek().text == text; }
    bool skip(std::string_view symbol) {
        const bool found = at(Kind::Symbol, symbol);
        i_ += found ? 1 : 0;
        return found;
    }
    bool skip_name(std::string_view name) {
        const bool found = at(Kind::Name, name);
        i_ += found ? 1 : 0;
        return found;
    }
    void expect(std::string_view symbol) {
        if (!skip(symbol)) {
            fail({"expected '", symbol, "'"});
        }
    }
    void tag_end() { expect(Kind::TagEnd, "expected '%}'"); }

    // Nodes.
    Node* make(Op op, Node* a = nullptr, Node* b = nullptr, Node* c = nullptr) {
        Node* n = new (arena_.array<Node>(1)) Node{op, at_};
        n->a = a;
        n->b = b;
        n->c = c;
        return n;
    }
    Node* constant(Value v) {
        Node* n = make(Op::Const);
        n->value = v;
        return n;
    }
    Node* named(Op op, std::string_view name, Node* a = nullptr, Node* b = nullptr) {
        Node* n = make(op, a, b);
        n->name = name;
        return n;
    }
    Nodes nodes(const std::vector<Node*>& v) {
        Nodes list;
        list.size = static_cast<uint32_t>(v.size());
        list.at = arena_.array<Node*>(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            list.at[i] = v[i];
        }
        return list;
    }

    // Statements. The name of the tag is consumed.
    Node* statement(std::string_view name) {
        if (name == "if") {
            return if_statement();
        }
        if (name == "for") {
            Node* n = make(Op::For);
            n->list = targets();
            if (!skip_name("in")) {
                fail("expected 'in'");
            }
            n->a = any();
            n->b = skip_name("if") ? expression() : nullptr;
            tag_end();
            n->body = statements({"else", "endfor"});
            if (end_ == "else") {
                tag_end();
                n->c = make(Op::Group);
                n->c->body = statements({"endfor"});
            }
            tag_end();
            return n;
        }
        if (name == "set") {
            Node* n = make(Op::Set);
            n->list = targets();
            if (skip("=")) {
                n->a = tuple();
                tag_end();
                return n;
            }
            Node* capture = make(Op::Capture);
            n->a = filters(capture);
            tag_end();
            capture->body = statements({"endset"});
            tag_end();
            return n;
        }
        if (name == "filter") {
            Node* capture = make(Op::Capture);
            Node* n = make(Op::Print, filters(capture, true));
            tag_end();
            capture->body = statements({"endfilter"});
            tag_end();
            return n;
        }
        if (name == "macro") {
            Node* n = named(Op::Macro, expect(Kind::Name, "expected the name of the macro").text);
            expect("(");
            n->list = arguments(true);
            tag_end();
            n->body = statements({"endmacro"});
            if (peek().kind == Kind::Name) {
                next();
            }
            tag_end();
            return n;
        }
        if (name == "generation") { // marks the answers for training
            Node* n = make(Op::Group);
            tag_end();
            n->body = statements({"endgeneration"});
            tag_end();
            return n;
        }
        if (name == "break" || name == "continue") {
            Node* n = make(name == "break" ? Op::Break : Op::Continue);
            tag_end();
            return n;
        }
        fail({"unknown tag '", name, "'"});
    }

    Node* if_statement() {
        const Nesting nesting(depth_);
        Node* n = make(Op::If, expression());
        tag_end();
        n->body = statements({"elif", "else", "endif"});
        if (end_ == "elif") {
            n->list = nodes({if_statement()});
            return n;
        }
        if (end_ == "else") {
            tag_end();
            n->list = statements({"endif"});
        }
        tag_end();
        return n;
    }

    // name, name.name, or several separated by commas
    Nodes targets() {
        std::vector<Node*> list;
        const bool open = skip("(");
        do {
            Node* n = named(Op::Name, expect(Kind::Name, "expected a name").text);
            if (skip(".")) {
                n = named(Op::Attribute, expect(Kind::Name, "expected a name").text, n);
            }
            list.push_back(n);
        } while (skip(","));
        if (open) {
            expect(")");
        }
        return nodes(list);
    }

    // Expressions, weakest first.
    Node* tuple() {
        Node* first = expression();
        if (!at(Kind::Symbol, ",")) {
            return first;
        }
        std::vector<Node*> list{first};
        while (skip(",")) {
            const Kind k = peek().kind;
            if (k == Kind::TagEnd || k == Kind::PrintEnd || at(Kind::Symbol, ")")) {
                break;
            }
            list.push_back(expression());
        }
        Node* n = make(Op::List);
        n->list = nodes(list);
        return n;
    }

    Node* expression() {
        const Nesting nesting(depth_);
        Node* n = any();
        while (skip_name("if")) {
            Node* test = any();
            n = make(Op::Choose, test, n, skip_name("else") ? expression() : constant({}));
        }
        return n;
    }

    Node* any() {
        Node* n = all();
        while (skip_name("or")) {
            n = make(Op::Or, n, all());
        }
        return n;
    }

    Node* all() {
        Node* n = negation();
        while (skip_name("and")) {
            n = make(Op::And, n, negation());
        }
        return n;
    }

    Node* negation() {
        const Nesting nesting(depth_);
        return skip_name("not") ? make(Op::Not, negation()) : comparison();
    }

    Node* comparison() {
        Node* left = sum();
        Node* chain = nullptr; // a < b < c is a < b and b < c
        for (;;) {
            const Token& t = peek();
            bool negated = false;
            if (t.kind == Kind::Symbol) {
                if (t.text != "==" && t.text != "!=" && t.text[0] != '<' && t.text[0] != '>') {
                    break;
                }
            } else if (at(Kind::Name, "not") && tokens_[i_ + 1].kind == Kind::Name && tokens_[i_ + 1].text == "in") {
                negated = true;
                ++i_;
            } else if (!at(Kind::Name, "in")) {
                break;
            }
            const std::string_view op = next().text;
            Node* right = sum();
            Node* n = named(Op::Compare, op, left, right);
            n = negated ? make(Op::Not, n) : n;
            chain = chain != nullptr ? make(Op::And, chain, n) : n;
            left = right;
        }
        return chain != nullptr ? chain : left;
    }

    Node* sum() {
        Node* n = joined();
        while (at(Kind::Symbol, "+") || at(Kind::Symbol, "-")) {
            const std::string_view op = next().text;
            n = named(Op::Binary, op, n, joined());
        }
        return n;
    }

    Node* joined() {
        Node* n = product();
        while (skip("~")) {
            n = named(Op::Binary, "~", n, product());
        }
        return n;
    }

    Node* product() {
        Node* n = unary(true);
        while (at(Kind::Symbol, "*") || at(Kind::Symbol, "/") || at(Kind::Symbol, "//") || at(Kind::Symbol, "%")) {
            const std::string_view op = next().text;
            n = named(Op::Binary, op, n, unary(true));
        }
        return n;
    }

    Node* unary(bool with_filters) {
        const Nesting nesting(depth_);
        Node* n = nullptr;
        if (skip("-")) {
            n = make(Op::Negate, unary(false));
        } else if (skip("+")) {
            n = unary(false);
        } else {
            n = primary();
        }
        n = postfix(n);
        return with_filters ? filters(n) : n;
    }

    Node* postfix(Node* n) {
        for (;;) {
            if (skip(".")) {
                const Token& t = next();
                if (t.kind == Kind::Number) {
                    n = make(Op::Index, n, constant(t.value));
                } else if (t.kind == Kind::Name) {
                    n = named(Op::Attribute, t.text, n);
                } else {
                    fail("expected a name");
                }
            } else if (skip("[")) {
                Node* parts[3] = {};
                int part = 0;
                for (; !skip("]"); ++part) {
                    if (part == 3) {
                        fail("expected ']'");
                    }
                    if (part > 0) {
                        expect(":");
                    }
                    if (!at(Kind::Symbol, ":") && !at(Kind::Symbol, "]")) {
                        parts[part] = expression();
                    }
                }
                if (part == 0) {
                    fail("expected an index");
                }
                if (part == 1) {
                    n = make(Op::Index, n, parts[0]);
                } else {
                    n = make(Op::Slice, n);
                    n->list = nodes({parts[0], parts[1], parts[2]});
                }
            } else if (at(Kind::Symbol, "(")) {
                n = call(n);
            } else {
                return n;
            }
        }
    }

    Node* call(Node* f) {
        expect("(");
        Node* n = make(Op::Call, f);
        n->list = arguments(false);
        return n;
    }

    // `named_first`: the first filter has no "|" before its name.
    Node* filters(Node* n, bool named_first = false) {
        for (;;) {
            if (named_first || skip("|")) {
                named_first = false;
                n = named(Op::Filter, expect(Kind::Name, "expected the name of a filter").text, n);
                if (skip("(")) {
                    n->list = arguments(false);
                }
            } else if (skip_name("is")) {
                const bool negated = skip_name("not");
                n = named(Op::Test, expect(Kind::Name, "expected the name of a test").text, n);
                const Token& t = peek();
                const bool word = t.kind == Kind::Name && t.text != "else" && t.text != "or" && t.text != "and" &&
                                  t.text != "if" && t.text != "is" && t.text != "in" && t.text != "not";
                if (skip("(")) {
                    n->list = arguments(false);
                } else if (word || t.kind == Kind::String || t.kind == Kind::Number || at(Kind::Symbol, "[") ||
                           at(Kind::Symbol, "{")) {
                    n->list = nodes({postfix(primary())});
                }
                n = negated ? make(Op::Not, n) : n;
            } else if (at(Kind::Symbol, "(")) {
                n = call(n);
            } else {
                return n;
            }
        }
    }

    // After "(". The parameters of a macro are all Argument nodes, those without a default have no operand.
    Nodes arguments(bool parameters) {
        std::vector<Node*> list;
        while (!skip(")")) {
            if (!list.empty()) {
                expect(",");
                if (skip(")")) {
                    break;
                }
            }
            const Token& t = peek();
            const bool has_name = t.kind == Kind::Name && tokens_[i_ + 1].kind == Kind::Symbol && tokens_[i_ + 1].text == "=";
            if (has_name) {
                i_ += 2;
                list.push_back(named(Op::Argument, t.text, expression()));
            } else if (parameters) {
                list.push_back(named(Op::Argument, expect(Kind::Name, "expected a name").text));
            } else {
                list.push_back(expression());
            }
        }
        return nodes(list);
    }

    Node* primary() {
        const Token& t = next();
        if (t.kind == Kind::Name) {
            if (t.text == "true" || t.text == "True" || t.text == "false" || t.text == "False") {
                return constant(Value::boolean((t.text[0] | 32) == 't'));
            }
            return t.text == "none" || t.text == "None" ? constant(Value::none()) : named(Op::Name, t.text);
        }
        if (t.kind == Kind::Number) {
            return constant(t.value);
        }
        if (t.kind == Kind::String) {
            if (peek().kind != Kind::String) {
                return constant(Value::string(t.text));
            }
            std::string text(t.text);
            while (peek().kind == Kind::String) {
                text += next().text;
            }
            return constant(Value::string(arena_.copy(text)));
        }
        const char c = t.kind == Kind::Symbol ? t.text[0] : '\0';
        if (c == '(') {
            if (skip(")")) {
                return make(Op::List);
            }
            Node* n = tuple();
            expect(")");
            return n;
        }
        if (c == '[' || c == '{') {
            const std::string_view close = c == '[' ? "]" : "}";
            std::vector<Node*> list;
            while (!skip(close)) {
                if (!list.empty()) {
                    expect(",");
                    if (skip(close)) {
                        break;
                    }
                }
                list.push_back(expression());
                if (c == '{') {
                    expect(":");
                    list.push_back(expression());
                }
            }
            Node* n = make(c == '[' ? Op::List : Op::Dict);
            n->list = nodes(list);
            return n;
        }
        fail("expected a value");
    }

    Arena& arena_;
    std::vector<Token> tokens_;
    uint32_t& at_;
    size_t i_ = 0;
    int depth_ = 0;
    std::string_view end_;
};

} // namespace

bool is_space(uint32_t c) {
    return (c >= 9 && c <= 13) || (c >= 28 && c <= 32) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

std::string_view strip(std::string_view s, bool left, bool right, std::string_view chars) {
    const auto goes = [&](std::string_view character, uint32_t c) {
        return chars.empty() ? is_space(c) : chars.find(character) != chars.npos;
    };
    while (left && !s.empty()) {
        size_t next = 0;
        const uint32_t c = decode(s, next);
        if (!goes(s.substr(0, next), c)) {
            break;
        }
        s.remove_prefix(next);
    }
    while (right && !s.empty()) {
        size_t begin = s.size() - 1;
        while (begin > 0 && s.size() - begin < 4 && (static_cast<uint8_t>(s[begin]) & 0xC0) == 0x80) {
            --begin;
        }
        size_t next = begin;
        const uint32_t c = decode(s, next);
        if (next != s.size() || !goes(s.substr(begin), c)) {
            break;
        }
        s.remove_suffix(s.size() - begin);
    }
    return s;
}

Nodes parse_template(Arena& arena, std::string_view source, uint32_t& pos) {
    if (source.size() > (size_t{1} << 20)) {
        fail("template too long");
    }
    if (source.find('\r') != source.npos) {
        std::string text;
        for (size_t i = 0; i < source.size(); ++i) {
            if (source[i] != '\r') {
                text += source[i];
            } else if (i + 1 == source.size() || source[i + 1] != '\n') {
                text += '\n';
            }
        }
        source = arena.copy(text);
    }
    if (!source.empty() && source.back() == '\n') {
        source.remove_suffix(1);
    }
    return Parser(arena, Lexer(arena, source, pos).run(), pos).statements({});
}

} // namespace eng::text
