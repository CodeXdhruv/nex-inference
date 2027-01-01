#include "text/jinja.h"

#include "text/jinja_parser.h"
#include "text/json.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <memory>
#include <new>
#include <vector>

namespace eng::text {

namespace {

constexpr uint64_t kMaxSteps = 20'000'000; // about a second
constexpr size_t kMaxOutput = size_t{64} << 20;
constexpr int kMaxDepth = 200;

// The functions a template can call, as filter, method or by name. The names double as their spelling.
#define ENG_FUNCTIONS(X)                                                                                              \
    X(trim) X(strip) X(lstrip) X(rstrip) X(upper) X(lower) X(title) X(capitalize) X(replace) X(indent)                \
    X(removeprefix) X(removesuffix) X(startswith) X(endswith) X(find) X(rfind) X(isdigit) X(isalpha) X(isspace)       \
    X(split) X(rsplit) X(splitlines) X(string) X(safe) X(int) X(float) X(abs) X(length) X(count) X(list) X(tojson)    \
    X(default) X(d) X(first) X(last) X(join) X(reverse) X(sort) X(unique) X(map) X(select) X(reject) X(selectattr)    \
    X(rejectattr) X(sum) X(min) X(max) X(items) X(keys) X(values) X(get) X(dictsort) X(append) X(format) X(cycle)               \
    X(raise_exception) X(strftime_now) X(namespace) X(range) X(dict)

#define ENG_TESTS(X)                                                                                                  \
    X(defined) X(undefined) X(none) X(string) X(number) X(integer) X(float) X(boolean) X(true) X(false) X(mapping)    \
    X(sequence) X(iterable) X(callable) X(odd) X(even) X(divisibleby) X(in) X(eq) X(equalto) X(sameas) X(ne) X(lt)    \
    X(lessthan) X(le) X(gt) X(greaterthan) X(ge)

#define ENG_ENUM(name) f_##name,
#define ENG_SPELLING(name) #name " "
enum FunctionId : int { ENG_FUNCTIONS(ENG_ENUM) f_none };
#undef ENG_ENUM
#define ENG_ENUM(name) t_##name,
enum TestId : int { ENG_TESTS(ENG_ENUM) t_none_of_these };
#undef ENG_ENUM
constexpr std::string_view kFunctions = ENG_FUNCTIONS(ENG_SPELLING);
constexpr std::string_view kTests = ENG_TESTS(ENG_SPELLING);
constexpr int kFirstGlobal = f_raise_exception;

// The index of `name` in a list of words that each end with a space, or their number.
int index_of(std::string_view words, std::string_view name) {
    int i = 0;
    while (!words.empty()) {
        const size_t end = words.find(' ');
        if (words.substr(0, end) == name) {
            break;
        }
        words.remove_prefix(end + 1);
        ++i;
    }
    return i;
}

struct Var {
    std::string_view name;
    Value value;
};

struct Scope {
    Scope* parent;
    Var* at = nullptr;
    uint32_t size = 0;
    uint32_t room = 0;
};

struct Loop {
    List items;
    uint32_t index0;
};

struct Macro {
    const Node* node;
    Scope* scope; // where it was defined
};

struct Args {
    Value* at = nullptr;
    uint32_t size = 0;
    Value named; // Dict

    const Value* find(uint32_t i, std::string_view name) const { return i < size ? &at[i] : named.find(name); }
    Value get(uint32_t i, std::string_view name, Value otherwise = {}) const {
        const Value* v = find(i, name);
        return v != nullptr ? *v : otherwise;
    }
};

enum class Flow : uint8_t { Next, Break, Continue };

bool truth(const Value& v) {
    switch (v.type) {
        case Type::Undefined:
        case Type::None: return false;
        case Type::Bool:
        case Type::Int: return v.i != 0;
        case Type::Float: return v.f != 0.0;
        case Type::String: return v.length != 0;
        case Type::List:
        case Type::Dict: return v.list->size != 0;
        default: return true;
    }
}

const char* type_name(const Value& v) {
    constexpr const char* names[] = {"undefined", "none", "bool", "int", "float", "string", "list", "dict", "namespace", "loop", "macro", "function"};
    return names[static_cast<size_t>(v.type)];
}

class Interpreter {
public:
    Interpreter(Arena& arena, std::string& out, int64_t now, uint32_t& pos) : arena_(arena), out_(out), now_(now), at_(pos) {}

    void run(const Nodes& body, const Value& globals) {
        Scope root{nullptr};
        scope_ = &root;
        for (uint32_t i = 0; i < globals.list->size; i += 2) {
            assign(globals.list->at[i].str(), globals.list->at[i + 1]);
        }
        execute(body);
    }

private:
    struct Nesting {
        int& depth;
        explicit Nesting(int& d) : depth(d) {
            if (++depth > kMaxDepth) {
                fail("nested too deeply");
            }
        }
        ~Nesting() { --depth; }
        Nesting(const Nesting&) = delete;
        Nesting& operator=(const Nesting&) = delete;
    };

    void tick(size_t cost = 1) {
        steps_ += cost;
        if (steps_ > kMaxSteps) {
            fail("takes too long");
        }
    }

    // For text that grows step by step: it may become as long as the memory that is left.
    void append(std::string& s, std::string_view part) {
        tick(1 + part.size() / 16);
        if (s.size() + part.size() > arena_.left()) {
            fail("needs too much memory");
        }
        s += part;
    }

    // s.find(part, from). Long parts are only compared where their start fits, and that counts as work.
    size_t search(std::string_view s, std::string_view part, size_t from = 0) {
        const std::string_view start = part.substr(0, 32);
        size_t p = s.find(start, from);
        while (p != s.npos && part.size() > start.size() && s.compare(p, part.size(), part) != 0) {
            tick(1 + part.size() / 16);
            p = s.find(start, p + 1);
        }
        return p;
    }
    size_t search_back(std::string_view s, std::string_view part) {
        const std::string_view end = part.substr(part.size() - std::min<size_t>(part.size(), 32));
        const size_t before = part.size() - end.size();
        size_t p = s.rfind(end);
        while (p != s.npos && before != 0 && (p < before || s.compare(p - before, part.size(), part) != 0)) {
            tick(1 + part.size() / 16);
            p = p == 0 ? s.npos : s.rfind(end, p - 1);
        }
        return p == s.npos ? p : p - before;
    }

    void put(Value& dict, std::string_view key, Value v) {
        tick(dict.list->size / 8);
        set(arena_, dict, key, v);
    }

    // Variables.

    const Value* lookup(std::string_view name) {
        for (const Scope* s = scope_; s != nullptr; s = s->parent) {
            tick(s->size / 8);
            for (uint32_t i = 0; i < s->size; ++i) {
                if (s->at[i].name == name) {
                    return &s->at[i].value;
                }
            }
        }
        return nullptr;
    }

    void assign(std::string_view name, Value v) {
        Scope& s = *scope_;
        tick(s.size / 8);
        for (uint32_t i = 0; i < s.size; ++i) {
            if (s.at[i].name == name) {
                s.at[i].value = v;
                return;
            }
        }
        if (s.size == s.room) {
            const uint32_t room = std::max<uint32_t>(8, s.room * 2);
            Var* at = arena_.array<Var>(room);
            std::uninitialized_copy_n(s.at, s.size, at);
            s.at = at;
            s.room = room;
        }
        new (&s.at[s.size++]) Var{name, v};
    }

    void bind(const Nodes& targets, Value v) {
        if (targets.size == 1) {
            const Node& t = *targets.at[0];
            if (t.op == Op::Name) {
                assign(t.name, v);
                return;
            }
            Value object = evaluate(*t.a);
            if (!object.is(Type::Namespace)) {
                fail("only attributes of a namespace can be set");
            }
            put(object, t.name, v);
            return;
        }
        if (!v.is(Type::List) || v.list->size != targets.size) {
            fail({"cannot unpack ", type_name(v), " into ", std::to_string(targets.size), " names"});
        }
        for (uint32_t i = 0; i < targets.size; ++i) {
            bind({targets.at + i, 1}, v.list->at[i]);
        }
    }

    // Statements.

    Flow execute(const Nodes& body) {
        const Nesting nesting(depth_);
        for (const Node* n : body) {
            const Flow flow = execute(*n);
            if (flow != Flow::Next) {
                return flow;
            }
        }
        return Flow::Next;
    }

    Flow execute(const Node& n) {
        tick();
        at_ = n.pos;
        switch (n.op) {
            case Op::Text: print(n.name); break;
            case Op::Print: {
                const Value v = evaluate(*n.a);
                print(v.is(Type::Undefined) ? std::string_view() : text(v));
                break;
            }
            case Op::If: return execute(truth(evaluate(*n.a)) ? n.body : n.list);
            case Op::For: return loop(n);
            case Op::Set: bind(n.list, evaluate(*n.a)); break;
            case Op::Macro: {
                Value v = Value::of(Type::Macro);
                v.p = new (arena_.array<Macro>(1)) Macro{&n, scope_};
                assign(n.name, v);
                break;
            }
            case Op::Break: return Flow::Break;
            case Op::Continue: return Flow::Continue;
            default: return inner(n.body, scope_);
        }
        return Flow::Next;
    }

    // Runs a body with its own variables.
    Flow inner(const Nodes& body, Scope* parent) {
        Scope* before = scope_;
        scope_ = new (arena_.array<Scope>(1)) Scope{parent};
        const Flow flow = execute(body);
        scope_ = before;
        return flow;
    }

    Flow loop(const Node& n) {
        List items = *sequence(evaluate(*n.a)).list;
        Scope* outside = scope_;
        Scope* scope = new (arena_.array<Scope>(1)) Scope{scope_};
        if (n.b != nullptr) {
            scope_ = scope;
            const Value kept = make_list(arena_);
            for (uint32_t i = 0; i < items.size; ++i) {
                scope->size = 0;
                bind(n.list, items.at[i]);
                if (truth(evaluate(*n.b))) {
                    push(arena_, *kept.list, items.at[i]);
                }
            }
            items = *kept.list;
        }
        Value state = Value::of(Type::Loop);
        auto* loop = new (arena_.array<Loop>(1)) Loop{items, 0};
        state.p = loop;
        Flow flow = Flow::Next;
        for (uint32_t i = 0; i < items.size && flow != Flow::Break; ++i) {
            tick();
            scope_ = scope;
            scope->size = 0;
            loop->index0 = i;
            assign("loop", state);
            bind(n.list, items.at[i]);
            flow = execute(n.body);
        }
        scope_ = outside;
        return items.size == 0 && n.c != nullptr ? execute(*n.c) : Flow::Next;
    }

    void print(std::string_view s) {
        tick(s.size() / 16);
        if (out_.size() + s.size() > kMaxOutput) {
            fail("output too long");
        }
        out_ += s;
    }

    // What the body prints, as a value.
    Value capture(const Nodes& body, Scope* parent) {
        const size_t begin = out_.size();
        inner(body, parent);
        const Value v = Value::string(arena_.copy(std::string_view(out_).substr(begin)));
        out_.resize(begin);
        return v;
    }

    // Expressions.

    Value evaluate(const Node& n) {
        const Nesting nesting(depth_);
        tick();
        switch (n.op) {
            case Op::Const: return n.value;
            case Op::Name: return variable(n.name);
            case Op::Attribute: return attribute(evaluate(*n.a), n.name);
            case Op::Index: {
                const Value object = evaluate(*n.a);
                return index(object, evaluate(*n.b));
            }
            case Op::Slice: return slice(n);
            case Op::Call: return call(n);
            case Op::Filter: {
                const Value v = evaluate(*n.a);
                return filter(n.name, v, arguments(n.list));
            }
            case Op::Test: {
                const Value v = evaluate(*n.a);
                return Value::boolean(test(n.name, v, arguments(n.list)));
            }
            case Op::Not: return Value::boolean(!truth(evaluate(*n.a)));
            case Op::Negate: {
                const Value v = evaluate(*n.a);
                if (v.is(Type::Float)) {
                    return Value::number(-v.f);
                }
                return arithmetic('-', Value::integer(0), v);
            }
            case Op::And: {
                const Value v = evaluate(*n.a);
                return truth(v) ? evaluate(*n.b) : v;
            }
            case Op::Or: {
                const Value v = evaluate(*n.a);
                return truth(v) ? v : evaluate(*n.b);
            }
            case Op::Choose: return evaluate(truth(evaluate(*n.a)) ? *n.b : *n.c);
            case Op::Binary: {
                const Value a = evaluate(*n.a);
                return binary(n.name, a, evaluate(*n.b));
            }
            case Op::Compare: {
                const Value a = evaluate(*n.a);
                return Value::boolean(compares(n.name, a, evaluate(*n.b)));
            }
            case Op::List:
            case Op::Dict: {
                const Value v = make_list(arena_, n.op == Op::List ? Type::List : Type::Dict);
                for (const Node* item : n.list) {
                    push(arena_, *v.list, evaluate(*item));
                }
                return v;
            }
            case Op::Capture: return capture(n.body, scope_);
            default: fail("not an expression");
        }
    }

    Value variable(std::string_view name) {
        if (const Value* v = lookup(name); v != nullptr) {
            return *v;
        }
        const int f = index_of(kFunctions, name);
        if (f < kFirstGlobal || f == f_none) {
            return {};
        }
        Value v = Value::of(Type::Function);
        v.i = f;
        return v;
    }

    Value attribute(const Value& object, std::string_view name) {
        if (object.is(Type::Undefined)) {
            fail({"'", name, "' of an undefined value"});
        }
        if (object.is(Type::Loop)) {
            const Loop& l = *static_cast<const Loop*>(object.p);
            const int64_t i = l.index0;
            const int64_t n = l.items.size;
            const auto number = [](int64_t v) { return Value::integer(v); };
            switch (index_of("index index0 revindex revindex0 first last length previtem nextitem ", name)) {
                case 0: return number(i + 1);
                case 1: return number(i);
                case 2: return number(n - i);
                case 3: return number(n - i - 1);
                case 4: return Value::boolean(i == 0);
                case 5: return Value::boolean(i + 1 == n);
                case 6: return number(n);
                case 7: return i > 0 ? l.items.at[i - 1] : Value{};
                case 8: return i + 1 < n ? l.items.at[i + 1] : Value{};
                default: return {};
            }
        }
        tick(object.is(Type::Dict) || object.is(Type::Namespace) ? object.list->size / 8 : 0);
        const Value* v = object.find(name);
        return v != nullptr ? *v : Value{};
    }

    Value index(const Value& object, const Value& key) {
        if (object.is(Type::Dict) || object.is(Type::Namespace)) {
            for (uint32_t i = 0; i < object.list->size; i += 2) {
                if (equal(object.list->at[i], key)) {
                    return object.list->at[i + 1];
                }
            }
            return {};
        }
        if (key.is(Type::String)) {
            return attribute(object, key.str());
        }
        if (object.is(Type::Undefined)) {
            fail("element of an undefined value");
        }
        if ((!object.is(Type::List) && !object.is(Type::String)) || (!key.is(Type::Int) && !key.is(Type::Bool))) {
            return {};
        }
        const Value list = sequence(object);
        const int64_t n = list.list->size;
        const int64_t i = key.i < 0 ? key.i + n : key.i;
        return i >= 0 && i < n ? list.list->at[i] : Value{};
    }

    Value slice(const Node& n) {
        const Value object = evaluate(*n.a);
        if (!object.is(Type::List) && !object.is(Type::String)) {
            fail({"cannot take a slice of ", type_name(object)});
        }
        const bool ascii = object.is(Type::String) &&
            std::all_of(object.s, object.s + object.length, [](char c) { return static_cast<uint8_t>(c) < 128; });
        tick(object.length / 16);
        const Value list = ascii ? Value{} : sequence(object);
        const int64_t size = ascii ? object.length : list.list->size;
        const auto part = [&](uint32_t i, int64_t otherwise) {
            const Value v = n.list.at[i] != nullptr ? evaluate(*n.list.at[i]) : Value::none();
            if (!v.is(Type::None) && !v.is(Type::Int)) {
                fail("the bounds of a slice must be integers");
            }
            return v.is(Type::None) ? otherwise : v.i;
        };
        const int64_t step = part(2, 1);
        if (step == 0 || step == INT64_MIN) {
            fail("bad step of a slice");
        }
        const int64_t low = step > 0 ? 0 : -1;
        const int64_t high = step > 0 ? size : size - 1;
        const auto clamp = [&](int64_t v) { return std::clamp(v < 0 ? v + size : v, low, high); };
        const int64_t missing = INT64_MIN; // clamps to `low`
        const int64_t begin = n.list.at[0] == nullptr && step < 0 ? high : clamp(part(0, step > 0 ? 0 : INT64_MAX));
        const int64_t end = n.list.at[1] == nullptr ? (step > 0 ? high : low) : clamp(part(1, step > 0 ? INT64_MAX : missing));
        if (ascii && step == 1) {
            return Value::string(begin < end ? object.str().substr(static_cast<size_t>(begin), static_cast<size_t>(end - begin))
                                             : std::string_view());
        }
        std::string joined;
        const Value result = make_list(arena_);
        for (int64_t i = begin; step > 0 ? i < end : i > end;) {
            tick();
            if (ascii) {
                joined += object.s[i];
            } else if (object.is(Type::String)) {
                joined += list.list->at[i].str();
            } else {
                push(arena_, *result.list, list.list->at[i]);
            }
            if (step > 0 ? step >= end - i : step <= end - i) {
                break;
            }
            i += step;
        }
        return object.is(Type::String) ? Value::string(arena_.copy(joined)) : result;
    }

    Args arguments(const Nodes& nodes) {
        Args args;
        args.at = arena_.array<Value>(nodes.size);
        for (const Node* n : nodes) {
            if (n->op != Op::Argument) {
                new (&args.at[args.size++]) Value(evaluate(*n));
                continue;
            }
            if (args.named.is(Type::Undefined)) {
                args.named = make_list(arena_, Type::Dict);
            }
            put(args.named, n->name, evaluate(*n->a));
        }
        return args;
    }

    Value call(const Node& n) {
        const Node& f = *n.a;
        if (f.op != Op::Attribute) {
            const Value v = evaluate(f);
            return invoke(v, arguments(n.list), f.name);
        }
        const Value self = evaluate(*f.a);
        if (const Value* member = self.find(f.name); member != nullptr && (member->is(Type::Macro) || member->is(Type::Function))) {
            return invoke(*member, arguments(n.list), f.name);
        }
        return method(f.name, self, arguments(n.list));
    }

    Value invoke(const Value& f, const Args& args, std::string_view name) {
        if (f.is(Type::Function)) {
            return apply(static_cast<FunctionId>(f.i), {}, args);
        }
        if (!f.is(Type::Macro)) {
            fail({"'", name, "' is ", type_name(f), ", not a function"});
        }
        const Macro& m = *static_cast<const Macro*>(f.p);
        Scope* before = scope_;
        scope_ = new (arena_.array<Scope>(1)) Scope{m.scope};
        const Nodes& parameters = m.node->list;
        if (args.size > parameters.size) {
            fail({"too many arguments for '", m.node->name, "'"});
        }
        for (uint32_t i = 0; i < parameters.size; ++i) {
            const Node& p = *parameters.at[i];
            tick(args.named.is(Type::Dict) ? args.named.list->size / 8 : 0);
            const Value* given = args.find(i, p.name);
            assign(p.name, given != nullptr ? *given : p.a != nullptr ? evaluate(*p.a) : Value{});
        }
        const Value v = capture(m.node->body, scope_);
        scope_ = before;
        return v;
    }

    // Values.

    std::string_view text(const Value& v) {
        if (v.is(Type::String) || v.is(Type::Undefined)) {
            return v.str();
        }
        JsonStyle style;
        style.python = true;
        return write(v, style);
    }

    std::string_view write(const Value& v, const JsonStyle& style) {
        std::string s;
        write_json(s, v, style, size_t{16} << 20);
        tick(s.size() / 4);
        return arena_.copy(s);
    }

    // The elements of v as a list: of a dict the keys, of a string the characters.
    Value sequence(const Value& v) {
        if (v.is(Type::List)) {
            return v;
        }
        const Value list = make_list(arena_);
        if (v.is(Type::Dict)) {
            tick(v.list->size);
            for (uint32_t i = 0; i < v.list->size; i += 2) {
                push(arena_, *list.list, v.list->at[i]);
            }
        } else if (v.is(Type::String)) {
            tick(v.length);
            for (size_t pos = 0; pos < v.length;) {
                const size_t begin = pos;
                decode(v.str(), pos);
                push(arena_, *list.list, Value::string(v.str().substr(begin, pos - begin)));
            }
        } else if (!v.is(Type::Undefined)) {
            fail({type_name(v), " is not iterable"});
        }
        return list;
    }

    bool equal(const Value& a, const Value& b) {
        const Nesting nesting(depth_);
        tick(1 + a.length / 64);
        if (a.is_number() && b.is_number()) {
            return compare(a, b) == 0;
        }
        if (a.type != b.type) {
            return false;
        }
        switch (a.type) {
            case Type::Undefined:
            case Type::None: return true;
            case Type::String: return a.str() == b.str();
            case Type::List:
                if (a.list->size != b.list->size) {
                    return false;
                }
                for (uint32_t i = 0; i < a.list->size; ++i) {
                    if (!equal(a.list->at[i], b.list->at[i])) {
                        return false;
                    }
                }
                return true;
            case Type::Dict:
                if (a.list->size != b.list->size) {
                    return false;
                }
                for (uint32_t i = 0; i < a.list->size; i += 2) {
                    if (!equal(index(b, a.list->at[i]), a.list->at[i + 1])) {
                        return false;
                    }
                }
                return true;
            case Type::Function: return a.i == b.i;
            default: return a.p == b.p;
        }
    }

    bool contains(const Value& all, const Value& one) {
        if (all.is(Type::String)) {
            if (!one.is(Type::String)) {
                fail("only a string can be in a string");
            }
            tick(all.length / 16);
            return search(all.str(), one.str()) != std::string_view::npos;
        }
        const Value list = sequence(all);
        for (uint32_t i = 0; i < list.list->size; ++i) {
            if (equal(list.list->at[i], one)) {
                return true;
            }
        }
        return false;
    }

    bool compares(std::string_view op, const Value& a, const Value& b) {
        if (op == "in") {
            return contains(b, a);
        }
        if (op[0] == '=' || op[0] == '!') {
            return equal(a, b) == (op[0] == '=');
        }
        tick(a.length / 64);
        const int order = compare(a, b);
        return (op.size() == 2 && order == 0) || (op[0] == '<' ? order < 0 : order > 0);
    }

    Value binary(std::string_view op, const Value& a, const Value& b) {
        if (op[0] == '~' || (op[0] == '+' && a.is(Type::String) && b.is(Type::String))) {
            const std::string_view left = text(a);
            const std::string_view right = text(b);
            tick((left.size() + right.size()) / 16);
            char* s = arena_.array<char>(left.size() + right.size());
            std::copy(left.begin(), left.end(), s);
            std::copy(right.begin(), right.end(), s + left.size());
            return Value::string({s, left.size() + right.size()});
        }
        if (op[0] == '+' && a.is(Type::List) && b.is(Type::List)) {
            const Value v = make_list(arena_);
            for (const List* part : {a.list, b.list}) {
                tick(part->size);
                for (uint32_t i = 0, n = part->size; i < n; ++i) {
                    push(arena_, *v.list, part->at[i]);
                }
            }
            return v;
        }
        if (op[0] == '*' && a.is(Type::String) && b.is(Type::Int)) {
            std::string s;
            for (int64_t i = 0; i < b.i; ++i) {
                append(s, a.str());
            }
            return Value::string(arena_.copy(s));
        }
        return arithmetic(op == "//" ? 'f' : op[0], a, b);
    }

    Value arithmetic(char op, const Value& a, const Value& b) {
        if (!a.is_number() || !b.is_number()) {
            fail({"cannot compute with ", type_name(a), " and ", type_name(b)});
        }
        if (op != '+' && op != '-' && op != '*' && b.as_double() == 0.0) {
            fail("division by zero");
        }
        if (a.is(Type::Float) || b.is(Type::Float) || op == '/') {
            const double x = a.as_double();
            const double y = b.as_double();
            switch (op) {
                case '+': return Value::number(x + y);
                case '-': return Value::number(x - y);
                case '*': return Value::number(x * y);
                case '/': return Value::number(x / y);
                case 'f': return Value::number(std::floor(x / y));
                default: return Value::number(x - std::floor(x / y) * y);
            }
        }
        int64_t r = 0;
        bool bad = false;
        switch (op) {
            case '+': bad = __builtin_add_overflow(a.i, b.i, &r); break;
            case '-': bad = __builtin_sub_overflow(a.i, b.i, &r); break;
            case '*': bad = __builtin_mul_overflow(a.i, b.i, &r); break;
            default: {
                if (b.i == -1) {
                    return op == 'f' ? arithmetic('-', Value::integer(0), a) : Value::integer(0);
                }
                const int64_t rest = a.i % b.i;
                const bool down = rest != 0 && (rest < 0) != (b.i < 0); // Python rounds down, C++ to zero
                r = op == 'f' ? a.i / b.i - (down ? 1 : 0) : rest + (down ? b.i : 0);
            }
        }
        if (bad) {
            fail("number too large");
        }
        return Value::integer(r);
    }

    // Tests, filters, methods.

    bool test(std::string_view name, const Value& v, const Args& args) {
        const Value other = args.get(0, "other");
        switch (index_of(kTests, name)) {
            case t_defined: return !v.is(Type::Undefined);
            case t_undefined: return v.is(Type::Undefined);
            case t_none: return v.is(Type::None);
            case t_string: return v.is(Type::String);
            case t_number: return v.is_number();
            case t_integer: return v.is(Type::Int);
            case t_float: return v.is(Type::Float);
            case t_boolean: return v.is(Type::Bool);
            case t_true: return v.is(Type::Bool) && v.i != 0;
            case t_false: return v.is(Type::Bool) && v.i == 0;
            case t_mapping: return v.is(Type::Dict);
            case t_sequence:
            case t_iterable: return v.is(Type::List) || v.is(Type::Dict) || v.is(Type::String) || v.is(Type::Undefined);
            case t_callable: return v.is(Type::Macro) || v.is(Type::Function);
            case t_odd: return arithmetic('%', v, Value::integer(2)).as_double() == 1.0;
            case t_even: return arithmetic('%', v, Value::integer(2)).as_double() == 0.0;
            case t_divisibleby: return arithmetic('%', v, args.get(0, "num")).as_double() == 0.0;
            case t_in: return contains(other, v);
            case t_sameas: return v.type == other.type && equal(v, other);
            case t_eq:
            case t_equalto: return compares("==", v, other);
            case t_ne: return compares("!=", v, other);
            case t_lt:
            case t_lessthan: return compares("<", v, other);
            case t_le: return compares("<=", v, other);
            case t_gt:
            case t_greaterthan: return compares(">", v, other);
            case t_ge: return compares(">=", v, other);
            default: fail({"unknown test '", name, "'"});
        }
    }

    Value filter(std::string_view name, const Value& v, const Args& args) {
        const int f = index_of(kFunctions, name);
        if (f >= f_append) { // only methods and functions from there on
            fail({"unknown filter '", name, "'"});
        }
        return apply(static_cast<FunctionId>(f), v, args);
    }

    Value method(std::string_view name, const Value& self, const Args& args) {
        const int f = index_of(kFunctions, name);
        const bool known = f < f_none && (self.is(Type::String) ? f <= f_splitlines || f == f_count || f == f_join || f == f_format
                                          : self.is(Type::Dict) ? f >= f_items && f <= f_get
                                          : self.is(Type::List) ? f == f_append
                                                                : self.is(Type::Loop) && f == f_cycle);
        if (!known) {
            fail({type_name(self), " has no method '", name, "'"});
        }
        if (f == f_join) { // of the separator, not of the list
            Args swapped;
            Value separator = self;
            swapped.at = &separator;
            swapped.size = 1;
            return apply(f_join, args.get(0, "iterable"), swapped);
        }
        if (f == f_count) {
            int64_t n = 0;
            const std::string_view part = argument(args, 0, "sub");
            tick(self.length);
            for (size_t p = search(self.str(), part); p != std::string_view::npos && !part.empty(); ++n) {
                p = search(self.str(), part, p + part.size());
            }
            return Value::integer(n);
        }
        return apply(static_cast<FunctionId>(f), self, args);
    }

    static std::string_view argument(const Args& args, uint32_t i, std::string_view name) {
        const Value v = args.get(i, name, Value::none());
        if (!v.is(Type::String) && !v.is(Type::None)) {
            fail("expected a string as argument");
        }
        return v.str();
    }

    static int64_t whole(const Args& args, uint32_t i, std::string_view name, int64_t otherwise) {
        const Value v = args.get(i, name, Value::integer(otherwise));
        if (!v.is(Type::Int) && !v.is(Type::Bool)) {
            fail("expected an integer as argument");
        }
        return v.i;
    }

    // ASCII letters only; others keep their case.
    Value change_case(FunctionId f, std::string_view s) {
        std::string t(s);
        bool inside = false; // a word
        for (char& c : t) {
            const bool up = f == f_upper || (!inside && f != f_lower);
            if ((c | 32) >= 'a' && (c | 32) <= 'z') {
                c = static_cast<char>(up ? c & ~32 : c | 32);
            }
            inside = f == f_capitalize || std::string_view(" \t\n-({[<").find(c) == s.npos;
        }
        return Value::string(arena_.copy(t));
    }

    Value replace(std::string_view s, std::string_view from, std::string_view to, int64_t limit) {
        std::string t;
        size_t p = 0;
        for (int64_t n = 0; n != limit && p <= s.size(); ++n) {
            const size_t hit = from.empty() ? p : search(s, from, p);
            if (hit == s.npos) {
                break;
            }
            append(t, s.substr(p, hit - p));
            append(t, to);
            p = hit + from.size();
            if (from.empty()) { // between all characters
                if (p == s.size()) {
                    return Value::string(arena_.copy(t));
                }
                const size_t begin = p;
                decode(s, p);
                t += s.substr(begin, p - begin);
            }
        }
        t += s.substr(std::min(p, s.size()));
        return Value::string(arena_.copy(t));
    }

    Value indent(std::string_view s, const Args& args) {
        const Value width = args.get(0, "width", Value::integer(4));
        const std::string gap = width.is(Type::String) ? std::string(width.str())
                                                       : std::string(static_cast<size_t>(std::clamp<int64_t>(whole(args, 0, "width", 4), 0, 1000)), ' ');
        const bool blank = truth(args.get(2, "blank"));
        std::string t = truth(args.get(1, "first")) ? gap : std::string();
        for (size_t p = 0; p < s.size();) {
            const size_t end = std::min(s.find('\n', p), s.size() - 1) + 1;
            t += s.substr(p, end - p);
            p = end;
            if (s[p - 1] == '\n' && (blank || (p < s.size() && s[p] != '\n'))) {
                append(t, gap);
            }
        }
        return Value::string(arena_.copy(t));
    }

    Value split(FunctionId f, std::string_view s, const Args& args) {
        const Value v = make_list(arena_);
        const auto add = [&](std::string_view part) {
            tick();
            push(arena_, *v.list, Value::string(part));
        };
        const std::string_view separator = f == f_splitlines ? std::string_view() : argument(args, 0, "sep");
        int64_t left = f == f_splitlines ? -1 : whole(args, 1, "maxsplit", -1);
        const bool backwards = f == f_rsplit;
        if (f == f_splitlines) {
            while (!s.empty()) {
                const size_t end = std::min(s.find_first_of("\r\n"), s.size());
                add(s.substr(0, end));
                s.remove_prefix(std::min(s.size(), end + (s.substr(end, 2) == "\r\n" ? 2 : 1)));
            }
        } else if (separator.empty()) {
            if (args.get(0, "sep").is(Type::String)) {
                fail("empty separator");
            }
            for (s = strip(s, !backwards, backwards); !s.empty(); s = strip(s, !backwards, backwards)) {
                // The first or last word.
                size_t cut = backwards ? s.size() : 0;
                for (size_t p = 0; left != 0 && p < s.size();) {
                    const size_t begin = p;
                    if (is_space(decode(s, p))) {
                        cut = backwards ? p : begin;
                        if (!backwards) {
                            break;
                        }
                    } else if (!backwards) {
                        cut = p;
                    } else if (begin == 0) {
                        cut = 0;
                    }
                }
                tick(1 + (backwards ? s.size() / 4 : 0));
                if (left-- == 0) {
                    add(strip(s, true, true));
                    break;
                }
                add(backwards ? s.substr(cut) : s.substr(0, cut));
                s = backwards ? s.substr(0, cut) : s.substr(cut);
            }
        } else {
            for (;;) {
                const size_t hit = left-- == 0 ? s.npos : backwards ? search_back(s, separator) : search(s, separator);
                if (hit == s.npos) {
                    add(s);
                    break;
                }
                add(backwards ? s.substr(hit + separator.size()) : s.substr(0, hit));
                s = backwards ? s.substr(0, hit) : s.substr(hit + separator.size());
            }
        }
        if (backwards) {
            std::reverse(v.list->at, v.list->at + v.list->size);
        }
        return v;
    }

    // map, select, reject, selectattr, rejectattr
    Value pick(FunctionId f, const Value& v, const Args& args) {
        const List in = *sequence(truth(v) ? v : Value{}).list;
        const Value out = make_list(arena_);
        const bool by_attribute = f == f_selectattr || f == f_rejectattr;
        const Value* key = f == f_map ? args.named.find("attribute") : by_attribute && args.size > 0 ? &args.at[0] : nullptr;
        const uint32_t used = by_attribute ? 1 : 0;
        const bool has_name = args.size > used;
        const std::string_view name = has_name ? args.at[used].str() : std::string_view();
        Args rest = args;
        rest.at += std::min(used + 1, args.size);
        rest.size -= std::min(used + 1, args.size);
        if ((f == f_map && key == nullptr && !has_name) || (by_attribute && key == nullptr)) {
            fail("missing argument of a filter");
        }
        for (uint32_t i = 0; i < in.size; ++i) {
            tick();
            Value item = in.at[i];
            if (key != nullptr) {
                item = path(item, *key);
            }
            if (f == f_map) {
                if (key == nullptr) {
                    item = filter(name, item, rest);
                } else if (item.is(Type::Undefined)) {
                    item = args.get(UINT32_MAX, "default");
                }
                push(arena_, *out.list, item);
            } else if ((has_name ? test(name, item, rest) : truth(item)) == (f == f_select || f == f_selectattr)) {
                push(arena_, *out.list, in.at[i]);
            }
        }
        return out;
    }

    // An attribute given as text: a name, a number, or several joined by dots.
    Value path(Value v, const Value& key) {
        if (!key.is(Type::String)) {
            return index(v, key);
        }
        std::string_view s = key.str();
        while (!s.empty()) {
            const std::string_view part = s.substr(0, s.find('.'));
            const bool digits = part.size() < 10 && !part.empty() && part.find_first_not_of("0123456789") == part.npos;
            v = index(v, digits ? Value::integer(std::strtoll(std::string(part).c_str(), nullptr, 10)) : Value::string(part));
            s.remove_prefix(std::min(s.size(), part.size() + 1));
        }
        return v;
    }

    // sort, dictsort, unique, min, max
    Value ordered(FunctionId f, const Value& v, const Args& args) {
        const bool dict = f == f_dictsort;
        if (dict && !v.is(Type::Dict)) {
            fail("dictsort needs a dict");
        }
        const List in = dict ? *v.list : *sequence(v).list;
        const uint32_t stride = dict ? 2 : 1;
        const uint32_t n = in.size / stride;
        const bool fold = !truth(args.get(dict ? 0 : 1, "case_sensitive"));
        const bool by_value = dict && args.get(1, "by").str() == "value";
        const bool backwards = truth(args.get(dict ? 2 : 0, "reverse"));
        const Value* key = args.named.find("attribute");
        Value* keys = arena_.array<Value>(n);
        for (uint32_t i = 0; i < n; ++i) {
            const Value& item = in.at[i * stride + (by_value ? 1 : 0)];
            new (&keys[i]) Value(key != nullptr ? path(item, *key) : item);
        }
        const Value out = make_list(arena_);
        if (f == f_unique) {
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t k = 0;
                while (k < i && !(equal(keys[k], keys[i]) ||
                                  (fold && keys[k].is(Type::String) && keys[i].is(Type::String) && compare(keys[k], keys[i], true) == 0))) {
                    ++k;
                }
                if (k == i) {
                    push(arena_, *out.list, in.at[i]);
                }
            }
            return out;
        }
        size_t cost = n;
        for (uint32_t i = 0; i < n; ++i) {
            cost += keys[i].length / 8;
        }
        tick(cost * 8);
        std::vector<uint32_t> order = sorted_order(keys, n, 1, fold);
        if (f == f_min || f == f_max) {
            return n == 0 ? Value{} : in.at[f == f_min ? order.front() : order.back()];
        }
        if (backwards) { // equal elements keep their order
            std::reverse(order.begin(), order.end());
            for (size_t a = 0; a < order.size();) {
                size_t b = a + 1;
                while (b < order.size() && compare(keys[order[a]], keys[order[b]], fold) == 0) {
                    ++b;
                }
                std::reverse(order.begin() + static_cast<std::ptrdiff_t>(a), order.begin() + static_cast<std::ptrdiff_t>(b));
                a = b;
            }
        }
        for (const uint32_t i : order) {
            push(arena_, *out.list, dict ? pair(in.at[2 * i], in.at[2 * i + 1]) : in.at[i]);
        }
        return out;
    }

    Value pair(const Value& a, const Value& b) {
        const Value v = make_list(arena_);
        push(arena_, *v.list, a);
        push(arena_, *v.list, b);
        return v;
    }

    Value number(FunctionId f, const Value& v, const Args& args) {
        const Value otherwise = args.get(0, "default", f == f_int ? Value::integer(0) : Value::number(0.0));
        double d = v.as_double();
        if (v.is(Type::String)) {
            const std::string s(strip(v.str(), true, true));
            char* end = nullptr;
            d = std::strtod(s.c_str(), &end);
            if (s.empty() || *end != '\0' || s.find_first_of("xXpPnN") != s.npos) {
                return otherwise;
            }
            if (f == f_int && s.size() < 19 && s.find_first_not_of("+-0123456789") == s.npos) {
                return Value::integer(std::strtoll(s.c_str(), nullptr, 10));
            }
        } else if (!v.is_number()) {
            return otherwise;
        }
        if (f == f_float) {
            return Value::number(d);
        }
        if (!v.is(Type::Float) && !v.is(Type::String)) {
            return Value::integer(v.i);
        }
        return std::fabs(d) < 9e18 ? Value::integer(static_cast<int64_t>(d)) : otherwise;
    }

    Value apply(FunctionId f, const Value& v, const Args& args) {
        // Filters turn what they get into text; methods are only called on strings.
        const std::string_view s = f <= f_string ? text(v) : std::string_view();
        tick((f <= f_string ? s : v.str()).size() / 16);
        const auto string = [](std::string_view t) { return Value::string(t); };
        switch (f) {
            case f_trim:
            case f_strip:
            case f_lstrip:
            case f_rstrip: {
                const std::string_view chars = argument(args, 0, "chars");
                tick(s.size() / 16 * (chars.size() / 64));
                return string(strip(s, f != f_rstrip, f != f_lstrip, chars));
            }
            case f_upper:
            case f_lower:
            case f_title:
            case f_capitalize: return change_case(f, s);
            case f_replace:
                return replace(s, argument(args, 0, "old"), argument(args, 1, "new"), whole(args, 2, "count", -1));
            case f_indent: return indent(s, args);
            case f_removeprefix: {
                const std::string_view part = argument(args, 0, "prefix");
                return string(s.substr(s.substr(0, part.size()) == part ? part.size() : 0));
            }
            case f_removesuffix: {
                const std::string_view part = argument(args, 0, "suffix");
                const bool ends = s.size() >= part.size() && s.substr(s.size() - part.size()) == part;
                return string(s.substr(0, s.size() - (ends ? part.size() : 0)));
            }
            case f_startswith:
            case f_endswith: {
                Value parts = args.get(0, "prefix");
                parts = parts.is(Type::List) ? parts : pair(parts, parts);
                for (uint32_t i = 0; i < parts.list->size; ++i) {
                    if (!parts.list->at[i].is(Type::String)) {
                        fail("expected a string as argument");
                    }
                    const std::string_view part = parts.list->at[i].str();
                    tick(1 + std::min(part.size(), s.size()) / 16);
                    if (part.size() <= s.size() && s.substr(f == f_startswith ? 0 : s.size() - part.size(), part.size()) == part) {
                        return Value::boolean(true);
                    }
                }
                return Value::boolean(false);
            }
            case f_find:
            case f_rfind: {
                const std::string_view part = argument(args, 0, "sub");
                const size_t hit = f == f_find ? search(s, part) : search_back(s, part);
                return Value::integer(hit == s.npos ? -1 : characters(s.substr(0, hit)));
            }
            case f_isdigit: return Value::boolean(!s.empty() && s.find_first_not_of("0123456789") == s.npos);
            case f_isalpha:
                return Value::boolean(!s.empty() && std::all_of(s.begin(), s.end(), [](char c) {
                    return ((c | 32) >= 'a' && (c | 32) <= 'z') || static_cast<uint8_t>(c) >= 128;
                }));
            case f_isspace: return Value::boolean(!s.empty() && strip(s, true, false).empty());
            case f_split:
            case f_rsplit:
            case f_splitlines: return split(f, s, args);
            case f_string: return string(s);
            case f_safe: return v;
            case f_int:
            case f_float: return number(f, v, args);
            case f_abs: return v.is_number() && v.as_double() < 0 ? arithmetic('-', Value::integer(0), v) : v;
            case f_length:
            case f_count:
                if (v.is(Type::String)) {
                    tick(v.length / 8);
                    return Value::integer(characters(v.str()));
                }
                return Value::integer(v.is(Type::Dict) ? v.list->size / 2 : sequence(v).list->size);
            case f_list: {
                const Value copy = make_list(arena_);
                return binary("+", sequence(v), copy);
            }
            case f_tojson: {
                JsonStyle style;
                const Value width = args.get(0, "indent", Value::none());
                if (!width.is(Type::None)) {
                    style.indent = static_cast<int>(std::clamp<int64_t>(whole(args, 0, "indent", 0), 0, 100));
                    style.item = ",";
                }
                if (const Value* separators = args.named.find("separators"); separators != nullptr && separators->is(Type::List)) {
                    style.item = index(*separators, Value::integer(0)).str();
                    style.key = index(*separators, Value::integer(1)).str();
                }
                style.ascii = truth(args.get(UINT32_MAX, "ensure_ascii"));
                style.sort = truth(args.get(UINT32_MAX, "sort_keys"));
                return string(write(v, style));
            }
            case f_default:
            case f_d: {
                const bool falsy = truth(args.get(1, "boolean")) && !truth(v);
                return v.is(Type::Undefined) || falsy ? args.get(0, "default_value", string({})) : v;
            }
            case f_first: return index(sequence(v), Value::integer(0));
            case f_last: return index(sequence(v), Value::integer(-1));
            case f_join: {
                const Value list = sequence(v);
                const Value* key = args.find(1, "attribute");
                const std::string_view gap = text(args.get(0, "d"));
                std::string joined;
                for (uint32_t i = 0; i < list.list->size; ++i) {
                    const std::string_view part = text(key != nullptr ? path(list.list->at[i], *key) : list.list->at[i]);
                    append(joined, i != 0 ? gap : std::string_view());
                    append(joined, part);
                }
                return string(arena_.copy(joined));
            }
            case f_reverse: {
                const List list = *sequence(v).list;
                const Value out = make_list(arena_);
                for (uint32_t i = list.size; i > 0; --i) {
                    tick();
                    push(arena_, *out.list, list.at[i - 1]);
                }
                if (v.is(Type::String)) {
                    return apply(f_join, out, {});
                }
                return out;
            }
            case f_sort:
            case f_unique:
            case f_dictsort:
            case f_min:
            case f_max: return ordered(f, v, args);
            case f_map:
            case f_select:
            case f_reject:
            case f_selectattr:
            case f_rejectattr: return pick(f, v, args);
            case f_sum: {
                const List list = *sequence(v).list;
                Value total = args.get(1, "start", Value::integer(0));
                const Value* key = args.find(0, "attribute");
                for (uint32_t i = 0; i < list.size; ++i) {
                    total = binary("+", total, key != nullptr ? path(list.at[i], *key) : list.at[i]);
                }
                return total;
            }
            case f_items:
            case f_keys:
            case f_values: {
                if (!v.is(Type::Dict) && !v.is(Type::Undefined)) {
                    fail({type_name(v), " has no items"});
                }
                const Value out = make_list(arena_);
                for (uint32_t i = 0; v.is(Type::Dict) && i < v.list->size; i += 2) {
                    tick();
                    const Value* entry = &v.list->at[i];
                    push(arena_, *out.list, f == f_items ? pair(entry[0], entry[1]) : entry[f == f_keys ? 0 : 1]);
                }
                return out;
            }
            case f_get: {
                const Value found = index(v, args.get(0, "key"));
                return found.is(Type::Undefined) ? args.get(1, "default", Value::none()) : found;
            }
            case f_append:
                push(arena_, *v.list, args.get(0, "object"));
                return Value::none();
            case f_format: { // with {} only, as templates use it
                std::string t;
                std::string_view rest = v.str();
                for (uint32_t i = 0;; ++i) {
                    const size_t p = rest.find_first_of("{}");
                    append(t, rest.substr(0, p));
                    if (p == rest.npos) {
                        return string(arena_.copy(t));
                    }
                    if (rest.substr(p, 2) != "{}" || i >= args.size) {
                        fail("format() only replaces {}, and needs a value for each");
                    }
                    append(t, text(args.at[i]));
                    rest.remove_prefix(p + 2);
                }
            }
            case f_cycle: return args.size == 0 ? Value{} : args.at[static_cast<const Loop*>(v.p)->index0 % args.size];
            case f_raise_exception: fail({text(args.get(0, "message"))});
            case f_strftime_now: {
                const std::string format(argument(args, 0, "format"));
                const std::time_t now = static_cast<std::time_t>(now_);
                std::tm local{};
                char buf[256];
                if (localtime_r(&now, &local) == nullptr) {
                    fail("no local time");
                }
                return string(arena_.copy({buf, std::strftime(buf, sizeof(buf), format.c_str(), &local)}));
            }
            case f_namespace:
            case f_dict: {
                Value out = make_list(arena_, f == f_dict ? Type::Dict : Type::Namespace);
                for (const Value& from : {args.get(0, "mapping"), args.named}) {
                    for (uint32_t i = 0; from.is(Type::Dict) && i < from.list->size; i += 2) {
                        put(out, from.list->at[i].str(), from.list->at[i + 1]);
                    }
                }
                return out;
            }
            case f_range: {
                const bool one = args.size == 1;
                const int64_t begin = one ? 0 : whole(args, 0, "start", 0);
                const int64_t end = whole(args, one ? 0 : 1, "stop", 0);
                const int64_t step = whole(args, 2, "step", 1);
                if (step == 0) {
                    fail("range with step 0");
                }
                const Value out = make_list(arena_);
                int64_t i = begin;
                while (step > 0 ? i < end : i > end) {
                    tick();
                    push(arena_, *out.list, Value::integer(i));
                    if (__builtin_add_overflow(i, step, &i)) {
                        break;
                    }
                }
                return out;
            }
            default: fail("unknown function");
        }
    }

    static int64_t characters(std::string_view s) {
        int64_t n = 0;
        for (size_t pos = 0; pos < s.size(); ++n) {
            decode(s, pos);
        }
        return n;
    }

    Arena& arena_;
    std::string& out_;
    int64_t now_;
    uint32_t& at_;
    Scope* scope_ = nullptr;
    uint64_t steps_ = 0;
    int depth_ = 0;
};

} // namespace

bool render_template(Arena& arena, std::string_view source, const Value& globals, int64_t now, std::string& out,
                     std::string& err) {
    uint32_t pos = 0;
    try {
        const Nodes body = parse_template(arena, source, pos);
        Interpreter(arena, out, now, pos).run(body, globals);
        return true;
    } catch (const Error& e) {
        const std::string_view before = source.substr(0, pos);
        err = "chat template, line " + std::to_string(1 + std::count(before.begin(), before.end(), '\n')) + ": " + e.message;
        return false;
    }
}

} // namespace eng::text
