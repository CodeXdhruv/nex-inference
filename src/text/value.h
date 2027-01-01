// Values of JSON and of chat templates, and the memory they live in.
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

namespace eng::text {

std::string join(std::initializer_list<std::string_view> parts);

// Thrown inside src/text only; every function meant for other parts catches it.
struct Error {
    std::string message;
};
[[noreturn]] void fail(std::initializer_list<std::string_view> parts); // joins them
[[noreturn]] void fail(const char* message);

// Memory that is freed all at once. Whatever is parsed or rendered lives in one, so values can point at each
// other in any way, and `limit` bounds what an untrusted input can use.
class Arena {
public:
    explicit Arena(size_t limit = size_t{64} << 20) : left_(limit) {}
    ~Arena();
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    void* alloc(size_t bytes); // aligned to 16
    template <class T>
    T* array(size_t n) {
        return static_cast<T*>(alloc(n > SIZE_MAX / sizeof(T) ? SIZE_MAX : n * sizeof(T)));
    }
    std::string_view copy(std::string_view s);
    size_t left() const { return left_; }

private:
    struct Block;
    Block* blocks_ = nullptr;
    char* next_ = nullptr;
    size_t room_ = 0;
    size_t left_;
};

enum class Type : uint8_t { Undefined, None, Bool, Int, Float, String, List, Dict, Namespace, Loop, Macro, Function };

struct List;

// Small and copied freely. A string is a view: into the input, or into the arena.
struct Value {
    Type type = Type::Undefined;
    uint32_t length = 0; // of a string
    union {
        int64_t i = 0; // Int, Bool, Function
        double f;
        const char* s;
        List* list; // List; Dict and Namespace: key, value, key, value, ...
        void* p;    // Loop, Macro
    };

    static Value none() { return of(Type::None); }
    static Value boolean(bool b) { Value v = of(Type::Bool); v.i = b ? 1 : 0; return v; }
    static Value integer(int64_t i) { Value v = of(Type::Int); v.i = i; return v; }
    static Value number(double f) { Value v = of(Type::Float); v.f = f; return v; }
    static Value string(std::string_view s);
    static Value of(Type t) { Value v; v.type = t; return v; }

    bool is(Type t) const { return type == t; }
    bool is_number() const { return is(Type::Int) || is(Type::Float) || is(Type::Bool); }
    double as_double() const { return is(Type::Float) ? f : static_cast<double>(i); }
    std::string_view str() const { return is(Type::String) ? std::string_view(s, length) : std::string_view(); }
    // Of a dict; nullptr if the key is missing or this is no dict. The last of several equal keys counts.
    const Value* find(std::string_view key) const;
};

struct List {
    Value* at;
    uint32_t size; // in values: a dict has two per entry
    uint32_t room;
};

Value make_list(Arena& arena, Type type = Type::List); // or Dict, Namespace
void push(Arena& arena, List& list, Value v);
void set(Arena& arena, Value& dict, std::string_view key, Value v);

// Order of numbers or of strings: negative, 0 or positive. `fold` ignores the case of ASCII letters.
int compare(const Value& a, const Value& b, bool fold = false);
// The indices of the n values at[0], at[stride], at[2 * stride], ... in ascending order; equal ones keep theirs.
std::vector<uint32_t> sorted_order(const Value* at, uint32_t n, uint32_t stride, bool fold);

// UTF-8. decode() reads the character at `pos` and moves on; a byte that belongs to none is returned as it is
// with `valid` false.
uint32_t decode(std::string_view s, size_t& pos, bool* valid = nullptr);
void append_utf8(std::string& out, uint32_t c);

} // namespace eng::text
