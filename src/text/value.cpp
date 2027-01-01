#include "text/value.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <utility>

namespace eng::text {

std::string join(std::initializer_list<std::string_view> parts) {
    size_t size = 0;
    for (const std::string_view part : parts) {
        size += part.size();
    }
    std::string s;
    s.reserve(size);
    for (const std::string_view part : parts) {
        s += part;
    }
    return s;
}

void fail(std::initializer_list<std::string_view> parts) {
    throw Error{join(parts)};
}

void fail(const char* message) {
    throw Error{message};
}

struct alignas(16) Arena::Block {
    Block* before;
};

Arena::~Arena() {
    while (blocks_ != nullptr) {
        Block* before = blocks_->before;
        std::free(blocks_);
        blocks_ = before;
    }
}

void* Arena::alloc(size_t bytes) {
    if (bytes > left_) {
        fail("needs too much memory");
    }
    bytes = (bytes + 15) & ~size_t{15};
    if (bytes > room_) {
        const size_t size = std::max<size_t>(bytes, 16384 - sizeof(Block));
        auto* block = static_cast<Block*>(std::malloc(sizeof(Block) + size));
        if (block == nullptr) {
            throw std::bad_alloc();
        }
        block->before = blocks_;
        blocks_ = block;
        next_ = reinterpret_cast<char*>(block + 1);
        room_ = size;
    }
    void* p = next_;
    next_ += bytes;
    room_ -= bytes;
    left_ -= std::min(left_, bytes);
    return p;
}

std::string_view Arena::copy(std::string_view s) {
    if (s.empty()) {
        return {};
    }
    char* p = array<char>(s.size());
    std::memcpy(p, s.data(), s.size());
    return {p, s.size()};
}

Value Value::string(std::string_view s) {
    if (s.size() > UINT32_MAX) {
        fail("string too long");
    }
    Value v = of(Type::String);
    v.s = s.data();
    v.length = static_cast<uint32_t>(s.size());
    return v;
}

const Value* Value::find(std::string_view key) const {
    if (is(Type::Dict) || is(Type::Namespace)) {
        for (uint32_t i = list->size; i >= 2; i -= 2) {
            const Value& k = list->at[i - 2];
            if (k.is(Type::String) && k.str() == key) {
                return &list->at[i - 1];
            }
        }
    }
    return nullptr;
}

Value make_list(Arena& arena, Type type) {
    Value v = Value::of(type);
    v.list = new (arena.array<List>(1)) List{nullptr, 0, 0};
    return v;
}

void push(Arena& arena, List& list, Value v) {
    if (list.size == list.room) {
        const uint32_t room = std::max<uint32_t>(4, list.room * 2);
        if (room < list.room) {
            fail("list too long");
        }
        Value* at = arena.array<Value>(room);
        std::uninitialized_copy_n(list.at, list.size, at);
        list.at = at;
        list.room = room;
    }
    new (&list.at[list.size++]) Value(v);
}

void set(Arena& arena, Value& dict, std::string_view key, Value v) {
    if (const Value* old = dict.find(key); old != nullptr) {
        *const_cast<Value*>(old) = v;
        return;
    }
    push(arena, *dict.list, Value::string(key));
    push(arena, *dict.list, v);
}

int compare(const Value& a, const Value& b, bool fold) {
    if (a.is_number() && b.is_number()) {
        if (a.is(Type::Float) || b.is(Type::Float)) {
            return a.as_double() < b.as_double() ? -1 : a.as_double() > b.as_double() ? 1 : 0;
        }
        return a.i < b.i ? -1 : a.i > b.i ? 1 : 0;
    }
    if (!a.is(Type::String) || !b.is(Type::String)) {
        fail("values cannot be put in order");
    }
    if (!fold) {
        return a.str().compare(b.str());
    }
    const auto lower = [](char c) { return static_cast<uint8_t>(c >= 'A' && c <= 'Z' ? c + 32 : c); };
    for (uint32_t i = 0; i < std::min(a.length, b.length); ++i) {
        if (lower(a.s[i]) != lower(b.s[i])) {
            return lower(a.s[i]) < lower(b.s[i]) ? -1 : 1;
        }
    }
    return a.length < b.length ? -1 : a.length > b.length ? 1 : 0;
}

std::vector<uint32_t> sorted_order(const Value* at, uint32_t n, uint32_t stride, bool fold) {
    std::vector<uint32_t> order(n);
    std::vector<uint32_t> merged(n);
    for (uint32_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    for (size_t run = 1; run < n; run *= 2) {
        for (size_t begin = 0; begin < n; begin += 2 * run) {
            const size_t middle = std::min<size_t>(begin + run, n);
            const size_t end = std::min<size_t>(begin + 2 * run, n);
            size_t a = begin;
            size_t b = middle;
            for (size_t k = begin; k < end; ++k) {
                const bool right = a == middle ||
                    (b < end && compare(at[size_t{order[b]} * stride], at[size_t{order[a]} * stride], fold) < 0);
                merged[k] = order[right ? b++ : a++];
            }
        }
        order.swap(merged);
    }
    return order;
}

uint32_t decode(std::string_view s, size_t& pos, bool* valid) {
    const auto byte = [&](size_t i) { return i < s.size() ? static_cast<uint8_t>(s[i]) : 0u; };
    const uint32_t first = byte(pos);
    const size_t extra = first < 0x80 ? 0 : first >= 0xF0 ? 3 : first >= 0xE0 ? 2 : first >= 0xC2 ? 1 : 4;
    uint32_t c = extra == 0 ? first : first & (0x3Fu >> extra);
    bool ok = first < 0xF5 && extra < 4;
    for (size_t i = 1; ok && i <= extra; ++i) {
        ok = (byte(pos + i) & 0xC0) == 0x80;
        c = c << 6 | (byte(pos + i) & 0x3F);
    }
    constexpr uint32_t least[] = {0, 0x80, 0x800, 0x10000};
    ok = ok && c >= least[extra] && c <= 0x10FFFF && (c < 0xD800 || c > 0xDFFF);
    if (valid != nullptr) {
        *valid = ok;
    }
    pos += ok ? extra + 1 : 1;
    return ok ? c : first;
}

void append_utf8(std::string& out, uint32_t c) {
    if (c < 0x80) {
        out += static_cast<char>(c);
        return;
    }
    const int extra = c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
    out += static_cast<char>((0xFF00u >> (extra + 1) & 0xFF) | c >> (6 * extra));
    for (int i = extra - 1; i >= 0; --i) {
        out += static_cast<char>(0x80 | (c >> (6 * i) & 0x3F));
    }
}

} // namespace eng::text
