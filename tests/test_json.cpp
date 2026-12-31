#include "text/json.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace eng::text;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

namespace {

// Reads and writes again; "error" if the text is not JSON.
std::string round_trip(std::string_view json) {
    Arena arena;
    Value v;
    std::string err;
    if (!parse_json(arena, json, v, err)) {
        CHECK(!err.empty());
        return "error";
    }
    std::string out;
    write_json(out, v);
    return out;
}

std::string text_of(std::string_view json) {
    Arena arena;
    Value v;
    std::string err;
    CHECK(parse_json(arena, json, v, err) && v.is(Type::String));
    return std::string(v.str());
}

std::string repeat(const char* s, int n) {
    std::string r;
    for (int i = 0; i < n; ++i) {
        r += s;
    }
    return r;
}

} // namespace

int main() {
    CHECK(round_trip(" { \"a\" : [ 1 , -2.5e1, true, false, null, {}, [] ] , \"b\\n\" : \"x\" } ") ==
          "{\"a\": [1, -25.0, true, false, null, {}, []], \"b\\n\": \"x\"}");
    CHECK(round_trip("0") == "0" && round_trip("-0.5") == "-0.5" && round_trip("1E3") == "1000.0");
    CHECK(round_trip("999999999999999999") == "999999999999999999");
    CHECK(round_trip("99999999999999999999999") == "1e+23");
    CHECK(number_text(0.1) == "0.1" && number_text(1.0 / 3) == "0.3333333333333333" && number_text(1e-7) == "1e-07");

    for (const char* bad : {"", " ", "{", "}", "[1,]", "[1 2]", "{\"a\"}", "{\"a\":}", "{a:1}", "{\"a\":1,}", "01", "1.", ".5", "-", "+1",
                            "1e", "1e999", "tru", "nul", "'a'", "\"a", "\"\\x\"", "\"\\u12g4\"", "\"\\u12\"", "\"a\nb\"", "\"\\", "1 1",
                            "[1]]", "NaN", "\"\x01\""}) {
        CHECK(round_trip(bad) == "error");
    }
    CHECK(round_trip(std::string_view("1\0", 2)) == "error");

    // Escapes, characters beyond the 16 bit range, and what cannot be a character.
    CHECK(text_of(R"("\"\\\/\b\f\n\r\t")") == "\"\\/\b\f\n\r\t");
    CHECK(text_of(R"("\u0041\u00e9\u65E5")") == "A\xC3\xA9\xE6\x97\xA5");
    CHECK(text_of(R"("\ud83d\ude00")") == "\xF0\x9F\x98\x80");
    CHECK(text_of(R"("\ud83d")") == "\xEF\xBF\xBD" && text_of(R"("\ude00x")") == "\xEF\xBF\xBDx");
    CHECK(text_of(R"("\ud83d\u0041")") == "\xEF\xBF\xBD" "A");
    CHECK(text_of("\"a\xFF\xC3\"") == "a\xEF\xBF\xBD\xEF\xBF\xBD");
    CHECK(text_of(R"("a\u0000b")") == std::string("a\0b", 3));

    std::string out;
    write_quoted(out, "\"\\/\n\x01\x7F\xC3\xA9\xF0\x9F\x98\x80\xFF");
    CHECK(out == "\"\\\"\\\\/\\n\\u0001\x7F\xC3\xA9\xF0\x9F\x98\x80\xEF\xBF\xBD\"");
    out.clear();
    write_quoted(out, "\xC3\xA9\xF0\x9F\x98\x80", true);
    CHECK(out == "\"\\u00e9\\ud83d\\ude00\"");

    // Limits.
    CHECK(round_trip(repeat("[", 50) + repeat("]", 50)) != "error");
    CHECK(round_trip(repeat("[", 100000)) == "error" && round_trip(repeat("{\"a\":", 100000)) == "error");
    {
        Arena small(1024);
        Value v;
        std::string err;
        CHECK(!parse_json(small, "[" + repeat("[],", 1000) + "1]", v, err));
    }

    // The last of equal keys counts.
    Arena arena;
    Value v;
    std::string err;
    CHECK(parse_json(arena, R"({"a": 1, "a": 2})", v, err));
    CHECK(v.find("a")->i == 2 && v.find("b") == nullptr);

    std::printf("JSON tests passed\n");
    return 0;
}
