// The server without sockets: requests, limits, and what is written.
#include "app/http.h"
#include "text/json.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace eng::app;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

namespace {

void expect(const std::string& got, const std::string& want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL\n  want: %s\n  got:  %s\n", want.c_str(), got.c_str());
        std::exit(1);
    }
}

// Status of a whole request that arrives in pieces of `size` bytes, or -1 if it is not complete.
int status_of(const std::string& text, size_t size, HttpRequest* out = nullptr) {
    RequestReader r(1000);
    for (size_t i = 0; i < text.size(); i += size) {
        if (r.add(std::string_view(text).substr(i, size))) {
            if (out != nullptr) {
                *out = r.request;
            }
            return r.status();
        }
    }
    return -1;
}

void test_reader() {
    const std::string post = "POST /v1/x?a=b HTTP/1.1\r\nHost: a\r\ncontent-LENGTH:  5 \r\n\r\nhello";
    for (const size_t size : {1, 2, 3, 7, 1000}) {
        HttpRequest r;
        CHECK(status_of(post + "rest", size, &r) == 0);
        CHECK(r.method == "POST" && r.path == "/v1/x" && r.body == "hello");
        CHECK(status_of("GET / HTTP/1.1\r\n\r\n", size, &r) == 0);
        CHECK(r.method == "GET" && r.path == "/" && r.body.empty());
    }
    CHECK(status_of(post.substr(0, post.size() - 1), 4) == -1);
    CHECK(status_of("POST / HTTP/1.1\r\nContent-Length: 1001\r\n\r\n", 9) == 413);
    CHECK(status_of("POST / HTTP/1.1\r\nContent-Length: 99999999999999999999999\r\n\r\n", 9) == 400);
    CHECK(status_of("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n", 9) == 400);
    CHECK(status_of("POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n", 9) == 400);
    CHECK(status_of("POST / HTTP/1.1\r\n\r\n", 9) == 411);
    CHECK(status_of("GET / HTTP/1.1\r\nno colon\r\n\r\n", 9) == 400);
    for (const char* bad : {"\r\n\r\n", "GET\r\n\r\n", "GET /\r\n\r\n", "GET x HTTP/1.1\r\n\r\n", " / HTTP/1.1\r\n\r\n", "GET  HTTP/1.1\r\n\r\n"}) {
        CHECK(status_of(bad, 100) == 400);
    }
    CHECK(status_of("GET / HTTP/1.1\r\nA: " + std::string(100000, 'a'), 4096) == 431);
    CHECK(status_of("GET / HTTP/1.1\r\nA: " + std::string(20000, 'a') + "\r\n\r\n", 100000) == 431);

    RequestReader r(1000);
    CHECK(!r.add("POST / HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 1\r\n\r\n"));
    CHECK(r.wants_continue() && !r.wants_continue());
    CHECK(r.add("x") && r.status() == 0);
}

void test_chunks() {
    const std::string head = "POST / HTTP/1.1\r\nTransfer-Encoding: Chunked\r\n\r\n";
    const std::string sixteen = "0123456789\r\nab\r\n"; // the line breaks are part of it
    for (const size_t size : {1, 2, 3, 7, 1000}) {
        HttpRequest r;
        CHECK(status_of(head + "5\r\nhello\r\n010;a=\"b\"\r\n" + sixteen + "\r\nA\r\n          \r\n0\r\n\r\nmore", size, &r) == 0);
        CHECK(r.method == "POST" && r.body == "hello" + sixteen + std::string(10, ' '));
        CHECK(status_of(head + "0;x\r\nDigest: 1\r\nA: b\r\n\r\n", size, &r) == 0 && r.body.empty());
        for (const char* bad : {"\r\n", "x\r\n", "-1\r\n", "+1\r\n", " 1\r\n", "1 \r\n", "0x1\r\n", "1\n", "1\ra\n", ";\r\n", "1\r\nab\r\n", "2\r\na\r\n\r\n",
                                "1\r\na\n", "1\r\na1\r\n", "123456789\r\n", "ffffffffffffffffffff\r\n", "0\r\na\n"}) {
            CHECK(status_of(head + bad, size) == 400);
        }
        // The limit holds for all chunks together.
        const std::string part = "1f4\r\n" + std::string(500, 'a') + "\r\n";
        CHECK(status_of(head + part + part + "0\r\n\r\n", size, &r) == 0 && r.body.size() == 1000);
        CHECK(status_of(head + part + part + "1\r\n", size) == 413);
        CHECK(status_of(head + "3e9\r\n", size) == 413);
        CHECK(status_of(head + "ffffffff\r\n", size) == 413);
    }
    const std::string whole = head + "1\r\na\r\n0\r\n\r\n";
    for (size_t n = 0; n < whole.size(); ++n) {
        CHECK(status_of(whole.substr(0, n), 5) == -1);
    }
    CHECK(status_of(head + "1;" + std::string(20000, 'a'), 100) == 400);
    CHECK(status_of(head + "0\r\nA: " + std::string(20000, 'a'), 100) == 400);
    for (size_t n = 16370; n < 16390; ++n) { // a line that is too long does not end at a \r either
        CHECK(status_of(head + "1;" + std::string(n, 'a') + "\rXZ\r\n0\r\n\r\n", 20000) == 400);
    }
    // Two lengths, or none that is understood.
    for (const char* fields : {"Transfer-Encoding: chunked\r\nContent-Length: 5", "Content-Length: 5\r\nTransfer-Encoding: chunked",
                               "Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked", "Transfer-Encoding: gzip, chunked", "Transfer-Encoding: gzip",
                               "Transfer-Encoding: chunked, chunked", "Transfer-Encoding:"}) {
        CHECK(status_of("POST / HTTP/1.1\r\n" + std::string(fields) + "\r\n\r\n0\r\n\r\n", 9) == 400);
    }
    RequestReader r(1000);
    CHECK(!r.add("POST / HTTP/1.1\r\nExpect: 100-continue\r\nTransfer-Encoding: chunked\r\n\r\n"));
    CHECK(r.wants_continue() && !r.add("1\r\nx\r\n") && !r.wants_continue() && r.add("0\r\n\r\n") && r.request.body == "x");
}

eng_params defaults() {
    eng_params p = eng_default_params();
    p.max_tokens = UINT32_MAX;
    p.temperature = 0.5f;
    p.seed = 7;
    return p;
}

std::string error_of(const char* body, bool chat = true) {
    ApiRequest r;
    std::string err;
    CHECK(!read_api_request(body, chat, defaults(), r, err));
    return err;
}

void test_requests() {
    ApiRequest r;
    std::string err;
    CHECK(read_api_request(R"({"messages": [{"role": "developer", "content": "Be \u00e9 nice"}, {"role": "user", "content":
        [{"type": "text", "text": "a"}, {"type": "text", "text": "b\u0000c"}]}, {"role": "assistant", "content": "x", "reasoning_content": "why"},
        {"role": "assistant", "content": null}], "max_tokens": 5, "max_completion_tokens": 6, "temperature": 0, "top_p": 0.25, "top_k": 3,
        "min_p": 0.125, "seed": 11, "stop": ["a", "b"], "stream": true, "stream_options": {"include_usage": true}, "user": null, "tools": [],
        "response_format": {"type": "json_object"}, "frequency_penalty": 0, "logprobs": false, "n": 1})", true, defaults(), r, err));
    CHECK(r.messages.size() == 4);
    CHECK(r.messages[0].role == "system" && r.messages[0].content == "Be \xC3\xA9 nice");
    CHECK(r.messages[1].role == "user" && r.messages[1].content == "abc");
    CHECK(r.messages[2].content == "<think>\nwhy\n</think>\n\nx" && r.messages[3].content.empty());
    CHECK(r.params.max_tokens == 6 && r.params.temperature == 0.0f && r.params.top_p == 0.25f && r.params.top_k == 3);
    CHECK(r.params.min_p == 0.125f && r.params.seed == 11 && r.params.json_mode == 2);
    CHECK(r.stops.size() == 2 && r.stops[1] == "b" && r.stream && r.stream_usage);
    CHECK(r.chat_flags == (ENG_CHAT_ADD_ASSISTANT | ENG_CHAT_NO_THINK));

    ApiRequest plain;
    CHECK(read_api_request(R"({"messages": [{"role": "user", "content": "x"}], "stop": "y", "max_tokens": -1,
        "chat_template_kwargs": {"enable_thinking": true}})", true, defaults(), plain, err));
    CHECK(plain.params.max_tokens == UINT32_MAX && plain.params.temperature == 0.5f && plain.params.seed == 7 && !plain.stream);
    CHECK(plain.stops.size() == 1 && plain.chat_flags == (ENG_CHAT_ADD_ASSISTANT | ENG_CHAT_THINK));

    ApiRequest text;
    CHECK(read_api_request(R"({"prompt": ["once"], "max_tokens": 2.0})", false, defaults(), text, err));
    CHECK(text.prompt == "once" && text.params.max_tokens == 2 && !text.chat);

    CHECK(error_of("").find("not valid JSON") != std::string::npos);
    CHECK(error_of("[]").find("object") != std::string::npos);
    CHECK(error_of("{}").find("'messages'") != std::string::npos);
    CHECK(error_of("{}", false).find("'prompt'") != std::string::npos);
    CHECK(error_of(R"({"messages": []})").find("'messages'") != std::string::npos);
    CHECK(error_of(R"({"messages": [{"content": "a"}]})").find("'role'") != std::string::npos);
    CHECK(error_of(R"({"messages": [{"role": "user", "content": 5}]})").find("'content'") != std::string::npos);
    CHECK(error_of(R"({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]})").find("'content'") != std::string::npos);
    constexpr const char* bad[][2] = {
        {"temperature", "-1"}, {"temperature", "\"1\""}, {"temperature", "1e30"}, {"top_p", "1.5"}, {"max_tokens", "1.5"}, {"max_tokens", "1e99"},
        {"max_tokens", "-5"}, {"max_tokens", "0"}, {"top_k", "true"}, {"seed", "1e19"}, {"stream", "1"}, {"n", "2"}, {"logprobs", "true"}, {"logprobs", "3"}, {"stop", "5"},
        {"stop", "[1]"}, {"response_format", "{\"type\": \"json_schema\"}"}, {"tools", "[{}]"}};
    for (const auto& [name, value] : bad) {
        const std::string body = std::string(R"({"messages": [{"role": "user", "content": "x"}], ")") + name + "\": " + value + "}";
        const std::string e = error_of(body.c_str());
        if (e.find(std::string("'") + name + "'") == e.npos) {
            std::fprintf(stderr, "FAIL %s=%s gave %s\n", name, value, e.c_str());
            std::exit(1);
        }
    }
    CHECK(error_of(("{\"messages\": " + std::string(100000, '[')).c_str()).find("deeply") != std::string::npos);
}

// Every event must be one line of valid JSON.
std::string event_json(const std::string& event) {
    CHECK(event.compare(0, 6, "data: ") == 0 && event.compare(event.size() - 2, 2, "\n\n") == 0);
    const std::string json = event.substr(6, event.size() - 8);
    CHECK(json.find('\n') == json.npos);
    eng::text::Arena arena;
    eng::text::Value v;
    std::string err;
    CHECK(eng::text::parse_json(arena, json, v, err));
    return json;
}

void test_writer() {
    ReplyWriter w{true, "id-1", "m\"x", 5};
    const std::string head = R"({"id": "id-1", "object": "chat.completion.chunk", "created": 5, "model": "m\"x", "choices": [)";
    expect(event_json(w.first()), head + R"({"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null}]})");
    expect(event_json(w.piece("", "a\n\"\xC3\xA9")),
           head + R"({"index": 0, "delta": {"content": "a\n\")" "\xC3\xA9" R"("}, "logprobs": null, "finish_reason": null}]})");
    expect(event_json(w.piece("why", "")), head + R"({"index": 0, "delta": {"reasoning_content": "why"}, "logprobs": null, "finish_reason": null}]})");
    expect(event_json(w.last("stop")), head + R"({"index": 0, "delta": {}, "logprobs": null, "finish_reason": "stop"}]})");
    eng_stats s{};
    s.prompt_tokens = 10;
    s.cached_tokens = 4;
    s.generated_tokens = 3;
    const std::string usage = R"("usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "prompt_tokens_details": {"cached_tokens": 4}}})";
    expect(event_json(w.usage(s)), head + "], " + usage);
    expect(w.whole("why", "a", "length", s),
           R"({"id": "id-1", "object": "chat.completion", "created": 5, "model": "m\"x", "choices": [{"index": 0, "message": {"role": "assistant", )"
           R"("reasoning_content": "why", "content": "a"}, "logprobs": null, "finish_reason": "length"}], )" + usage);
    w.chat = false;
    CHECK(w.first().empty());
    CHECK(event_json(w.piece("", "a")).find(R"({"index": 0, "text": "a", "logprobs")") != std::string::npos);
    CHECK(w.whole("", "a", "stop", s).find(R"("object": "text_completion")") != std::string::npos);

    expect(error_json(400, "a\"b"), R"({"error": {"message": "a\"b", "type": "invalid_request_error", "code": 400}})");
    const size_t length = 3;
    expect(http_head(200, "application/json", &length),
           "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 3\r\nConnection: close\r\n\r\n");
    CHECK(http_head(200, "text/event-stream", nullptr).find("Content-Length") == std::string::npos);
}

} // namespace

int main() {
    test_reader();
    test_chunks();
    test_requests();
    test_writer();
    std::printf("HTTP tests passed\n");
    return 0;
}
