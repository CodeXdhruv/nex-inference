// The whole server over a real socket, with a small random model.
#include "app/server.h"
#include "text/json.h"
#include "tiny_model.h"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace eng::app;
using eng::text::Value;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

namespace {

double seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Client {
    int fd;

    explicit Client(uint16_t port) : fd(::socket(AF_INET, SOCK_STREAM, 0)) {
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        a.sin_port = htons(port);
        CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
    }
    ~Client() { ::close(fd); }

    void send(const std::string& s) { CHECK(::send(fd, s.data(), s.size(), 0) == static_cast<ssize_t>(s.size())); }
    std::string rest() {
        std::string s;
        char buf[4096];
        for (ssize_t n = 0; (n = ::recv(fd, buf, sizeof(buf), 0)) > 0;) {
            s.append(buf, static_cast<size_t>(n));
        }
        return s;
    }
};

std::string post(const std::string& path, const std::string& body) {
    return "POST " + path + " HTTP/1.1\r\nHost: x\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
}

std::string ask(uint16_t port, const std::string& request) {
    Client c(port);
    c.send(request);
    return c.rest();
}

int status_of(const std::string& reply) {
    CHECK(reply.compare(0, 9, "HTTP/1.1 ") == 0);
    return std::atoi(reply.c_str() + 9);
}

std::string body_of(const std::string& reply) {
    return reply.substr(reply.find("\r\n\r\n") + 4);
}

std::string chat(const std::string& more) {
    return post("/v1/chat/completions", "{\"messages\": [{\"role\": \"user\", \"content\": \"abc\"}], \"temperature\": 0, " + more + "}");
}

// choices[0].<outer>.<inner>
std::string choice(const std::string& json, const char* outer, const char* inner) {
    eng::text::Arena arena;
    Value v;
    std::string err;
    CHECK(eng::text::parse_json(arena, json, v, err));
    const Value* choices = v.find("choices");
    CHECK(choices != nullptr);
    if (choices->list->size == 0) {
        return "";
    }
    const Value* o = choices->list->at[0].find(outer);
    const Value* i = o != nullptr && inner != nullptr ? o->find(inner) : o;
    return i != nullptr ? std::string(i->str()) : "";
}

void test_answers(uint16_t port) {
    CHECK(body_of(ask(port, "GET /health HTTP/1.1\r\n\r\n")) == "{\"status\": \"ok\"}");
    CHECK(ask(port, "GET /v1/models HTTP/1.1\r\n\r\n").find("\"tiny\"") != std::string::npos);
    CHECK(status_of(ask(port, "GET /nothing HTTP/1.1\r\n\r\n")) == 404);
    CHECK(status_of(ask(port, "GET /v1/chat/completions HTTP/1.1\r\n\r\n")) == 405);
    CHECK(status_of(ask(port, post("/health", ""))) == 405);
    CHECK(status_of(ask(port, post("/v1/chat/completions", "{"))) == 400);
    CHECK(status_of(ask(port, "nonsense\r\n\r\n")) == 400);
    CHECK(status_of(ask(port, "POST /v1/completions HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n")) == 413);
    CHECK(ask(port, "POST /v1/completions HTTP/1.1\r\n\r\n").find("Content-Length is needed") != std::string::npos);

    const std::string whole = ask(port, chat("\"max_tokens\": 30"));
    CHECK(status_of(whole) == 200);
    const std::string text = choice(body_of(whole), "message", "content");
    CHECK(!text.empty());

    const std::string stream = body_of(ask(port, chat("\"max_tokens\": 30, \"stream\": true, \"stream_options\": {\"include_usage\": true}")));
    std::string joined;
    std::string finish;
    size_t events = 0;
    size_t pos = 0;
    for (size_t end = 0; (end = stream.find("\n\n", pos)) != stream.npos; pos = end + 2, ++events) {
        CHECK(stream.compare(pos, 6, "data: ") == 0);
        const std::string event = stream.substr(pos + 6, end - pos - 6);
        if (event == "[DONE]") {
            CHECK(end + 2 == stream.size());
            break;
        }
        joined += choice(event, "delta", "content");
        finish += choice(event, "finish_reason", nullptr);
    }
    CHECK(joined == text && events >= 4 && (finish == "stop" || finish == "length"));
    CHECK(stream.find("\"usage\"") != std::string::npos);

    // Without a seed every answer is another one.
    const auto sampled = [&](const char* more) {
        const std::string body = std::string("{\"prompt\": \"abc\", \"max_tokens\": 30, \"temperature\": 3") + more + "}";
        return choice(body_of(ask(port, post("/v1/completions", body))), "text", nullptr);
    };
    CHECK(sampled("") != sampled("") && sampled(", \"seed\": 5") == sampled(", \"seed\": 5"));

    const std::string plain = ask(port, post("/v1/completions", "{\"prompt\": \"abc\", \"max_tokens\": 5, \"temperature\": 0}"));
    CHECK(status_of(plain) == 200 && !choice(body_of(plain), "text", nullptr).empty());
    const std::string chunks = ask(port, "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
                                         "20\r\n{\"prompt\": \"abc\", \"max_tokens\": \r\n14\r\n5, \"temperature\": 0}\r\n0\r\n\r\n");
    CHECK(choice(body_of(chunks), "text", nullptr) == choice(body_of(plain), "text", nullptr));
}

// A client that has closed its sending side, like nc -N, still gets its answer. Before it may come what asks whether it is there.
void test_half_closed(uint16_t port) {
    const std::string want = choice(body_of(ask(port, chat("\"max_tokens\": 40"))), "message", "content");
    for (const char* stream : {"false", "true"}) {
        for (const bool at_once : {false, true}) {
            Client c(port);
            c.send(chat(std::string("\"max_tokens\": 40, \"stream\": ") + stream));
            if (!at_once) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ::shutdown(c.fd, SHUT_WR);
            std::string reply = c.rest();
            while (status_of(reply) == 100) {
                reply = body_of(reply);
            }
            CHECK(status_of(reply) == 200);
            CHECK(stream[0] == 't' ? reply.find("[DONE]") != std::string::npos : choice(body_of(reply), "message", "content") == want);
        }
    }
}

void test_clients(uint16_t port) {
    // Two that never finish their request, and one that does not read its answer, delay nobody.
    Client silent(port);
    Client slow(port);
    slow.send("POST /v1/chat/completions HTTP/1.1\r\nContent-Le");
    Client deaf(port);
    deaf.send(chat("\"stream\": true"));

    std::vector<std::thread> threads;
    std::atomic<int> good{0};
    const std::string want = choice(body_of(ask(port, chat("\"max_tokens\": 20"))), "message", "content");
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&] { good += choice(body_of(ask(port, chat("\"max_tokens\": 20"))), "message", "content") == want ? 1 : 0; });
    }
    for (std::thread& t : threads) {
        t.join();
    }
    CHECK(good == 8);

    // Clients that go away while they wait or while they are being answered.
    for (int i = 0; i < 5; ++i) {
        Client gone(port);
        gone.send(chat(i % 2 == 0 ? "\"stream\": true" : "\"stream\": false"));
    }
    CHECK(status_of(ask(port, chat("\"max_tokens\": 2"))) == 200);
}

void test_limits(eng_model* model, ServerOptions o) {
    std::string err;
    o.timeout_ms = 300;
    {
        Server server(model, o);
        CHECK(server.start(err));
        Client slow(server.port());
        slow.send("GET / HTT");
        const double t0 = seconds();
        CHECK(status_of(slow.rest()) == 408 && seconds() - t0 < 20.0);
    }
    o.timeout_ms = 60000;
    o.max_connections = 2;
    o.params.n_ctx = 1000000;
    Server server(model, o);
    CHECK(server.start(err) && err.find("2048") == 0); // says that it has less
    {
        Client first(server.port());
        Client second(server.port());
        Client third(server.port());
        CHECK(first.rest().empty()); // the oldest makes room, and only that one
        second.send("GET /health HTTP/1.1\r\n\r\n");
        CHECK(status_of(second.rest()) == 200);
    }
    // Idle connections, and some that are slow to ask, keep nobody out.
    std::vector<std::unique_ptr<Client>> idle;
    for (int i = 0; i < 20; ++i) {
        idle.push_back(std::make_unique<Client>(server.port()));
        idle.back()->send(i % 2 == 0 ? "" : "POST /v1/comp");
        int status = 503; // for a moment, while the threads of the old ones end
        for (int k = 0; k < 1000 && status == 503; ++k) {
            status = status_of(ask(server.port(), chat("\"max_tokens\": 2")));
        }
        CHECK(status == 200);
    }
    CHECK(idle.front()->rest().empty());
    o.port = server.port();
    CHECK(!Server(model, o).start(err) && !err.empty());
}

// With a model that never ends an answer by itself.
void test_endless(ServerOptions o) {
    tiny::File f = tiny::transformer("llama", 2);
    f.u32("llama.context_length", 400000);
    f.str("tokenizer.chat_template", "{{ messages[0].content }}");
    std::vector<uint8_t>& output = f.tensors["output.weight"].data;
    std::fill(output.end() - 2 * tiny::kEmbd * 4, output.end(), uint8_t{0}); // the control tokens
    eng_model* model = nullptr;
    const std::string path = f.write();
    CHECK(eng_model_load(path.c_str(), &model) == ENG_OK);
    ::unlink(path.c_str());
    o.params.n_ctx = 400000;
    Server server(model, o);
    std::string err;
    CHECK(server.start(err));
    {
        // Gone, although something it has sent is still unread.
        Client gone(server.port());
        gone.send(chat("\"stream\": false"));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        gone.send("GET /health HTTP/1.1\r\n\r\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    {
        // Gone, after it was asked to send its body.
        Client gone(server.port());
        const std::string request = chat("\"stream\": false");
        const size_t body = request.find("\r\n\r\n") + 4;
        gone.send(request.substr(0, body - 2) + "Expect: 100-continue\r\n\r\n");
        char answer[25]; // all of it, or closing the connection would say more
        CHECK(::recv(gone.fd, answer, sizeof(answer), MSG_WAITALL) == 25);
        gone.send(request.substr(body));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    {
        // Those that wait for an answer keep their place.
        ServerOptions two = o;
        two.max_connections = 2;
        Server busy(model, two);
        CHECK(busy.start(err));
        Client a(busy.port());
        a.send(chat("\"stream\": true"));
        char c = 0;
        CHECK(::recv(a.fd, &c, 1, 0) == 1); // so it is the one that is being answered
        Client b(busy.port());
        b.send(chat("\"stream\": false"));
        int status = 200; // until the request of b has been read
        for (int i = 0; i < 1000 && status != 503; ++i) {
            status = status_of(ask(busy.port(), "GET /health HTTP/1.1\r\n\r\n"));
        }
        CHECK(status == 503 && ::recv(a.fd, &c, 1, 0) == 1);
    }
    const double t0 = seconds();
    CHECK(status_of(ask(server.port(), chat("\"max_tokens\": 2"))) == 200);
    CHECK(seconds() - t0 < 10.0);
    server.stop();
    eng_model_free(model);
}

} // namespace

int main() {
    const char* temporary = std::getenv("TMPDIR");
    std::string dir = std::string(temporary != nullptr ? temporary : "/tmp") + "/nex_server_test_XXXXXX";
    CHECK(::mkdtemp(&dir[0]) != nullptr && ::setenv("TMPDIR", dir.c_str(), 1) == 0);
    tiny::File f = tiny::transformer("llama", 2);
    f.u32("llama.context_length", 2048);
    f.str("tokenizer.chat_template", "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}[assistant]");
    const std::string path = f.write();
    eng_model* model = nullptr;
    CHECK(eng_model_load(path.c_str(), &model) == ENG_OK);
    ::unlink(path.c_str());

    ServerOptions o;
    o.model_name = "tiny";
    o.params = eng_model_params(model);
    o.params.max_tokens = UINT32_MAX;
    {
        Server server(model, o);
        std::string err;
        CHECK(server.start(err) && server.port() != 0 && err.empty());
        test_answers(server.port());
        test_half_closed(server.port());
        test_clients(server.port());
        // Stopping waits neither for the end of an answer nor for a slow client.
        Client slow(server.port());
        slow.send("POST ");
        Client c(server.port());
        c.send(chat("\"stream\": true"));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const double t0 = seconds();
        server.stop();
        CHECK(seconds() - t0 < 10.0);
    }
    test_limits(model, o);
    test_endless(o);
    ::rmdir(dir.c_str());
    eng_model_free(model);
    std::printf("server tests passed\n");
    return 0;
}
