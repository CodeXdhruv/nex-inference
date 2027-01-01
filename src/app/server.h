// An HTTP server with the chat API of OpenAI, for one model.
#pragma once

#include "engine.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace eng::app {

struct ServerOptions {
    std::string host = "127.0.0.1";
    uint16_t port = 0; // 0: any free one
    std::string model_name;
    eng_params params{}; // for what a request leaves open; pointers must stay valid
    bool random_seed = true; // a new one for every request that has none
    bool log = false;        // one line per answer, to stderr
    size_t max_body = size_t{4} << 20;
    size_t max_connections = 64;
    int timeout_ms = 30000; // for a whole request to arrive, and for a client to take more of the answer
};

// Every connection has a thread, so that a slow client delays nobody. One thread owns the session and
// answers one request after the other, in the order in which they came.
class Server {
public:
    Server(eng_model* model, ServerOptions options);
    ~Server(); // stops

    bool start(std::string& err); // leaves a warning in `err` if an option has no effect
    uint16_t port() const;
    void stop(); // cancels what is running

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace eng::app
