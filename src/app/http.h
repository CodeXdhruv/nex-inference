// The parts of the server that need no socket: HTTP requests, and the JSON of the OpenAI API.
#pragma once

#include "engine.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace eng::app {

struct HttpRequest {
    std::string method;
    std::string path; // without the query
    std::string body;
};

// Takes a request apart while it arrives.
class RequestReader {
public:
    explicit RequestReader(size_t max_body) : max_body_(max_body) {}

    // Returns true when no more input is needed: the request is complete, or status() is not 0.
    bool add(std::string_view data);
    int status() const { return status_; } // HTTP status of the error, or 0
    // Whether the client waits for a "100 Continue" before it sends the body. True only once.
    bool wants_continue();

    HttpRequest request;

private:
    int read_head(std::string_view head);
    int add_chunks(std::string_view data);

    size_t max_body_;
    std::string raw_; // the head until it is complete; then a line between chunks, and what follows the last one
    bool in_body_ = false;
    bool expects_continue_ = false;
    bool chunked_ = false;
    bool last_chunk_ = false;
    bool complete_ = false; // the body in chunks
    size_t length_ = 0; // of the body, or what is left of a chunk and the line break behind it
    int status_ = 0;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

// The body of a request for /v1/chat/completions or /v1/completions.
struct ApiRequest {
    bool chat = true;
    std::vector<ChatMessage> messages; // of a chat
    std::string prompt;                // otherwise
    eng_params params{};               // its `stop` points into `stops`
    std::vector<std::string> stops;
    uint32_t chat_flags = ENG_CHAT_ADD_ASSISTANT;
    bool stream = false;
    bool stream_usage = false;
};

// `defaults` are used for what the request does not mention. Returns false with a message for the client.
bool read_api_request(std::string_view body, bool chat, const eng_params& defaults, ApiRequest& out, std::string& err);

// Writes the answers to one request.
struct ReplyWriter {
    bool chat = true;
    std::string id;
    std::string model;
    int64_t created = 0;

    std::string whole(std::string_view reasoning, std::string_view answer, const char* finish, const eng_stats& s) const;
    // Events of a stream, which ends with "data: [DONE]". The first one of a chat has only the role, the last one
    // only the reason.
    std::string first() const;
    std::string piece(std::string_view reasoning, std::string_view answer) const;
    std::string last(const char* finish) const;
    std::string usage(const eng_stats& s) const;

private:
    std::string head(const char* kind) const;
    std::string event(std::string_view delta, const char* finish) const;
};

std::string models_json(std::string_view name);
std::string error_json(int status, std::string_view message);
// Without `length` the body ends with the connection.
std::string http_head(int status, const char* type, const size_t* length);

} // namespace eng::app
