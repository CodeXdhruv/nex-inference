#include "engine.h"

#include <arpa/inet.h>
#include <cctype>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

namespace {

int on_token(const char* text, size_t len, void* user) {
    auto* out = static_cast<std::string*>(user);
    if (out) {
        out->append(text, len);
    }
    return 0;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool extract_last_content(const std::string& body, std::string& out) {
    const std::string key = "\"content\"";
    size_t pos = body.rfind(key);
    if (pos == std::string::npos) {
        return false;
    }
    pos += key.size();
    while (pos < body.size() && std::isspace(static_cast<unsigned char>(body[pos]))) {
        ++pos;
    }
    if (pos >= body.size() || body[pos] != ':') {
        return false;
    }
    ++pos;
    while (pos < body.size() && std::isspace(static_cast<unsigned char>(body[pos]))) {
        ++pos;
    }
    if (pos >= body.size() || body[pos] != '"') {
        return false;
    }
    ++pos;

    out.clear();
    while (pos < body.size()) {
        const char c = body[pos++];
        if (c == '"') {
            return true;
        }
        if (c == '\\') {
            if (pos >= body.size()) {
                return false;
            }
            const char esc = body[pos++];
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                default:   out.push_back(esc);  break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

std::string model_display_name(const std::string& path) {
    size_t slash = path.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    const std::string suffix = ".gguf";
    if (base.size() > suffix.size() &&
        base.compare(base.size() - suffix.size(), suffix.size(), suffix) == 0) {
        base.erase(base.size() - suffix.size());
    }
    return base;
}

std::string to_lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

size_t parse_content_length(const std::string& headers) {
    const std::string lower = to_lower(headers);
    const std::string key = "content-length:";
    size_t pos = lower.find(key);
    if (pos == std::string::npos) {
        return 0;
    }
    pos += key.size();
    while (pos < lower.size() && (lower[pos] == ' ' || lower[pos] == '\t')) {
        ++pos;
    }
    return static_cast<size_t>(std::strtoull(lower.c_str() + pos, nullptr, 10));
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > 65536 && header_end == std::string::npos) {
            return false;
        }
    }

    const std::string headers = raw.substr(0, header_end);
    const size_t body_start = header_end + 4;
    const size_t content_length = parse_content_length(headers);

    while (raw.size() - body_start < content_length) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
    }

    const size_t line_end = headers.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? headers : headers.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) {
        return false;
    }
    const size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) {
        return false;
    }
    method = req_line.substr(0, sp1);
    path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    const size_t q = path.find('?');
    if (q != std::string::npos) {
        path.erase(q);
    }
    body = raw.substr(body_start, content_length);
    return true;
}

void send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, 0);
        if (n <= 0) {
            break;
        }
        sent += static_cast<size_t>(n);
    }
}

void send_json(int fd, int status_code, const char* status_text, const std::string& json) {
    std::string resp = "HTTP/1.1 " + std::to_string(status_code) + " " + status_text +
                       "\r\nContent-Type: application/json\r\n"
                       "Content-Length: " + std::to_string(json.size()) +
                       "\r\nConnection: close\r\n\r\n" + json;
    send_all(fd, resp.data(), resp.size());
}

void print_usage(const char* prog) {
    std::fprintf(stderr, "Usage: %s [--port 8080] [--threads 8] [--gpu] <model.gguf>\n", prog);
}

} // namespace

int main(int argc, char** argv) {
    int port = 8080;
    eng_params params = eng_default_params();
    params.n_threads = 8;
    std::string model_path;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            params.n_threads = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--gpu") == 0) {
            params.use_gpu = 1;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (argv[i][0] == '-') {
            std::fprintf(stderr, "Unknown flag: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        } else {
            model_path = argv[i];
        }
    }

    if (model_path.empty() || port <= 0 || port > 65535) {
        print_usage(argv[0]);
        return 1;
    }

    std::signal(SIGPIPE, SIG_IGN);

    eng_model* model = nullptr;
    if (eng_model_load(model_path.c_str(), &model) != ENG_OK) {
        std::fprintf(stderr, "Failed to load %s: %s\n", model_path.c_str(), eng_last_error());
        return 1;
    }

    const std::string model_id = model_display_name(model_path);
    const std::string escaped_model_id = json_escape(model_id);

    const int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd < 0) {
        std::perror("socket");
        eng_model_free(model);
        return 1;
    }

    int opt = 1;
    ::setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(static_cast<uint16_t>(port));

    if (::bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(server_fd);
        eng_model_free(model);
        return 1;
    }

    if (::listen(server_fd, 16) < 0) {
        std::perror("listen");
        ::close(server_fd);
        eng_model_free(model);
        return 1;
    }

    std::printf("nex_server listening on http://0.0.0.0:%d (model=%s, threads=%u, gpu=%u)\n",
                port, model_id.c_str(), params.n_threads, params.use_gpu);
    std::fflush(stdout);

    for (;;) {
        sockaddr_in client_addr{};
        socklen_t client_len = sizeof(client_addr);
        const int client_fd = ::accept(server_fd, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
        if (client_fd < 0) {
            continue;
        }

        std::string method;
        std::string path;
        std::string body;
        if (!read_http_request(client_fd, method, path, body)) {
            send_json(client_fd, 400, "Bad Request", "{\"error\":\"invalid request\"}");
            ::close(client_fd);
            continue;
        }

        if (method == "GET" && path == "/health") {
            send_json(client_fd, 200, "OK", "{\"status\":\"ok\"}");
        } else if (method == "GET" && path == "/v1/models") {
            const std::string resp =
                "{\"object\":\"list\",\"data\":[{\"id\":\"" + escaped_model_id +
                "\",\"object\":\"model\",\"owned_by\":\"nex\"}]}";
            send_json(client_fd, 200, "OK", resp);
        } else if (method == "POST" && path == "/v1/chat/completions") {
            std::string prompt;
            if (!extract_last_content(body, prompt)) {
                send_json(client_fd, 400, "Bad Request",
                          "{\"error\":\"missing \\\"content\\\" field in request body\"}");
                ::close(client_fd);
                continue;
            }

            eng_session* session = nullptr;
            if (eng_session_new(model, &params, &session) != ENG_OK) {
                const std::string err = json_escape(eng_last_error());
                send_json(client_fd, 500, "Internal Server Error",
                          "{\"error\":\"" + err + "\"}");
                ::close(client_fd);
                continue;
            }

            std::string output;
            const eng_status st = eng_generate(session, prompt.c_str(), on_token, &output);
            eng_session_free(session);

            if (st != ENG_OK) {
                const std::string err = json_escape(eng_last_error());
                send_json(client_fd, 500, "Internal Server Error",
                          "{\"error\":\"" + err + "\"}");
                ::close(client_fd);
                continue;
            }

            const std::string resp =
                "{\"object\":\"chat.completion\",\"model\":\"" + escaped_model_id +
                "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                json_escape(output) + "\"},\"finish_reason\":\"stop\"}]}";
            send_json(client_fd, 200, "OK", resp);
        } else {
            send_json(client_fd, 404, "Not Found", "{\"error\":\"not found\"}");
        }

        ::close(client_fd);
    }

    ::close(server_fd);
    eng_model_free(model);
    return 0;
}
