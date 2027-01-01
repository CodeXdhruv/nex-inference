#include "app/server.h"

#include "app/http.h"
#include "app/reply.h"
#include "text/value.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <random>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace eng::app {

using text::join;

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto kLookForHangup = std::chrono::milliseconds(200);
constexpr int kLingerMs = 2000;
constexpr char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";

bool wait_for(int fd, short events, Clock::time_point until) {
    for (;;) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - Clock::now()).count();
        pollfd p{fd, events, 0};
        const int n = ::poll(&p, 1, static_cast<int>(std::max<long long>(left, 0)));
        if (n > 0) {
            return true;
        }
        if (n == 0 || errno != EINTR) {
            return false;
        }
    }
}

struct Socket {
    int fd;
    int timeout_ms;
    bool alive = true;
    bool silent = true; // nothing has been sent since the request was complete

    ~Socket() { ::close(fd); }

    void send(std::string_view data) {
        silent = false;
        while (alive && !data.empty()) {
            alive = wait_for(fd, POLLOUT, Clock::now() + std::chrono::milliseconds(timeout_ms));
            const ssize_t n = alive ? ::send(fd, data.data(), data.size(), MSG_DONTWAIT) : 0;
            if (n > 0) {
                data.remove_prefix(static_cast<size_t>(n));
            } else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                alive = false;
            }
        }
    }

    // Whether the client is gone. First it has to have closed its sending side, which shows only behind what it has
    // sent after its request and nobody will read. But it may still wait for the answer: who does not refuses whatever
    // is sent to it, and for that any client takes a 100 Continue before the answer.
    bool hung_up() {
        char rest[4096];
        ssize_t n = 1;
        for (int i = 0; i < 64 && n > 0; ++i) {
            n = ::recv(fd, rest, sizeof(rest), MSG_DONTWAIT);
        }
        if (n != 0) {
            return n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
        }
        if (silent) {
            send(kContinue);
        }
        return ::send(fd, "", 0, MSG_DONTWAIT) < 0;
    }

    void reply(int status, const std::string& json) {
        const size_t size = json.size();
        send(join({http_head(status, "application/json", &size), json}));
    }

    // Closing with unread input would make the system throw away what was just sent.
    void linger() {
        ::shutdown(fd, SHUT_WR);
        const auto until = Clock::now() + std::chrono::milliseconds(std::min(kLingerMs, timeout_ms));
        char buf[16384];
        while (alive && wait_for(fd, POLLIN, until) && ::recv(fd, buf, sizeof(buf), MSG_DONTWAIT) > 0) {
        }
    }
};

// One request on its way through the queue. Lives on the stack of the connection; the lock of the server guards it.
struct Job {
    const ApiRequest& request;
    const std::string& prompt;
    std::string text{}; // generated, but not taken by the connection yet
    bool cancelled = false;
    bool done = false;
    eng_status status = ENG_OK;
    std::string error{};
    eng_stats stats{};
    std::condition_variable changed{};
};

} // namespace

struct Server::Impl {
    Impl(eng_model* m, ServerOptions o) : model(m), options(std::move(o)) {}

    eng_model* model;
    ServerOptions options;
    uint16_t port = 0;

    int listener = -1;
    int wake[2] = {-1, -1}; // a byte ends accept_all()
    std::thread acceptor;
    std::thread worker;

    std::mutex lock;
    std::condition_variable work;     // for the worker
    std::condition_variable finished; // a connection has ended
    std::vector<Job*> queue;
    eng_session* session = nullptr;
    std::vector<int> connections; // their sockets
    std::vector<int> asking;      // those whose request is not complete yet, the oldest first
    uint64_t requests = 0;
    bool stopping = false;

    // The session.

    static int on_text(const char* text, size_t size, void* user) {
        auto& [impl, job] = *static_cast<std::pair<Impl*, Job*>*>(user);
        const std::lock_guard<std::mutex> guard(impl->lock);
        job->text.append(text, size);
        job->changed.notify_one();
        return job->cancelled ? 1 : 0;
    }

    void run(Job& job, std::unique_lock<std::mutex>& guard) {
        eng_params p = job.request.params;
        std::vector<const char*> stops;
        for (const std::string& s : job.request.stops) {
            stops.push_back(s.c_str());
        }
        if (!stops.empty()) {
            p.stop = stops.data();
            p.n_stop = static_cast<uint32_t>(stops.size());
        }
        job.status = session != nullptr ? eng_session_set_params(session, &p) : ENG_UNSUPPORTED;
        if (job.status == ENG_UNSUPPORTED) {
            eng_session_free(session);
            session = nullptr;
            job.status = eng_session_new(model, &p, &session);
        }
        if (job.status == ENG_OK) {
            std::pair<Impl*, Job*> user(this, &job);
            guard.unlock();
            for (;;) {
                job.status = eng_generate(session, job.prompt.c_str(), on_text, &user);
                guard.lock();
                if (job.status != ENG_CANCELLED || job.cancelled) {
                    break;
                }
                guard.unlock(); // eng_cancel came too late for the job before this one
            }
        }
        if (job.status != ENG_OK) {
            job.error = eng_last_error();
        }
        job.stats.struct_size = sizeof(eng_stats);
        if (session == nullptr || eng_session_stats(session, &job.stats) != ENG_OK) {
            job.stats = {};
        }
    }

    void work_all() {
        std::unique_lock<std::mutex> guard(lock);
        for (;;) {
            work.wait(guard, [&] { return stopping || !queue.empty(); });
            if (stopping) {
                return;
            }
            Job& job = *queue.front();
            queue.erase(queue.begin());
            try {
                run(job, guard);
            } catch (const std::exception&) {
                job.status = ENG_NO_MEMORY;
            }
            job.done = true;
            job.changed.notify_one();
        }
    }

    // Puts the job in the queue and gives its text to `take` as it comes. Ends early if the client hangs up.
    template <class F>
    void follow(Socket& socket, Job& job, const F& take) {
        std::unique_lock<std::mutex> guard(lock);
        queue.push_back(&job);
        work.notify_one();
        for (bool done = false; !done;) {
            job.changed.wait_for(guard, kLookForHangup, [&] { return job.done || !job.text.empty(); });
            std::string text;
            text.swap(job.text);
            done = job.done;
            guard.unlock();
            socket.alive = socket.alive && !socket.hung_up();
            try {
                take(text);
            } catch (const std::exception&) {
                socket.alive = false;
            }
            guard.lock();
            if ((socket.alive && !stopping) || job.done || job.cancelled) {
                continue;
            }
            job.cancelled = true;
            const auto waiting = std::find(queue.begin(), queue.end(), &job);
            if (waiting != queue.end()) {
                queue.erase(waiting);
                return;
            }
            eng_cancel(session);
        }
    }

    // The connections.

    static std::string stream_start(const ReplyWriter& writer) {
        return join({http_head(200, "text/event-stream", nullptr), writer.first()});
    }

    void answer(Socket& socket, const HttpRequest& http, bool chat) {
        ApiRequest request;
        std::string err;
        eng_params defaults = options.params;
        if (options.random_seed) {
            defaults.seed = std::random_device{}();
        }
        if (!read_api_request(http.body, chat, defaults, request, err)) {
            return socket.reply(400, error_json(400, err));
        }
        std::string prompt = request.prompt;
        if (chat) {
            std::vector<eng_message> messages;
            for (const ChatMessage& m : request.messages) {
                messages.push_back({m.role.c_str(), m.content.c_str()});
            }
            char* text = nullptr;
            if (eng_chat_format(model, messages.data(), messages.size(), request.chat_flags, &text) != ENG_OK) {
                return socket.reply(400, error_json(400, eng_last_error()));
            }
            prompt = text;
            eng_string_free(text);
        }

        ReplyWriter writer;
        writer.chat = chat;
        writer.model = options.model_name;
        writer.created = static_cast<int64_t>(std::time(nullptr));
        {
            const std::lock_guard<std::mutex> guard(lock);
            writer.id = join({chat ? "chatcmpl-" : "cmpl-", std::to_string(writer.created), "-", std::to_string(++requests)});
        }
        ReplySplitter splitter(chat ? prompt : "");
        bool began = false; // the head of the answer is sent, errors can no longer be reported
        bool any = false;
        const auto pass_on = [&] {
            if (request.stream && socket.alive && !(splitter.reasoning.empty() && splitter.answer.empty())) {
                socket.send(join({began ? "" : stream_start(writer), writer.piece(splitter.reasoning, splitter.answer)}));
                began = true;
                splitter.reasoning.clear();
                splitter.answer.clear();
            }
        };
        Job job{request, prompt};
        follow(socket, job, [&](const std::string& text) {
            any = any || !text.empty();
            if (chat) {
                splitter.add(text);
            } else {
                splitter.answer += text;
            }
            pass_on();
        });
        splitter.finish();
        pass_on();

        const bool cut = job.status == ENG_CONTEXT_FULL && any;
        if (!socket.alive) {
            log(http, "client gone", job.stats);
            return;
        }
        if (job.cancelled || (job.status != ENG_OK && !cut)) {
            const int status = job.cancelled ? 503 : job.status == ENG_CONTEXT_FULL || job.status == ENG_BAD_ARG ? 400 : 500;
            const std::string body = error_json(status, job.cancelled ? "the server is shutting down" : job.error);
            log(http, "failed", job.stats);
            return began ? socket.send(join({"data: ", body, "\n\n"})) : socket.reply(status, body);
        }
        const char* finish = cut || job.stats.finish == ENG_FINISH_LENGTH || job.stats.finish == ENG_FINISH_CONTEXT ? "length" : "stop";
        if (request.stream) {
            socket.send(join({began ? "" : stream_start(writer), writer.last(finish), request.stream_usage ? writer.usage(job.stats) : "",
                              "data: [DONE]\n\n"}));
        } else {
            socket.reply(200, writer.whole(splitter.reasoning, splitter.answer, finish, job.stats));
        }
        log(http, finish, job.stats);
    }

    void log(const HttpRequest& http, const char* what, const eng_stats& s) const {
        if (options.log) {
            std::fprintf(stderr, "%s: %s, %u prompt tokens (%u cached) in %.2f s, %u generated in %.2f s\n", http.path.c_str(), what,
                         s.prompt_tokens, s.cached_tokens, s.prefill_seconds, s.generated_tokens, s.decode_seconds);
        }
    }

    void route(Socket& socket, const HttpRequest& http) {
        const bool get = http.method == "GET";
        const bool post = http.method == "POST";
        const bool chat = http.path == "/v1/chat/completions";
        if (chat || http.path == "/v1/completions") {
            return post ? answer(socket, http, chat) : socket.reply(405, error_json(405, "use POST"));
        }
        if (http.path == "/health") {
            return get ? socket.reply(200, "{\"status\": \"ok\"}") : socket.reply(405, error_json(405, "use GET"));
        }
        if (http.path == "/v1/models") {
            return get ? socket.reply(200, models_json(options.model_name)) : socket.reply(405, error_json(405, "use GET"));
        }
        socket.reply(404, error_json(404, "there is nothing at " + http.path));
    }

    void serve(Socket& socket) {
        const int fd = socket.fd;
        const int on = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on)); // every piece of text goes out at once
        RequestReader reader(options.max_body);
        const auto until = Clock::now() + std::chrono::milliseconds(options.timeout_ms);
        char buf[16384];
        for (bool complete = false; !complete;) {
            const bool ready = wait_for(fd, POLLIN, until);
            const ssize_t n = ready ? ::recv(fd, buf, sizeof(buf), 0) : 0;
            if (!ready) {
                socket.reply(408, error_json(408, "the request took too long to arrive"));
                return socket.linger();
            }
            if (n <= 0) {
                return;
            }
            complete = reader.add({buf, static_cast<size_t>(n)});
            if (!complete && reader.wants_continue()) {
                socket.send(kContinue);
            }
        }
        socket.silent = true;
        forget(fd, false);
        if (reader.status() != 0) {
            const char* why = reader.status() == 411 ? "a Content-Length is needed" : "the request is malformed or too large";
            socket.reply(reader.status(), error_json(reader.status(), why));
        } else {
            route(socket, reader.request);
        }
        socket.linger();
    }

    void connection(int fd) {
        Socket socket{fd, options.timeout_ms}; // stays open until nobody can find it in the list
        try {
            serve(socket);
        } catch (const std::exception&) { // no memory: the connection is closed
        }
        forget(fd, true);
    }

    static void drop(std::vector<int>& list, int fd) {
        if (const auto at = std::find(list.begin(), list.end(), fd); at != list.end()) {
            list.erase(at);
        }
    }

    // `done`: with the whole connection, not only with reading the request.
    void forget(int fd, bool done) {
        const std::lock_guard<std::mutex> guard(lock);
        drop(asking, fd);
        if (done) {
            drop(connections, fd);
            finished.notify_all(); // with the lock: stop() may be the end of this object
        }
    }

    void accept_all() {
        for (;;) {
            pollfd p[2] = {{listener, POLLIN, 0}, {wake[0], POLLIN, 0}};
            if (::poll(p, 2, -1) < 0 && errno != EINTR) {
                return;
            }
            if (p[1].revents != 0) {
                return;
            }
            const int fd = p[0].revents != 0 ? ::accept(listener, nullptr, nullptr) : -1;
            if (fd < 0) {
                if (p[0].revents != 0) { // no more files, for example
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                continue;
            }
            bool taken = false;
            {
                const std::lock_guard<std::mutex> guard(lock);
                taken = connections.size() < options.max_connections;
                if (!taken && !asking.empty()) {
                    // Who has waited longest with the request makes room, so that idle connections keep nobody out.
                    ::shutdown(asking[0], SHUT_RD);
                    asking.erase(asking.begin());
                    taken = connections.size() < 2 * options.max_connections; // until their threads have ended
                }
                if (taken) {
                    connections.push_back(fd);
                    asking.push_back(fd);
                }
            }
            if (taken) {
                try {
                    std::thread([this, fd] { connection(fd); }).detach();
                    continue;
                } catch (const std::exception&) {
                    forget(fd, true);
                }
            }
            Socket socket{fd, 0};
            socket.reply(503, error_json(503, "too many connections"));
            socket.linger();
        }
    }

    bool listen(std::string& err) {
        addrinfo hints{};
        hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* found = nullptr;
        if (const int e = ::getaddrinfo(options.host.c_str(), std::to_string(options.port).c_str(), &hints, &found); e != 0) {
            err = join({options.host, ": ", ::gai_strerror(e)});
            return false;
        }
        const int on = 1;
        listener = ::socket(found->ai_family, SOCK_STREAM, 0);
        sockaddr_storage address{};
        socklen_t size = sizeof(address);
        if (listener < 0 || ::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on)) != 0 ||
            ::bind(listener, found->ai_addr, found->ai_addrlen) != 0 || ::listen(listener, 64) != 0 ||
            ::fcntl(listener, F_SETFL, O_NONBLOCK) != 0 || ::pipe(wake) != 0 ||
            ::getsockname(listener, reinterpret_cast<sockaddr*>(&address), &size) != 0) {
            err = join({"cannot listen on ", options.host, ":", std::to_string(options.port), ": ", std::strerror(errno)});
        }
        ::freeaddrinfo(found);
        port = ntohs(address.ss_family == AF_INET6 ? reinterpret_cast<const sockaddr_in6*>(&address)->sin6_port
                                                   : reinterpret_cast<const sockaddr_in*>(&address)->sin_port);
        return err.empty();
    }

    void stop() {
        {
            std::unique_lock<std::mutex> guard(lock);
            stopping = true;
            work.notify_all();
        }
        if (wake[1] >= 0 && acceptor.joinable()) {
            while (::write(wake[1], "", 1) < 0 && errno == EINTR) {
            }
            acceptor.join();
        }
        {
            std::unique_lock<std::mutex> guard(lock);
            for (const int fd : connections) {
                ::shutdown(fd, SHUT_RDWR); // nobody has to wait for a slow client
            }
            finished.wait(guard, [&] { return connections.empty(); });
        }
        if (worker.joinable()) {
            worker.join();
        }
        for (int* fd : {&listener, &wake[0], &wake[1]}) {
            if (*fd >= 0) {
                ::close(*fd);
                *fd = -1;
            }
        }
        eng_session_free(session);
        session = nullptr;
    }
};

Server::Server(eng_model* model, ServerOptions options) : impl_(new Impl(model, std::move(options))) {}

Server::~Server() {
    stop();
}

bool Server::start(std::string& err) {
    std::signal(SIGPIPE, SIG_IGN);
    if (!impl_->listen(err)) {
        return false;
    }
    // Fails now instead of at the first request if the parameters make no sense.
    if (eng_session_new(impl_->model, &impl_->options.params, &impl_->session) != ENG_OK) {
        err = eng_last_error();
        return false;
    }
    impl_->worker = std::thread([this] { impl_->work_all(); });
    impl_->acceptor = std::thread([this] { impl_->accept_all(); });
    return true;
}

uint16_t Server::port() const {
    return impl_->port;
}

void Server::stop() {
    impl_->stop();
}

} // namespace eng::app
