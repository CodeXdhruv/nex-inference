#include "app/commands.h"
#include "app/models.h"
#include "app/options.h"
#include "app/server.h"

#include <csignal>
#include <cstdio>

namespace eng::app {

int serve_command(int argc, char** argv, int first) {
    Options o;
    FoundModel found;
    std::string err;
    const bool valid = read_options(argc, argv, first, kServe, o, err);
    if (!valid || (!o.help && o.words.size() == 1 && !resolve_model(o.words[0], found, err))) {
        std::fprintf(stderr, "%s\n", plain(err).c_str());
        return valid ? 1 : 2;
    }
    if (o.help || o.words.size() != 1) {
        std::fprintf(o.help ? stdout : stderr, "usage: %s%s [options] MODEL\n\n%s", argv[0], first > 1 ? " serve" : "", options_help(kServe).c_str());
        return o.help ? 0 : 2;
    }
    // Threads inherit the mask, so the signals wait for sigwait() below.
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);

    eng_model* model = nullptr;
    if (eng_model_load(found.path.c_str(), &model) != ENG_OK) {
        std::fprintf(stderr, "%s: %s\n", plain(found.path).c_str(), plain(eng_last_error()).c_str());
        return 1;
    }
    ServerOptions so;
    so.host = o.host;
    so.port = o.port;
    so.model_name = found.name;
    so.log = o.stats;
    so.random_seed = !o.seeded;
    so.params = eng_model_params(model);
    o.apply(so.params);
    int status = 1;
    {
        Server server(model, so);
        if (server.start(err)) {
            if (!err.empty()) {
                std::fprintf(stderr, "[%s]\n", err.c_str());
            }
            std::fprintf(stderr, "%s is served at http://%s:%u/v1 with %u threads\n", plain(found.name).c_str(), so.host.c_str(), server.port(),
                         so.params.n_threads);
            int signal = 0;
            sigwait(&signals, &signal);
            status = 0;
        } else {
            std::fprintf(stderr, "%s\n", plain(err).c_str());
        }
    }
    eng_model_free(model);
    return status;
}

} // namespace eng::app
