#include "engine.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

struct StreamState {
    size_t chunks = 0;
    size_t bytes = 0;
};

int on_token(const char* text, size_t len, void* user) {
    auto* state = static_cast<StreamState*>(user);
    if (state) {
        state->chunks++;
        state->bytes += len;
    }
    std::fwrite(text, 1, len, stdout);
    std::fflush(stdout);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    const char* prompt = nullptr;
    eng_params params = eng_default_params();
    bool show_stats = false;

    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--stats") == 0) {
            show_stats = true;
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            params.n_threads = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--draft") == 0 && i + 1 < argc) {
            params.draft_max = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (pos == 0) {
            model_path = argv[i];
            pos++;
        } else if (pos == 1) {
            prompt = argv[i];
            pos++;
        } else if (pos == 2) {
            char* end = nullptr;
            const unsigned long val = std::strtoul(argv[i], &end, 10);
            if (end == argv[i] || *end != '\0') {
                std::fprintf(stderr, "Invalid max_tokens: %s\n", argv[i]);
                return 1;
            }
            params.max_tokens = static_cast<uint32_t>(val);
            pos++;
        } else {
            std::fprintf(stderr, "Unexpected argument: %s\n", argv[i]);
            return 1;
        }
    }

    if (!model_path || !prompt) {
        std::fprintf(stderr,
                     "Usage: %s [--threads N] [--draft N] [--stats] <model.gguf> <prompt> [max_tokens]\n",
                     argc > 0 ? argv[0] : "eng_cli");
        return 1;
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    eng_model* model = nullptr;
    eng_status st = eng_model_load(model_path, &model);
    const auto t_load1 = std::chrono::steady_clock::now();
    if (st != ENG_OK) {
        std::fprintf(stderr, "Failed to load model: %s\n", eng_last_error());
        return 1;
    }

    eng_session* session = nullptr;
    st = eng_session_new(model, &params, &session);
    if (st != ENG_OK) {
        std::fprintf(stderr, "Failed to create session: %s\n", eng_last_error());
        eng_model_free(model);
        return 1;
    }

    StreamState state{};
    const auto t_gen0 = std::chrono::steady_clock::now();
    st = eng_generate(session, prompt, on_token, &state);
    const auto t_gen1 = std::chrono::steady_clock::now();
    std::fputc('\n', stdout);
    std::fflush(stdout);

    if (st != ENG_OK) {
        std::fprintf(stderr, "Generation failed (%d): %s\n",
                     static_cast<int>(st), eng_last_error());
        eng_session_free(session);
        eng_model_free(model);
        return 1;
    }

    if (show_stats) {
        const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
        const double gen_ms = std::chrono::duration<double, std::milli>(t_gen1 - t_gen0).count();
        const double tok_s = gen_ms > 0.0 ? (static_cast<double>(state.chunks) / (gen_ms / 1000.0)) : 0.0;
        std::fprintf(stderr, "stats: load=%.1f ms, gen=%.1f ms, tokens=%zu, speed=%.2f tok/s\n",
                     load_ms, gen_ms, state.chunks, tok_s);
    }

    eng_session_free(session);
    eng_model_free(model);
    return 0;
}
