// The shortest useful program on the C API: continues a text. `nex` is the one for daily use.
#include "engine.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int on_text(const char* text, size_t size, void*) {
    std::fwrite(text, 1, size, stdout);
    std::fflush(stdout);
    return 0; // anything else stops the answer
}

} // namespace

int main(int argc, char** argv) {
    const char* words[2] = {};
    int n_words = 0;
    bool stats = false;
    bool ok = true;
    eng_params params = eng_default_params();
    params.max_tokens = UINT32_MAX; // until the model stops or the context is full
    for (int i = 1; i < argc; ++i) {
        const bool more = i + 1 < argc;
        if (std::strcmp(argv[i], "--stats") == 0) {
            stats = true;
        } else if (std::strcmp(argv[i], "--threads") == 0 && more) {
            params.n_threads = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--draft") == 0 && more) {
            params.draft_max = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (n_words < 2 && std::strncmp(argv[i], "--", 2) != 0) {
            words[n_words++] = argv[i];
        } else if (n_words == 2 && std::atoi(argv[i]) > 0) {
            params.max_tokens = static_cast<uint32_t>(std::atoi(argv[i]));
        } else {
            ok = false;
        }
    }
    if (!ok || n_words != 2) {
        std::fprintf(stderr, "usage: %s [--threads N] [--draft N] [--stats] MODEL.gguf TEXT [MAX_TOKENS]\n", argv[0]);
        return 2;
    }

    eng_model* model = nullptr;
    eng_session* session = nullptr;
    eng_status st = eng_model_load(words[0], &model);
    if (st == ENG_OK) {
        st = eng_session_new(model, &params, &session);
    }
    if (st == ENG_OK) {
        st = eng_generate(session, words[1], on_text, nullptr);
        std::putchar('\n');
    }
    if (st != ENG_OK) {
        std::fprintf(stderr, "%s\n", eng_last_error());
    }
    eng_stats s{};
    s.struct_size = sizeof(s);
    if (stats && session != nullptr && eng_session_stats(session, &s) == ENG_OK) {
        std::fprintf(stderr, "prompt: %u tokens in %.3f s, answer: %u tokens in %.3f s\n", s.prompt_tokens, s.prefill_seconds,
                     s.generated_tokens, s.decode_seconds);
    }
    eng_session_free(session);
    eng_model_free(model);
    return st == ENG_OK ? 0 : 1;
}
