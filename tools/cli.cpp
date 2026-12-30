#include "engine.h"

#include <cstdio>
#include <cstdlib>

namespace {

int on_token(const char* text, size_t len, void* /*user*/) {
    std::fwrite(text, 1, len, stdout);
    std::fflush(stdout);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <prompt> [max_tokens]\n",
                     argc > 0 ? argv[0] : "eng_cli");
        return 1;
    }

    const char* model_path = argv[1];
    const char* prompt = argv[2];

    eng_params params = eng_default_params();
    if (argc == 4) {
        char* end = nullptr;
        const unsigned long val = std::strtoul(argv[3], &end, 10);
        if (end == argv[3] || *end != '\0') {
            std::fprintf(stderr, "Invalid max_tokens: %s\n", argv[3]);
            return 1;
        }
        params.max_tokens = static_cast<uint32_t>(val);
    }

    eng_model* model = nullptr;
    eng_status st = eng_model_load(model_path, &model);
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

    st = eng_generate(session, prompt, on_token, nullptr);
    std::fputc('\n', stdout);
    std::fflush(stdout);

    if (st != ENG_OK) {
        std::fprintf(stderr, "Generation failed (%d): %s\n",
                     static_cast<int>(st), eng_last_error());
        eng_session_free(session);
        eng_model_free(model);
        return 1;
    }

    eng_session_free(session);
    eng_model_free(model);
    return 0;
}
