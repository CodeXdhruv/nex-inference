#include "engine.h"

#include "model/model.h"
#include "runtime/session.h"
#include "text/chat.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <memory>
#include <new>
#include <string>

struct eng_model {
    eng::Model impl;
};

struct eng_session {
    eng::Session impl;
};

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) {
    g_last_error = msg;
}

void set_error(const char* msg) {
    g_last_error = (msg != nullptr) ? msg : "";
}

void clear_error() {
    g_last_error.clear();
}

// Copies as much as the caller knows of; `out` starts with the defaults.
bool read_params(const eng_params& in, eng_params& out) {
    constexpr size_t oldest = offsetof(eng_params, min_p);
    const size_t size = in.struct_size == 0 ? oldest : in.struct_size;
    if (size < oldest || size % alignof(eng_params) != 0) { // no version of the struct ends inside a pointer
        set_error("invalid eng_params struct_size");
        return false;
    }
    std::memcpy(&out, &in, std::min(size, sizeof(eng_params)));
    out.struct_size = sizeof(eng_params);
    return true;
}

} // namespace

extern "C" {

eng_params eng_default_params(void) {
    eng_params p{};
    p.struct_size = sizeof(eng_params);
    p.n_ctx = 0;
    p.n_threads = 1;
    p.max_tokens = 128;
    p.temperature = 0.0f;
    p.top_k = 0;
    p.top_p = 1.0f;
    p.seed = 42;
    p.draft_max = 0;
    p.use_gpu = 0;
    p.kv_type = 0;
    p.json_mode = 0;
    p.min_p = 0.0f;
    p.repeat_penalty = 1.0f;
    p.repeat_last_n = 64;
    p.n_stop = 0;
    p.stop = nullptr;
    p.cache_mb = 128;
    p.cache_file = nullptr;
    return p;
}

eng_status eng_model_load(const char* path, eng_model** out) {
    try {
        clear_error();
        if (path == nullptr || out == nullptr) {
            set_error("path and out must not be null");
            return ENG_BAD_ARG;
        }
        *out = nullptr;

        auto m = std::make_unique<eng_model>();
        std::string err;
        if (!m->impl.load(path, err)) {
            set_error(err);
            return ENG_BAD_MODEL;
        }
        *out = m.release();
        return ENG_OK;
    } catch (const std::bad_alloc&) {
        set_error("out of memory");
        return ENG_NO_MEMORY;
    } catch (const std::exception& e) {
        set_error(e.what());
        return ENG_BAD_MODEL;
    } catch (...) {
        set_error("unknown error");
        return ENG_BAD_MODEL;
    }
}

eng_params eng_model_params(const eng_model* m) {
    eng_params p = eng_default_params();
    if (m != nullptr) {
        const eng::SamplingHints& h = m->impl.sampling;
        p.temperature = h.temperature;
        p.top_k = h.top_k;
        p.top_p = h.top_p;
        p.min_p = h.min_p;
        p.repeat_penalty = h.repeat_penalty;
        p.repeat_last_n = h.repeat_last_n;
    }
    return p;
}

eng_status eng_chat_format(const eng_model* m, const eng_message* messages, size_t n, uint32_t flags, char** out) {
    try {
        clear_error();
        if (m == nullptr || out == nullptr || (messages == nullptr && n != 0)) {
            set_error("model, messages and out must not be null");
            return ENG_BAD_ARG;
        }
        *out = nullptr;
        size_t size = 0;
        for (size_t i = 0; i < n; ++i) {
            if (messages[i].role == nullptr || messages[i].content == nullptr) {
                set_error("role and content of a message must not be null");
                return ENG_BAD_ARG;
            }
            size += std::strlen(messages[i].content);
        }

        eng::text::Arena arena((size_t{64} << 20) + 16 * size);
        const eng::Tokenizer& tokenizer = m->impl.tokenizer;
        const std::string bos = tokenizer.decode_token(tokenizer.bos_id());
        const std::string eos = tokenizer.decode_token(tokenizer.eos_id());
        eng::text::ChatInput in;
        in.source = m->impl.chat_template;
        in.arch = m->impl.arch->name;
        in.vocabulary = &tokenizer;
        in.has_token = [](const void* vocabulary, std::string_view text) {
            return static_cast<const eng::Tokenizer*>(vocabulary)->find(text) != eng::Tokenizer::kNone;
        };
        in.messages = eng::text::make_list(arena);
        for (size_t i = 0; i < n; ++i) {
            push(arena, *in.messages.list, eng::text::make_message(arena, messages[i].role, messages[i].content));
        }
        in.bos = bos;
        in.eos = eos;
        in.adds_bos = tokenizer.add_bos();
        in.add_assistant = (flags & ENG_CHAT_ADD_ASSISTANT) != 0;
        in.think = (flags & ENG_CHAT_THINK) != 0 ? 1 : (flags & ENG_CHAT_NO_THINK) != 0 ? 0 : -1;
        in.now = static_cast<int64_t>(std::time(nullptr));
        std::string prompt;
        std::string err;
        const bool ok = eng::text::chat_prompt(arena, in, prompt, err);
        set_error(err); // may be a warning
        if (!ok) {
            return ENG_UNSUPPORTED;
        }
        *out = static_cast<char*>(std::malloc(prompt.size() + 1));
        if (*out == nullptr) {
            set_error("out of memory");
            return ENG_NO_MEMORY;
        }
        std::memcpy(*out, prompt.c_str(), prompt.size() + 1);
        return ENG_OK;
    } catch (const eng::text::Error& e) {
        set_error(e.message);
        return ENG_UNSUPPORTED;
    } catch (const std::exception&) {
        set_error("out of memory");
        return ENG_NO_MEMORY;
    }
}

void eng_string_free(char* s) {
    std::free(s);
}

eng_status eng_session_new(eng_model* m, const eng_params* p, eng_session** out) {
    try {
        clear_error();
        if (m == nullptr || out == nullptr) {
            set_error("model and out must not be null");
            return ENG_BAD_ARG;
        }
        *out = nullptr;

        eng_params params = eng_default_params();
        if (p != nullptr) {
            if (!read_params(*p, params)) {
                return ENG_BAD_ARG;
            }
        }

        auto s = std::make_unique<eng_session>();
        std::string err;
        if (!s->impl.init(&m->impl, params, err)) {
            set_error(err);
            return ENG_BAD_ARG;
        }
        *out = s.release();
        return ENG_OK;
    } catch (const std::bad_alloc&) {
        set_error("out of memory");
        return ENG_NO_MEMORY;
    } catch (const std::exception& e) {
        set_error(e.what());
        return ENG_BAD_MODEL;
    } catch (...) {
        set_error("unknown error");
        return ENG_BAD_MODEL;
    }
}

eng_status eng_generate(eng_session* s, const char* prompt,
                        eng_token_cb cb, void* user) {
    try {
        clear_error();
        if (s == nullptr || prompt == nullptr) {
            set_error("session and prompt must not be null");
            return ENG_BAD_ARG;
        }

        std::string err;
        const eng_status st = s->impl.generate(prompt, cb, user, err);
        if (st != ENG_OK) {
            set_error(err);
        }
        return st;
    } catch (const std::bad_alloc&) {
        set_error("out of memory");
        return ENG_NO_MEMORY;
    } catch (const std::exception& e) {
        set_error(e.what());
        return ENG_BAD_MODEL;
    } catch (...) {
        set_error("unknown error");
        return ENG_BAD_MODEL;
    }
}

eng_status eng_session_set_params(eng_session* s, const eng_params* p) {
    try {
        clear_error();
        eng_params params = eng_default_params();
        if (s == nullptr || p == nullptr || !read_params(*p, params)) {
            set_error("session and params must be valid");
            return ENG_BAD_ARG;
        }
        std::string err;
        if (!s->impl.set_params(params, err)) {
            set_error(err);
            return ENG_BAD_ARG;
        }
        return ENG_OK;
    } catch (const std::exception&) {
        set_error("out of memory");
        return ENG_NO_MEMORY;
    }
}

eng_status eng_session_stats(const eng_session* s, eng_stats* out) {
    clear_error();
    if (s == nullptr || out == nullptr || out->struct_size < sizeof(eng_stats)) {
        set_error("session and stats must be valid");
        return ENG_BAD_ARG;
    }
    *out = s->impl.stats();
    out->struct_size = sizeof(eng_stats);
    return ENG_OK;
}

void eng_cancel(eng_session* s) {
    if (s != nullptr) {
        s->impl.cancel();
    }
}

void eng_session_free(eng_session* s) {
    if (s != nullptr) {
        try {
            s->impl.save_cache();
        } catch (const std::exception&) { // no memory for it; the old file is still there
        }
    }
    delete s;
}

void eng_model_free(eng_model* m) {
    delete m;
}

const char* eng_last_error(void) {
    return g_last_error.c_str();
}

} // extern "C"
