#include "engine.h"

#include "model/model.h"
#include "runtime/session.h"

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
            if (p->struct_size != 0 && p->struct_size < sizeof(eng_params)) {
                set_error("invalid eng_params struct_size");
                return ENG_BAD_ARG;
            }
            params = *p;
        }

        auto s = std::make_unique<eng_session>();
        std::string err;
        if (!s->impl.init(&m->impl, params, err)) {
            set_error(err);
            return ENG_BAD_MODEL;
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

void eng_cancel(eng_session* s) {
    if (s != nullptr) {
        s->impl.cancelled.store(true, std::memory_order_relaxed);
    }
}

void eng_session_free(eng_session* s) {
    delete s;
}

void eng_model_free(eng_model* m) {
    delete m;
}

const char* eng_last_error(void) {
    return g_last_error.c_str();
}

} // extern "C"
