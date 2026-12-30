// Minimal JNI bridge for `ai.nex.engine.NexNative` over the `eng` C ABI
// (`include/engine.h`). No C++ exceptions are allowed to escape across JNI.

#include <jni.h>

#include <cstddef>
#include <cstdint>
#include <new>
#include <string>

#include "engine.h"

namespace {

const char *status_field_name(eng_status status) {
    switch (status) {
        case ENG_OK:           return "OK";
        case ENG_BAD_ARG:      return "BAD_ARG";
        case ENG_IO:           return "IO";
        case ENG_BAD_MODEL:    return "BAD_MODEL";
        case ENG_UNSUPPORTED:  return "UNSUPPORTED";
        case ENG_NO_MEMORY:    return "NO_MEMORY";
        case ENG_CONTEXT_FULL: return "CONTEXT_FULL";
        case ENG_CANCELLED:    return "CANCELLED";
        default:               return "BAD_ARG";
    }
}

void throw_runtime_exception(JNIEnv *env, const char *message) {
    if (env->ExceptionCheck()) {
        return;
    }
    jclass cls = env->FindClass("java/lang/RuntimeException");
    if (cls) {
        env->ThrowNew(cls, message ? message : "");
        env->DeleteLocalRef(cls);
    }
}

void throw_nex_exception(JNIEnv *env, eng_status status, const char *message) {
    if (env->ExceptionCheck()) {
        return;
    }
    const char *err = message ? message : eng_last_error();
    if (!err) {
        err = "";
    }

    jclass status_cls = env->FindClass("ai/nex/engine/NexStatus");
    jobject status_obj = nullptr;
    if (status_cls) {
        jfieldID fid = env->GetStaticFieldID(
            status_cls, status_field_name(status), "Lai/nex/engine/NexStatus;");
        if (fid) {
            status_obj = env->GetStaticObjectField(status_cls, fid);
        }
        env->DeleteLocalRef(status_cls);
    }

    if (!status_obj) {
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        throw_runtime_exception(env, err);
        return;
    }

    jclass exc_cls = env->FindClass("ai/nex/engine/NexException");
    jstring jmsg = env->NewStringUTF(err);
    if (exc_cls && jmsg) {
        jmethodID ctor = env->GetMethodID(
            exc_cls, "<init>", "(Lai/nex/engine/NexStatus;Ljava/lang/String;)V");
        if (ctor) {
            jobject exc = env->NewObject(exc_cls, ctor, status_obj, jmsg);
            if (exc) {
                env->Throw(static_cast<jthrowable>(exc));
                env->DeleteLocalRef(exc);
            }
        }
    }

    if (jmsg) {
        env->DeleteLocalRef(jmsg);
    }
    if (exc_cls) {
        env->DeleteLocalRef(exc_cls);
    }
    env->DeleteLocalRef(status_obj);
}

// Returns the largest prefix length that ends on a complete UTF-8 scalar boundary.
size_t valid_utf8_prefix_len(const std::string &bytes) {
    const size_t count = bytes.size();
    size_t i = count;
    size_t cont = 0;
    while (i > 0 && cont < 3 && (static_cast<unsigned char>(bytes[i - 1]) & 0xC0u) == 0x80u) {
        --i;
        ++cont;
    }
    if (i == 0) {
        return count;
    }
    const unsigned char lead = static_cast<unsigned char>(bytes[i - 1]);
    size_t expected = 0;
    if (lead < 0x80u) {
        expected = 1;
    } else if ((lead & 0xE0u) == 0xC0u) {
        expected = 2;
    } else if ((lead & 0xF0u) == 0xE0u) {
        expected = 3;
    } else if ((lead & 0xF8u) == 0xF0u) {
        expected = 4;
    } else {
        return count;
    }
    const size_t available = count - (i - 1);
    return available < expected ? (i - 1) : count;
}

struct StreamCtx {
    JNIEnv *env;
    jobject callback;
    jmethodID on_token;
    std::string pending;
    bool failed;

    bool emit(const std::string &chunk) {
        if (failed || env->ExceptionCheck()) {
            failed = true;
            return false;
        }
        jstring jtext = env->NewStringUTF(chunk.c_str());
        if (!jtext) {
            failed = true;
            return false;
        }
        jboolean keep_going = env->CallBooleanMethod(callback, on_token, jtext);
        env->DeleteLocalRef(jtext);
        if (env->ExceptionCheck()) {
            failed = true;
            return false;
        }
        return keep_going == JNI_TRUE;
    }

    int push(const char *text, size_t len) {
        if (!text || len == 0) {
            return 0;
        }
        try {
            pending.append(text, len);
            const size_t valid_len = valid_utf8_prefix_len(pending);
            if (valid_len == 0) {
                return 0;
            }
            std::string chunk = pending.substr(0, valid_len);
            pending.erase(0, valid_len);
            return emit(chunk) ? 0 : 1;
        } catch (...) {
            failed = true;
            return 1;
        }
    }

    void flush() {
        if (failed || pending.empty() || env->ExceptionCheck()) {
            return;
        }
        try {
            std::string chunk;
            chunk.swap(pending);
            (void)emit(chunk);
        } catch (...) {
            failed = true;
        }
    }
};

int token_callback_trampoline(const char *text, size_t len, void *user) {
    if (!user) {
        return 1;
    }
    auto *ctx = static_cast<StreamCtx *>(user);
    return ctx->push(text, len);
}

bool read_params(JNIEnv *env, jobject params, eng_params *out) {
    *out = eng_default_params();
    if (!params) {
        return true;
    }

    jclass cls = env->GetObjectClass(params);
    if (!cls) {
        return false;
    }

    jfieldID f_n_ctx       = env->GetFieldID(cls, "nCtx", "I");
    jfieldID f_n_threads   = env->GetFieldID(cls, "nThreads", "I");
    jfieldID f_max_tokens  = env->GetFieldID(cls, "maxTokens", "I");
    jfieldID f_temperature = env->GetFieldID(cls, "temperature", "F");
    jfieldID f_top_k       = env->GetFieldID(cls, "topK", "I");
    jfieldID f_top_p       = env->GetFieldID(cls, "topP", "F");
    jfieldID f_seed        = env->GetFieldID(cls, "seed", "J");
    jfieldID f_draft_max   = env->GetFieldID(cls, "draftMax", "I");

    const bool ok = f_n_ctx && f_n_threads && f_max_tokens && f_temperature &&
                    f_top_k && f_top_p && f_seed && f_draft_max;
    if (ok) {
        out->n_ctx       = static_cast<uint32_t>(env->GetIntField(params, f_n_ctx));
        out->n_threads   = static_cast<uint32_t>(env->GetIntField(params, f_n_threads));
        out->max_tokens  = static_cast<uint32_t>(env->GetIntField(params, f_max_tokens));
        out->temperature = static_cast<float>(env->GetFloatField(params, f_temperature));
        out->top_k       = static_cast<int32_t>(env->GetIntField(params, f_top_k));
        out->top_p       = static_cast<float>(env->GetFloatField(params, f_top_p));
        out->seed        = static_cast<uint64_t>(env->GetLongField(params, f_seed));
        out->draft_max   = static_cast<uint32_t>(env->GetIntField(params, f_draft_max));
    }

    env->DeleteLocalRef(cls);
    return ok && !env->ExceptionCheck();
}

} // namespace

extern "C" {

JNIEXPORT jobject JNICALL
Java_ai_nex_engine_NexNative_defaultParams(JNIEnv *env, jobject /*thiz*/) {
    try {
        const eng_params p = eng_default_params();
        jclass cls = env->FindClass("ai/nex/engine/NexParams");
        if (!cls) {
            return nullptr;
        }
        jmethodID ctor = env->GetMethodID(cls, "<init>", "(IIIFIFJI)V");
        jobject obj = nullptr;
        if (ctor) {
            obj = env->NewObject(
                cls,
                ctor,
                static_cast<jint>(p.n_ctx),
                static_cast<jint>(p.n_threads),
                static_cast<jint>(p.max_tokens),
                static_cast<jfloat>(p.temperature),
                static_cast<jint>(p.top_k),
                static_cast<jfloat>(p.top_p),
                static_cast<jlong>(p.seed),
                static_cast<jint>(p.draft_max));
        }
        env->DeleteLocalRef(cls);
        return obj;
    } catch (const std::bad_alloc &) {
        throw_nex_exception(env, ENG_NO_MEMORY, "out of memory");
        return nullptr;
    } catch (...) {
        throw_nex_exception(env, ENG_BAD_ARG, "unexpected native error");
        return nullptr;
    }
}

JNIEXPORT jlong JNICALL
Java_ai_nex_engine_NexNative_modelLoad(JNIEnv *env, jobject /*thiz*/, jstring path) {
    try {
        if (!path) {
            throw_nex_exception(env, ENG_BAD_ARG, "path is null");
            return 0;
        }
        const char *c_path = env->GetStringUTFChars(path, nullptr);
        if (!c_path) {
            return 0;
        }

        eng_model *model = nullptr;
        const eng_status status = eng_model_load(c_path, &model);
        env->ReleaseStringUTFChars(path, c_path);

        if (status != ENG_OK || !model) {
            throw_nex_exception(env, status == ENG_OK ? ENG_BAD_MODEL : status, nullptr);
            return 0;
        }
        return static_cast<jlong>(reinterpret_cast<uintptr_t>(model));
    } catch (const std::bad_alloc &) {
        throw_nex_exception(env, ENG_NO_MEMORY, "out of memory");
        return 0;
    } catch (...) {
        throw_nex_exception(env, ENG_BAD_ARG, "unexpected native error");
        return 0;
    }
}

JNIEXPORT jlong JNICALL
Java_ai_nex_engine_NexNative_sessionNew(
    JNIEnv *env, jobject /*thiz*/, jlong model_handle, jobject params) {
    try {
        if (model_handle == 0) {
            throw_nex_exception(env, ENG_BAD_ARG, "model handle is null");
            return 0;
        }
        auto *model = reinterpret_cast<eng_model *>(static_cast<uintptr_t>(model_handle));

        eng_params c_params{};
        const eng_params *p_ptr = nullptr;
        if (params) {
            if (!read_params(env, params, &c_params)) {
                return 0;
            }
            p_ptr = &c_params;
        }

        eng_session *session = nullptr;
        const eng_status status = eng_session_new(model, p_ptr, &session);
        if (status != ENG_OK || !session) {
            throw_nex_exception(env, status == ENG_OK ? ENG_NO_MEMORY : status, nullptr);
            return 0;
        }
        return static_cast<jlong>(reinterpret_cast<uintptr_t>(session));
    } catch (const std::bad_alloc &) {
        throw_nex_exception(env, ENG_NO_MEMORY, "out of memory");
        return 0;
    } catch (...) {
        throw_nex_exception(env, ENG_BAD_ARG, "unexpected native error");
        return 0;
    }
}

JNIEXPORT jint JNICALL
Java_ai_nex_engine_NexNative_generate(
    JNIEnv *env, jobject /*thiz*/, jlong session_handle, jstring prompt, jobject callback) {
    try {
        if (session_handle == 0 || !prompt || !callback) {
            return static_cast<jint>(ENG_BAD_ARG);
        }
        auto *session = reinterpret_cast<eng_session *>(static_cast<uintptr_t>(session_handle));

        jclass cb_cls = env->GetObjectClass(callback);
        if (!cb_cls) {
            return static_cast<jint>(ENG_BAD_ARG);
        }
        jmethodID on_token = env->GetMethodID(cb_cls, "onToken", "(Ljava/lang/String;)Z");
        env->DeleteLocalRef(cb_cls);
        if (!on_token) {
            return static_cast<jint>(ENG_BAD_ARG);
        }

        const char *c_prompt = env->GetStringUTFChars(prompt, nullptr);
        if (!c_prompt) {
            return static_cast<jint>(ENG_NO_MEMORY);
        }

        StreamCtx ctx{env, callback, on_token, {}, false};
        const eng_status status = eng_generate(session, c_prompt, token_callback_trampoline, &ctx);
        env->ReleaseStringUTFChars(prompt, c_prompt);

        if (status == ENG_OK && !ctx.failed) {
            ctx.flush();
        }
        return static_cast<jint>(status);
    } catch (const std::bad_alloc &) {
        return static_cast<jint>(ENG_NO_MEMORY);
    } catch (...) {
        return static_cast<jint>(ENG_BAD_ARG);
    }
}

JNIEXPORT void JNICALL
Java_ai_nex_engine_NexNative_cancel(JNIEnv * /*env*/, jobject /*thiz*/, jlong session_handle) {
    if (session_handle == 0) {
        return;
    }
    try {
        eng_cancel(reinterpret_cast<eng_session *>(static_cast<uintptr_t>(session_handle)));
    } catch (...) {
    }
}

JNIEXPORT void JNICALL
Java_ai_nex_engine_NexNative_sessionFree(JNIEnv * /*env*/, jobject /*thiz*/, jlong session_handle) {
    if (session_handle == 0) {
        return;
    }
    try {
        eng_session_free(reinterpret_cast<eng_session *>(static_cast<uintptr_t>(session_handle)));
    } catch (...) {
    }
}

JNIEXPORT void JNICALL
Java_ai_nex_engine_NexNative_modelFree(JNIEnv * /*env*/, jobject /*thiz*/, jlong model_handle) {
    if (model_handle == 0) {
        return;
    }
    try {
        eng_model_free(reinterpret_cast<eng_model *>(static_cast<uintptr_t>(model_handle)));
    } catch (...) {
    }
}

JNIEXPORT jstring JNICALL
Java_ai_nex_engine_NexNative_lastError(JNIEnv *env, jobject /*thiz*/) {
    try {
        const char *err = eng_last_error();
        return env->NewStringUTF(err ? err : "");
    } catch (...) {
        return env->NewStringUTF("");
    }
}

} // extern "C"
