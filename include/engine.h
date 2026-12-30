#ifndef ENG_ENGINE_H
#define ENG_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct eng_model eng_model;
typedef struct eng_session eng_session;

typedef enum eng_status {
    ENG_OK = 0,
    ENG_BAD_ARG = 1,
    ENG_IO = 2,
    ENG_BAD_MODEL = 3,
    ENG_UNSUPPORTED = 4,
    ENG_NO_MEMORY = 5,
    ENG_CONTEXT_FULL = 6,
    ENG_CANCELLED = 7
} eng_status;

typedef struct eng_params {
    uint32_t struct_size;
    uint32_t n_ctx;
    uint32_t n_threads;
    uint32_t max_tokens;
    float temperature;
    int32_t top_k;
    float top_p;
    uint64_t seed;
    uint32_t draft_max;
    uint32_t use_gpu;   /* 0 = CPU (NEON/AVX2/scalar), 1 = GPU if built with Metal */
    uint32_t kv_type;   /* 0 = F16, 1 = Q8 */
    uint32_t json_mode; /* 0 = off, 1 = enforce valid JSON output */
} eng_params;

/* Return non-zero from the callback to stop generation. */
typedef int (*eng_token_cb)(const char *text, size_t len, void *user);

eng_params eng_default_params(void);

eng_status eng_model_load(const char *path, eng_model **out);
eng_status eng_session_new(eng_model *m, const eng_params *p, eng_session **out);
eng_status eng_generate(eng_session *s, const char *prompt,
                        eng_token_cb cb, void *user);
void       eng_cancel(eng_session *s);
void       eng_session_free(eng_session *s);
void       eng_model_free(eng_model *m);

/* Thread-local error message for the most recent failing call. */
const char *eng_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* ENG_ENGINE_H */
