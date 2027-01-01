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

/* Why the last generation ended. */
typedef enum eng_finish {
    ENG_FINISH_NONE = 0,
    ENG_FINISH_STOP = 1,     /* the model ended its answer, or a stop string was found */
    ENG_FINISH_LENGTH = 2,   /* max_tokens */
    ENG_FINISH_CONTEXT = 3,  /* the context is full */
    ENG_FINISH_CANCELLED = 4
} eng_finish;

#define ENG_DRAFT_AUTO 0xFFFFFFFFu

typedef struct eng_params {
    uint32_t struct_size;
    uint32_t n_ctx;
    uint32_t n_threads;
    uint32_t max_tokens; /* 0 = until the context is full */
    float temperature;
    int32_t top_k;
    float top_p;
    uint64_t seed;      /* every eng_generate starts from it: the same call gives the same text */
    uint32_t draft_max; /* tokens guessed ahead at most; 0 = off, ENG_DRAFT_AUTO = when it pays off.
                           The text is the same in any case */
    uint32_t use_gpu;   /* 0 = CPU (NEON/AVX2/scalar), 1 = GPU if built with Metal */
    uint32_t kv_type;   /* 0 = F16, 1 = Q8 */
    uint32_t json_mode; /* 0 = off, 1 = the answer is one valid JSON value, 2 = it is a JSON object. This holds
                           also when it is cut short by max_tokens or the context; stop strings are ignored */

    /* Added later. A caller with a smaller struct_size gets the defaults. */
    float min_p;              /* 0 = off */
    float repeat_penalty;     /* 1 = off */
    uint32_t repeat_last_n;   /* how many tokens the penalty looks back */
    uint32_t n_stop;
    const char *const *stop;  /* n_stop strings that end the answer and are not part of it; copied */
    uint32_t cache_mb;        /* memory for the states of earlier conversations; the current one is free */
    const char *cache_file;   /* keeps these states between runs: read by eng_session_new, written by
                                 eng_session_free; NULL = off; copied */
} eng_params;

typedef struct eng_stats {
    uint32_t struct_size; /* set by the caller */
    uint32_t prompt_tokens;
    uint32_t cached_tokens; /* of the prompt, taken from the prefix cache */
    uint32_t generated_tokens;
    uint32_t drafted_tokens;
    uint32_t accepted_tokens; /* of the drafted ones */
    eng_finish finish;
    double prefill_seconds;
    double decode_seconds;
} eng_stats;

typedef struct eng_message {
    const char *role; /* "system", "user", "assistant" or "tool" */
    const char *content;
} eng_message;

/* Flags of eng_chat_format. Without THINK or NO_THINK the template decides. */
#define ENG_CHAT_ADD_ASSISTANT 1u /* end with the start of an assistant message */
#define ENG_CHAT_THINK 2u
#define ENG_CHAT_NO_THINK 4u

/* Return non-zero from the callback to stop generation. */
typedef int (*eng_token_cb)(const char *text, size_t len, void *user);

eng_params eng_default_params(void);

eng_status eng_model_load(const char *path, eng_model **out);
/* Like eng_default_params, with the sampling settings the model file suggests. */
eng_params eng_model_params(const eng_model *m);
/* Renders a conversation with the chat template of the model. Free the result with eng_string_free.
   An assistant message may start with its reasoning in <think>...</think>; the template decides whether to use it.
   If the file has no template or it fails, the format of the model family is used, which is known for about twenty.
   Then the result is ENG_OK and eng_last_error says what is missing. ENG_UNSUPPORTED if the family is unknown. */
eng_status eng_chat_format(const eng_model *m, const eng_message *messages, size_t n, uint32_t flags,
                           char **out);
void       eng_string_free(char *s);

/* If n_ctx is more than the model allows, or use_gpu has no effect, eng_last_error says so although it is ENG_OK. */
eng_status eng_session_new(eng_model *m, const eng_params *p, eng_session **out);
/* A prompt that starts like an earlier one is continued from there. ENG_OK also if the context got full, see
   eng_session_stats; ENG_CONTEXT_FULL if the prompt alone is too long. The callback may call eng_cancel and
   eng_session_stats; while it runs, the session refuses other calls with ENG_BAD_ARG and must not be freed. */
eng_status eng_generate(eng_session *s, const char *prompt,
                        eng_token_cb cb, void *user);
/* Changes everything except n_ctx, n_threads, use_gpu and kv_type, which must stay the same, and cache_file,
   which is ignored. The cached prompts are kept. */
eng_status eng_session_set_params(eng_session *s, const eng_params *p);
/* About the last eng_generate. */
eng_status eng_session_stats(const eng_session *s, eng_stats *out);
/* Ends the running eng_generate soon, or the next one at once if none is running. It returns ENG_CANCELLED.
   May be called from any thread. */
void       eng_cancel(eng_session *s);
void       eng_session_free(eng_session *s);
void       eng_model_free(eng_model *m);

/* Thread-local error message for the most recent failing call. */
const char *eng_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* ENG_ENGINE_H */
