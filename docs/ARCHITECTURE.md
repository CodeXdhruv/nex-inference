# Architecture and technical spec

## Architecture

### Layers
    Bindings   Swift, Kotlin (later Rust, JS)
    C API      include/engine.h
    Runtime    decode loop, sampler, KV cache, prefix cache, drafter
    Model      GGUF loader, tokenizer, Llama/Qwen graph
    Backend    scalar, NEON, AVX2
    Platform   threads, file mapping, CPU detection, timers

A layer calls only layers below it. Bindings use only the C API.

### Layout
    include/engine.h
    src/api/  src/runtime/  src/model/
    src/backend/{scalar,neon,avx2}/
    src/platform/{posix,windows}/
    bindings/{swift,kotlin}/
    tools/  tests/  bench/  docs/

### What each part does
| Part | Job | Must not |
|---|---|---|
| API | Validate input, own handles, map errors | Let C++ exceptions escape |
| Loader | Parse and check GGUF, memory-map weights | Trust sizes in the file |
| Tokenizer | Text to IDs and back | Depend on the model graph |
| Model | Describe the forward pass | Contain CPU intrinsics |
| Backend | Kernels | Know about tokens or sessions |
| KV cache | Store keys and values, track position | Allocate while generating |
| Sampler | Turn logits into a token | Change the KV cache |
| Prefix cache | Save and restore state by token prefix | Restore state from another model or config |
| Drafter | Propose tokens from history | Decide what is accepted |
| Platform | Hide OS differences | Contain model logic |

### How one request flows
1. Load: map the file, validate, read metadata, bind tensors, pick a backend.
2. Session: allocate KV cache, scratch buffers and thread pool.
3. Tokenize the prompt.
4. Find the longest saved prefix and restore it.
5. Prefill the remaining tokens in batches.
6. Decode: forward pass, logits, sampler, callback, append to KV cache.
7. Stop on end token, limit, full context or cancel.

### With drafting
The drafter looks for the last few tokens earlier in the history and proposes what followed. The model evaluates the proposals in one batch. Accept while each proposal equals the token the model picks, then roll the KV position back past the rest. v1 allows this with greedy sampling only. Turn it off for the session when acceptance stays low.

### Ownership and threads
- Model: read-only after load, shared by many sessions.
- Session: used by one caller thread at a time.
- `eng_cancel` may be called from any thread (atomic flag).
- Free all sessions before freeing their model.

### Memory
- Weights: memory-mapped. Repacked weights are extra private memory, so measure both.
- KV cache with F16: `2 x layers x context x kv_heads x head_dim x 2` bytes.
  Example: 16 layers, 4096 context, 8 KV heads, head_dim 64 = 128 MiB.
- Scratch: one arena sized at session creation.

### Extending
New chip: add a backend folder. New OS: add a platform folder. New model: add a graph in `model/` after updating PRODUCT.md.

## Technical spec

### GGUF v3 (little-endian)
Header: magic `GGUF`, u32 version, u64 tensor_count, u64 kv_count.
KV entry: string key, u32 type, value. A string is u64 length plus bytes, no terminator.
Value types: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array (u32 element type, u64 count), 10 u64, 11 i64, 12 f64.
Tensor info: string name, u32 n_dims, u64 dims[n_dims], u32 type, u64 offset.
Data starts at the next multiple of `general.alignment` (default 32). Offsets are relative to it. dims[0] is the contiguous (row) length.
Tensor types used: 0 F32, 2 Q4_0, 8 Q8_0.

Check every length, count, offset and multiplication against file size and overflow.

### Metadata needed
`general.architecture`, then `<arch>.` plus: block_count, context_length, embedding_length, feed_forward_length, attention.head_count, attention.head_count_kv, attention.layer_norm_rms_epsilon, rope.freq_base, rope.dimension_count.
Tokenizer: `tokenizer.ggml.` model (`gpt2` = byte-level BPE), pre, tokens, token_type, merges, eos_token_id.
The pre-tokenizer splitting rules differ per `pre` value. Implement only those of your test models.

### Quantization
| Type | Block | Value |
|---|---|---|
| Q4_0 | 32 weights: f16 scale + 16 bytes | scale x (q - 8) |
| Q8_0 | 32 weights: f16 scale + 32 int8 | scale x q |

Q4_0 byte j holds weight j in the low nibble and weight j+16 in the high nibble.

### Tensor names
`token_embd.weight`, `output_norm.weight`, `output.weight` (if missing, reuse token_embd).
Per layer `blk.N.`: attn_norm, attn_q, attn_k, attn_v, attn_output, ffn_norm, ffn_gate, ffn_up, ffn_down (`.weight`). Qwen2 also has `.bias` on attn_q, attn_k, attn_v.

### Forward pass
    x = embed(token)
    for each layer:
        h = rms_norm(x)
        q, k, v = Wq h, Wk h, Wv h          (+ bias for Qwen2)
        apply RoPE to q and k
        append k, v to cache
        a = softmax(q k^T / sqrt(head_dim), causal mask) v
        x = x + Wo a
        h = rms_norm(x)
        x = x + Wdown( silu(Wgate h) * Wup h )
    logits = Wout rms_norm(x)

- RMSNorm: x / sqrt(mean(x^2) + eps) x weight
- Grouped attention: each KV head serves head_count / head_count_kv query heads
- RoPE pairing differs. Llama GGUF rotates pairs (2i, 2i+1). Qwen2 rotates (i, i + d/2). Getting this wrong gives fluent-looking or garbage errors, so test both.

### Backend interface
    typedef struct {
        const char *name;
        int  (*supported)(void);
        void (*matmul)(const tensor *w, const void *x, float *out, int row0, int row1);
        void (*attention)(const attn_args *a, int head0, int head1);
        void (*rms_norm)(const float *in, const float *w, float eps, float *out, int n);
    } backend_ops;
For quantized weights, activations are first quantized to 8-bit blocks.

### C API (draft)
    eng_status eng_model_load(const char *path, eng_model **out);
    eng_status eng_session_new(eng_model *m, const eng_params *p, eng_session **out);
    eng_status eng_generate(eng_session *s, const char *prompt,
                            eng_token_cb cb, void *user);
    void       eng_cancel(eng_session *s);
    void       eng_session_free(eng_session *s);
    void       eng_model_free(eng_model *m);
    const char *eng_last_error(void);   /* per thread */

eng_params: struct_size, n_ctx, n_threads, max_tokens, temperature, top_k, top_p, seed, draft_max.
Status: OK, BAD_ARG, IO, BAD_MODEL, UNSUPPORTED, NO_MEMORY, CONTEXT_FULL, CANCELLED.
The callback receives only complete UTF-8. Returning non-zero stops generation.

### Prefix cache key
Model file hash, engine state version, context settings, quantization and the exact token IDs. Any mismatch means recompute. Write to a temp file, then rename. Saved state contains user text, so let the app choose the folder and delete it.

### RoPE scaling
Llama 3.1 and later use scaled RoPE frequencies. If the file has a `rope_freqs.weight` tensor, use it instead of deriving frequencies from `rope.freq_base`.
