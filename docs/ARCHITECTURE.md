# Architecture and technical spec

## Architecture

### Layers
    Bindings   Swift, Kotlin (later Rust, JS)
    C API      include/engine.h
    Runtime    executor, thread pool, sequence state, session loop, sampler, prefix cache, drafter
    Model      GGUF parser, checked loader, architecture table, tokenizer
    Ops        attention, feed-forward, norms, RoPE
    Backend    scalar, NEON, AVX2
    Platform   threads, file mapping, CPU detection, timers

A layer calls only layers below it, with one exception: the code that loads a block sits next to the code that runs it, so
ops use the loader of the model layer, and the state and thread pool of the runtime. Bindings use only the C API.

### Layout
    include/engine.h
    src/api/  src/runtime/  src/model/  src/ops/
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
| Architecture table | Say what a model family does that its file does not | Contain code |
| Ops | Run one kind of mixer or feed-forward block | Know architecture names |
| Executor | Run all layers over a batch, for prefill and decode alike | Allocate while decoding |
| Backend | Kernels | Know about tokens or sessions |
| Sequence state | Keep what each layer remembers; go back, save, restore | Allocate while generating |
| Sampler | Turn logits into a token | Change the KV cache |
| Prefix cache | Save and restore state by token prefix | Restore state from another model or config |
| Drafter | Propose tokens from history | Decide what is accepted |
| Platform | Hide OS differences | Contain model logic |

### How one request flows
1. Load: map the file, find the table row of its architecture, read metadata, and build a list of layers. Every tensor
   passes one check of type and shape, and a tensor that nothing uses is an error.
2. Session: allocate sequence state, scratch memory and thread pool.
3. Tokenize the prompt.
4. Find the longest saved prefix and restore it.
5. Prefill the remaining tokens in batches.
6. Decode: the same forward pass with one token, sampler, callback.
7. Stop on end token, limit, full context or cancel.

### With drafting
The drafter looks for the last few tokens earlier in the history and proposes what followed. The model evaluates the proposals in one batch. Accept while each proposal equals the token the model picks, then roll the KV position back past the rest. v1 allows this with greedy sampling only. Turn it off for the session when acceptance stays low.

### Ownership and threads
- Model: read-only after load, shared by many sessions.
- Session: used by one caller thread at a time.
- `eng_cancel` may be called from any thread (atomic flag).
- Free all sessions before freeing their model.

### Inside a forward pass
All threads run the same code from the embedding to the logits and share out the work of each step: rows of matrices,
heads of attention, or tokens. A step starts when the one before it is complete. Pieces are taken as threads get done,
large ones first, so a slow or busy core takes fewer. Matrices that read the same input form one step, and what follows
row by row (bias, activation, rounding for the next matrix, adding to the residual stream) is done on the spot. An
ordinary layer needs five meeting points. Threads sleep when there is nothing to do for 0.1 ms.

The result does not depend on the number of threads or on how tokens are grouped into batches, down to the last bit.

### The most likely token
With a Q8_0 vocabulary the output matrix is a third or more of all bytes read per token. If only the largest logit matters
(greedy decoding, `Executor::set_best_only`), most of it can stay unread. The backend stores the upper and the lower four
bits of these weights apart. One pass over the upper halves gives each group of eight rows a limit that none of its logits
can exceed; the exact value of the most promising ones then rules out all but a few groups, which are computed in full.
The limit is a proven bound (see `packed_plain.cpp`), not an estimate, so the token is always the one that all logits would
give. The logits left out are -infinity.

### Memory
- Weights: memory-mapped. Repacked weights are extra private memory, so measure both.
- KV cache with F16: `2 x layers x context x kv_heads x head_dim x 2` bytes at most; pages are used as the text grows.
  Layers with a sliding window hold about two windows instead of the whole context.
  Example: 16 layers, 4096 context, 8 KV heads, head_dim 64 = 128 MiB.
- Scratch: one arena sized at session creation.

### Extending
New chip: add a backend folder. New OS: add a platform folder. New transformer: add a row to `src/model/arch.cpp`.
New kind of layer: add a file in `src/ops/` that implements `Mixer` or `Ffn` and its loader (`src/model/layer.h`).

## Technical spec

### GGUF v3 (little-endian)
Header: magic `GGUF`, u32 version, u64 tensor_count, u64 kv_count.
KV entry: string key, u32 type, value. A string is u64 length plus bytes, no terminator.
Value types: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array (u32 element type, u64 count), 10 u64, 11 i64, 12 f64.
Tensor info: string name, u32 n_dims, u64 dims[n_dims], u32 type, u64 offset.
Data starts at the next multiple of `general.alignment` (default 32). Offsets are relative to it. dims[0] is the contiguous (row) length.
Tensor types used: 0 F32, 1 F16, 2 Q4_0, 3 Q4_1, 6 Q5_0, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K.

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
`BackendOps` in `src/backend/backend.h`. For quantized weights, activations are first quantized to 8-bit blocks. A backend
may keep a private, rearranged copy of a weight (`pack`).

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
