# Architecture

### Layers
    Programs   nex, nex_server            Bindings   Swift, Kotlin
    C API      include/engine.h
    Text       chat templates, JSON
    Runtime    executor, thread pool, sequence state, session loop, sampler, prefix cache, drafter
    Model      GGUF parser, checked loader, architecture table, tokenizer
    Ops        attention, feed-forward, norms, RoPE
    Backend    scalar, NEON, AVX2
    Platform   threads, file mapping, CPU detection, timers

A layer calls only layers below it, with one exception: the code that loads a block sits next to the code that runs it, so
ops use the loader of the model layer, and the state and thread pool of the runtime. Bindings use only the C API, and so do the
programs, except for the JSON code, `nex list`, `nex info` and `nex bench`.

### Layout
    include/engine.h
    src/api/  src/text/  src/runtime/  src/model/  src/ops/
    src/backend/{scalar,neon,avx2,metal}/
    src/platform/posix/
    src/app/                what nex and nex_server share: finding models, options, the HTTP server
    bindings/{swift,kotlin}/
    tools/  tests/  docs/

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
| Chat template | Turn messages into a prompt, with the template of the file | Reach anything but its input; run without limits |
| Prefix cache | Save and restore state by token prefix | Restore state from another model or config |
| Drafter | Propose tokens from history | Decide what is accepted |
| Platform | Hide OS differences | Contain model logic |

### How one request flows
1. Load: map the file, find the table row of its architecture, read metadata, and build a list of layers. Every tensor
   passes one check of type and shape, and a tensor that nothing uses is an error.
2. Session: allocate sequence state, scratch memory and thread pool.
3. Chat: render the messages with the template of the file. Then tokenize the prompt.
4. Find the longest saved prefix and restore it.
5. Prefill the remaining tokens in batches.
6. Decode: the same forward pass with one token, sampler, callback.
7. Stop on end token, limit, full context or cancel.

### With drafting
The drafter looks for the last few tokens earlier in the history and proposes what followed. The model evaluates
the proposals in one batch. They are accepted while each one equals the token that is picked anyway, so the text is the same as
without drafting, and the state is rolled back past the rest. With `ENG_DRAFT_AUTO` it is done only while it pays off: the session measures
what a batch costs and how often proposals are right.

### Earlier texts
A new prompt goes on from the live state as far as both texts are the same. The states of other conversations are kept in the prefix cache
(`cache_mb`), so changing between them does not start again. Keys and values can be cut at any token. The state of a
convolution or a gated delta net cannot, so for such models a copy is kept at the end of the last message, where the next prompt will differ.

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
The output matrix is 20 to 40 % of all bytes read per token in the models tried here. If it is in Q8_0 or Q6_K and only the largest
logit matters (greedy decoding, `Executor::set_best_only`), the lower bits of most weights can stay unread. The backend stores
the upper four bits of these weights apart from the rest. One pass over the upper bits gives each group of eight rows a limit
that none of its logits can exceed; the exact value of the most promising ones then rules out all but a few groups, which are
computed in full. The limit is a proven bound (see `packed_plain.cpp`), not an estimate, so the token is always the one that
all logits would give. The logits left out are -infinity. Where several tokens are checked at once, as with a draft, Q6_K
is multiplied in full, because that is faster.

### Memory
- Weights: memory-mapped. Repacked weights are private memory; the pages of the file they came from are given back. Only as many are
  repacked as fit into the free memory.
- KV cache with F16: `2 x layers x context x kv_heads x head_dim x 2` bytes at most; pages are used as the text grows.
  Layers with a sliding window hold about two windows instead of the whole context.
  Example: 16 layers, 4096 context, 8 KV heads, head_dim 64 = 128 MiB.
- Scratch: one arena sized at session creation.

### Extending
New chip: add a backend folder. New OS: add a platform folder. New transformer: add a row to `src/model/arch.cpp`.
New kind of layer: add a file in `src/ops/` that implements `Mixer` or `Ffn` and its loader (`src/model/layer.h`).

### Chat templates
`src/text/` has an interpreter for the part of Jinja that templates use: `if`, `for`, `set`, `macro`, `namespace`, filters, tests, slices,
and the methods of strings and lists. `tests/test_jinja.cpp` compares it with what Python prints. A template comes with the model file, so it is
not trusted: nesting, steps, memory and output are limited, and it sees nothing but the messages and the clock.

Some templates refuse system messages, or lose them without a word, or want content in parts. `chat_prompt` notices this and tries again with
the messages rewritten: the system message goes in front of the next one of the user. If the tokenizer adds BOS, the one of the template is
left out.

If there is no template or it cannot be used at all, the format of the family is used, and `eng_last_error` says so. `kFormats` in
`src/text/chat.cpp` has a row for each: the marks it is known by, which are tokens of the vocabulary or words of the template, and the parts
of a small template. What a vocabulary does not tell is how a family changed without new tokens: Qwen 3.5 gets the format of its small models,
which reason only on request, Gemma 4 that of its small ones, which have no empty reasoning in front of the answer, and DeepSeek V2.5 that
of V2, whose small models people can run.

An answer goes into the history with its reasoning in `<think>` tags. The template gets it as `reasoning_content` and decides
whether the model should see it again.

### Server
Every connection has a thread (64 at most) with time limits for reading and writing. It parses the request, renders the prompt and
puts a job in a queue. One thread owns the only session and takes the jobs in order, so the prefix cache serves all conversations. The text goes into
the job, and the connection sends it at the speed of its client: a slow client holds up nobody. While it waits, the connection looks five times a second whether
the client has hung up, and then takes the job back or cancels it. A client that has closed only its sending side looks the same until something is
sent to it, so it gets a `100 Continue` first, which every HTTP/1.1 client skips: one that is gone refuses it.

When all places are taken, the connection that has waited longest without a complete request is closed for a new one. There is no limit per
address, because many clients may share one behind a proxy. Whoever sends 64 real requests at once still keeps others out until they are answered.

## Technical spec

### GGUF v2 and v3 (little-endian)
Header: magic `GGUF`, u32 version, u64 tensor_count, u64 kv_count.
KV entry: string key, u32 type, value. A string is u64 length plus bytes, no terminator.
Value types: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array (u32 element type, u64 count), 10 u64, 11 i64, 12 f64.
Tensor info: string name, u32 n_dims, u64 dims[n_dims], u32 type, u64 offset.
Data starts at the next multiple of `general.alignment` (default 32). Offsets are relative to it. dims[0] is the contiguous (row) length.
Tensor types used: 0 F32, 1 F16, 2 Q4_0, 3 Q4_1, 6 Q5_0, 7 Q5_1, 8 Q8_0, 10 Q2_K, 11 Q3_K, 12 Q4_K, 13 Q5_K, 14 Q6_K, 20 IQ4_NL, 23 IQ4_XS,
30 BF16, 39 MXFP4.

Check every length, count, offset and multiplication against file size and overflow.

### Metadata needed
`general.architecture`, then `<arch>.` plus: block_count, context_length, embedding_length, feed_forward_length, attention.head_count, attention.head_count_kv, attention.layer_norm_rms_epsilon, rope.freq_base, rope.dimension_count.
Tokenizer: `tokenizer.ggml.` model (`gpt2` = byte-level BPE, `gemma4` = BPE on UTF-8, `llama` = SentencePiece), pre, tokens, scores, token_type,
merges, bos_token_id, eos_token_id and the ids of other special tokens.
The rules for splitting text differ per `pre` value. `tokenizer.chat_template` is the Jinja source, `general.sampling.*` suggests settings.

### Quantization
| Type | Block | Value |
|---|---|---|
| Q4_0, Q4_1 | 32 weights: f16 scale (+ f16 min) + 16 bytes | scale x (q - 8), scale x q + min |
| Q5_0, Q5_1 | the same with a fifth bit for each weight | scale x (q - 16), scale x q + min |
| Q8_0 | 32 weights: f16 scale + 32 int8 | scale x q |
| IQ4_NL | like Q4_0 | scale x table[q] |
| MXFP4 | 32 weights: 8-bit exponent e + 16 bytes | 2^(e - 128) x table[q] |
| IQ4_XS | 256 weights: 8 blocks with a 6-bit scale each, in units of an f16 | scale x table[q] |
| Q2_K, Q3_K | 256 weights: 16 parts with a scale of 4 or 6 bits each, Q2_K also with a min | scale x q - min, scale x (q - 4) |
| Q4_K, Q5_K | 256 weights: 8 parts with a scale and a min of 6 bits each | scale x q - min |
| Q6_K | 256 weights: 16 parts with an 8-bit scale each | scale x (q - 32) |

In blocks of 32 weights, byte j holds weight j in the low nibble and weight j+16 in the high nibble. The structs in `backend/backend.h` say
where the rest is, `backend/quant.cpp` converts each type to float.

The AVX2 backend copies quantized weights when a model is loaded, eight rows interleaved (`backend/avx2/packed_plain.cpp` for blocks of 32,
`packed_k.cpp` for 256). The copy replaces the pages of the file and is at most 6 % larger. MXFP4 and IQ4 stay 4-bit codes there: a byte
shuffle looks up what they stand for, and the values go through the kernels of Q4_0 and Q8_0. Where a copy would not fit into memory,
small pieces of it are made during the product, with the same result.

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

### C API
`include/engine.h` is the description. It only grows: `eng_params` and `eng_stats` start with their size, so a program built against an older header
keeps working. The callback never receives a part of a UTF-8 character, but a model can generate bytes that are no UTF-8 at all. Returning
non-zero stops the answer.

### Prefix cache key
The states can be kept in a file between runs (`cache_file`). It is refused as a whole unless its checksum is right and it was made with the
same model file (size and a checksum of 64 of its pages), context size, precision of the KV cache and kernels. Each state belongs to exact token ids. The file
contains what users wrote, so the app chooses where it is and deletes it.

### RoPE scaling
Llama 3.1 and later use scaled RoPE frequencies. If the file has a `rope_freqs.weight` tensor, use it instead of deriving frequencies from `rope.freq_base`.
