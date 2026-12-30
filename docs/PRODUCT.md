# Product: scope, rules and decisions

## Product requirements

### Problem
App developers want to run small LLMs on user devices without a large, hard-to-build dependency.

### Users
- Mobile developers (Android, iOS)
- Desktop and embedded developers
- Later: web developers (WASM)

### Product promise
One small library with one C API that loads a model and generates text on common devices, at good speed.

### v1 scope
| ID | Requirement | Accepted when |
|---|---|---|
| F1 | Load GGUF v3 | Bad files return an error, never crash |
| F2 | Byte-level BPE and SentencePiece (`llama`) tokenizer | Token IDs match llama.cpp on the test set |
| F3 | Llama-style, Qwen2.5, and Gemma text models | Passes BUILD.md correctness |
| F4 | F32, Q4_0, Q4_1, Q8_0, Q4_K, Q6_K weights (F32 for debugging) | Same |
| F5 | Greedy, temperature, top-k, top-p, fixed seed | Same seed, build, device and threads give same output |
| F6 | Streaming and cancel | Cancel takes effect before the next token |
| F7 | ARM NEON and x86 AVX2, with scalar fallback | Runs on a CPU without the extensions |
| F8 | Prefix cache | Reused prompt skips prefill, output unchanged |
| F9 | n-gram drafting, off by default | Greedy output matches drafting off (see BUILD.md) |
| F10 | Swift and Kotlin bindings | Sample app generates on a real phone |

### Which models run in v1
SLM (small language model) describes size, not architecture. The engine runs a small model if all of these are true:
- Architecture is Llama-style, Qwen2.5, or Gemma (`general.architecture` is `llama`, `qwen2`, `gemma`, or `gemma2`)
- Tokenizer is byte-level BPE (`gpt2`) or SentencePiece (`llama`), with its pre-tokenizer implemented
- Weights are F32, Q4_0, Q4_1, Q8_0, Q4_K, or Q6_K (including Q4_K_M files)
- It fits in the device's memory

Examples: SmolLM2 (135M, 360M, 1.7B), Qwen2.5 (0.5B, 1.5B, 3B, 7B, 14B), Llama 3.2 (1B, 3B), Llama 3.1 (8B).
Not in v1: Gemma, Phi, Qwen3, LFM2, and SentencePiece models such as TinyLlama.
Adding a family after v1: graph, tokenizer support, tensor names, then correctness tests.

### Targets (goals, not guarantees)
- Stripped CPU library under 2 MB
- Zero third-party runtime dependencies (OS and C/C++ standard libraries only)
- Decode speed at least 80% of llama.cpp (same device, model, threads)
- No memory allocation during generation
- No leaks or sanitizer errors in tests

### Platforms
Order: macOS or Linux (development), Android arm64, iOS arm64, Windows x64.

### Not in v1
GPU, NPU, WASM, training, vision, audio, MoE, hybrid or linear-attention models, SentencePiece tokenizer, chat templates, HTTP server, GUI, model downloading, KV compression, context eviction, thermal governor, JSON grammar.

### After v1, in this order
1. JSON grammar  2. Thermal and memory governor  3. WASM  4. KV compression  5. GPU

## Rules to stay on track

Read this at the start of each session. AI coding assistants must read it too.

### The one question
"Does this help finish the current milestone in BUILD.md?" If not, write it under Parking lot and go back.

### Hard rules
1. One milestone at a time. Do not start the next until "Done when" is true.
2. Correct first, fast second. No SIMD before the scalar path matches the reference.
3. No speed change without a before and after benchmark.
4. No new runtime dependency.
5. No new model, format or platform unless PRODUCT.md is changed first.
6. No abstraction until two real users of it exist (the backend interface is the one exception).
7. Keep the main branch building and passing tests.
8. A bug gets a test before it gets a fix.

### Stuck for more than a day?
1. Reproduce it with the smallest model and prompt.
2. Set threads to 1 and use the scalar backend.
3. Compare tensors layer by layer with llama.cpp. Find the first one that differs.
4. Write down what you tried, then ask for help.

### Common traps
- Rewriting the code layout instead of finishing the forward pass
- Starting GPU work because CPU work got hard
- Adding model families because they are popular
- Tuning kernels without profiling
- Comparing speed with different quantization or thread counts

### Weekly check (15 minutes)
- What did I finish?
- What is blocking the current milestone?
- Did I work on anything outside it?

### Parking lot
(idea, date, why it can wait)

## Decision log

| # | Decision | Why | Revisit when |
|---|---|---|---|
| 1 | C++17 with C ABI | Intrinsics, mobile toolchains, easy bindings | Team is much stronger in Rust |
| 2 | GGUF only | Existing models, no converter to build | A needed model has no GGUF |
| 3 | CPU before GPU | Widest reach, simpler to verify | v1 is released |
| 4 | Llama-style and Qwen2.5 only | Keeps code small | v1 is released |
| 5 | Q4_0, Q4_1, Q8_0, Q4_K, Q6_K | Unlocks medium models (3B-14B) and Q4_K_M GGUF files | Quality tests show a need |
| 6 | Governor and grammar after v1 | Focus is speed and portability | v1 is released |
| 7 | llama.cpp is the reference | Mature, inspectable | Never for v1 |

Reference commit: `llama.cpp` `2fead039fe2fd66454700420662ccb7132ef6f09`.

New entry: number, decision, reason, revisit condition. Do not delete old ones; mark them replaced.
