# Build: tools, roadmap and testing

## Tools

### Core
| Need | Tool |
|---|---|
| Language | C++17 (C ABI outside) |
| Build | CMake 3.22+ and Ninja |
| Compiler | Clang (main), GCC and MSVC in CI |
| Version control | Git |
| Format and lint | clang-format, clang-tidy |
| CI | GitHub Actions |

### Debug and safety
- AddressSanitizer and UndefinedBehaviorSanitizer on every test run
- ThreadSanitizer for the thread pool
- libFuzzer for the GGUF parser and tokenizer
- lldb or gdb

### Reference
- llama.cpp, pinned to one commit: converting, quantizing, tensor dumps (`llama-eval-callback`), speed baseline
- Python 3.11+ with `gguf` and `numpy` (tools and tests only)

### Profiling
| Platform | Tool |
|---|---|
| Linux | perf |
| Apple | Instruments |
| Android | simpleperf, Perfetto |

### Mobile
Android Studio with NDK (JNI for Kotlin), Xcode (Swift package).

### Test models
- SmolLM2-135M: fast development loop
- Qwen2.5-0.5B-Instruct: second architecture
- A 1B-class Llama: realistic benchmarks

Record each file's source, licence and SHA-256. For Q4_0, quantize with `llama-quantize --pure` so large tensors do not get other quant types.

### Build commands (once CMakeLists.txt exists)
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build --output-on-failure

## Roadmap

Estimates assume one developer who knows C++ and some SIMD. Core (M0-M4): about 2-4 months. M5-M7: about 3-5 more.

### M0 Setup
- [ ] Repo, CMake, CI, empty test
- [ ] Pin llama.cpp, fetch test models
Done when: CI passes on Linux and macOS.

### M1 Loader and tokenizer
- [ ] GGUF parser with bounds checks
- [ ] `tools/inspect` prints metadata and tensors
- [ ] BPE encode and decode
Done when: token IDs match the reference and short fuzz runs find no crash.

### M2 Scalar forward pass
- [ ] F32 first, then Q8_0 and Q4_0
- [ ] Llama graph, then Qwen2.5
Done when: BUILD.md correctness passes.

### M3 Runtime and API
- [ ] KV cache, sampler, streaming, cancel, C API, small CLI
Done when: CLI generates text and no allocation happens during decode.

### M4 Speed
- [ ] Profile first
- [ ] Thread pool, NEON matmul, dotprod and i8mm, AVX2
- [ ] Weight repacking if profiling justifies it
Done when: decode reaches 80% of the reference.

### M5 Mobile
- [ ] Android and iOS builds, Kotlin and Swift bindings, sample apps
Done when: both run on real phones.

### M6 Prefix cache and drafting
Done when: F8 and F9 in PRODUCT.md pass.

### M7 Release v1
- [ ] API docs, licence, size check, benchmarks published with settings
Done when: every PRD requirement passes.

## Testing and benchmarks

### Correctness
1. Unit tests for each kernel: scalar against a float reference, SIMD against scalar (include odd sizes).
2. Tokenizer: English, Hindi, Punjabi, emoji, code, spaces, empty string, special tokens.
3. Logits on fixed prompts against llama.cpp: start with F32. Suggested start: cosine similarity above 0.999. Set quantized limits from measured data and record them.
4. Greedy output: compare 50 tokens. Small float differences can flip close choices, so inspect logits at the first mismatch.
5. Drafting on against off: batched and single-token maths can round differently. Require the same tokens on the scalar backend; investigate any other mismatch.
6. Malformed files: truncated, huge counts, bad offsets.
7. Stress: cancel mid-run, full context, 1000 create and free cycles.

### Benchmarks
Measure: load time, time to first token, prefill tokens/s, decode tokens/s, peak memory, library size.

Method:
- Release build, same model file, prompt, context and threads for both engines
- One warm-up, then 5 runs; report median and range
- Phones: unplugged, same starting temperature, plus one 10-minute run
- Record device, OS, compiler, commit and flags

| Date | Commit | Device | Model | Threads | Prefill | Decode | Peak RAM |
|---|---|---|---|---|---|---|---|
| 2026-12-30 | `838f3c9` | Apple M5 (scalar) | SmolLM2-135M Q8_0 | 1 | — | 13.75 tok/s | — |
| 2026-12-30 | M4 | Apple M5 (NEON) | SmolLM2-135M Q8_0 | 1 | — | 42.68 tok/s | — |
| 2026-12-30 | M4 | Apple M5 (NEON) | SmolLM2-135M Q8_0 | 4 | — | 80.92 tok/s | — |
| 2026-12-30 | M4 | Apple M5 (NEON) | Qwen2.5-0.5B Q8_0 | 4 | — | 19.26 tok/s | — |
| 2026-12-30 | M4 | Apple M5 (`eng_cli` NEON) | SmolLM2-135M Q8_0 | 4 | — | 65.58 tok/s (1020 ms wall) | — |
| 2026-12-30 | ref | Apple M5 (`llama.cpp` CPU) | SmolLM2-135M Q8_0 | auto | — | ~137 tok/s (468 ms wall) | — |
| 2026-12-30 | M4 | Apple M5 (`eng_cli` NEON) | Qwen2.5-0.5B Q8_0 | 4 | — | 25.48 tok/s (2637 ms wall) | — |
| 2026-12-30 | ref | Apple M5 (`llama.cpp` CPU) | Qwen2.5-0.5B Q8_0 | auto | — | ~62.5 tok/s (1023 ms wall) | — |
| 2026-12-30 | M4+ | Apple M5 (`eng_cli` dotprod) | SmolLM2-135M Q8_0 | 1 | — | 100.70 tok/s (636 ms gen) | — |
| 2026-12-30 | M4+ | Apple M5 (`eng_cli` dotprod) | SmolLM2-135M Q8_0 | 4 | — | 110.13 tok/s (621 ms wall) | — |
| 2026-12-30 | M4+ | Apple M5 (`eng_cli` dotprod) | Qwen2.5-0.5B Q8_0 | 4 | — | 43.53 tok/s (1575 ms wall) | — |
| 2026-12-30 | M4+ | Apple M5 (`eng_cli` dotprod) | Qwen2.5-0.5B Q8_0 | 8 | — | 48.91 tok/s (1404 ms wall) | — |
| 2026-12-30 | M4++ | Apple M5 (`eng_cli` spin+fused) | SmolLM2-135M Q8_0 | 8 | — | 143.78 tok/s (477 ms wall) | — |
| 2026-12-30 | ref | Apple M5 (`llama.cpp` CPU) | SmolLM2-135M Q8_0 | auto | — | ~116 tok/s (552 ms wall) | — |
| 2026-12-30 | M4++ | Apple M5 (`eng_cli` spin+fused) | Qwen2.5-0.5B Q4_K_M | 8 | — | 52.40 tok/s (1222 ms gen) | — |
| 2026-12-30 | ref | Apple M5 (`llama.cpp` CPU) | Qwen2.5-0.5B Q4_K_M | auto | — | ~47 tok/s (1373 ms wall) | — |
| 2026-12-30 | 7B | Apple M5 (`eng_cli` spin+fused) | Qwen2.5-Coder-7B Q4_K_M | 8 | — | 3.95 tok/s (16.19 s gen) | — |
| 2026-12-30 | ref | Apple M5 (`llama.cpp` CPU) | Qwen2.5-Coder-7B Q4_K_M | auto | — | 3.63 tok/s (17.64 s wall) | — |

### Merge gate
Tests pass, sanitizers clean, no unexplained slowdown over 5%.
