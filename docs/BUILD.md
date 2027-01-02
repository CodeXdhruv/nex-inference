# Building, testing, measuring

## Build

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build
    ctest --test-dir build --output-on-failure

| option | default | |
|---|---|---|
| `ENG_ENABLE_SANITIZERS` | off | AddressSanitizer and UndefinedBehaviorSanitizer |
| `ENG_SMALL` | off | smaller programs through link-time optimization; `libeng.a` can then only be linked by the same compiler |
| `ENG_ENABLE_METAL` | on | the Metal backend, only on Apple systems |

The library is `eng`. The programs are `nex`, `nex_server`, and for work on the engine:

| program | |
|---|---|
| `inspect FILE` | all metadata and tensors of a GGUF file |
| `eng_cli FILE TEXT` | example for the C API |
| `nex_eval FILE IDS` | log-probabilities for given token ids, as JSON |
| `nex_eval FILE --bench` | speed, as JSON |

This version was built and tested with GCC 15 on Linux with an x86-64 processor only, by a script that takes the files and options from
`CMakeLists.txt`. CMake itself, Clang, macOS, ARM processors, Metal, Xcode and the Swift and Kotlin bindings had not been tried
with it when this was written. The CI builds it with CMake on Ubuntu and macOS and runs the tests, so its results say more.

Release builds use `-O2`, but `-Os` for loading, text and the programs, and `-O3` for two files of kernels that need it. The linker drops what a program does
not use.

## Tests

The tests need no model files: they write small models with random weights. Run them with sanitizers before a commit:

    cmake -S . -B build-san -G Ninja -DENG_ENABLE_SANITIZERS=ON

| test | |
|---|---|
| `test_gguf`, `test_model` | loading, also of broken files; the forward pass; rollback |
| `test_arch` | metadata and tensor names as converters write them, above all Ollama's |
| `test_scalar` | kernels against plain C++ |
| `test_moe`, `test_latent_attention`, `test_recurrent` | the kinds of layers that are not plain attention or feed-forward |
| `test_packed`, `test_plain_kernels` | kernels for repacked weights |
| `test_tokenizer`, `test_runtime` | tokenizer; sampler, caches, drafting, JSON grammar |
| `test_session` | whole answers: drafting, earlier texts, stop strings and JSON do not change what they should not |
| `test_json`, `test_jinja`, `test_chat_template` | JSON; the template language against Python's Jinja2; messages to prompts |
| `test_app`, `test_http`, `test_server` | options and model search; requests and replies; the whole server on a socket |

A bug gets a test before it gets a fix.

## Correctness against llama.cpp

Weights are quantized and activations are rounded to 8 bits, so two correct engines differ a little, and so does llama.cpp from itself when it reads
a text in one batch or token by token. Equal text is therefore not the test. Compare log-probabilities at every position of a fixed text:

1. Record the greedy answer of llama.cpp with the likeliest tokens and their log-probabilities at each step.
2. Give the same ids to `nex_eval` and compare. The likeliest token should agree at least 94 % of the time, and where it does not, the two candidates
   should be nearly equal. The mean difference of log-probabilities should be at most 0.15, or what llama.cpp shows against itself.
3. For new model families use `nex_eval --float --kv f32`, which rounds nothing, and small models with random weights.

If something is wrong, compare layer by layer and look for the first one that jumps.

## Speed

Use the same file, prompt length, context and number of threads for both engines, on an idle machine. Alternate the two instead of running one after
the other, and report medians. `nex bench MODEL --prompt 128 --decode 32 --reps 5` measures reading and answering separately; the time for loading is
not in it. It answers like `nex run --temp 0 --draft off`: the search for the likeliest token does not compute every logit, so with sampling, a
penalty or JSON mode an answer takes a little longer. `nex_eval --bench` takes fixed tokens as the answer and computes every logit unless `--best`
is given. Record device, system, compiler, commit and flags.

### Earlier measurements

Made with the engine as it was before its forward pass was rewritten, on an Apple M5. They say nothing about the present one.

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

