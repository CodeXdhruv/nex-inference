# nex-inference

`nex-inference` is a small, zero-dependency C++17 inference engine with a C API for running transformer models in GGUF v3 files (`F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q4_K`, `Q6_K`).

A model family is one row of a table ([`src/model/arch.cpp`](src/model/arch.cpp)). Checked against real models: `llama`, `qwen2`, `qwen3`, `gemma3`. Checked against llama.cpp on small random-weight models only: `mistral3`, `gemma`, `gemma2`, `phi3`, `smollm3`, `olmo2`, `granite`, `arcee`, `chatglm`, `cohere2`, `command-r`, `ernie4_5`, `exaone`, `exaone4`, `glm4`, `hunyuan-dense`, `internlm2`, `maincoder`, `minicpm`, `nemotron`, `phi2`, `qwen3vl` (text), `seed_oss`, `spark2_5`, `stablelm`, `starcoder2`.

## Benchmarks (Apple M5, CPU-only, `-ngl 0`)

| Model | `nex-inference` (`371 KB`) | `llama.cpp` (`~6.4 MB` CPU) |
|---|---|---|
| **SmolLM2-135M** (`Q8_0`) | **143.78 tok/s** | ~116 tok/s |
| **Qwen2.5-0.5B** (`Q4_K_M`) | **52.40 tok/s** | ~47 tok/s |
| **Gemma 2 2B IT** (`Q4_K_M`) | **12.70 tok/s** | 14.20 tok/s |
| **Qwen2.5-Coder-7B** (`Q4_K_M`) | **3.95 tok/s** | 3.63 tok/s |

## Build & Test

Requires CMake 3.22+, Ninja, and a C++17 compiler.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

To build with AddressSanitizer and UndefinedBehaviorSanitizer:

```sh
cmake -S . -B build -G Ninja -DENG_ENABLE_SANITIZERS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

## CLI Usage

Use the `nex` command (built at `./build/nex`; symlink it into `~/.local/bin/nex` to run it from anywhere):

```sh
nex list                                 # List local, Ollama, LM Studio, and HF models
nex scan                                 # Deep-scan HOME for .gguf files
nex info <model>                         # Show model metadata and tensor types
nex load [--threads N] [--stats] <model> # Load a model and start an interactive prompt
nex run  [--threads N] [--stats] <model> "<prompt>" [max_tokens]
```

`nex` accepts either a file path or a short name from `nex list` (for example `nex load qwen2.5-coder:7b` or `nex load gemma-2-2b-it-q4_k_m`). It automatically detects **ChatML**, **Llama 3**, and **Gemma** chat templates and supports multi-turn chat (`/clear` to reset). Set `NEX_MODELS_DIR=/path/to/models` to add another default search folder.

Common `nex` flags:
- `--threads N` — CPU threads (default: `8`).
- `--gpu` — use Apple Metal GPU backend when built with `-DENG_ENABLE_METAL=ON`.
- `--kv q8|f16` — 8-bit or 16-bit KV cache (default: `f16`).
- `--json` — constrain output to valid JSON.
- `--ctx N` — context window size (default: `min(model_max, 8192)`).
- `--prompt-file <path>` — read prompt from a file (useful for long prompts).
- `--temp F`, `--top-k N`, `--top-p F`, `--seed N`, `--max-tokens N`, `--system "..."`, `--raw`, `--draft N`, `--stats`.

OpenAI-compatible local HTTP server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`):

```sh
./build/nex_server --port 8080 --threads 8 model.gguf
```

Low-level tools are also available:

Inspect GGUF metadata and tensor layout:

```sh
./build/inspect model.gguf
```

Generate text with `eng_cli`:

```sh
./build/eng_cli [--threads N] [--draft N] [--stats] <model.gguf> <prompt> [max_tokens]
```

Example:

```sh
./build/eng_cli --threads 4 --draft 4 --stats model.gguf "Hello, world!" 64
```

- `--threads N`: number of worker threads to use.
- `--draft N`: maximum speculative draft tokens (`draft_max`).
- `--stats`: print load time, generation time, token count, and throughput to `stderr`.

Print log-probabilities for given token ids, or measure prefill and decode speed, as JSON:

```sh
./build/nex_eval model.gguf ids.txt --top 5
./build/nex_eval model.gguf --bench --threads 4
```

## C API Example

Include [`include/engine.h`](include/engine.h) and link against the `eng` static library:

```c
#include "engine.h"

#include <stdio.h>

static int on_token(const char *text, size_t len, void *user) {
    (void)user;
    fwrite(text, 1, len, stdout);
    fflush(stdout);
    return 0; /* return non-zero to stop generation */
}

int main(int argc, char **argv) {
    if (argc < 3) {
        return 1;
    }

    eng_model *model = NULL;
    if (eng_model_load(argv[1], &model) != ENG_OK) {
        fprintf(stderr, "load failed: %s\n", eng_last_error());
        return 1;
    }

    eng_params params = eng_default_params();
    params.n_threads = 4;
    params.max_tokens = 64;

    eng_session *session = NULL;
    if (eng_session_new(model, &params, &session) != ENG_OK) {
        fprintf(stderr, "session failed: %s\n", eng_last_error());
        eng_model_free(model);
        return 1;
    }

    eng_status st = eng_generate(session, argv[2], on_token, NULL);
    fputc('\n', stdout);
    if (st != ENG_OK) {
        fprintf(stderr, "generate failed (%d): %s\n", (int)st, eng_last_error());
    }

    eng_session_free(session);
    eng_model_free(model);
    return st == ENG_OK ? 0 : 1;
}
```

## Backends

- **ARM64 NEON (`src/backend/neon/`):** 8-bit quantized activations + `vdotq_s32` dotprod, 4-row tiled `Q4_K`/`Q6_K`, hardware FP16 attention.
- **x86_64 AVX2 (`src/backend/avx2/`):** auto-enabled per file with `-mavx2 -mfma -mf16c` (runtime `__builtin_cpu_supports("avx2")` fallback), 8-bit activations via `_mm256_maddubs_epi16`, 4-row tiled `Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`, and F16C attention.
- **Apple Metal (`src/backend/metal/`, optional):** persistent cached `MTLBuffer` weights with `F32`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `rms_norm`, and `silu_mul` shaders (enable with `-DENG_ENABLE_METAL=ON`).
- **Scalar (`src/backend/scalar/`):** portable C++17 fallback covering all weight formats.

## Mobile Bindings

- **Android (Kotlin + JNI):** [`bindings/kotlin/NexEngine.kt`](bindings/kotlin/NexEngine.kt) and [`bindings/kotlin/eng_jni.cpp`](bindings/kotlin/eng_jni.cpp).
- **iOS / macOS (Swift):** [`bindings/swift/NexEngine.swift`](bindings/swift/NexEngine.swift) and [`bindings/swift/Package.swift`](bindings/swift/Package.swift).

## Layout

- `include/` — public C API header (`engine.h`).
- `src/` — engine implementation:
  - `api/` — exception-safe C API wrapper.
  - `backend/` — `scalar`, `neon`, `avx2`, and optional `metal` compute kernels, and the weight formats.
  - `model/` — GGUF parser, checked loader, architecture table, and BPE + SentencePiece tokenizer.
  - `ops/` — the building blocks of a layer: attention, feed-forward, norms, RoPE.
  - `platform/` — POSIX file mapping (`mmap`), timer, and CPU count.
  - `runtime/` — executor, thread pool, per-layer sequence state (`F16`/`Q8` KV cache, sliding windows), prefix cache, JSON grammar, sampler, drafter, and session loop.
- `bindings/` — Swift and Kotlin/JNI wrappers.
- `tools/` — CLI executables (`nex`, `nex_server`, `nex_eval`, `inspect`, and `eng_cli`).
- `tests/` — unit tests run via CTest; they generate the small models they need.
- [`docs/`](docs/) — architecture, product scope, and roadmap docs.

## License

MIT License — see [`LICENSE`](LICENSE).
