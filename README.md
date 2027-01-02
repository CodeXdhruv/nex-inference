# nex-inference

A small engine that runs language models from GGUF files on the CPU. It is written in C++17, needs nothing but the
standard library, and has a C API, a command-line program and an HTTP server.

## Build

CMake 3.22 or later, Ninja and a C++17 compiler, on Linux or macOS:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
```

The programs are then in `build/`. [docs/BUILD.md](docs/BUILD.md) has the options, how to test and measure, and on
which systems this version was tried.

## Use

```sh
nex list                             # models on this machine
nex run qwen2.5:0.5b "Why is the sky blue?"
nex run model.gguf < question.txt
nex load qwen2.5:0.5b                # chat; /help lists the commands, Ctrl-C stops an answer
nex serve qwen2.5:0.5b               # HTTP server on http://127.0.0.1:8080/v1
nex bench qwen2.5:0.5b               # tokens per second
nex info qwen2.5:0.5b                # what is in the file
```

A model is a file, a name from `nex list`, or a part of a name that fits only one file. `nex list` finds the models of Ollama
(`OLLAMA_MODELS`, `~/.ollama/models`, `/usr/share/ollama/.ollama/models`) and GGUF files in `NEX_MODELS_DIR`, `.`, `models`,
`~/models`, `~/Documents/nex-inference/models`,
`~/Downloads` and the directories of LM Studio and Hugging Face. `nex scan DIRECTORY` adds the files below another one. The
list says which architectures are not supported, and shows the paths of different files with the same name, which are then needed.

The prompt is written with the chat template in the model file. Sampling settings come from the file too; if it gives no temperature, every
token is the likeliest one (`--temp 0`). Options override them. An answer goes on until the model ends it or the context is full, and nex
says so when a limit cut it short. Small models may then repeat themselves until the context is full; `--temp 0.8` makes that less likely,
`--max-tokens` sets a limit.

Some files have no chat template, above all those that Ollama converted. They get the format that their special tokens stand for, and `nex run`
and `nex load` say so: Llama 3 and 4, Qwen 2.5 to 3.5 and other ChatML models, Gemma 1 to 4, gpt-oss, Mistral, Phi 3 and 4, GLM 4, DeepSeek,
Granite, LFM 2 and 3. The standard system messages of Mistral, Granite and OLMo 3, for conversations without one, are then missing. Models that were
only trained to continue a text often have no template either, but the tokens: use `--raw` for them.

The exit status is 0 after an answer, 1 if something failed, 2 if the command line makes no sense, and 130 after Ctrl-C.

| option | |
|---|---|
| `--threads N` | default: one per physical core |
| `--ctx N` | context size in tokens; default: 8192 or what the model allows. nex says so if that is less than N |
| `--max-tokens N`, `--stop TEXT` | end the answer earlier |
| `--temp X`, `--top-k N`, `--top-p X`, `--min-p X`, `--repeat-penalty X`, `--seed N` | sampling |
| `--system TEXT` | system message |
| `--think`, `--no-think` | ask the model to reason first, or not to, if its template knows the difference |
| `--show-thinking`, `--hide-thinking` | print the reasoning or not; default: only on a terminal, dimmed |
| `--json` | the answer is valid JSON; `--stop` has no effect then |
| `--draft N\|auto\|off` | guess tokens ahead from the text so far and check them together |
| `--kv f16\|q8` | precision of the KV cache |
| `--raw` | continue the text without the chat template |
| `--prompt-file PATH` | read the prompt from a file |
| `--stats` | print token counts and speed |
| `--gpu` | use Metal; nex says so if there is none |

`nex COMMAND --help` lists the options of a command.

## Server

`nex serve MODEL`, or the separate program `nex_server MODEL`, answers `POST /v1/chat/completions`, `POST /v1/completions`,
`GET /v1/models` and `GET /health` like the API of OpenAI:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

- It understands `messages` (text only), `max_tokens`, `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`,
  `repeat_penalty`, `seed`, `stop`, `stream`, `stream_options.include_usage`, `response_format` (`text`, or `json_object` for an
  answer that is one JSON object, also when it is cut short), `reasoning_effort` (only `none` or not) and
  `chat_template_kwargs.enable_thinking`. Tools, `logprobs` and `n` above 1 are refused. Other fields are ignored.
- The reasoning of a model comes as `reasoning_content`, apart from `content`.
- One answer is generated at a time; others wait in the order in which they came. Hanging up cancels an answer.
- Request bodies can come with a `Content-Length` or in chunks. A client may close its sending side after the request.
- It listens on 127.0.0.1 only, on port 8080 or the one that `--port` names. `--host 0.0.0.0` opens it to the network, but it has neither
  passwords nor encryption. Idle connections keep nobody out: when there are 64, a new one takes the place of the oldest that has not sent its
  request yet.

## Models

A model family is one row of the table in [src/model/arch.cpp](src/model/arch.cpp), which has almost 80, among them:

- Llama 2 to 4, Mistral and Mixtral, Qwen 2 to 3.5, Gemma 1 to 4, Phi 2 and 3, DeepSeek 1 to 3, gpt-oss, GLM 4, Granite, OLMo 2, SmolLM3,
  Falcon, GPT-2;
- mixture-of-experts variants of these;
- models that replace some of the attention layers with short convolutions (LFM 2 and 3) or gated delta nets (Qwen 3.5).

Checked token by token against llama.cpp with real models: `llama`, `qwen2`, `qwen3`, `qwen35`, `gemma3`, `lfm3`. The others were
compared with llama.cpp on small models with random weights only. The names that Ollama's converter gives to OLMo 3, Qwen 2.5 VL,
GLM 4.7 Flash, gpt-oss and their tensors are understood as well, but not those of GLM-OCR. Text only: the image and audio parts of a model are not used.

Weights can be F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q5_0, Q5_1, Q4_K, Q4_0, Q4_1, IQ4_NL, IQ4_XS, MXFP4, Q3_K and Q2_K, in any mixture. That
covers the files called Q2_K to Q8_0, IQ4 and MXFP4. IQ1, IQ2, IQ3, TQ1 and TQ2 are not supported.

There are kernels for AVX2 and NEON, and plain C++ for everything else. AVX2 is used if the CPU has it. The NEON kernels do not know F16, BF16,
Q5_1, Q5_K, Q3_K, Q2_K, IQ4 and MXFP4: these weights take the much slower plain C++ there. Metal is optional (`--gpu`). The
NEON and Metal code was adapted to this version without a machine to compile it on.

## Benchmarks

*Placeholder: not measured yet for this version.* The numbers to fill in are tokens per second at the same number of threads, medians of several
runs, measured as [docs/BUILD.md](docs/BUILD.md) describes.

| model | threads | prompt, nex | prompt, llama.cpp | answer, nex | answer, llama.cpp |
|---|---|---|---|---|---|
| to be measured | | | | | |

## C API

[include/engine.h](include/engine.h) describes it completely. [tools/cli.cpp](tools/cli.cpp) is a short program that uses it. In essence:

```c
eng_model *model;
eng_session *session;
eng_model_load("model.gguf", &model);
eng_params params = eng_model_params(model); /* with the sampling settings of the file */
params.n_threads = 4;
eng_session_new(model, &params, &session);

eng_message messages[] = {{"user", "Hello"}};
char *prompt;
eng_chat_format(model, messages, 1, ENG_CHAT_ADD_ASSISTANT, &prompt);
eng_generate(session, prompt, on_text, NULL); /* int on_text(const char *text, size_t size, void *user) */
eng_string_free(prompt);
```

Every call returns a status, and `eng_last_error()` says what went wrong. There are bindings for
[Kotlin](bindings/kotlin/NexEngine.kt) and [Swift](bindings/swift/NexEngine.swift).

## More

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the engine works. [docs/BUILD.md](docs/BUILD.md): building, testing, measuring.
[docs/PRODUCT.md](docs/PRODUCT.md): goals, rules and decisions.

MIT License, see [LICENSE](LICENSE). [THIRD_PARTY.md](THIRD_PARTY.md) names the data that comes from other projects.
