# Goals, rules and decisions

## Goal

One small library with one C API that loads a model file and generates text on common devices, at a speed that need not hide from llama.cpp.
It is for developers of mobile, desktop and embedded programs who do not want a large dependency that is hard to build.

| | |
|---|---|
| Bad files | give an error, never a crash |
| Tokens | the same as llama.cpp's |
| Log-probabilities | as close to llama.cpp as it is to itself, see [BUILD.md](BUILD.md) |
| Same settings, build and device | the same text, with any number of threads |
| Cancelling | takes effect before the next token |
| Prefix cache and drafting | save work without changing the text |
| Dependencies | the standard libraries of C and C++ |
| Size | `nex`, stripped, below 550 KB |
| Memory | the forward pass allocates nothing; a whole answer allocates some KB for its text and for drafting |

Not planned: training, images and sound, downloading models, a graphical interface. Not there yet: Windows, tool calls in the server, more than one
answer at a time.

## Rules

1. Correct first, fast second. The plain C++ kernels define what the others must compute.
2. No speed change without a measurement before and after.
3. No new dependency.
4. No abstraction until two real users of it exist.
5. The main branch always builds and passes its tests.
6. A bug gets a test before it gets a fix.
7. Nothing in a model file is trusted: sizes, indices, counts and the chat template.

### Stuck for more than a day?
1. Reproduce it with the smallest model and prompt.
2. Set threads to 1 and use the scalar backend.
3. Compare tensors layer by layer with llama.cpp. Find the first one that differs.
4. Write down what you tried, then ask for help.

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
| 8 | A table of architectures instead of code per family; replaces 4 | Dozens of families differ in a few switches | A family does not fit |
| 9 | JSON grammar and Metal are in; replaces 3 and 6 | They were needed | — |
| 10 | Run the Jinja template of the file | New models work without new code | — |
| 11 | One HTTP server for `nex serve` and `nex_server`, on 127.0.0.1 | Local programs expect the API of OpenAI | Someone needs it on a network |
| 12 | All weight types of common files from 2 to 8 bits, including MXFP4, IQ4 and BF16; replaces 5 | Published files of gpt-oss and small Q5_K_M models were refused | Files with IQ2 or IQ3 become common |

Reference commit: `llama.cpp` `2fead039fe2fd66454700420662ccb7132ef6f09`; since the rewrite of the forward pass `39febd2a`.

New entry: number, decision, reason, revisit condition. Do not delete old ones; mark them replaced.
