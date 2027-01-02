# Third-party material

nex-inference has no third-party dependencies. The files below contain data taken from other projects.

## Cephes Mathematical Library

Source: https://www.netlib.org/cephes/, by Stephen L. Moshier, who holds the copyright and lets everybody use it freely, without support or
guarantee.

| file | what |
|---|---|
| `src/backend/avx2/avx2.cpp` | the numbers in `exp_f32`: coefficients of the polynomial and ln 2 in two parts, from `expf.c` |

## llama.cpp

Source: https://github.com/ggml-org/llama.cpp, commit 39febd2a, MIT License.

| file | what |
|---|---|
| `src/model/unicode_table.inc` | classes of all code points, converted from `src/unicode-data.cpp` by `tools/unicode_table.py` |
| `src/model/pretokenizer.cpp` | names of the splitting rules and their character ranges, from `src/llama-vocab.cpp`; the matcher is our own |
| `src/backend/backend.h` | the 16 values that the codes of IQ4_NL and IQ4_XS stand for, from `ggml/src/ggml-common.h` |
| `src/model/tokenizer_load.cpp` | names of the tokens with a special role or that end an answer, from `src/llama-vocab.cpp` |

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
