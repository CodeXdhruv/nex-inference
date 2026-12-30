# Start here

## Read first (about 30 minutes)
1. PRODUCT.md: scope and rules
2. ARCHITECTURE.md: layers and request flow (skim the spec for now)
3. BUILD.md: milestone M0 and M1

## Step 1: install
Git, CMake 3.22+, Ninja, Clang, Python 3.11+. On Windows, use WSL2 to begin.

## Step 2: create the project
    mkdir -p eng/{include,src,tests,tools,docs,models}
    cd eng && git init
    echo -e "build/\nmodels/\nthird_party/\n.venv/" > .gitignore
Copy these four files into `docs/`.

## Step 3: first build
`CMakeLists.txt`:

    cmake_minimum_required(VERSION 3.22)
    project(eng LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    add_executable(inspect tools/inspect.cpp)
    enable_testing()
    add_test(NAME runs COMMAND inspect --help)

`tools/inspect.cpp`:

    #include <cstdio>
    int main() { std::puts("eng inspect"); return 0; }

Run:

    cmake -S . -B build -G Ninja
    cmake --build build
    ctest --test-dir build --output-on-failure

## Step 4: get the reference and a test model
    git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r third_party/llama.cpp/requirements.txt huggingface_hub
    cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DCMAKE_BUILD_TYPE=Release
    cmake --build third_party/llama.cpp/build -j
    hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2
    python third_party/llama.cpp/convert_hf_to_gguf.py models/smollm2 --outtype f32 --outfile models/smollm2-f32.gguf

Write the llama.cpp commit (`git -C third_party/llama.cpp rev-parse HEAD`) into PRODUCT.md.

## Step 5: your first real code
Make `inspect` read a GGUF file, one piece at a time:
1. Check the magic and version.
2. Print the tensor and metadata counts.
3. Print every metadata key and value.
4. Print every tensor's name, shape, type and offset.
5. Reject truncated files without crashing.

Compare the output with `gguf-dump models/smollm2-f32.gguf`. When they agree, move on to the tokenizer (M1).

## Each work session
Read the rules, pick one unchecked task, write its test, implement it, commit.
