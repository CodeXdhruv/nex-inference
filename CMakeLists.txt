cmake_minimum_required(VERSION 3.22)
project(eng LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENG_ENABLE_SANITIZERS "Enable ASan and UBSan" OFF)
option(ENG_ENABLE_METAL "Enable optional Apple Metal GPU backend" ON)

if(ENG_ENABLE_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    add_compile_options(-mcpu=native)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set(avx2_sources src/backend/avx2/avx2.cpp src/backend/avx2/packed_k.cpp src/backend/avx2/packed_plain.cpp
        src/backend/avx2/recurrent.cpp)
    if(MSVC)
        set_source_files_properties(${avx2_sources} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        set_source_files_properties(${avx2_sources} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    endif()
endif()

# These run once, while loading.
if(NOT MSVC)
    set_source_files_properties(
        src/model/arch.cpp
        src/model/gguf.cpp
        src/model/hparams.cpp
        src/model/layer.cpp
        src/model/loader.cpp
        src/model/model.cpp
        src/model/pretokenizer.cpp
        src/model/special_tokens.cpp
        src/model/tokenizer_load.cpp
        src/model/unicode.cpp
        PROPERTIES COMPILE_OPTIONS "$<$<CONFIG:Release>:-Os>")
endif()

add_library(eng STATIC
    src/platform/posix/platform_posix.cpp
    src/backend/quant.cpp
    src/backend/scalar/scalar.cpp
    src/backend/neon/neon.cpp
    src/backend/avx2/avx2.cpp
    src/backend/avx2/packed_k.cpp
    src/backend/avx2/packed_plain.cpp
    src/backend/avx2/recurrent.cpp
    src/ops/attention.cpp
    src/ops/gated_delta.cpp
    src/ops/latent_attention.cpp
    src/ops/layer_inputs.cpp
    src/ops/mlp.cpp
    src/ops/moe.cpp
    src/ops/pass.cpp
    src/ops/rope.cpp
    src/ops/short_conv.cpp
    src/model/arch.cpp
    src/model/gguf.cpp
    src/model/hparams.cpp
    src/model/layer.cpp
    src/model/loader.cpp
    src/model/model.cpp
    src/model/pretokenizer.cpp
    src/model/special_tokens.cpp
    src/model/tokenizer.cpp
    src/model/tokenizer_load.cpp
    src/model/unicode.cpp
    src/runtime/executor.cpp
    src/runtime/history.cpp
    src/runtime/kv_state.cpp
    src/runtime/state.cpp
    src/runtime/json_grammar.cpp
    src/runtime/sampler.cpp
    src/runtime/thread_pool.cpp
    src/runtime/prefix_cache.cpp
    src/runtime/drafter.cpp
    src/runtime/session.cpp
    src/api/engine.cpp
)
target_include_directories(eng PUBLIC include PRIVATE src)

if(ENG_ENABLE_METAL AND APPLE)
    enable_language(OBJCXX)
    target_sources(eng PRIVATE src/backend/metal/metal_backend.mm)
    target_compile_definitions(eng PRIVATE ENG_ENABLE_METAL=1)
    target_link_libraries(eng PRIVATE "-framework Metal" "-framework Foundation")
endif()

add_executable(inspect tools/inspect.cpp)
target_link_libraries(inspect PRIVATE eng)
target_include_directories(inspect PRIVATE src)

add_executable(eng_cli tools/cli.cpp)
target_link_libraries(eng_cli PRIVATE eng)

add_executable(nex tools/nex.cpp)
target_link_libraries(nex PRIVATE eng)
target_include_directories(nex PRIVATE src)

add_executable(nex_eval tools/nex_eval.cpp)
target_link_libraries(nex_eval PRIVATE eng)
target_include_directories(nex_eval PRIVATE src)

add_executable(nex_server tools/nex_server.cpp)
target_link_libraries(nex_server PRIVATE eng)

enable_testing()

add_test(NAME inspect_help COMMAND inspect --help)

add_executable(test_gguf tests/test_gguf.cpp)
target_link_libraries(test_gguf PRIVATE eng)
target_include_directories(test_gguf PRIVATE src)
add_test(NAME test_gguf COMMAND test_gguf)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE eng)
target_include_directories(test_tokenizer PRIVATE src)
add_test(NAME test_tokenizer COMMAND test_tokenizer)

add_executable(test_scalar tests/test_scalar.cpp)
target_link_libraries(test_scalar PRIVATE eng)
target_include_directories(test_scalar PRIVATE src)
add_test(NAME test_scalar COMMAND test_scalar)

add_executable(test_plain_kernels tests/test_plain_kernels.cpp)
target_link_libraries(test_plain_kernels PRIVATE eng)
target_include_directories(test_plain_kernels PRIVATE src)
add_test(NAME test_plain_kernels COMMAND test_plain_kernels)

add_executable(test_packed tests/test_packed.cpp)
target_link_libraries(test_packed PRIVATE eng)
target_include_directories(test_packed PRIVATE src)
add_test(NAME test_packed COMMAND test_packed)

add_executable(test_runtime tests/test_runtime.cpp)
target_link_libraries(test_runtime PRIVATE eng)
target_include_directories(test_runtime PRIVATE src)
add_test(NAME test_runtime COMMAND test_runtime)

add_executable(test_model tests/test_model.cpp)
target_link_libraries(test_model PRIVATE eng)
target_include_directories(test_model PRIVATE src)
add_test(NAME test_model COMMAND test_model)

add_executable(test_moe tests/test_moe.cpp)
target_link_libraries(test_moe PRIVATE eng)
target_include_directories(test_moe PRIVATE src)
add_test(NAME test_moe COMMAND test_moe)

add_executable(test_latent_attention tests/test_latent_attention.cpp)
target_link_libraries(test_latent_attention PRIVATE eng)
target_include_directories(test_latent_attention PRIVATE src)
add_test(NAME test_latent_attention COMMAND test_latent_attention)

add_executable(test_recurrent tests/test_recurrent.cpp)
target_link_libraries(test_recurrent PRIVATE eng)
target_include_directories(test_recurrent PRIVATE src)
add_test(NAME test_recurrent COMMAND test_recurrent)

add_executable(test_session tests/test_session.cpp)
target_link_libraries(test_session PRIVATE eng)
target_include_directories(test_session PRIVATE src)
add_test(NAME test_session COMMAND test_session)
