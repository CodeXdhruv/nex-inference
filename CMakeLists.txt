cmake_minimum_required(VERSION 3.22)
project(eng LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENG_ENABLE_SANITIZERS "Enable ASan and UBSan" OFF)
option(ENG_ENABLE_METAL "Enable optional Apple Metal GPU backend" ON)
option(ENG_SMALL "Smallest programs: link-time optimization and packed relocations (glibc 2.36)" OFF)

if(ENG_ENABLE_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

# Leave out what a program does not use.
if(NOT MSVC)
    add_compile_options(-ffunction-sections -fdata-sections)
    if(APPLE)
        add_link_options(-Wl,-dead_strip)
    else()
        add_link_options(-Wl,--gc-sections)
    endif()
endif()

if(ENG_SMALL)
    include(CheckIPOSupported)
    include(CheckLinkerFlag)
    check_ipo_supported()
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
    check_linker_flag(CXX -Wl,-z,pack-relative-relocs ENG_HAS_PACKED_RELOCS)
    if(ENG_HAS_PACKED_RELOCS)
        add_link_options(-Wl,-z,pack-relative-relocs)
    endif()
endif()

find_package(Threads REQUIRED)

# Not when compiling for another machine, or for architectures that were named, like those of a universal binary.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64" AND NOT CMAKE_CROSSCOMPILING AND NOT CMAKE_OSX_ARCHITECTURES)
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

# Release builds use -Os for what runs once or between answers and -O2 for the rest, which -O3 makes larger but not faster.
# Two files of kernels keep -O3: packed_plain.cpp loses 9 % of its speed without it, neon.cpp was not measured.
# Xcode projects cannot have options for one file and one configuration.
if(NOT MSVC AND NOT XCODE)
    string(REPLACE "-O3" "-O2" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
    file(GLOB rarely_used CONFIGURE_DEPENDS src/api/*.cpp src/app/*.cpp src/model/*.cpp
        src/platform/*/*.cpp src/text/*.cpp)
    list(REMOVE_ITEM rarely_used ${CMAKE_CURRENT_SOURCE_DIR}/src/model/tokenizer.cpp)
    list(APPEND rarely_used src/runtime/prefix_cache.cpp src/runtime/session.cpp tools/nex.cpp tools/nex_server.cpp)
    set_property(SOURCE src/backend/avx2/packed_plain.cpp src/backend/neon/neon.cpp
        APPEND PROPERTY COMPILE_OPTIONS "$<$<CONFIG:Release>:-O3>")
    set_property(SOURCE ${rarely_used} APPEND PROPERTY COMPILE_OPTIONS "$<$<CONFIG:Release>:-Os>")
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
    src/text/chat.cpp
    src/text/jinja.cpp
    src/text/jinja_parser.cpp
    src/text/json.cpp
    src/text/value.cpp
    src/api/engine.cpp
)
target_include_directories(eng PUBLIC include PRIVATE src)
target_link_libraries(eng PUBLIC Threads::Threads)

if(ENG_ENABLE_METAL AND APPLE)
    enable_language(OBJCXX)
    target_sources(eng PRIVATE src/backend/metal/metal_backend.mm)
    target_compile_definitions(eng PRIVATE ENG_ENABLE_METAL=1)
    target_link_libraries(eng PRIVATE "-framework Metal" "-framework Foundation")
endif()

# What nex and nex_server share.
add_library(nex_app STATIC
    src/app/http.cpp
    src/app/models.cpp
    src/app/options.cpp
    src/app/reply.cpp
    src/app/serve.cpp
    src/app/server.cpp
)
target_link_libraries(nex_app PUBLIC eng)
target_include_directories(nex_app PUBLIC src)

add_executable(inspect tools/inspect.cpp)
target_link_libraries(inspect PRIVATE eng)
target_include_directories(inspect PRIVATE src)

add_executable(eng_cli tools/cli.cpp)
target_link_libraries(eng_cli PRIVATE eng)

add_executable(nex tools/nex.cpp)
target_link_libraries(nex PRIVATE nex_app)

add_executable(nex_eval tools/nex_eval.cpp)
target_link_libraries(nex_eval PRIVATE eng)
target_include_directories(nex_eval PRIVATE src)

add_executable(nex_server tools/nex_server.cpp)
target_link_libraries(nex_server PRIVATE nex_app)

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

add_executable(test_arch tests/test_arch.cpp)
target_link_libraries(test_arch PRIVATE eng)
target_include_directories(test_arch PRIVATE src)
add_test(NAME test_arch COMMAND test_arch)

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
if(ENG_ENABLE_METAL AND APPLE)
    target_compile_definitions(test_session PRIVATE ENG_ENABLE_METAL=1)
endif()
add_test(NAME test_session COMMAND test_session)

add_executable(test_json tests/test_json.cpp)
target_link_libraries(test_json PRIVATE eng)
target_include_directories(test_json PRIVATE src)
add_test(NAME test_json COMMAND test_json)

add_executable(test_jinja tests/test_jinja.cpp)
target_link_libraries(test_jinja PRIVATE eng)
target_include_directories(test_jinja PRIVATE src)
add_test(NAME test_jinja COMMAND test_jinja)

add_executable(test_chat_template tests/test_chat_template.cpp)
target_link_libraries(test_chat_template PRIVATE eng)
target_include_directories(test_chat_template PRIVATE src)
add_test(NAME test_chat_template COMMAND test_chat_template)

add_executable(test_app tests/test_app.cpp)
target_link_libraries(test_app PRIVATE nex_app)
add_test(NAME test_app COMMAND test_app)

add_executable(test_http tests/test_http.cpp)
target_link_libraries(test_http PRIVATE nex_app)
add_test(NAME test_http COMMAND test_http)

add_executable(test_server tests/test_server.cpp)
target_link_libraries(test_server PRIVATE nex_app)
add_test(NAME test_server COMMAND test_server)
