// Command-line options, the same for every program and command.
#pragma once

#include "engine.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace eng::app {

// The commands an option belongs to.
enum Command : uint32_t { kRun = 1, kLoad = 2, kServe = 4, kBench = 8, kOther = 0 };

struct Options {
    std::vector<std::string> words; // what is not an option
    std::string system;
    std::string prompt_file;
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    bool help = false;
    bool raw = false; // no chat template
    bool stats = false;
    bool seeded = false; // the user gave a seed
    uint32_t chat_flags = 0; // ENG_CHAT_THINK or ENG_CHAT_NO_THINK
    int show_thinking = -1;  // 1 or 0; -1: if the output is a terminal
    uint32_t max_tokens = UINT32_MAX; // unless the option of that name is given
    uint32_t bench_prompt = 128;
    uint32_t bench_decode = 32;
    uint32_t bench_repeat = 3;

    std::vector<const char*> stops;

    // Sets everything the user asked for on top of what `p` has, which then points into this object.
    void apply(eng_params& p) const;

    std::vector<std::pair<int, const char*>> given; // number of the option and its value
};

// Reads argv[first...]. Returns false with a message for an unknown option, a bad value, or an option that
// `command` does not have.
bool read_options(int argc, char** argv, int first, Command command, Options& out, std::string& err);

std::string options_help(Command command);

} // namespace eng::app
