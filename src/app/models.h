// Finds model files on this machine.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace eng::app {

// For short lists: std::sort is ten times the code.
template <class T, class Less>
void sort_few(std::vector<T>& v, Less less) {
    for (size_t i = 1; i < v.size(); ++i) {
        for (size_t k = i; k > 0 && less(v[k], v[k - 1]); --k) {
            std::swap(v[k], v[k - 1]);
        }
    }
}

struct FoundModel {
    std::string name; // to use on the command line, such as qwen2.5:0.5b
    std::string path;
    uint64_t size = 0;
    std::string arch; // as the file names it, empty if it cannot be read
    std::string type; // of most weights, such as Q4_K_M
    std::pair<uint64_t, uint64_t> id; // of the file: links and Ollama may give it several names
    bool shares_name = false; // with another file: only the path tells them apart
};

// Looks at the models of Ollama, in NEX_MODELS_DIR and in the usual places. Sorted by name.
std::vector<FoundModel> find_models();

// `name` is a path, a name that find_models() gives, or a part of one that fits a single model.
bool resolve_model(const std::string& name, FoundModel& out, std::string& err);

// Searches a whole directory tree and remembers what it finds for find_models().
bool scan_models(const std::string& dir, size_t& found, std::string& err);

std::string size_text(uint64_t bytes);
// Text from a file for the terminal: without control characters, which could change more than what is shown.
std::string plain(std::string s);

} // namespace eng::app
