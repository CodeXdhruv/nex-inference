#include "app/models.h"

#include "platform/platform.h"
#include "text/json.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>

namespace eng::app {

namespace {

std::string lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(c >= 'A' && c <= 'Z' ? c + 32 : c);
    }
    return s;
}

bool ends_with(const std::string& s, const char* end) {
    const size_t n = std::strlen(end);
    return s.size() >= n && s.compare(s.size() - n, n, end) == 0;
}

std::string environment(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr ? v : "";
}

std::string read_start(const std::string& path, size_t limit) {
    std::string s;
    if (std::FILE* f = std::fopen(path.c_str(), "rb"); f != nullptr) {
        s.resize(limit);
        s.resize(std::fread(&s[0], 1, limit, f));
        std::fclose(f);
    }
    return s;
}

// Finds two names in a GGUF file, without keeping anything else. The second often comes behind the vocabulary.
void describe(FoundModel& m) {
    platform::MappedFile file;
    std::string ignored;
    if (!platform::map_file_readonly(m.path.c_str(), file, ignored)) {
        return;
    }
    const std::string_view head(reinterpret_cast<const char*>(file.data), std::min<size_t>(file.size, 64 << 20));
    size_t pos = 24;
    if (head.size() < pos || head.compare(0, 4, "GGUF") != 0) {
        return;
    }
    const auto number = [&](size_t bytes) {
        uint64_t v = 0;
        if (head.size() - pos >= bytes) {
            std::memcpy(&v, &head[pos], bytes);
            pos += bytes;
        } else {
            pos = head.size();
        }
        return v;
    };
    const auto string = [&] {
        const uint64_t size = number(8);
        if (size > head.size() - pos) {
            pos = head.size();
            return std::string_view();
        }
        pos += static_cast<size_t>(size);
        return head.substr(pos - static_cast<size_t>(size), static_cast<size_t>(size));
    };
    constexpr uint8_t sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}; // of the value types
    while (pos < head.size() && (m.arch.empty() || m.type.empty())) {
        const std::string_view key = string();
        const auto type = static_cast<uint32_t>(number(4));
        if (type == 8) {
            const std::string_view v = string();
            if (key == "general.architecture") {
                m.arch = v;
            }
        } else if (type == 9) {
            const auto element = static_cast<uint32_t>(number(4));
            const uint64_t n = number(8);
            if (element == 8) {
                for (uint64_t i = 0; i < n && pos < head.size(); ++i) {
                    string();
                }
            } else {
                const size_t left = head.size() - pos;
                const size_t bytes = element >= sizeof(sizes) || n > left ? left : static_cast<size_t>(n) * sizes[element];
                pos += std::min(bytes, left);
            }
        } else if (type < sizeof(sizes)) {
            const uint64_t v = number(sizes[type]);
            if (key == "general.file_type") {
                // The numbers from 0 to 38. Ollama's converter writes 4 for MXFP4, which llama.cpp no longer uses for anything.
                const char* name = "F32\0F16\0Q4_0\0Q4_1\0MXFP4\0?\0?\0Q8_0\0Q5_0\0Q5_1\0Q2_K\0Q3_K_S\0Q3_K_M\0Q3_K_L\0Q4_K_S\0Q4_K_M\0Q5_K_S\0"
                                   "Q5_K_M\0Q6_K\0IQ2_XXS\0IQ2_XS\0Q2_K_S\0IQ3_XS\0IQ3_XXS\0IQ1_S\0IQ4_NL\0IQ3_S\0IQ3_M\0IQ2_S\0IQ2_M\0"
                                   "IQ4_XS\0IQ1_M\0BF16\0?\0?\0?\0TQ1_0\0TQ2_0\0MXFP4";
                for (uint64_t i = v; i > 0 && v <= 38; --i) {
                    name += std::strlen(name) + 1;
                }
                m.type = v <= 38 ? name : "?";
            }
        } else {
            return;
        }
    }
}

struct Finder {
    std::vector<FoundModel> models;

    void add(std::string name, const std::string& path) {
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size == 0) {
            return;
        }
        FoundModel m;
        m.id = {static_cast<uint64_t>(st.st_dev), static_cast<uint64_t>(st.st_ino)};
        for (const FoundModel& known : models) { // two of the places may be the same
            if (known.id == m.id && known.name == name) {
                return;
            }
        }
        m.name = std::move(name);
        m.path = path;
        m.size = static_cast<uint64_t>(st.st_size);
        describe(m);
        models.push_back(std::move(m));
    }

    // Adds the GGUF files below `dir`, or all models whose Ollama manifests are there.
    void walk(const std::string& dir, int depth, const std::string* ollama = nullptr) {
        DIR* d = ::opendir(dir.c_str());
        if (d == nullptr) {
            return;
        }
        while (const dirent* e = ::readdir(d)) {
            const std::string name = e->d_name;
            const std::string path = dir + "/" + name;
            struct stat st{};
            if (name[0] == '.' || ::lstat(path.c_str(), &st) != 0) {
                continue;
            }
            if (S_ISDIR(st.st_mode)) {
                if (depth > 0 && name != "node_modules") {
                    walk(path, depth - 1, ollama);
                }
            } else if (ollama != nullptr) {
                manifest(path, name, *ollama);
            } else if (ends_with(lower(name), ".gguf")) {
                add(name.substr(0, name.size() - 5), path);
            }
        }
        ::closedir(d);
    }

    // manifests/<registry>/<owner>/<model>/<tag> names the file in blobs/.
    void manifest(const std::string& path, const std::string& tag, const std::string& dir) {
        const std::string json = read_start(path, 1 << 20);
        text::Arena arena;
        text::Value root;
        std::string err;
        if (!text::parse_json(arena, json, root, err)) {
            return;
        }
        const text::Value* layers = root.find("layers");
        for (uint32_t i = 0; layers != nullptr && layers->is(text::Type::List) && i < layers->list->size; ++i) {
            const text::Value* kind = layers->list->at[i].find("mediaType");
            const text::Value* digest = layers->list->at[i].find("digest");
            if (kind == nullptr || digest == nullptr || kind->str() != "application/vnd.ollama.image.model") {
                continue;
            }
            std::string name = path.substr(dir.size() + std::strlen("/manifests/"));
            name[name.size() - tag.size() - 1] = ':';
            for (const char* usual : {"registry.ollama.ai/", "library/"}) {
                name.erase(0, name.compare(0, std::strlen(usual), usual) == 0 ? std::strlen(usual) : 0);
            }
            std::string blob(digest->str());
            std::replace(blob.begin(), blob.end(), ':', '-');
            if (blob.find('/') == blob.npos) {
                add(name, text::join({dir, "/blobs/", blob}));
            }
            return;
        }
    }
};

std::string scan_file() {
    const std::string home = environment("HOME");
    return home.empty() ? "" : home + "/.config/nex/models.txt";
}

std::vector<std::string> scanned_files() {
    std::vector<std::string> paths;
    const std::string list = read_start(scan_file(), 1 << 20);
    for (size_t pos = 0, end = 0; pos < list.size(); pos = end + 1) {
        end = std::min(list.find('\n', pos), list.size());
        paths.push_back(list.substr(pos, end - pos));
    }
    return paths;
}

} // namespace

std::vector<FoundModel> find_models() {
    Finder f;
    const std::string home = environment("HOME");
    const std::string own = environment("NEX_MODELS_DIR");
    for (const std::string& dir : {own, environment("OLLAMA_MODELS"), home + "/.ollama/models", std::string("/usr/share/ollama/.ollama/models")}) {
        if (!dir.empty()) {
            f.walk(dir + "/manifests", 6, &dir);
        }
    }
    if (!own.empty()) {
        f.walk(own, 3);
    }
    f.walk(".", 0);
    f.walk("models", 2);
    if (!home.empty()) {
        f.walk(home + "/models", 2);
        f.walk(home + "/Documents/nex-inference/models", 2);
        f.walk(home + "/Downloads", 2);
        f.walk(home + "/.lmstudio/models", 4);
        f.walk(home + "/.cache/lm-studio/models", 4);
        f.walk(home + "/.cache/huggingface/hub", 5);
    }
    for (const std::string& path : scanned_files()) {
        const std::string name = path.substr(path.find_last_of('/') + 1);
        if (name.size() > 5) {
            f.add(name.substr(0, name.size() - 5), path);
        }
    }
    sort_few(f.models, [](const FoundModel& a, const FoundModel& b) {
        const int order = a.name.compare(b.name);
        return order < 0 || (order == 0 && a.path < b.path);
    });
    for (size_t i = 1; i < f.models.size(); ++i) {
        if (f.models[i].name == f.models[i - 1].name) {
            f.models[i].shares_name = f.models[i - 1].shares_name = true;
        }
    }
    return std::move(f.models);
}

bool resolve_model(const std::string& name, FoundModel& out, std::string& err) {
    Finder direct;
    const std::string file = name.substr(name.find_last_of('/') + 1);
    direct.add(ends_with(lower(file), ".gguf") ? file.substr(0, file.size() - 5) : file, name);
    if (!direct.models.empty()) {
        out = direct.models[0];
        return true;
    }
    const std::vector<FoundModel> all = find_models();
    const std::string wanted = lower(name);
    std::vector<const FoundModel*> fits; // those that fit best
    int best = 1;
    for (const FoundModel& m : all) {
        const std::string known = lower(m.name);
        const int fit = m.name == name ? 4 : known == wanted ? 3 : known == wanted + ":latest" ? 2 : !name.empty() && known.find(wanted) != known.npos;
        // Copies of a model in several places count as one.
        const auto same = [&](const FoundModel* f) { return f->id == m.id || (f->name == m.name && f->size == m.size); };
        if (fit > best) {
            fits.clear();
            best = fit;
        }
        if (fit == best && std::none_of(fits.begin(), fits.end(), same)) {
            fits.push_back(&m);
        }
    }
    if (fits.size() == 1) {
        out = *fits[0];
        return true;
    }
    struct stat st{};
    if (!fits.empty()) {
        err = "\"" + name + "\" could be";
    } else if (::stat(name.c_str(), &st) == 0) {
        err = name + (S_ISDIR(st.st_mode) ? " is a directory" : S_ISREG(st.st_mode) ? " is an empty file" : " is not a file");
    } else {
        err = "no model \"" + name + "\", see nex list";
    }
    for (const FoundModel* m : fits) {
        err += (m == fits[0] ? " " : ", ") + (m->shares_name ? m->path : m->name);
    }
    return false;
}

bool scan_models(const std::string& dir, size_t& found, std::string& err) {
    const std::string file = scan_file();
    char* full = ::realpath(dir.c_str(), nullptr);
    const std::string root = full != nullptr ? full : "";
    std::free(full);
    DIR* d = file.empty() ? nullptr : ::opendir(root.c_str());
    if (d == nullptr) {
        err = file.empty() ? "HOME is not set" : text::join({"cannot read the directory ", dir, ": ", std::strerror(errno)});
        return false;
    }
    ::closedir(d);
    Finder f;
    f.walk(root, 8);
    std::string list;
    for (const std::string& path : scanned_files()) { // what was found elsewhere stays
        if (path.compare(0, root.size() + 1, root + "/") != 0) {
            list += path + "\n";
        }
    }
    for (const FoundModel& m : f.models) {
        list += m.path + "\n";
    }
    int why = 0;
    for (size_t i = file.find('/', 1); i != file.npos; i = file.find('/', i + 1)) {
        const bool failed = ::mkdir(file.substr(0, i).c_str(), 0755) != 0 && errno != EEXIST;
        why = failed && why == 0 ? errno : why; // the first error is the reason
    }
    std::FILE* out = std::fopen(file.c_str(), "w");
    const bool written = out != nullptr && std::fwrite(list.data(), 1, list.size(), out) == list.size();
    if ((out != nullptr && std::fclose(out) != 0) || !written) {
        err = text::join({"cannot write ", file, ": ", std::strerror(why != 0 ? why : errno)});
        return false;
    }
    found = f.models.size();
    return true;
}

std::string plain(std::string s) {
    for (char& c : s) {
        c = (static_cast<uint8_t>(c) < 32 && c != '\n') || c == 127 ? '?' : c;
    }
    return s;
}

std::string size_text(uint64_t bytes) {
    char buf[32];
    const double mb = static_cast<double>(bytes) / 1e6;
    std::snprintf(buf, sizeof(buf), mb < 1000 ? "%.0f MB" : "%.1f GB", mb < 1000 ? mb : mb / 1000);
    return buf;
}

} // namespace eng::app
