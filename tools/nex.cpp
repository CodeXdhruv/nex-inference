#include "engine.h"
#include "model/gguf.h"
#include "platform/platform.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct ModelEntry {
    std::string name;
    std::string source;
    fs::path path;
    uintmax_t size_bytes = 0;
};

struct StreamState {
    size_t chunks = 0;
    std::string* capture = nullptr;
};

int on_token(const char* text, size_t len, void* user) {
    auto* state = static_cast<StreamState*>(user);
    if (state) {
        state->chunks++;
        if (state->capture) {
            state->capture->append(text, len);
        }
    }
    std::fwrite(text, 1, len, stdout);
    std::fflush(stdout);
    return 0;
}

std::string get_home() {
    const char* h = std::getenv("HOME");
    if (h && h[0] != '\0') {
        return h;
    }
    const char* u = std::getenv("USERPROFILE");
    if (u && u[0] != '\0') {
        return u;
    }
    return "";
}

fs::path scan_cache_file() {
    const std::string home = get_home();
    if (home.empty()) {
        return {};
    }
    return fs::path(home) / ".config" / "nex" / "models.txt";
}

std::string format_size(uintmax_t bytes) {
    const double gb = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    char buf[32];
    if (gb >= 1.0) {
        std::snprintf(buf, sizeof(buf), "%.1f GB", gb);
    } else {
        const double mb = static_cast<double>(bytes) / (1024.0 * 1024.0);
        std::snprintf(buf, sizeof(buf), "%.0f MB", mb);
    }
    return buf;
}

std::string canonical_or_raw(const fs::path& p) {
    std::error_code ec;
    fs::path c = fs::canonical(p, ec);
    return ec ? p.string() : c.string();
}

void add_entry(std::vector<ModelEntry>& out, std::set<std::string>& seen,
               const std::string& name, const std::string& source, const fs::path& path) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) {
        return;
    }
    const std::string key = canonical_or_raw(path);
    if (seen.count(key) != 0) {
        return;
    }
    const uintmax_t sz = fs::file_size(path, ec);
    if (ec || sz == 0) {
        return;
    }
    seen.insert(key);
    out.push_back(ModelEntry{name, source, path, sz});
}

void scan_dir_for_gguf(const fs::path& dir, const std::string& source, int max_depth,
                       std::vector<ModelEntry>& out, std::set<std::string>& seen) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec) || ec) {
        return;
    }
    fs::recursive_directory_iterator it(
        dir, fs::directory_options::skip_permission_denied, ec);
    if (ec) {
        return;
    }
    for (fs::recursive_directory_iterator end; it != end; it.increment(ec)) {
        if (ec) {
            ec.clear();
            continue;
        }
        if (it.depth() > max_depth) {
            it.disable_recursion_pending();
            continue;
        }
        const fs::path p = it->path();
        const std::string fname = p.filename().string();
        if (it->is_directory(ec)) {
            if (fname == ".git" || fname == "node_modules" || fname == "build" ||
                fname == "third_party" || fname == ".venv" || fname == "Library" ||
                fname == ".Trash") {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!it->is_regular_file(ec)) {
            continue;
        }
        std::string ext = p.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
            return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
        });
        if (ext == ".gguf") {
            add_entry(out, seen, p.stem().string(), source, p);
        }
    }
}

void scan_ollama(const std::string& home, std::vector<ModelEntry>& out,
                 std::set<std::string>& seen) {
    if (home.empty()) {
        return;
    }
    const fs::path manifests = fs::path(home) / ".ollama" / "models" / "manifests";
    const fs::path blobs = fs::path(home) / ".ollama" / "models" / "blobs";
    std::error_code ec;
    if (!fs::is_directory(manifests, ec) || !fs::is_directory(blobs, ec)) {
        return;
    }

    fs::recursive_directory_iterator it(
        manifests, fs::directory_options::skip_permission_denied, ec);
    if (ec) {
        return;
    }
    for (fs::recursive_directory_iterator end; it != end; it.increment(ec)) {
        if (ec) {
            ec.clear();
            continue;
        }
        if (!it->is_regular_file(ec)) {
            continue;
        }
        std::ifstream f(it->path());
        if (!f) {
            continue;
        }
        std::string content((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
        // Find the model layer blob digest (application/vnd.ollama.image.model).
        const size_t media_pos = content.find("application/vnd.ollama.image.model");
        if (media_pos == std::string::npos) {
            continue;
        }
        const size_t digest_pos = content.find("sha256:", media_pos);
        if (digest_pos == std::string::npos || digest_pos + 71 > content.size()) {
            continue;
        }
        const std::string hex = content.substr(digest_pos + 7, 64);
        const fs::path blob = blobs / ("sha256-" + hex);
        const std::string tag = it->path().filename().string();
        const std::string model = it->path().parent_path().filename().string();
        add_entry(out, seen, model + ":" + tag, "ollama", blob);
    }
}

void load_scan_cache(std::vector<ModelEntry>& out, std::set<std::string>& seen) {
    const fs::path cache = scan_cache_file();
    if (cache.empty()) {
        return;
    }
    std::ifstream f(cache);
    if (!f) {
        return;
    }
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) {
            continue;
        }
        const fs::path p(line);
        add_entry(out, seen, p.stem().string(), "scan", p);
    }
}

std::vector<ModelEntry> discover_models() {
    std::vector<ModelEntry> out;
    std::set<std::string> seen;
    const std::string home = get_home();

    if (const char* env_dir = std::getenv("NEX_MODELS_DIR"); env_dir && env_dir[0] != '\0') {
        scan_dir_for_gguf(env_dir, "env", 3, out, seen);
    }
    scan_dir_for_gguf(".", "local", 0, out, seen);
    scan_dir_for_gguf("models", "local", 2, out, seen);

    if (!home.empty()) {
        scan_dir_for_gguf(fs::path(home) / "models", "local", 2, out, seen);
        scan_dir_for_gguf(fs::path(home) / "Documents" / "nex-inference" / "models", "local", 2, out, seen);
        scan_dir_for_gguf(fs::path(home) / "Downloads", "downloads", 2, out, seen);
        scan_dir_for_gguf(fs::path(home) / ".lmstudio" / "models", "lmstudio", 4, out, seen);
        scan_dir_for_gguf(fs::path(home) / ".cache" / "lm-studio" / "models", "lmstudio", 4, out, seen);
        scan_dir_for_gguf(fs::path(home) / ".cache" / "huggingface" / "hub", "hf", 5, out, seen);
        scan_ollama(home, out, seen);
    }

    load_scan_cache(out, seen);
    std::sort(out.begin(), out.end(), [](const ModelEntry& a, const ModelEntry& b) {
        return a.name < b.name;
    });
    return out;
}

bool resolve_model(const std::string& query, fs::path& out_path, std::string& out_name) {
    // 1. Direct file path.
    std::error_code ec;
    fs::path direct(query);
    if (fs::is_regular_file(direct, ec) && !ec) {
        out_path = direct;
        out_name = direct.stem().string();
        return true;
    }

    std::string qlow = query;
    std::transform(qlow.begin(), qlow.end(), qlow.begin(), [](unsigned char c) {
        return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    });

    const auto models = discover_models();
    // 2. Exact case-insensitive name match.
    for (const auto& m : models) {
        std::string nlow = m.name;
        std::transform(nlow.begin(), nlow.end(), nlow.begin(), [](unsigned char c) {
            return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
        });
        if (nlow == qlow) {
            out_path = m.path;
            out_name = m.name;
            return true;
        }
    }
    // 3. Partial substring match (returns first match).
    for (const auto& m : models) {
        std::string nlow = m.name;
        std::transform(nlow.begin(), nlow.end(), nlow.begin(), [](unsigned char c) {
            return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
        });
        if (nlow.find(qlow) != std::string::npos) {
            out_path = m.path;
            out_name = m.name;
            return true;
        }
    }
    return false;
}

int cmd_list() {
    const auto models = discover_models();
    if (models.empty()) {
        std::puts("No local models found. Try `nex scan` or set NEX_MODELS_DIR.");
        return 0;
    }
    std::printf("%-34s %-10s %-10s %s\n", "NAME", "SIZE", "SOURCE", "PATH");
    for (const auto& m : models) {
        std::printf("%-34s %-10s %-10s %s\n",
                    m.name.c_str(),
                    format_size(m.size_bytes).c_str(),
                    m.source.c_str(),
                    m.path.c_str());
    }
    return 0;
}

int cmd_scan() {
    const std::string home = get_home();
    if (home.empty()) {
        std::fprintf(stderr, "HOME directory not set.\n");
        return 1;
    }
    std::vector<ModelEntry> found;
    std::set<std::string> seen;
    std::printf("Scanning %s for .gguf files...\n", home.c_str());
    scan_dir_for_gguf(home, "scan", 6, found, seen);

    const fs::path cache = scan_cache_file();
    std::error_code ec;
    fs::create_directories(cache.parent_path(), ec);
    std::ofstream out(cache, std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "Could not write cache file: %s\n", cache.c_str());
        return 1;
    }
    for (const auto& m : found) {
        out << m.path.string() << '\n';
    }
    std::printf("Saved %zu model(s) to %s. Run `nex list` to view them.\n",
                found.size(), cache.c_str());
    return 0;
}

int cmd_info(const std::string& query) {
    fs::path path;
    std::string name;
    if (!resolve_model(query, path, name)) {
        std::fprintf(stderr, "Model not found: %s\nRun `nex list` to see available models.\n",
                     query.c_str());
        return 1;
    }

    eng::platform::MappedFile file;
    std::string err;
    if (!eng::platform::map_file_readonly(path.c_str(), file, err)) {
        std::fprintf(stderr, "Failed to open %s: %s\n", path.c_str(), err.c_str());
        return 1;
    }
    eng::GgufFile gguf;
    if (!eng::parse_gguf(file.data, file.size, gguf, err)) {
        std::fprintf(stderr, "Failed to parse GGUF: %s\n", err.c_str());
        return 1;
    }

    std::string arch = "unknown";
    if (const auto* v = gguf.get_kv("general.architecture")) {
        v->as_str(arch);
    }
    std::string gname = name;
    if (const auto* v = gguf.get_kv("general.name")) {
        v->as_str(gname);
    }
    uint32_t layers = 0, ctx = 0, embd = 0, ff = 0, heads = 0, kv_heads = 0;
    if (const auto* v = gguf.get_kv(arch + ".block_count")) v->as_u32(layers);
    if (const auto* v = gguf.get_kv(arch + ".context_length")) v->as_u32(ctx);
    if (const auto* v = gguf.get_kv(arch + ".embedding_length")) v->as_u32(embd);
    if (const auto* v = gguf.get_kv(arch + ".feed_forward_length")) v->as_u32(ff);
    if (const auto* v = gguf.get_kv(arch + ".attention.head_count")) v->as_u32(heads);
    if (const auto* v = gguf.get_kv(arch + ".attention.head_count_kv")) v->as_u32(kv_heads);

    std::map<std::string, size_t> type_counts;
    for (const auto& t : gguf.tensors) {
        type_counts[eng::ggml_type_name(t.type)]++;
    }

    std::printf("Name:         %s\n", gname.c_str());
    std::printf("Path:         %s\n", path.c_str());
    std::printf("File size:    %s\n", format_size(file.size).c_str());
    std::printf("Architecture: %s\n", arch.c_str());
    std::printf("Layers:       %u\n", layers);
    std::printf("Embedding:    %u (FFN: %u)\n", embd, ff);
    std::printf("Heads:        %u (KV: %u)\n", heads, kv_heads);
    std::printf("Max context:  %u\n", ctx);
    std::printf("Tensors:      %zu\n", gguf.tensors.size());
    std::printf("Types:       ");
    for (const auto& [k, v] : type_counts) {
        std::printf(" %s(%zu)", k.c_str(), v);
    }
    std::putchar('\n');
    return 0;
}

int parse_common_flags(int argc, char** argv, int start_idx, eng_params& params,
                       bool& show_stats, bool& raw_mode, std::string& system_prompt,
                       std::string& prompt_file, std::vector<std::string>& positional) {
    for (int i = start_idx; i < argc; ++i) {
        if (std::strcmp(argv[i], "--stats") == 0) {
            show_stats = true;
        } else if (std::strcmp(argv[i], "--raw") == 0) {
            raw_mode = true;
        } else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            params.n_ctx = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            params.n_threads = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--draft") == 0 && i + 1 < argc) {
            params.draft_max = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            params.temperature = std::strtof(argv[++i], nullptr);
        } else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            params.top_k = static_cast<int32_t>(std::strtol(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            params.top_p = std::strtof(argv[++i], nullptr);
        } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            params.seed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            params.max_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--gpu") == 0) {
            params.use_gpu = 1;
        } else if (std::strcmp(argv[i], "--kv") == 0 && i + 1 < argc) {
            const char* kv = argv[++i];
            if (std::strcmp(kv, "q8") == 0) {
                params.kv_type = 1;
            } else if (std::strcmp(kv, "f16") == 0) {
                params.kv_type = 0;
            } else {
                std::fprintf(stderr, "Unknown --kv type '%s' (expected 'q8' or 'f16')\n", kv);
            }
        } else if (std::strcmp(argv[i], "--json") == 0) {
            params.json_mode = 1;
        } else if (std::strcmp(argv[i], "--system") == 0 && i + 1 < argc) {
            system_prompt = argv[++i];
        } else if (std::strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) {
            prompt_file = argv[++i];
        } else {
            positional.emplace_back(argv[i]);
        }
    }
    return 0;
}

enum class ChatTemplate {
    None,
    ChatML,
    Llama3,
    Gemma,
};

const char* chat_template_name(ChatTemplate t) {
    switch (t) {
        case ChatTemplate::ChatML: return "chatml";
        case ChatTemplate::Llama3: return "llama3";
        case ChatTemplate::Gemma:  return "gemma";
        case ChatTemplate::None:   return "raw";
    }
    return "raw";
}

ChatTemplate detect_chat_template(const fs::path& path) {
    eng::platform::MappedFile file;
    std::string err;
    if (!eng::platform::map_file_readonly(path.c_str(), file, err)) {
        return ChatTemplate::None;
    }
    eng::GgufFile gguf;
    if (!eng::parse_gguf(file.data, file.size, gguf, err)) {
        return ChatTemplate::None;
    }
    std::string tmpl;
    if (const auto* v = gguf.get_kv("tokenizer.chat_template")) {
        if (v->as_str(tmpl)) {
            if (tmpl.find("<|im_start|>") != std::string::npos) {
                return ChatTemplate::ChatML;
            }
            if (tmpl.find("<|start_header_id|>") != std::string::npos) {
                return ChatTemplate::Llama3;
            }
            if (tmpl.find("<start_of_turn>") != std::string::npos) {
                return ChatTemplate::Gemma;
            }
        }
    }
    return ChatTemplate::None;
}

std::string format_system_prefix(ChatTemplate tmpl, const std::string& system_prompt) {
    if (system_prompt.empty()) {
        return "";
    }
    switch (tmpl) {
        case ChatTemplate::ChatML:
            return "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
        case ChatTemplate::Llama3:
            return "<|start_header_id|>system<|end_header_id|>\n\n" + system_prompt + "<|eot_id|>";
        case ChatTemplate::Gemma:
        case ChatTemplate::None:
            return "";
    }
    return "";
}

std::string format_user_turn(ChatTemplate tmpl, const std::string& user_msg,
                             const std::string& inline_system = "") {
    const std::string body = inline_system.empty() ? user_msg : (inline_system + "\n\n" + user_msg);
    switch (tmpl) {
        case ChatTemplate::ChatML:
            return "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n";
        case ChatTemplate::Llama3:
            return "<|start_header_id|>user<|end_header_id|>\n\n" + body +
                   "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
        case ChatTemplate::Gemma:
            return "<start_of_turn>user\n" + body + "<end_of_turn>\n<start_of_turn>model\n";
        case ChatTemplate::None:
            return body;
    }
    return body;
}

std::string format_turn_end(ChatTemplate tmpl) {
    switch (tmpl) {
        case ChatTemplate::ChatML: return "<|im_end|>\n";
        case ChatTemplate::Llama3: return "<|eot_id|>";
        case ChatTemplate::Gemma:  return "<end_of_turn>\n";
        case ChatTemplate::None:   return "";
    }
    return "";
}

std::string format_prompt(const std::string& prompt, ChatTemplate tmpl, bool raw_mode,
                          const std::string& system_prompt = "") {
    if (raw_mode || tmpl == ChatTemplate::None) {
        return prompt;
    }
    if (prompt.find("<|im_start|>") != std::string::npos ||
        prompt.find("<|start_header_id|>") != std::string::npos ||
        prompt.find("<start_of_turn>") != std::string::npos) {
        return prompt;
    }
    if (tmpl == ChatTemplate::Gemma) {
        return format_user_turn(tmpl, prompt, system_prompt);
    }
    return format_system_prefix(tmpl, system_prompt) + format_user_turn(tmpl, prompt);
}

int cmd_run(int argc, char** argv, int start_idx) {
    eng_params params = eng_default_params();
    params.n_threads = 8;
    bool show_stats = false;
    bool raw_mode = false;
    std::string system_prompt;
    std::string prompt_file;
    std::vector<std::string> pos;
    parse_common_flags(argc, argv, start_idx, params, show_stats, raw_mode, system_prompt, prompt_file, pos);

    const bool has_prompt_file = !prompt_file.empty();
    if (pos.empty() || (!has_prompt_file && pos.size() < 2)) {
        std::fprintf(stderr, "Usage: nex run [flags] <model> \"<prompt>\" [max_tokens]\n"
                             "       nex run [flags] --prompt-file <path> <model> [max_tokens]\n");
        return 1;
    }

    std::string raw_prompt;
    if (has_prompt_file) {
        std::ifstream f(prompt_file, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "Failed to open prompt file: %s\n", prompt_file.c_str());
            return 1;
        }
        raw_prompt.assign((std::istreambuf_iterator<char>(f)),
                          std::istreambuf_iterator<char>());
        if (pos.size() >= 2) {
            params.max_tokens = static_cast<uint32_t>(std::strtoul(pos[1].c_str(), nullptr, 10));
        }
    } else {
        raw_prompt = pos[1];
        if (pos.size() >= 3) {
            params.max_tokens = static_cast<uint32_t>(std::strtoul(pos[2].c_str(), nullptr, 10));
        }
    }

    fs::path path;
    std::string name;
    if (!resolve_model(pos[0], path, name)) {
        std::fprintf(stderr, "Model not found: %s\nRun `nex list` to see available models.\n",
                     pos[0].c_str());
        return 1;
    }

    const ChatTemplate tmpl = detect_chat_template(path);
    const std::string prompt = format_prompt(raw_prompt, tmpl, raw_mode, system_prompt);

    const auto t0 = std::chrono::steady_clock::now();
    eng_model* model = nullptr;
    eng_status st = eng_model_load(path.c_str(), &model);
    const auto t1 = std::chrono::steady_clock::now();
    if (st != ENG_OK) {
        std::fprintf(stderr, "Failed to load %s: %s\n", name.c_str(), eng_last_error());
        return 1;
    }

    eng_session* session = nullptr;
    st = eng_session_new(model, &params, &session);
    if (st != ENG_OK) {
        std::fprintf(stderr, "Failed to create session: %s\n", eng_last_error());
        eng_model_free(model);
        return 1;
    }

    StreamState state{};
    const auto g0 = std::chrono::steady_clock::now();
    st = eng_generate(session, prompt.c_str(), on_token, &state);
    const auto g1 = std::chrono::steady_clock::now();
    std::putchar('\n');

    if (st != ENG_OK) {
        std::fprintf(stderr, "Generation error: %s\n", eng_last_error());
    } else if (show_stats) {
        const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double gen_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
        const double tok_s = gen_ms > 0.0 ? static_cast<double>(state.chunks) / (gen_ms / 1000.0) : 0.0;
        std::fprintf(stderr, "stats: load=%.1f ms, gen=%.1f ms, tokens=%zu, speed=%.2f tok/s\n",
                     load_ms, gen_ms, state.chunks, tok_s);
    }

    eng_session_free(session);
    eng_model_free(model);
    return (st == ENG_OK) ? 0 : 1;
}

int cmd_load(int argc, char** argv, int start_idx) {
    eng_params params = eng_default_params();
    params.n_threads = 8;
    bool show_stats = false;
    bool raw_mode = false;
    std::string system_prompt;
    std::string prompt_file;
    std::vector<std::string> pos;
    parse_common_flags(argc, argv, start_idx, params, show_stats, raw_mode, system_prompt, prompt_file, pos);

    if (pos.empty()) {
        std::fprintf(stderr, "Usage: nex load [flags] <model>\n");
        return 1;
    }

    fs::path path;
    std::string name;
    if (!resolve_model(pos[0], path, name)) {
        std::fprintf(stderr, "Model not found: %s\nRun `nex list` to see available models.\n",
                     pos[0].c_str());
        return 1;
    }

    const ChatTemplate tmpl = detect_chat_template(path);
    const bool use_chat = (tmpl != ChatTemplate::None) && !raw_mode;

    const auto t0 = std::chrono::steady_clock::now();
    eng_model* model = nullptr;
    eng_status st = eng_model_load(path.c_str(), &model);
    const auto t1 = std::chrono::steady_clock::now();
    if (st != ENG_OK) {
        std::fprintf(stderr, "Failed to load %s: %s\n", name.c_str(), eng_last_error());
        return 1;
    }

    eng_session* session = nullptr;
    st = eng_session_new(model, &params, &session);
    if (st != ENG_OK) {
        std::fprintf(stderr, "Failed to create session: %s\n", eng_last_error());
        eng_model_free(model);
        return 1;
    }

    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("Loaded %s in %.1f ms (threads=%u, chat=%s). Type a prompt, '/clear' to reset, or 'exit' to quit.\n",
                name.c_str(), load_ms, params.n_threads, use_chat ? chat_template_name(tmpl) : "raw");

    bool first_turn = true;
    auto init_conversation = [&]() {
        first_turn = true;
        return use_chat ? format_system_prefix(tmpl, system_prompt) : std::string{};
    };
    std::string conversation = init_conversation();

    std::string line;
    while (true) {
        std::printf("\n> ");
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) {
            break;
        }
        if (line == "exit" || line == "quit" || line == "/bye") {
            break;
        }
        if (line == "/clear") {
            conversation = init_conversation();
            std::puts("Conversation cleared.");
            continue;
        }
        if (line.empty()) {
            continue;
        }
        std::string reply;
        StreamState state{};
        std::string prompt;
        if (use_chat) {
            const std::string inline_sys =
                (tmpl == ChatTemplate::Gemma && first_turn) ? system_prompt : std::string{};
            prompt = conversation + format_user_turn(tmpl, line, inline_sys);
            state.capture = &reply;
        } else {
            prompt = line;
        }
        const auto g0 = std::chrono::steady_clock::now();
        st = eng_generate(session, prompt.c_str(), on_token, &state);
        const auto g1 = std::chrono::steady_clock::now();
        std::putchar('\n');
        if (st != ENG_OK) {
            if (st == ENG_CONTEXT_FULL) {
                std::fprintf(stderr, "Error: context is full (%s). Run /clear to reset the conversation.\n",
                             eng_last_error());
            } else {
                std::fprintf(stderr, "Error: %s\n", eng_last_error());
            }
        } else {
            if (use_chat) {
                conversation = prompt + reply + format_turn_end(tmpl);
                first_turn = false;
            }
            if (show_stats) {
                const double gen_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
                const double tok_s = gen_ms > 0.0 ? static_cast<double>(state.chunks) / (gen_ms / 1000.0) : 0.0;
                std::fprintf(stderr, "stats: gen=%.1f ms, tokens=%zu, speed=%.2f tok/s\n",
                             gen_ms, state.chunks, tok_s);
            }
        }
    }

    eng_session_free(session);
    eng_model_free(model);
    return 0;
}

void print_help() {
    std::puts(
        "nex - simple local LLM runner powered by nex-inference\n"
        "\n"
        "Commands:\n"
        "  nex list                                 List discovered local & Ollama models\n"
        "  nex scan                                 Deep-scan HOME for .gguf files\n"
        "  nex info <model>                         Show model metadata and tensor types\n"
        "  nex load [flags] <model>                 Load model and start interactive chat\n"
        "  nex run  [flags] <model> \"<prompt>\" [n]  Generate n tokens from a prompt\n"
        "  nex help                                 Show this help message\n"
        "\n"
        "Flags:\n"
        "  --ctx N              Context window size (tokens)\n"
        "  --prompt-file <path> Read prompt text from a file (for `nex run`)\n"
        "  --threads N          CPU threads to use (default: 8)\n"
        "  --draft N            Enable greedy n-gram drafting (default: 0)\n"
        "  --temp F             Sampling temperature\n"
        "  --top-k N            Top-k sampling limit\n"
        "  --top-p F            Nucleus (top-p) sampling threshold\n"
        "  --seed N             RNG seed\n"
        "  --max-tokens N       Maximum tokens to generate\n"
        "  --gpu                Enable GPU acceleration (if built with Metal)\n"
        "  --kv q8|f16          KV cache precision (default: f16)\n"
        "  --json               Enforce valid JSON output\n"
        "  --system \"text\"      System prompt for chat models\n"
        "  --stats              Show load time and tok/s stats\n"
        "  --raw                Skip automatic chat template wrapping\n"
        "\n"
        "Interactive commands (in `nex load`):\n"
        "  /clear           Reset conversation history\n"
        "  exit, /bye       Quit the session\n"
        "\n"
        "Environment:\n"
        "  NEX_MODELS_DIR  Extra folder to search for .gguf models");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_help();
        return 0;
    }
    const std::string cmd = argv[1];
    if (cmd == "list" || cmd == "ls") {
        return cmd_list();
    }
    if (cmd == "scan") {
        return cmd_scan();
    }
    if (cmd == "info" && argc >= 3) {
        return cmd_info(argv[2]);
    }
    if (cmd == "load") {
        return cmd_load(argc, argv, 2);
    }
    if (cmd == "run") {
        return cmd_run(argc, argv, 2);
    }
    if (cmd == "help" || cmd == "--help" || cmd == "-h") {
        print_help();
        return 0;
    }
    std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    print_help();
    return 1;
}
