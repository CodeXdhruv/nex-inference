// Runs a model on token ids and prints log-probabilities or speed as JSON. For checking the engine against
// another one and for benchmarks; it uses the engine's internals, not the C API.
#include "model/model.h"
#include "runtime/executor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Options {
    const char* model = nullptr;
    const char* ids = nullptr;
    const char* logits = nullptr;
    size_t top = 10;
    size_t from = 0;
    bool one = false;
    bool bench = false;
    bool best = false;
    size_t prompt = 256;
    size_t decode = 64;
    int reps = 5;
    uint64_t pack = UINT64_MAX;
    eng::ExecParams exec;
};

int usage() {
    std::fputs(
        "usage: nex_eval MODEL IDS [options]       log-probabilities after every token\n"
        "       nex_eval MODEL --bench [options]   speed of prefill and decode\n"
        "IDS is a file (or - for stdin) with one sequence of token ids per line. One JSON line per sequence:\n"
        "  {\"top\": [[[id, logprob], ...] for each token]}\n"
        "  --top K          entries per token (10)\n"
        "  --from N         leave out the first N tokens of each sequence\n"
        "  --logits FILE    also write all logits as float32\n"
        "  --best           only the largest logit matters, as in greedy decoding; others may be -infinity\n"
        "  --one            evaluate token by token instead of in batches\n"
        "  --batch N        tokens per batch (32)\n"
        "  --threads N      (1)\n"
        "  --ctx N          context size\n"
        "  --kv f16|q8|f32  type of the KV cache\n"
        "  --float          do not round matmul inputs to int8\n"
        "  --scalar         use the portable kernels\n"
        "  --pack MB        repack at most this much of the weights\n"
        "  --min-work N     multiply-adds worth handing to another thread; 1 splits even tiny models\n"
        "  --prompt N, --decode N, --reps N   sizes for --bench (256, 64, 5)\n",
        stderr);
    return 2;
}

bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto number = [&] { return i + 1 < argc ? static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)) : 0u; };
        if (a == "--best") {
            o.best = true;
        } else if (a == "--one") {
            o.one = true;
        } else if (a == "--bench") {
            o.bench = true;
        } else if (a == "--float") {
            o.exec.float_input = true;
        } else if (a == "--scalar") {
            o.exec.backend = eng::scalar_backend();
        } else if (a == "--top") {
            o.top = number();
        } else if (a == "--from") {
            o.from = number();
        } else if (a == "--batch") {
            o.exec.n_batch = number();
        } else if (a == "--threads") {
            o.exec.n_threads = number();
        } else if (a == "--ctx") {
            o.exec.n_ctx = number();
        } else if (a == "--min-work") {
            o.exec.min_work = static_cast<int>(number());
        } else if (a == "--pack") {
            o.pack = uint64_t{number()} << 20;
        } else if (a == "--prompt") {
            o.prompt = number();
        } else if (a == "--decode") {
            o.decode = number();
        } else if (a == "--reps") {
            o.reps = static_cast<int>(number());
        } else if (a == "--logits" && i + 1 < argc) {
            o.logits = argv[++i];
        } else if (a == "--kv" && i + 1 < argc) {
            const std::string t = argv[++i];
            if (t != "f16" && t != "q8" && t != "f32") {
                return false;
            }
            o.exec.kv = t == "q8" ? eng::KvType::Q8 : t == "f32" ? eng::KvType::F32 : eng::KvType::F16;
        } else if (a.compare(0, 2, "--") == 0) {
            return false;
        } else if (o.model == nullptr) {
            o.model = argv[i];
        } else if (o.ids == nullptr) {
            o.ids = argv[i];
        } else {
            return false;
        }
    }
    return o.model != nullptr && (o.bench || o.ids != nullptr);
}

void print_top(const float* logits, uint32_t n_vocab, size_t k, std::vector<uint32_t>& order) {
    const float max = *std::max_element(logits, logits + n_vocab);
    double sum = 0.0;
    order.resize(n_vocab);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        order[i] = i;
        sum += std::exp(static_cast<double>(logits[i]) - max);
    }
    k = std::min<size_t>(k, n_vocab);
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(), [&](uint32_t a, uint32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    });
    std::putchar('[');
    for (size_t i = 0; i < k; ++i) {
        const double lp = static_cast<double>(logits[order[i]]) - max - std::log(sum);
        std::printf("%s[%u, %.5f]", i != 0 ? ", " : "", order[i], lp);
    }
    std::putchar(']');
}

int evaluate(eng::Executor& exec, const Options& o) {
    std::ifstream file;
    if (std::strcmp(o.ids, "-") != 0) {
        file.open(o.ids);
        if (!file) {
            std::fprintf(stderr, "cannot read %s\n", o.ids);
            return 1;
        }
    }
    std::istream& in = file.is_open() ? file : std::cin;
    std::ofstream raw;
    if (o.logits != nullptr) {
        raw.open(o.logits, std::ios::binary);
    }

    std::string line;
    std::vector<uint32_t> order;
    while (std::getline(in, line)) {
        std::istringstream words(line);
        std::vector<uint32_t> ids;
        for (uint32_t id = 0; words >> id;) {
            ids.push_back(id);
        }
        if (ids.empty()) {
            continue;
        }
        exec.state().reset();
        std::printf("{\"top\": [");
        const size_t step = o.one ? 1 : exec.params().n_batch;
        for (size_t i = 0; i < ids.size(); i += step) {
            const size_t n = std::min(step, ids.size() - i);
            if (!exec.eval(ids.data() + i, n, i + n > o.from ? eng::Logits::All : eng::Logits::None)) {
                std::fprintf(stderr, "bad token id, or more than %u tokens\n", exec.params().n_ctx);
                return 1;
            }
            for (size_t t = 0; t < n; ++t) {
                if (i + t < o.from) {
                    continue;
                }
                std::printf(i + t > o.from ? ", " : "");
                print_top(exec.logits(t), exec.n_vocab(), o.top, order);
                if (raw.is_open()) {
                    raw.write(reinterpret_cast<const char*>(exec.logits(t)),
                              static_cast<std::streamsize>(exec.n_vocab() * sizeof(float)));
                }
            }
        }
        std::puts("]}");
        std::fflush(stdout);
    }
    return 0;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

int bench(eng::Executor& exec, const Options& o) {
    std::vector<uint32_t> ids;
    for (uint32_t i = 0; i < o.prompt + o.decode; ++i) {
        ids.push_back((100 + i * 7919) % std::min<uint32_t>(5000, exec.n_vocab()));
    }
    const auto seconds = [] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    std::vector<double> prefill;
    std::vector<double> decode;
    for (int r = 0; r < o.reps; ++r) {
        exec.state().reset();
        const double t0 = seconds();
        bool ok = exec.eval(ids.data(), o.prompt, eng::Logits::Last);
        const double t1 = seconds();
        for (size_t i = 0; i < o.decode && ok; ++i) {
            ok = exec.eval(&ids[o.prompt + i], 1, eng::Logits::Last);
        }
        const double t2 = seconds();
        if (!ok) {
            std::fprintf(stderr, "context too small\n");
            return 1;
        }
        prefill.push_back(static_cast<double>(o.prompt) / (t1 - t0));
        decode.push_back(static_cast<double>(o.decode) / (t2 - t1));
    }
    std::printf("{\"backend\": \"%s\", \"threads\": %u, \"prompt\": %zu, \"decode\": %zu, \"reps\": %d, "
                "\"prefill_tps\": %.2f, \"decode_tps\": %.2f, \"prefill_best\": %.2f, \"decode_best\": %.2f}\n",
                exec.params().backend->name, exec.params().n_threads, o.prompt, o.decode, o.reps, median(prefill),
                median(decode), *std::max_element(prefill.begin(), prefill.end()),
                *std::max_element(decode.begin(), decode.end()));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) {
        return usage();
    }
    if (o.bench) {
        if (o.prompt == 0 || o.decode == 0 || o.reps <= 0) {
            return usage();
        }
        o.exec.n_ctx = std::max<uint32_t>(o.exec.n_ctx, static_cast<uint32_t>(o.prompt + o.decode));
    }
    eng::Model model;
    model.max_packed = o.pack;
    eng::Executor exec;
    std::string err;
    if (!model.load(o.model, err) || !exec.init(model, o.exec, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    exec.set_best_only(o.best);
    return o.bench ? bench(exec, o) : evaluate(exec, o);
}
