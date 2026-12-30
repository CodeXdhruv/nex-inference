#include "model/tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

int main() {
    eng::Tokenizer tok;

    std::vector<std::string> vocab = {
        "<bos>", "<eos>",
        "a", "b", "c", "d",
        "ab", "cd", "abcd",
        " ", "Ġ"
    };
    std::vector<std::pair<std::string, std::string>> merges = {
        {"a", "b"},
        {"c", "d"},
        {"ab", "cd"},
    };
    tok.init_vocab(vocab, merges, 0, 1, "default");

    // Empty string
    CHECK(tok.encode("").empty());
    auto bos_only = tok.encode("", true);
    CHECK(bos_only.size() == 1 && bos_only[0] == 0);

    // BPE merge chain: "abcd" -> ["ab", "cd"] -> ["abcd"]
    auto ids = tok.encode("abcd");
    CHECK(ids.size() == 1 && ids[0] == 8);
    CHECK(tok.decode(ids) == "abcd");

    // Partial merge: "ab" -> [6], "cd" -> [7]
    auto ids_ab = tok.encode("ab");
    CHECK(ids_ab.size() == 1 && ids_ab[0] == 6);
    CHECK(tok.decode(ids_ab) == "ab");

    // Round-trip with BOS
    auto ids_bos = tok.encode("ab", true);
    CHECK(ids_bos.size() == 2 && ids_bos[0] == 0 && ids_bos[1] == 6);

    // Out-of-range decode returns empty string
    CHECK(tok.decode_token(999999).empty());

    // SentencePiece ("llama") mode used by Gemma
    {
        eng::Tokenizer spm;
        std::vector<std::string> spm_vocab = {
            "<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>",
            "\xE2\x96\x81", "h", "i", "hi", "\xE2\x96\x81hi", "<0x21>"
        };
        std::vector<float> spm_scores = {
            0.0f, 0.0f, 0.0f, 0.0f,
            -1.0f, -2.0f, -2.0f, 5.0f, 10.0f, -3.0f
        };
        spm.init_vocab(spm_vocab, {}, 0, 1, "default", true, spm_scores);
        CHECK(spm.is_spm());
        auto spm_ids = spm.encode(" hi!", false);
        CHECK(spm_ids.size() == 2 && spm_ids[0] == 8 && spm_ids[1] == 9);
        CHECK(spm.decode(spm_ids) == " hi!");
    }

    std::puts("test_tokenizer: PASS");
    return 0;
}
