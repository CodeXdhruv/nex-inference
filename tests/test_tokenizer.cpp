#include "model/tokenizer.h"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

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
    assert(tok.encode("").empty());
    auto bos_only = tok.encode("", true);
    assert(bos_only.size() == 1 && bos_only[0] == 0);

    // BPE merge chain: "abcd" -> ["ab", "cd"] -> ["abcd"]
    auto ids = tok.encode("abcd");
    assert(ids.size() == 1 && ids[0] == 8);
    assert(tok.decode(ids) == "abcd");

    // Partial merge: "ab" -> [6], "cd" -> [7]
    auto ids_ab = tok.encode("ab");
    assert(ids_ab.size() == 1 && ids_ab[0] == 6);
    assert(tok.decode(ids_ab) == "ab");

    // Round-trip with BOS
    auto ids_bos = tok.encode("ab", true);
    assert(ids_bos.size() == 2 && ids_bos[0] == 0 && ids_bos[1] == 6);

    // Out-of-range decode returns empty string
    assert(tok.decode_token(999999).empty());

    std::puts("test_tokenizer: PASS");
    return 0;
}
