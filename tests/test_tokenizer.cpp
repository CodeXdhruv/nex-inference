// Tokenizers on small vocabularies made up here. The splits below were computed by llama.cpp, the rest follows its code.
#include "model/pretokenizer.h"
#include "model/tokenizer.h"
#include "tiny_model.h"

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

using eng::Tokenizer;
using eng::TokenizerData;
using Ids = std::vector<uint32_t>;

namespace {

constexpr uint32_t kNone = Tokenizer::kNone;
enum Type : int32_t { Normal = 1, Unknown, Control, UserDefined, Unused, Byte }; // of tokens, as in GGUF

struct Vocab {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    std::vector<std::string> merges;
    TokenizerData d;

    // The 256 bytes in GPT-2's alphabet: id = byte.
    static Vocab bytes(const std::string& pre) {
        Vocab v;
        uint32_t next = 256;
        for (uint32_t b = 0; b < 256; ++b) {
            const bool printable = (b > 32 && b < 127) || (b > 160 && b != 173);
            std::string s;
            eng::append_utf8(s, printable ? b : next++);
            v.add(s);
        }
        v.d.pre = pre;
        return v;
    }
    uint32_t add(const std::string& text, int32_t type = Normal) {
        tokens.push_back(text);
        types.push_back(type);
        return static_cast<uint32_t>(tokens.size() - 1);
    }
    // The merge and its result.
    uint32_t merge(const std::string& left, const std::string& right) {
        merges.push_back(left + " " + right);
        return add(left + right);
    }
    bool build(Tokenizer& t, std::string& err) {
        const std::vector<std::string_view> token_views(tokens.begin(), tokens.end());
        const std::vector<std::string_view> merge_views(merges.begin(), merges.end());
        d.tokens = &token_views;
        d.merges = &merge_views;
        d.types = types;
        return t.build(d, err);
    }
    Tokenizer build() {
        Tokenizer t;
        std::string err;
        if (!build(t, err)) std::fprintf(stderr, "%s\n", err.c_str());
        CHECK(err.empty());
        return t;
    }
};

struct Split {
    const char* pre;   // names of rules, separated by spaces
    const char* words; // of the text, separated by \u00A6
};

// All rules on the same four texts. Rules that look alike differ somewhere here.
const Split kSplits[] = {
    {"flint kimi-k2", "I'VE¦x¦ he's¦y¦ ¦123¦456¦7¦ v¦2¦.¦0¦\n\n¦ ¦ camelCaseHTML¦ x¦=='¦y¦'//\r\n¦ .¦net¦!?\n¦/¦ ¦12¦\t\t¦ a¦ b¦9¦  "},
    {"default", "I¦'¦VEx¦ he¦'¦sy¦ ¦123¦456¦7¦ v¦2¦.¦0¦\n\n ¦ camelCaseHTML¦ x¦=='¦y¦'//¦\r\n ¦.¦net¦!?¦\n¦/¦ ¦12¦\t\t¦ a¦ b¦9¦  "},
    {"minicpm5 llama3 jais-2 dbrx glm4 k2-horizon", "I¦'VE¦x¦ he¦'s¦y¦ ¦123¦456¦7¦ v¦2¦.¦0¦\n\n¦ ¦ camelCaseHTML¦ x¦=='¦y¦'//\r\n¦ .¦net¦!?\n¦/¦ ¦12¦\t\t¦ a¦ b¦9¦  "},
    {"deepseek-llm", "I¦'¦VEx¦ he¦'¦sy¦ ¦1234567¦ v¦2¦.¦0¦\n¦\n¦ ¦ camelCaseHTML¦ x¦=='¦y¦'//¦\r¦\n¦ .¦net¦!?¦\n¦/¦ ¦12¦\t\t¦ a¦ b¦9¦  "},
    {"deepseek-coder", "I¦'¦VEx¦ he¦'¦sy¦ ¦1¦2¦3¦4¦5¦6¦7¦ v¦2¦.¦0¦\n¦\n¦ ¦ camelCaseHTML¦ x¦==¦'¦y¦'//¦\r¦\n¦ .¦net¦!?¦\n¦/¦ ¦1¦2¦\t\t¦ a¦ b¦9¦  "},
    {"deepseek-v3", "I¦'VEx¦ he¦'sy¦ ¦123¦456¦7¦ v¦2¦.¦0¦\n\n¦ ¦ camelCaseHTML¦ x¦=='¦y¦'//\r\n¦ .¦net¦!?\n¦/¦ ¦12¦\t\t¦ a¦ b¦9¦  "},
    {"spark2_5", "I¦'VEx¦ he¦'sy¦ ¦1¦2¦3¦4¦5¦6¦7¦ v¦2¦.¦0¦\n¦\n¦ ¦ camelCaseHTML¦ x¦=='¦y¦'//¦\r¦\n¦ .¦net¦!?¦\n¦/¦ ¦1¦2¦\t\t¦ a¦ b¦9¦  "},
    {"youtu", "I'VE¦x¦ he's¦y¦ ¦1¦2¦3¦4¦5¦6¦7¦ v¦2¦.¦0¦\n\n¦ ¦ camelCaseHTML¦ x¦=='¦y¦'//\r\n¦ .¦net¦!?\n/¦ ¦1¦2¦\t\t¦ a¦ b¦9¦  "},
    {"falcon", "I¦'¦VEx¦ he¦'¦sy¦ ¦123¦456¦7¦ v¦2¦.¦0¦\n\n ¦ camelCaseHTML¦ x¦=='¦y¦'//¦\r\n ¦.¦net¦!?¦\n¦/¦ 12¦\t\t¦ a¦ b¦9¦  "},
    {"starcoder", "I¦'¦VEx¦ he¦'s¦y¦ ¦1¦2¦3¦4¦5¦6¦7¦ v¦2¦.¦0¦\n\n ¦ camelCaseHTML¦ x¦=='¦y¦'//¦\r\n¦ .¦net¦!?¦\n¦/¦ ¦1¦2¦\t\t¦ a¦ b¦9¦  "},
    {"gpt-2", "I¦'¦VEx¦ he¦'s¦y¦ 1234567¦ v¦2¦.¦0¦\n\n ¦ camelCaseHTML¦ x¦=='¦y¦'//¦\r\n¦ .¦net¦!?¦\n¦/¦ 12¦\t\t¦ a¦ b¦9¦  "},
    {"gemma4 sarvam-moe", "I'VEx▁he'sy▁1234567▁v2.0¦\n\n¦▁▁camelCaseHTML▁x=='y'//\r¦\n¦▁.net!?¦\n¦/▁12\t\t▁a▁b9▁▁"},
    {"qwen2 qwen35", "I¦'VE¦x¦ he¦'s¦y¦ ¦1¦2¦3¦4¦5¦6¦7¦ v¦2¦.¦0¦\n\n¦ ¦ camelCaseHTML¦ x¦=='¦y¦'//\r\n¦ .¦net¦!?\n¦/¦ ¦1¦2¦\t\t¦ a¦ b¦9¦  "},
    {"poro-chat", "I'VEx¦ he'sy¦ 1234567¦ v2¦.¦0¦\n\n ¦ camelCaseHTML¦ x=='y'//¦\r\n .¦net¦!?\n¦/¦ 12¦\t\t¦ a¦ b9¦  "},
    {"viking", "I'VEx¦ he'sy¦ ¦1¦2¦3¦4¦5¦6¦7¦ v¦2¦.¦0¦\n\n ¦ camelCaseHTML¦ x=='y'//¦\r\n .¦net¦!?\n¦/¦ ¦1¦2¦\t\t¦ a¦ b¦9¦  "},
    {"tekken", "I¦'VEx¦ he¦'sy¦ ¦1¦2¦3¦4¦5¦6¦7¦ v¦2¦.¦0¦\n\n¦ ¦ camel¦Case¦HTML¦ x¦=='¦y¦'//\r\n¦ .¦net¦!?\n/¦ ¦1¦2¦\t\t¦ a¦ b¦9¦  "},
    {"exaone-moe", "I¦'VE¦x he¦'s¦y¦ ¦1¦2¦3¦4¦5¦6¦7¦ v¦2¦.¦0¦\n\n¦ ¦ camelCaseHTML x¦=='¦y¦'//\r¦\n¦ .¦net¦!?\n¦/¦ ¦1¦2¦\t\t¦ a b¦9¦  "},
    {"gpt-4o granite-embed-multi-97m", "I'VE¦x¦ he's¦y¦ ¦123¦456¦7¦ v¦2¦.¦0¦\n\n¦ ¦ camel¦Case¦HTML¦ x¦=='¦y¦'//\r\n¦ .¦net¦!?\n/¦ ¦12¦\t\t¦ a¦ b¦9¦  "},
    {"tiny_aya", "I'VE¦x¦ he's¦y¦ ¦1¦234¦567¦ v¦2¦.¦0¦\n\n¦ ¦ camelCaseHTML¦ x¦=='¦y¦'//\r\n¦ .¦net¦!?\n/¦ ¦12¦\t\t¦ a¦ b¦9¦  "},
    {"superbpe", "I'VEx he'sy ¦1¦234¦567¦ v¦2¦.¦0¦\n\n  camelCaseHTML x=='y'//\r\n .net!?\n/ ¦12¦\t\t a b¦9¦  "},
    {"seed-coder", "I¦'VE¦x¦ he¦'s¦y¦ ¦1¦2¦3¦4¦5¦6¦7¦ v¦2¦.¦0¦\n\n¦ ¦ camelCaseHTML¦ x¦=='¦y¦'//¦\r\n¦ .¦net¦!?¦\n¦/¦ ¦1¦2¦\t\t¦ a¦ b¦9¦  "},
    {"ufakzeka", "I¦'VEx¦ he¦'sy¦ ¦1¦2¦3¦4¦5¦6¦7¦ v¦2¦.¦0¦\n\n¦ ¦ camelCaseHTML¦ x¦=='¦y¦'//\r\n¦ .¦net¦!?\n¦/¦ ¦1¦2¦\t\t¦ a¦ b¦9¦  "},
    {"afmoe", "I¦'VEx¦ he¦'sy¦ ¦1¦234¦567¦ v¦2¦.¦0¦\n\n¦ ¦ camelCaseHTML¦ x¦=='¦y¦'//\r\n¦ .¦net¦!?\n¦/¦ ¦12¦\t\t¦ a¦ b¦9¦  "},
    {"laguna", "I¦'VE¦x¦ he¦'s¦y¦ ¦1¦2¦3¦4¦5¦6¦7¦ v¦2¦.¦0¦\n\n¦ ¦ camelCaseHTML¦ x¦=='¦y¦'//\r¦\n¦ .¦net¦!?¦\n¦/¦ ¦1¦2¦\t\t¦ a¦ b¦9¦  "},
    {"flint", "it¦'\u017Fx¦ Éa¦ e\u0301x¦ a\u0308¦ ¦½٣٤¦ ¦中文字¦abc¦ ¦カナ¦ㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200Dz¦\u3000¦!»…¦ A¦ ¦1¦ +$"},
    {"default", "it¦'¦\u017Fx¦ Éa¦ e¦\u0301¦x¦ a¦\u0308¦ ¦½٣٤¦ 中文字abc¦ カナㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200D¦z¦\u3000¦!»…¦ A¦ ¦1¦ ¦+$"},
    {"minicpm5 llama3 jais-2 dbrx glm4", "it¦'\u017Fx¦ Éa¦ e¦\u0301x¦ a¦\u0308¦ ¦½٣٤¦ 中文字abc¦ カナㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200Dz¦\u3000¦!»…¦ A¦ ¦1¦ +$"},
    {"deepseek-llm", "it¦'¦\u017F¦x¦ É¦a¦ e¦\u0301¦x¦ a¦\u0308 ¦½٣٤¦ ¦中文字¦abc¦ ¦カナㄅ한국어¦，¦。“¦q¦”¦ ¦ไทย\u200D¦z¦\u3000!¦»¦…¦ A¦ ¦1¦ +$"},
    {"deepseek-coder", "it¦'¦\u017Fx¦ Éa¦ e¦\u0301¦x¦ a¦\u0308 ¦½¦٣¦٤¦ ¦中文字¦abc¦ ¦カナㄅ한국어¦，¦。“¦q¦”¦ ¦ไทย¦\u200D¦z¦\u3000!»¦…¦ A¦ ¦1¦ +$"},
    {"deepseek-v3", "it¦'¦\u017Fx¦ Éa¦ e\u0301x¦ a\u0308¦ ¦½٣٤¦ ¦中文字¦abc¦ ¦カナ¦ㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200Dz¦\u3000¦!»…¦ A¦ ¦1¦ +$"},
    {"spark2_5", "it¦'¦\u017Fx¦ Éa¦ e\u0301x¦ a\u0308¦ ¦½¦٣¦٤¦ ¦中文字¦abc¦ ¦カナ¦ㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200Dz¦\u3000¦!»…¦ A¦ ¦1¦ +$"},
    {"youtu", "it¦'\u017Fx¦ Éa¦ e\u0301x¦ a\u0308¦ ¦½¦٣¦٤¦ ¦中文字¦abc¦ ¦カナ¦ㄅ¦한국어¦，。“¦q¦”¦ ไทย¦\u200Dz¦\u3000¦!»¦…¦ A¦ ¦1¦ +$"},
    {"falcon", "it¦'¦\u017Fx¦ Éa¦ e¦\u0301¦x¦ a¦\u0308¦ ½٣٤¦ 中文字abc¦ カナㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200D¦z¦\u3000¦!»…¦ A¦ 1¦ ¦+$"},
    {"starcoder", "it¦'¦\u017Fx¦ Éa¦ e¦\u0301¦x¦ a¦\u0308¦ ¦½¦٣¦٤¦ 中文字abc¦ カナㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200D¦z¦\u3000¦!»…¦ A¦ ¦1¦ +$"},
    {"gpt-2", "it¦'¦\u017Fx¦ Éa¦ e¦\u0301¦x¦ a¦\u0308¦ ½٣٤¦ 中文字abc¦ カナㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200D¦z¦\u3000¦!»…¦ A¦ 1¦ +$"},
    {"gemma4 sarvam-moe", "it'\u017Fx▁Éa▁e\u0301x▁a\u0308▁½٣٤▁中文字abc▁カナㄅ한국어，。“q”▁ไทย\u200Dz\u3000!»…▁A▁1▁+$"},
    {"qwen2 seed-coder ufakzeka laguna", "it¦'\u017Fx¦ Éa¦ e¦\u0301x¦ a¦\u0308¦ ¦½¦٣¦٤¦ 中文字abc¦ カナㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200Dz¦\u3000¦!»…¦ A¦ ¦1¦ +$"},
    {"qwen35 tekken", "it¦'\u017Fx¦ Éa¦ e\u0301x¦ a\u0308¦ ¦½¦٣¦٤¦ 中文字abc¦ カナㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200Dz¦\u3000¦!»…¦ A¦ ¦1¦ +$"},
    {"poro-chat", "it'\u017Fx¦ Éa¦ e\u0301x¦ a\u0308¦ ½٣٤¦ 中文字abc¦ カナㄅ한국어¦，。¦“q”¦ ไทย\u200Dz¦\u3000!¦»¦…¦ A¦ 1¦ +$"},
    {"viking", "it'\u017Fx¦ Éa¦ e\u0301x¦ a\u0308¦ ¦½¦٣¦٤¦ 中文字abc¦ カナㄅ한국어¦，。¦“q”¦ ไทย\u200Dz¦\u3000!¦»¦…¦ A¦ ¦1¦ +$"},
    {"exaone-moe", "it¦'\u017Fx Éa e\u0301x a\u0308¦ ¦½¦٣¦٤¦ 中文字abc カナㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200Dz¦\u3000¦!»…¦ A¦ ¦1¦ +$"},
    {"gpt-4o granite-embed-multi-97m tiny_aya", "it¦'\u017Fx¦ Éa¦ e\u0301x¦ a\u0308¦ ¦½٣٤¦ 中文字abc¦ カナㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200Dz¦\u3000¦!»…¦ A¦ ¦1¦ +$"},
    {"superbpe", "it'\u017Fx Éa e\u0301x a\u0308 ¦½٣٤¦ 中文字abc カナㄅ한국어，。“q” ไทย\u200Dz\u3000!»… A ¦1¦ +$"},
    {"kimi-k2", "it¦'\u017Fx¦ Éa¦ e¦\u0301x¦ a¦\u0308¦ ¦½٣٤¦ ¦中文字¦abc¦ カナㄅ한국어¦，。“¦q¦”¦ ไทย¦\u200Dz¦\u3000¦!»…¦ A¦ ¦1¦ +$"},
    {"afmoe", "it¦'¦\u017Fx¦ Éa¦ e\u0301x¦ a\u0308¦ ¦½٣٤¦ ¦中文字¦abc¦ ¦カナ¦ㄅ¦한국어¦，。“¦q¦”¦ ¦ไ¦ทย¦\u200Dz¦\u3000¦!»…¦ A¦ ¦1¦ +$"},
    {"k2-horizon", "it¦'\u017F¦x¦ Éa¦ e\u0301x¦ a\u0308¦ ¦½٣٤¦ 中文字abc¦ カナㄅ한국어¦，。“¦q¦”¦ ไทย\u200Dz¦\u3000¦!»…¦ A¦ ¦1¦ +$"},
    {"flint minicpm5 llama3 jais-2 qwen2 qwen35 dbrx glm4 tekken gpt-4o granite-embed-multi-97m tiny_aya ufakzeka laguna k2-horizon", "aᄀbကcកd¦⼀e㐀fｱg¦ xㄱaㄅb한c¦ a¦—b¦‘c¦︰d¦！e¦：f¦/¦ g¦(h¦,i¦|j¦،k¦۔l¦।m¦ -^-|-~-`-\r¦-¥！⼀¥：¥¦  "},
    {"default", "aᄀbကcកd¦⼀¦e㐀fｱg¦ xㄱaㄅb한c¦ a¦—¦b¦‘¦c¦︰¦d¦！¦e¦：¦f¦/¦ g¦(¦h¦,¦i¦|¦j¦،¦k¦۔¦l¦।¦m¦ ¦-^-|-~-¦`¦-¦\r¦-¦¥¦！¦⼀¥¦：¦¥¦  "},
    {"deepseek-llm", "a¦ᄀ¦b¦က¦c¦ក¦d¦⼀¦e¦㐀¦f¦ｱ¦g¦ x¦ㄱ¦a¦ㄅ¦b¦한¦c¦ a¦—¦b¦‘¦c¦︰¦d¦！¦e¦：¦f¦/¦ g¦(¦h¦,¦i¦|¦j¦،¦k¦۔¦l¦।¦m¦ -^-|-~-`-¦\r¦-¦¥¦！¦⼀¦¥¦：¦¥¦  "},
    {"deepseek-coder", "a¦ᄀ¦b¦က¦c¦ក¦d¦⼀¦e¦㐀¦fｱg¦ x¦ㄱ¦a¦ㄅ¦b¦한¦c¦ a¦—¦b¦‘¦c¦︰¦d¦！¦e¦：¦f¦/¦ g¦(¦h¦,¦i¦|¦j¦،¦k¦۔¦l¦।¦m¦ -¦^¦-¦|¦-¦~¦-¦`¦-¦\r¦-¦¥¦！¦⼀¦¥¦：¦¥  "},
    {"deepseek-v3", "aᄀbကcកd¦⼀¦e㐀fｱg¦ xㄱaㄅb한c¦ a¦—¦b¦‘¦c¦︰¦d¦！¦e¦：¦f¦/¦ g¦(h¦,i¦|j¦،¦k¦۔¦l¦।¦m¦ -^-|-~-`-\r¦-¥！⼀¥：¥¦  "},
    {"spark2_5", "aᄀbကcកd¦⼀¦e㐀fｱg¦ xㄱaㄅb한c¦ a¦—¦b¦‘¦c¦︰¦d¦！¦e¦：¦f¦/¦ g¦(h¦,i¦|j¦،¦k¦۔¦l¦।¦m¦ -^-|-~-`-¦\r¦-¥！⼀¥：¥¦  "},
    {"youtu", "aᄀbကcកd¦⼀e㐀fｱg¦ x¦ㄱ¦a¦ㄅ¦b¦한¦c¦ a¦—¦b¦‘¦c¦︰¦d¦！¦e¦：¦f¦/¦ g¦(h¦,i¦|j¦،k¦۔l¦।m¦ -^-|-~-`-\r¦-¥¦！¦⼀¥¦：¦¥¦  "},
    {"falcon", "aᄀbကcកd¦⼀¦e㐀fｱg¦ xㄱaㄅb한c¦ a¦—¦b¦‘¦c¦︰¦d¦！¦e¦：¦f¦/¦ g¦(¦h¦,¦i¦|¦j¦،¦k¦۔¦l¦।¦m¦ ¦-^-|-~-`-¦\r¦-¦¥¦！¦⼀¥¦：¦¥¦  "},
    {"starcoder gpt-2", "aᄀbကcកd¦⼀¦e㐀fｱg¦ xㄱaㄅb한c¦ a¦—¦b¦‘¦c¦︰¦d¦！¦e¦：¦f¦/¦ g¦(¦h¦,¦i¦|¦j¦،¦k¦۔¦l¦।¦m¦ -^-|-~-`-¦\r¦-¥！⼀¥：¥¦  "},
    {"gemma4 sarvam-moe", "aᄀbကcកd⼀e㐀fｱg▁xㄱaㄅb한c▁a—b‘c︰d！e：f/▁g(h,i|j،k۔l।m▁-^-|-~-`-\r-¥！⼀¥：¥▁▁"},
    {"poro-chat viking", "aᄀbကcកd⼀e㐀fｱg¦ xㄱaㄅb한c¦ a—b‘c︰d！e：f/¦ g¦(¦h¦,¦i¦|¦j¦،¦k¦۔¦l¦।¦m¦ -^-¦|¦-~-`-¦\r¦-¥！⼀¥：¥¦  "},
    {"exaone-moe", "aᄀbကcកd¦⼀e㐀fｱg xㄱaㄅb한c a¦—b¦‘c¦︰d¦！e¦：f¦/¦ g¦(h¦,i¦|j¦،k¦۔l¦।m¦ -^-|-~-`-\r¦-¥！⼀¥：¥¦  "},
    {"superbpe", "aᄀbကcកd⼀e㐀fｱg xㄱaㄅb한c a—b‘c︰d！e：f/ g(h,i|j،k۔l।m -^-|-~-`-\r-¥！⼀¥：¥  "},
    {"seed-coder", "aᄀbကcកd¦⼀e㐀fｱg¦ xㄱaㄅb한c¦ a¦—b¦‘c¦︰d¦！e¦：f¦/¦ g¦(h¦,i¦|j¦،k¦۔l¦।m¦ -^-|-~-`-¦\r¦-¥！⼀¥：¥¦  "},
    {"kimi-k2", "aᄀbကcកd¦⼀e¦㐀¦fｱg¦ xㄱaㄅb한c¦ a¦—b¦‘c¦︰d¦！e¦：f¦/¦ g¦(h¦,i¦|j¦،k¦۔l¦।m¦ -^-|-~-`-\r¦-¥！⼀¥：¥¦  "},
    {"afmoe", "a¦ᄀ¦b¦က¦c¦ក¦d¦⼀¦e¦㐀¦f¦ｱ¦g¦ xㄱaㄅb¦한¦c¦ a¦—¦b¦‘¦c¦︰¦d¦！¦e¦：¦f¦/¦ g¦(h¦,i¦|j¦،¦k¦۔¦l¦।¦m¦ -^-|-~-`-\r¦-¥！¦⼀¦¥：¥¦  "},
    {"flint minicpm5 llama3 deepseek-v3 youtu qwen2 qwen35 dbrx glm4 tekken exaone-moe gpt-4o granite-embed-multi-97m tiny_aya seed-coder kimi-k2 ufakzeka afmoe k2-horizon", "\n \n   \n¦      ¦ ok¦         "},
    {"default falcon starcoder gpt-2 poro-chat viking", "\n \n   \n      ¦ ok¦         "},
    {"deepseek-llm deepseek-coder laguna", "\n¦ ¦\n¦   ¦\n¦      ¦ ok¦         "},
    {"spark2_5", "\n¦ \n   \n      ¦ ok¦         "},
    {"jais-2", "\n \n   \n¦    ¦  ¦ ok¦        ¦ "},
    {"gemma4 sarvam-moe", "\n¦▁¦\n¦▁▁▁¦\n¦▁▁▁▁▁▁▁ok▁▁▁▁▁▁▁▁▁"},
    {"superbpe", "\n \n   \n       ok         "},
};

void test_splits() {
    const std::string bar = "\u00A6";
    for (const Split& split : kSplits) {
        std::string text;
        std::vector<uint32_t> want;
        std::vector<eng::Char> chars;
        for (std::string rest = split.words; !rest.empty();) {
            const size_t n = std::min(rest.find(bar), rest.size());
            text += rest.substr(0, n);
            chars.clear();
            eng::read_utf8(text, chars);
            want.push_back(static_cast<uint32_t>(chars.size()));
            rest.erase(0, n + bar.size());
        }
        std::string names = split.pre;
        while (!names.empty()) {
            const std::string name = names.substr(0, names.find(' '));
            names.erase(0, name.size() + 1);
            const eng::PreType* type = eng::find_pre_type(name);
            CHECK(type != nullptr);
            std::vector<uint32_t> ends;
            eng::split_words(*type, chars, ends);
            if (ends != want) std::fprintf(stderr, "%s: %s\n", name.c_str(), split.words);
            CHECK(ends == want);
        }
    }
    CHECK(eng::find_pre_type("") == eng::find_pre_type("default"));
    CHECK(eng::find_pre_type("something") == nullptr && eng::find_pre_type("qwen") == nullptr);
}

void test_merges() {
    Vocab v = Vocab::bytes("gpt-2");
    const uint32_t bc = v.merge("b", "c");
    const uint32_t ab = v.merge("a", "b");
    const uint32_t abab = v.merge("ab", "ab");
    const uint32_t aa = v.merge("a", "a");
    v.merges.push_back("x y"); // makes a word that is no token
    v.merges.push_back("a a"); // the first of equal merges counts
    v.add("abc");              // no merge leads there
    const Tokenizer t = v.build();
    CHECK((t.encode("abc") == Ids{'a', bc})); // the best rank first, not the leftmost place
    CHECK((t.encode("ababab") == Ids{abab, ab}));
    CHECK((t.encode("aaa") == Ids{aa, 'a'}));
    CHECK((t.encode("xyxy") == Ids{'x', 'y', 'x', 'y'}));
    CHECK((t.encode("ab ab") == Ids{ab, ' ', ab}));
    CHECK(t.encode("").empty());

    // Words of this length need a queue: trying all pairs after every merge would take minutes.
    std::string word;
    for (int i = 0; i < 200000; ++i) word += "ab";
    CHECK(t.encode(word) == Ids(100000, abab));

    std::string all;
    for (int b = 0; b < 128; ++b) all += static_cast<char>(b);
    all += "\u00E9\u4E2D\U0001F600";
    CHECK(t.decode(t.encode(all)) == all);
    CHECK((t.encode("\u00E9") == Ids{0xC3, 0xA9}));
    CHECK((t.encode("\xC3") == Ids{0xEF, 0xBF, 0xBD})); // U+FFFD for what is not UTF-8
    CHECK((t.encode("\xF0\x9F\x98" "a") == Ids{0xEF, 0xBF, 0xBD, 0xEF, 0xBF, 0xBD, 0xEF, 0xBF, 0xBD, 'a'}));
}

void test_whole_words() {
    for (const char* pre : {"llama-bpe", "tekken", "glm4", "youtu", "minicpm5", "granite-embed-multi-97m", "gpt-2", "qwen2"}) {
        Vocab v = Vocab::bytes(pre);
        const uint32_t word = v.add("abc");
        const bool whole = std::string(pre) != "gpt-2" && std::string(pre) != "qwen2";
        CHECK(v.build().encode("abc") == (whole ? Ids{word} : Ids{'a', 'b', 'c'}));
    }
}

void test_special_tokens() {
    Vocab v = Vocab::bytes("gpt-2");
    const uint32_t end = v.add("<|end_x|>", Control);
    const uint32_t think = v.add("<think>", UserDefined);
    const uint32_t thinking = v.add("<think>ing", UserDefined);
    const uint32_t part = v.add("ing<", Control);
    const uint32_t unk = v.add("<unk>", Unknown);
    v.add("<|plain|>");
    v.add("<|unused|>", Unused);
    const Tokenizer t = v.build();
    CHECK((t.encode("a<|end_x|><think>b") == Ids{'a', end, think, 'b'}));
    CHECK((t.encode("<think>ing<") == Ids{thinking, '<'})); // the longest one, not the first in the vocabulary
    CHECK((t.encode("ing<think>") == Ids{'i', 'n', 'g', think}));
    CHECK((t.encode("ing<<unk>") == Ids{part, unk}));
    CHECK(t.encode("<|end_x|").size() == 8 && t.encode("<|plain|>").size() == 9 && t.encode("<|unused|>").size() == 10);

    // Text of others: control tokens in it are text.
    CHECK((t.encode("a<|end_x|>", false, false) == Ids{'a', '<', '|', 'e', 'n', 'd', '_', 'x', '|', '>'}));
    CHECK((t.encode("<think>", false, false) == Ids{think}));
    CHECK((t.encode("ing<", false, false) == Ids{'i', 'n', 'g', '<'}));

    CHECK(t.is_control(end) && t.is_control(unk) && !t.is_control(think) && !t.is_control('a') && !t.is_control(kNone));
    CHECK(t.find("<think>") == think && t.find("nothing") == kNone);

    // A token that is a prefix of another one is still found when the longer one does not fit.
    Vocab w = Vocab::bytes("gpt-2");
    const uint32_t a = w.add("[[", Control);
    const uint32_t b = w.add("[[a]]", UserDefined);
    const uint32_t c = w.add("]][[ab", Control);
    const Tokenizer u = w.build();
    CHECK((u.encode("[[a]][[a") == Ids{b, a, 'a'}));
    CHECK((u.encode("[[a]][[ab") == Ids{a, 'a', c})); // the longest one wins wherever it is
    CHECK((u.encode("[[a]") == Ids{a, 'a', ']'}));
}

void test_strip() {
    // White space next to special tokens belongs to them in Phi-3, except for three of them.
    Vocab v = Vocab::bytes("gpt-2");
    const uint32_t user = v.add("<|user|>", Control);
    const uint32_t s = v.add("<s>", Control);
    CHECK((v.build().encode("<|user|> \n a") == Ids{user, ' ', '\n', ' ', 'a'}));
    v.d.file_name = "Phi-3 mini";
    CHECK((v.build().encode("a <|user|> \n b<s> c") == Ids{'a', ' ', user, 'b', s, ' ', 'c'}));

    Vocab w = Vocab::bytes("jina-v2-code");
    const uint32_t mask = w.add("<mask>", Control);
    CHECK((w.build().encode("a  <mask> b") == Ids{'a', mask, ' ', 'b'}));
}

void test_bos() {
    const auto bos = [](const std::string& pre, int add) {
        Vocab v = Vocab::bytes(pre);
        v.d.bos = v.add("<s>", Control);
        v.d.add_bos = add;
        return v.build().add_bos();
    };
    for (const char* pre : {"llama-bpe", "llama3", "tekken", "lfm2", "falcon-h1", "pixtral"}) CHECK(bos(pre, -1) && !bos(pre, 0));
    for (const char* pre : {"", "qwen2", "gpt-2", "gpt-4o", "deepseek-v3", "smaug-bpe"}) CHECK(!bos(pre, -1) && bos(pre, 1));
    CHECK(bos("gemma4", 0)); // files say no by mistake

    Vocab v = Vocab::bytes("llama-bpe");
    CHECK(!v.build().add_bos()); // there is none
    v.d.bos = v.d.eos = v.add("<s>", Control);
    v.d.add_eos = 1;
    const Tokenizer t = v.build();
    CHECK(t.bos_id() == 256 && t.eos_id() == 256 && t.add_eos());
    CHECK((t.encode("a", t.add_bos()) == Ids{256, 'a'}) && (t.encode("", true) == Ids{256}));
}

// The tokens of a vocabulary that end an answer.
std::string ends(Vocab v) {
    const Tokenizer t = v.build();
    std::string out;
    for (uint32_t id = 0; id < t.vocab_size(); ++id) {
        if (t.is_end(id)) out += v.tokens[id] + " ";
    }
    CHECK(!t.is_end(t.vocab_size()) && !t.is_end(kNone));
    return out;
}

void test_end() {
    const auto with = [](const std::vector<std::string>& names, const std::string& pre = "gpt-2") {
        Vocab v = Vocab::bytes(pre);
        for (const std::string& name : names) v.add(name, Control);
        return v;
    };
    CHECK(ends(with({"<s>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|fim_pad|>", "<|fim_prefix|>"})) == "<|im_end|> <|endoftext|> <|fim_pad|> ");
    CHECK(ends(with({"<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "</s>", "<|user|>"})) == "<|eot_id|> <|eom_id|> <|end_of_text|> </s> ");
    CHECK(ends(with({"<eos>", "<turn|>", "<|tool_response>", "</s>"})) == "<eos> <turn|> <|tool_response> "); // Gemma 4: </s> is HTML
    CHECK(ends(with({"<|end|>", "<|return|>", "<|call|>"})) == "<|return|> <|call|> ");                       // gpt-oss: only the end of a part
    CHECK(ends(with({"<|end|>", "<|flush|>", "<|calls|>"})) == "<|flush|> <|calls|> ");
    CHECK(ends(with({"<|end|>", "<|return|>"})) == "<|end|> <|return|> ");
    CHECK(ends(with({"<|user|>", "<|observation|>"}, "flint")) == "<|user|> <|observation|> ");

    // Tokens that the file names, whatever they are called.
    Vocab v = with({"<x>", "<y>", "<z>", "<pad>", "<|im_end|>"});
    v.d.eos = 256;
    v.d.roles[TokenizerData::Eot] = 257;
    v.d.roles[TokenizerData::FimPad] = 259;
    v.d.roles[TokenizerData::FimPrefix] = 258;
    CHECK(ends(v) == "<x> <y> <pad> <|im_end|> ");

    // Tokens with such names are control tokens even if the file calls them normal, and those of gpt-oss are shown.
    Vocab w = Vocab::bytes("gpt-4o");
    const uint32_t end = w.add("<|im_end|>");
    const uint32_t channel = w.add("<|channel|>", Control);
    const Tokenizer t = w.build();
    CHECK(t.is_control(end) && t.decode_token(end, false).empty() && t.encode("<|im_end|>") == Ids{end});
    CHECK(!t.is_control(channel) && t.decode_token(channel, false) == "<|channel|>");
}

void test_utf8_bpe() {
    Vocab v;
    v.d.model = "gemma4";
    for (const char* s : {"\u2581", "a", "b", "\n", "\u00E9", "<0x41>", "<0xE4>", "<0xB8>", "<0xAD>"}) v.add(s);
    const uint32_t space_a = v.merge("\u2581", "a");
    const uint32_t lines = v.add("\n\n\n");
    const uint32_t many = v.merge("\u2581", "\u2581");
    const Tokenizer t = v.build();
    CHECK((t.encode(" a b") == Ids{space_a, 0, 2}));
    CHECK((t.encode("a\n\n\nb\n\n") == Ids{1, lines, 2, 3, 3})); // runs of line breaks are looked up as a whole
    CHECK((t.encode("   a") == Ids{many, space_a}));
    CHECK((t.encode("\u00E9\u4E2D" "A") == Ids{4, 6, 7, 8, 5})); // bytes for characters that are no tokens
    CHECK(t.decode({space_a, 4, many}) == " a\u00E9  ");
    CHECK(t.encode("c").empty()); // not even its byte is there

    v.d.mark_start = true;
    CHECK((v.build().encode("a") == Ids{space_a}) && (v.build().encode(" a") == Ids{space_a}));
    v.d.model = "gpt2";
    v.d.pre = "sarvam-moe"; // the same without the rule for line breaks
    CHECK((v.build().encode("a\n\n\n") == Ids{space_a, 3, 3, 3}));
}

void test_sentencepiece() {
    Vocab v;
    v.d.model = "llama";
    for (const char* s : {"<unk>", "<s>", "</s>"}) v.add(s, s[1] == 'u' ? Unknown : Control);
    for (const char* s : {"\u2581", "h", "i", "hi", "\u2581h", "\u2581hi", "ih"}) v.add(s);
    v.add("<0x21>", Byte);
    v.add("<unused0>", Unused);
    v.d.scores = {0, 0, 0, -9, -9, -9, -2, -1, -3, -2, 0, 0};
    const Tokenizer t = v.build();
    CHECK(t.is_spm() && t.add_bos() && !t.add_eos() && t.bos_id() == 1 && t.eos_id() == 2);
    CHECK((t.encode("hi") == Ids{8}) && (t.encode(" hi") == Ids{3, 8})); // a space is put in front
    CHECK((t.encode("hihi") == Ids{7, 9, 5})); // best score first, of equal ones the leftmost
    CHECK((t.encode("<s>hi</s>hi!") == Ids{1, 8, 2, 8, 10})); // and after special tokens
    CHECK((t.encode("x!") == Ids{3, 0, 10})); // no token and no byte: unknown
    CHECK(t.decode({8, 10, 3, 11, 0, 1}) == " hi! <unk><s>" && t.decode({0, 1, 8}, false) == " hi");
    CHECK(t.is_end(2) && !t.is_end(1));

    v.d.add_space_prefix = 0;
    v.d.add_bos = 0;
    v.d.scores.clear();
    const Tokenizer u = v.build();
    CHECK(!u.add_bos() && (u.encode("hi") == Ids{6}) && (u.encode(" hi") == Ids{8}));
}

void test_decode() {
    Vocab v = Vocab::bytes("gpt-2");
    const uint32_t control = v.add("<|x|>", Control);
    const uint32_t unused = v.add("[PAD1]", Unused);
    const uint32_t user = v.add("two words \u0120", UserDefined);
    const uint32_t foreign = v.add("a\u2581");
    const uint32_t empty = v.add("");
    const Tokenizer t = v.build();
    CHECK(t.decode_token(control) == "<|x|>" && t.decode_token(control, false).empty());
    CHECK(t.decode_token(unused).empty() && t.decode_token(v.tokens.size()).empty() && t.decode_token(kNone).empty());
    CHECK(t.decode_token(user, false) == "two words \u0120"); // not in the alphabet of bytes
    CHECK(t.decode_token(foreign) == "a[UNK_BYTE_0xe29681a\u2581]");
    CHECK(t.decode_token(empty) == "[EMPTY_260]");
    CHECK(t.decode_token(0xE4) == "\xE4"); // part of a character
}

void test_refused() {
    const auto refused = [](Vocab v, const char* why) {
        Tokenizer t;
        std::string err;
        const bool ok = v.build(t, err);
        if (ok || err.find(why) == std::string::npos) std::fprintf(stderr, "%s: %s\n", why, err.c_str());
        CHECK(!ok && err.find(why) != std::string::npos);
    };
    Vocab v = Vocab::bytes("something");
    refused(v, "something");
    v.d.pre = "gpt-2";
    v.build();
    v.d.model = "bert";
    refused(v, "bert");
    v.d.model = "gpt2";
    v.d.scores = {1.0f};
    refused(v, "scores");
    refused(Vocab(), "empty");

    // From a file: arrays of the wrong type or length, and ids that are no tokens.
    const auto load = [](const std::function<void(tiny::File&)>& change, Tokenizer& t) {
        tiny::File f = tiny::base("llama", 0);
        f.tensors.clear();
        change(f);
        const std::string path = f.write();
        std::ifstream in(path, std::ios::binary);
        const std::vector<char> data((std::istreambuf_iterator<char>(in)), {});
        std::remove(path.c_str());
        eng::GgufFile gguf;
        std::string err;
        CHECK(eng::parse_gguf(reinterpret_cast<const uint8_t*>(data.data()), data.size(), gguf, err));
        return t.load_from_gguf(gguf, err) && err.empty();
    };
    const std::string k = "tokenizer.ggml.";
    Tokenizer t;
    CHECK(load([](tiny::File&) {}, t) && t.vocab_size() == tiny::kVocab && t.bos_id() == 94 && t.eos_id() == 95);
    CHECK((t.encode("abth") == Ids{'a' - '!', 'b' - '!', 't' - '!', 'h' - '!'}));
    CHECK(load([&](tiny::File& f) { f.str(k + "pre", "tekken"); }, t) && t.add_bos());
    CHECK(load([&](tiny::File& f) { f.str(k + "pre", "tekken"); f.boolean(k + "add_bos_token", false); }, t) && !t.add_bos());
    CHECK(load([&](tiny::File& f) { f.u32(k + "eot_token_id", 90); f.u32(k + "eom_token_id", 1000); }, t) && t.is_end(90) && t.is_end(95));
    // Ollama lists all tokens that end an answer. Those that do not exist are ignored.
    CHECK(load([&](tiny::File& f) { f.i32s(k + "eos_token_ids", {95, 90, 1000, -1}); }, t) && t.is_end(90) && t.is_end(95) && !t.is_end(91));
    CHECK(load([&](tiny::File& f) { f.u32(k + "eos_token_ids", 90); }, t) && !t.is_end(90));
    std::vector<int32_t> types(tiny::kVocab, Normal);
    types[95] = Control;
    CHECK(load([&](tiny::File& f) { f.i32s(k + "token_type", types); }, t) && t.encode("<|special95|>") == Ids{95} && t.encode("<|special94|>").size() == 13);
    types.pop_back();
    CHECK(!load([&](tiny::File& f) { f.i32s(k + "token_type", types); }, t));
    CHECK(!load([&](tiny::File& f) { f.i32s(k + "token_type", {}); }, t));
    CHECK(!load([&](tiny::File& f) { f.str(k + "pre", "something"); }, t));
    CHECK(!load([&](tiny::File& f) { f.u32(k + "pre", 1); }, t));
    CHECK(!load([&](tiny::File& f) { f.str(k + "model", "t5"); }, t));
    CHECK(!load([&](tiny::File& f) { f.meta.erase(k + "model"); }, t));
    CHECK(!load([&](tiny::File& f) { f.meta.erase(k + "merges"); }, t));
    CHECK(!load([&](tiny::File& f) { f.i32s(k + "merges", {1, 2}); }, t));
    CHECK(!load([&](tiny::File& f) { f.i32s(k + "tokens", {1, 2}); }, t));
    CHECK(!load([&](tiny::File& f) { f.strings(k + "scores", {"1"}); }, t));
    CHECK(!load([&](tiny::File& f) { f.u32(k + "add_bos_token", 1); }, t));
    CHECK(!load([&](tiny::File& f) { f.str(k + "metaspace.prepend_scheme", "always"); }, t));
    CHECK(load([&](tiny::File& f) { f.str(k + "metaspace.prepend_scheme", "never"); }, t));
    CHECK(!load([&](tiny::File& f) { f.u32(k + "eos_token_id", tiny::kVocab); }, t));
    CHECK(load([&](tiny::File& f) { f.meta.erase(k + "merges"); f.str(k + "pre", "kimi-k2"); }, t));
}

// Vocabularies and texts made to take long or to use much memory.
void test_hostile() {
    Vocab v = Vocab::bytes("spark2_5");
    std::string wide;
    for (int i = 0; i < 3000; ++i) wide += "\u4E2D";
    const uint32_t foreign = v.add(wide);
    const uint32_t longest = v.add(std::string(512, 'b'), Control);
    v.add(std::string(513, 'c'), Control);
    const Tokenizer t = v.build();
    CHECK(t.decode_token(foreign).size() < 100000); // once had the whole token for each of its characters
    CHECK(t.encode(std::string(512, 'b')) == Ids{longest});
    CHECK(t.encode(std::string(513, 'c')).size() == 513); // too long to be looked for at every place

    // Four times the text may take about four times as long, not sixteen times. Measured in time of the processor.
    const auto seconds = [](const Tokenizer& with, size_t n, char c) {
        const std::clock_t start = std::clock();
        CHECK(with.encode(std::string(n, c)).size() == n);
        return static_cast<double>(std::clock() - start) / CLOCKS_PER_SEC;
    };
    const Tokenizer halves = Vocab::bytes("jais-2").build();
    CHECK(seconds(t, 400000, '\n') < 0.5 + 10.0 * seconds(t, 100000, '\n'));
    CHECK(seconds(halves, 2000000, ' ') < 0.5 + 10.0 * seconds(halves, 500000, ' '));

    // Strings of two words, the second of which undoes what the first did to the hash.
    std::vector<std::string> same;
    for (uint64_t i = 0; same.size() < 5000; ++i) {
        constexpr uint64_t kMul = 0x9E3779B97F4A7C15u;
        const uint64_t word = 0x6161616161616161u + i * 0x10001;
        uint64_t h = (16 * kMul ^ word) * kMul;
        h ^= h >> 32;
        std::string s(16, '\0');
        const uint64_t second = h ^ 0x12345678;
        std::memcpy(&s[0], &word, 8);
        std::memcpy(&s[8], &second, 8);
        if (s.find('\0') == s.npos && s.find(' ') == s.npos) same.push_back(s);
    }
    CHECK(eng::StringTable::hash(same[0]) == eng::StringTable::hash(same[1]));
    Tokenizer bad;
    std::string err;
    Vocab tokens = Vocab::bytes("gpt-2");
    for (const std::string& s : same) tokens.add(s);
    CHECK(!tokens.build(bad, err) && err.find("hash") != err.npos);
    Vocab merges = Vocab::bytes("gpt-2");
    for (const std::string& s : same) merges.merges.push_back("a " + s);
    CHECK(!merges.build(bad, err) && err.find("hash") != err.npos);

    // Merges of harmless strings that all belong to one place of the table of pairs.
    Vocab pairs = Vocab::bytes("gpt-2");
    for (int i = 0; i < 6000; ++i) pairs.add("t" + std::to_string(i));
    for (uint64_t left = 256; left < 6256; ++left) {
        for (uint64_t right = 256; right < 6256 && pairs.merges.size() < 3000; ++right) {
            const uint64_t h = (left << 21 | right) * 0x9E3779B97F4A7C15u;
            if (((h ^ h >> 32) & 8191) == 5) pairs.merges.push_back(pairs.tokens[left] + " " + pairs.tokens[right]);
        }
    }
    CHECK(pairs.merges.size() == 3000);
    CHECK(!pairs.build(bad, err) && err.find("hash") != err.npos);
}

// Arbitrary bytes and arbitrary vocabularies: nothing may crash, no text may get lost.
void test_random(int rounds) {
    std::mt19937 rng(7);
    const auto below = [&](size_t n) { return static_cast<size_t>(rng() % n); };
    const std::vector<std::string> bits = {" ", "\n", "\r\n", "\t", "'s", "'LL", "a", "B", "word", "Case", "12", "1234567", ".", "//", "$", "_", "<|x|>", "<|", "[[a]]", "[[",
                                           "\u00E9", "\u0301", "\u017F", "\u00A0", "\u3000", "\u2581", "\u4E2D\u6587", "\u30AB", "\uD55C", "\u3105", "\u200D", "\u0663", "\U0001F600", "\U000E0100",
                                           "\xFF", "\xC3", "\xE4\xB8", "\xF0\x9F", "\x80", "\xED\xA0\x80", "\xC0\x80", "\xF4\x90\x80\x80", std::string(1, '\0'), std::string(40, ' '), std::string(30, 'a')};
    const auto text = [&] {
        std::string s;
        const bool raw = below(5) == 0;
        for (size_t n = below(40); n > 0; --n) s += raw ? std::string(1, static_cast<char>(below(256))) : bits[below(bits.size())];
        return s;
    };
    const auto cleaned = [](const std::string& s) { // what is not UTF-8 is replaced
        std::vector<eng::Char> chars;
        eng::read_utf8(s, chars);
        std::string out;
        for (const eng::Char c : chars) eng::append_utf8(out, eng::code_of(c));
        return out;
    };

    std::vector<std::string> pres;
    for (const Split& split : kSplits) pres.push_back(std::string(split.pre).substr(0, std::string(split.pre).find(' ')));
    std::vector<Tokenizer> good;
    for (const std::string& pre : pres) {
        if (pre == "gemma4") continue;
        Vocab v = Vocab::bytes(pre);
        v.merge("a", "a");
        v.merge("aa", "aa");
        v.merge("\u0120", "\u0120");
        v.merge("o", "r");
        v.add("<|x|>", Control);
        v.add("[[", Control);
        v.add("[[a]]", UserDefined);
        good.push_back(v.build());
    }
    for (int i = 0; i < rounds; ++i) {
        const std::string s = text();
        const Tokenizer& t = good[below(good.size())];
        for (const bool special : {true, false}) CHECK(cleaned(t.decode(t.encode(s, false, special))) == cleaned(s));
    }

    for (int i = 0; i < rounds; ++i) {
        Vocab v;
        const size_t kind = below(3);
        v.d.model = kind == 0 ? "gpt2" : kind == 1 ? "gemma4" : "llama";
        v.d.pre = pres[below(pres.size())];
        for (size_t n = 1 + below(60); n > 0; --n) v.add(below(8) == 0 ? "<0x" + std::to_string(10 + below(90)) + ">" : text().substr(0, below(12)), static_cast<int32_t>(below(9)) - 1);
        for (size_t n = below(30); n > 0; --n) {
            const std::string& left = v.tokens[below(v.tokens.size())];
            v.merges.push_back(below(6) == 0 ? text() : left + " " + v.tokens[below(v.tokens.size())]);
        }
        const auto id = [&] { return below(3) == 0 ? kNone : static_cast<uint32_t>(below(v.tokens.size() + 5)); };
        v.d.bos = id();
        v.d.eos = id();
        v.d.unknown = id();
        for (uint32_t& role : v.d.roles) role = id();
        v.d.mark_start = below(2) == 0;
        if (below(2) == 0) {
            for (size_t n = 0; n < v.tokens.size(); ++n) v.d.scores.push_back(static_cast<float>(below(7)) - 3.0f);
            if (below(4) == 0) v.d.scores[0] = std::nanf("");
        }
        Tokenizer t;
        std::string err;
        CHECK(v.build(t, err));
        for (int k = 0; k < 3; ++k) {
            const std::string s = text() + v.tokens[below(v.tokens.size())] + text();
            for (const uint32_t token : t.encode(s, true, k != 0)) CHECK(token < t.vocab_size());
        }
        for (uint32_t token = 0; token <= t.vocab_size(); ++token) t.decode_token(token);
    }
}

} // namespace

int main(int argc, char** argv) {
    test_splits();
    test_merges();
    test_whole_words();
    test_special_tokens();
    test_strip();
    test_bos();
    test_end();
    test_utf8_bpe();
    test_sentencepiece();
    test_decode();
    test_refused();
    test_hostile();
    test_random(argc > 1 ? std::atoi(argv[1]) : 1000); // more under a sanitizer
    std::puts("test_tokenizer: PASS");
    return 0;
}
