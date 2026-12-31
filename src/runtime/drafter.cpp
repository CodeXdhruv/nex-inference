#include "runtime/drafter.h"

#include <algorithm>

namespace eng {

namespace {

constexpr size_t kGram = 2;           // tokens that must match at least
constexpr size_t kLongMatch = 32;     // long enough not to look for a better one
constexpr int kMaxTries = 16;         // earlier places to compare
constexpr size_t kNear = 8;           // tokens that a small change may insert or remove
constexpr size_t kSure = 6;           // trust that is needed when the last pass brought no luck
constexpr size_t kFirstDraft = 4;     // length of the first guess, which doubles while everything is right. Shorter
                                      // ones save little, and tell little about kernels that take four tokens at once
constexpr float kMemory = 0.97f;      // weight of what was learned one token earlier
constexpr double kPriorWeight = 4.0;  // observations that the first guess of a rate counts for
constexpr double kAllowance = 0.01;   // share of the time that wrong guesses may cost
constexpr double kMostCredit = 8.0;   // passes over one token that they may cost at once, after enough was saved

} // namespace

void Drafter::restart(size_t expected) {
    text_.clear();
    previous_.assign(1, 0);
    text_.reserve(expected);
    previous_.reserve(expected + 1);
    size_t slots = 1024;
    while (slots < expected && slots < (1u << 16)) {
        slots *= 2;
    }
    last_.assign(slots, 0);
    trust_ = 0;
    rest_ = 0;
    window_ = kFirstDraft;
}

// Number of tokens before position `end` that are the same as at the end of the text.
size_t Drafter::common_suffix(size_t end) const {
    size_t n = 0;
    while (n < end && n < kLongMatch && text_[end - 1 - n] == text_[text_.size() - 1 - n]) {
        ++n;
    }
    return n;
}

void Drafter::add(uint32_t token, bool generated) {
    if (trust_ != 0) {
        const bool right = text_[match_] == token;
        if (generated) {
            Rate& r = rates_[rate_index(trust_)];
            r.right = r.right * kMemory + (right ? 1.0f : 0.0f);
            r.tried = r.tried * kMemory + 1.0f;
        }
        // A copy with small changes goes on at the same place after a change.
        rest_ = right ? rest_ : trust_ / 2; // so three wrong guesses in a row are enough to stop
        trust_ = right ? std::min(trust_ + 1, kLongMatch) : rest_;
        ++match_;
    }
    text_.push_back(token);
    previous_.push_back(0);
    const size_t size = text_.size();
    if (size < kGram) {
        return;
    }
    uint32_t hash = 0;
    for (size_t i = size - kGram; i < size; ++i) {
        hash = (hash ^ text_[i]) * 0x9e3779b1u;
        hash ^= hash >> 15;
    }
    uint32_t& last = last_[hash & (last_.size() - 1)];
    previous_[size] = last;
    size_t at = last;
    last = static_cast<uint32_t>(size);
    const size_t before = match_;
    const size_t rest = rest_;
    for (int i = 0; i < kMaxTries && at != 0 && trust_ < kLongMatch; ++i, at = previous_[at]) {
        const size_t same = common_suffix(at);
        const bool near = at + kNear >= before && at <= before + kNear;
        const size_t trust = same + (near ? rest : 0);
        if (same >= kGram && trust > trust_) {
            match_ = at;
            trust_ = trust;
            rest_ = trust - same;
        }
    }
}

size_t Drafter::rate_index(size_t trust) {
    size_t i = 0;
    for (size_t limit : {2, 3, 4, 6, 9, 14, 24}) {
        if (trust <= limit) {
            break;
        }
        ++i;
    }
    return i;
}

double Drafter::hit_rate(size_t trust) const {
    constexpr double kPrior[] = {0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95};
    const size_t i = rate_index(trust);
    return (rates_[i].right + kPriorWeight * kPrior[i]) / (rates_[i].tried + kPriorWeight);
}

double Drafter::cost(size_t n) const {
    if (n < cost_.size() && cost_[n] != 0.0) {
        return cost_[n];
    }
    double extra = extra_;
    if (extra == 0.0) { // no draft was checked yet
        extra = prefill_ != 0.0 && single_ != 0.0 ? std::clamp(prefill_ / single_, 0.05, 1.0) : 0.7;
    }
    return 1.0 + extra * static_cast<double>(n - 1);
}

void Drafter::guess(size_t max, bool thrifty, std::vector<uint32_t>& out) const {
    out.clear();
    if (trust_ == 0) {
        return;
    }
    if (thrifty) {
        if (single_ == 0.0 || debt_ > 0.0 || (window_ == kFirstDraft && trust_ < kSure)) {
            return;
        }
        max = std::min(max, window_);
    }
    size_t best = 0;
    double best_saving = 0.0;
    double sure = 1.0;   // probability that everything up to here is right
    double gained = 0.0; // expected number of right tokens
    max = std::min(max, kMaxDraft);
    while (out.size() < max) {
        const size_t i = match_ + out.size();
        out.push_back(i < text_.size() ? text_[i] : out[i - text_.size()]); // the text may repeat itself right away
        if (!thrifty) {
            best = out.size();
            continue;
        }
        sure *= hit_rate(trust_ + out.size() - 1);
        gained += sure;
        const double saving = gained - (cost(out.size() + 1) - 1.0);
        if (saving > best_saving && out.size() >= std::min(kFirstDraft, max)) {
            best_saving = saving;
            best = out.size();
        }
    }
    out.resize(best);
}

void Drafter::record_pass(size_t n, double seconds, size_t gained) {
    window_ = n > 1 && gained == n ? std::min(2 * window_, kMaxDraft) : kFirstDraft;
    if (n == 1) {
        // One slow pass says more about the machine than about the model.
        single_ += single_ == 0.0 ? seconds : 0.1 * (std::min(seconds, 2.0 * single_) - single_);
        debt_ = std::max(debt_ - kAllowance, -kMostCredit);
        // What has not been measured for a while may have become cheaper; so it gets another try some time.
        extra_ *= 0.999;
        for (double& c : cost_) {
            c *= 0.999;
        }
        return;
    }
    if (single_ == 0.0 || n >= cost_.size()) {
        return;
    }
    const double singles = static_cast<double>(n);
    const double measured = seconds / single_;
    debt_ = std::max(debt_ + measured - static_cast<double>(gained), -kMostCredit);
    const double c = std::clamp(measured, 1.0, singles);
    const double extra = (c - 1.0) / (singles - 1.0);
    cost_[n] += cost_[n] == 0.0 ? c : 0.3 * (c - cost_[n]);
    extra_ += extra_ == 0.0 ? extra : 0.3 * (extra - extra_);
}

} // namespace eng
