#pragma once
#include "adaptivespec/backend.hpp"
#include "adaptivespec/draft.hpp"
#include "adaptivespec/policy.hpp"
#include <functional>

namespace aspec {
struct Request {
    std::string prompt;
    int max_tokens = 32;
    // 回调不可重入。每个 token 的字节串不保证单独构成 UTF-8。
    std::function<void(Token)> emit{};
};
struct Result {
    Tokens ids;
    std::string text;
    std::string stop;
    int prompt_tokens{};
    int64_t prefill_calls{};
    double ttft_ms{}, latency_ms{}, cpu_ms{}, prefill_ms{};
    int64_t rss_kib{}, peak_rss_kib{};
    Counters target;
    std::vector<Round> rounds;
    double tpot_ms() const;
    double tps() const;
};
Result baseline(Backend&, const Request&, const Control& ctl = {});
Result speculative(Backend&, const Request&, DraftGenerator&, Policy&, const Control& ctl = {},
                   int width = 1);
} // namespace aspec
