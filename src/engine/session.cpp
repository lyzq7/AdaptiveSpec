// 以请求生命周期统一起止时间和预算。Session 独占后端使用权，持有 prompt、结果与回调所需临时状态。
// 忽略模型运算，分词后保存 O(P+N) 个 ID，输出拼接量与生成字节数成正比。
// Handbook 第 70 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/70
// 验证　build/debug/unit_tests --gtest_filter=Baseline.LimitsEosAndInterrupt
#include "session.hpp"
#include <algorithm>
#include <fstream>
#include <sys/resource.h>
#include <unistd.h>

namespace aspec {
double Result::tpot_ms() const {
    return ids.size() > 1 ? (latency_ms - ttft_ms) / static_cast<double>(ids.size() - 1) : 0;
}
double Result::tps() const {
    return latency_ms > 0 ? 1000.0 * static_cast<double>(ids.size()) / latency_ms : 0;
}

Session::Session(Backend& b, const Request& r, const Control& c)
    : before_(b.stats()), backend(b), req(r), ctl(c) {
    ctl.check();
    if (r.max_tokens <= 0 || r.max_tokens > 131072 || r.prompt.empty())
        throw std::invalid_argument("invalid prompt or max_tokens");
    prompt = b.tokenize(r.prompt);
    if (prompt.empty() || prompt.size() >= static_cast<size_t>(b.limits().context))
        throw std::length_error("prompt leaves no room in context");
    result.prompt_tokens = static_cast<int>(prompt.size());
    capacity = std::min(r.max_tokens, b.limits().context - result.prompt_tokens);
    result.ids.reserve(capacity);
    b.clear();
}
Token Session::start(DraftGenerator* draft) {
    auto t = Clock::now();
    Token first = -1;
    if (!draft || !draft->needs_features())
        first = backend.ingest(prompt, 0, ctl);
    else {
        // 特征指针只在下一次前向前有效，长 prompt 必须每块注入，不能只保留最后一块。
        std::vector<size_t> indices(backend.limits().batch);
        for (size_t i = 0; i < indices.size(); i++)
            indices[i] = i;
        for (size_t pos = 0; pos < prompt.size();) {
            size_t n = std::min(prompt.size() - pos, indices.size());
            first =
                backend.linear(View(prompt).subspan(pos, n), static_cast<int>(pos), false, ctl).front();
            draft->consume(static_cast<int>(pos), std::span(indices).first(n), ctl);
            pos += n;
        }
    }
    result.prefill_ms = elapsed_ms(t);
    result.prefill_calls = (backend.stats() - before_).calls;
    return first;
}
bool Session::emit(Token t) {
    ctl.check();
    if (!left())
        throw std::logic_error("output capacity exceeded");
    const bool done = backend.eog(t);
    result.ids.push_back(t);
    if (!done)
        result.text += backend.piece(t);
    if (result.ids.size() == 1)
        result.ttft_ms = elapsed_ms(begin_);
    if (req.emit)
        req.emit(t);
    if (done)
        result.stop = "eos";
    else if (!left())
        result.stop = capacity == req.max_tokens ? "length" : "context";
    return !result.stop.empty();
}
Result Session::finish() {
    if (result.stop.empty())
        throw std::logic_error("unfinished generation");
    result.latency_ms = elapsed_ms(begin_);
    result.cpu_ms = 1000.0 * static_cast<double>(std::clock() - cpu_) / CLOCKS_PER_SEC;
    result.target = backend.stats() - before_;
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        result.peak_rss_kib = usage.ru_maxrss;
    long pages{}, resident{};
    if (std::ifstream("/proc/self/statm") >> pages >> resident)
        result.rss_kib = resident * (sysconf(_SC_PAGESIZE) / 1024);
    result.peak_rss_kib = std::max(result.peak_rss_kib, result.rss_kib);
    return std::move(result);
}
} // namespace aspec
