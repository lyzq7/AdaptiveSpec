// 只保存整数账本。稳定时 history 以未计算的末项结尾或已完全计算，暂存尾部始终对草稿器不可见。
// 追加 k 项额外 O(k)，重建 O(S) 个输入行外加前向代价。单写者独占，后端和借用视图不可并发修改。
// Handbook 第 125 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/125
// 验证　build/debug/unit_tests --gtest_filter=Cache.RollbackFallback
#include "adaptivespec/cache.hpp"
namespace aspec {
KVCache::KVCache(Backend& b) : backend_(b) {
    ledger_.reserve(b.limits().context);
}
void KVCache::reset() noexcept {
    backend_.clear();
    ledger_.clear();
    committed_ = 0;
    staged_ = pending_ = false;
    rebuilds_ = 0;
}
void KVCache::audit() const {
    if (committed_ > ledger_.size() ||
        ledger_.size() > static_cast<size_t>(backend_.limits().context) ||
        (pending_ && committed_ == 0) || (!staged_ && ledger_.size() != committed_) ||
        (staged_ && !pending_))
        throw std::logic_error("invalid KV ledger");
    const size_t expected = staged_ ? ledger_.size() : committed_ - static_cast<size_t>(pending_);
    if (computed() != static_cast<int>(expected))
        throw std::logic_error("logical/physical KV mismatch");
}
void KVCache::adopt_prefill(View prompt, Token first) {
    if (!ledger_.empty() || prompt.empty() ||
        prompt.size() >= static_cast<size_t>(backend_.limits().context) || first < 0 ||
        first >= backend_.vocab_size() || computed() != static_cast<int>(prompt.size()))
        throw std::invalid_argument("invalid prefill binding");
    ledger_.assign(prompt.begin(), prompt.end());
    ledger_.push_back(first);
    committed_ = ledger_.size();
    pending_ = true;
    audit();
}
Tokens KVCache::stage(View draft, const Control& ctl) {
    audit();
    if (!pending_ || staged_)
        throw std::logic_error("stage requires a pending token");
    if (draft.size() > static_cast<size_t>(backend_.limits().context) - committed_ ||
        draft.size() >= static_cast<size_t>(backend_.limits().batch))
        throw std::length_error("stage too large");
    // 预留全长，追加不重分配。不允许直接用 ledger_ 迭代器往自身 insert。
    for (Token t : draft)
        ledger_.push_back(t);
    staged_ = true;
    try {
        auto rows = backend_.linear(View(ledger_).subspan(committed_ - 1),
                                    static_cast<int>(committed_ - 1), true, ctl);
        audit();
        return rows;
    } catch (...) {
        reset();
        throw;
    }
}
void KVCache::adopt_path(View draft) {
    if (staged_ || !pending_ ||
        draft.size() > static_cast<size_t>(backend_.limits().context) - committed_ ||
        computed() != static_cast<int>(committed_ + draft.size()))
        throw std::logic_error("branch does not match KV");
    for (Token t : draft)
        ledger_.push_back(t);
    staged_ = true;
    audit();
}
void KVCache::resize_kv(size_t keep, bool force, const Control& ctl) {
    try {
        ctl.check();
        if (!force && computed() == static_cast<int>(keep))
            return;
        // 半开区间 [keep,end)。后端若无法删除局部 KV，宁愿多跑 ceil(keep/B)
        // 次前向，也不能只减一个计数器；失败后回到空缓存，禁止继续使用残缺状态。
        if (force || !backend_.truncate(static_cast<int>(keep)) ||
            computed() != static_cast<int>(keep)) {
            backend_.clear();
            if (keep)
                backend_.ingest(View(ledger_).first(keep), 0, ctl);
            ++rebuilds_;
        }
        if (computed() != static_cast<int>(keep))
            throw std::logic_error("cache rebuild failed");
    } catch (...) {
        reset();
        throw;
    }
}
void KVCache::settle(size_t accepted, std::optional<Token> next, const Control& ctl) {
    audit();
    if (!staged_ || accepted > ledger_.size() - committed_)
        throw std::logic_error("invalid accepted length");
    const size_t keep = committed_ + accepted;
    if (next && (*next < 0 || *next >= backend_.vocab_size() ||
                 keep >= static_cast<size_t>(backend_.limits().context)))
        throw std::invalid_argument("invalid next token");
    // 示例：已提交 11 个（第 11 个 pending），一次送入它和 4 个候选，物理长度 15。
    // 前 2 个对，第三个错。保留 13 个 KV，再提交修正 token，逻辑长度 14、物理 13。
    resize_kv(keep, false, ctl);
    ledger_.resize(keep);
    if (next)
        ledger_.push_back(*next);
    committed_ = ledger_.size();
    pending_ = next.has_value();
    staged_ = false;
    audit();
}
void KVCache::truncate(size_t keep, const Control& ctl) {
    audit();
    if (staged_ || keep > static_cast<size_t>(computed()))
        throw std::out_of_range("invalid stable prefix");
    resize_kv(keep, false, ctl);
    ledger_.resize(keep);
    committed_ = keep;
    pending_ = false;
    audit();
}
void KVCache::rebuild(const Control& ctl) {
    if (staged_)
        throw std::logic_error("settle before rebuild");
    resize_kv(committed_ - static_cast<size_t>(pending_), true, ctl);
    audit();
}
} // namespace aspec
