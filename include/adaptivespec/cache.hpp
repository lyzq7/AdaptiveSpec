#pragma once
#include "adaptivespec/backend.hpp"
#include <optional>

namespace aspec {
// Handbook 69、125、130。只记一条请求主路径，实际 K/V 张量归 Backend 所有。
// ledger = [已提交且已计算 | 已提交待计算 | 临时候选]。committed_ 只数用户已可见的
// 前两段。稳定时 past = committed 或 committed-1；暂存时 past = ledger.size()。
// 单写者，history() 的借用只保证有效到下一次修改。内存 O(context) 个 int32。
class KVCache {
  public:
    explicit KVCache(Backend& b);
    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;
    void reset() noexcept;
    void adopt_prefill(View prompt, Token first);
    Tokens stage(View draft, const Control& ctl = {});
    // 树验证 已由后端裁去其他分支，将唯一的主路径交给同一结算函数。
    void adopt_path(View draft);
    void settle(size_t accepted, std::optional<Token> next, const Control& ctl = {});
    void truncate(size_t keep, const Control& ctl = {});
    void rebuild(const Control& ctl = {});
    void audit() const;
    View history() const { return View(ledger_).first(committed_); }
    size_t committed() const { return committed_; }
    int computed() const { return backend_.past(); }
    bool pending() const { return pending_; }
    bool staged() const { return staged_; }
    size_t rebuilds() const { return rebuilds_; }

  private:
    Backend& backend_;
    Tokens ledger_;
    size_t committed_ = 0;
    size_t rebuilds_ = 0;
    bool staged_ = false, pending_ = false;
    void resize_kv(size_t keep, bool force, const Control& ctl);
};
} // namespace aspec
