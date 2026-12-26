#include "adaptivespec/cache.hpp"
#include "adaptivespec/draft.hpp"
#include "adaptivespec/verify.hpp"
#include "session.hpp"
#include <algorithm>
namespace aspec {
namespace {
struct ResetDraft {
    DraftGenerator& draft;
    ~ResetDraft() { draft.reset(); }
};
} // namespace
// Handbook 68、69、96、130。同步、单写者；每次进入循环都有且只有一个 pending。
// 1. 读已提交历史，草稿器绝不直接改目标 KV。
// 2. 把 pending 和所有候选共用一次目标前向，至少预测一个新 token。
// 3. 只提交首个分歧之前的路径，rollback 后才能通知调用者，异常时由会话清空。
// 总成本由各轮的矩阵计算决定；业务内存 O(context + rounds)，无 logits 历史副本。
Result speculative(Backend& b, const Request& req, DraftGenerator& draft, Policy& policy,
                   const Control& ctl) {
    Session run(b, req, ctl);
    draft.reset();
    ResetDraft guard{draft};
    Token first = run.start();
    if (run.emit(first))
        return run.finish();
    KVCache cache(b);
    cache.adopt_prefill(run.prompt, first);
    auto& trace = run.result.rounds;
    trace.reserve(run.left());
    double pressure = -1;
    while (run.left()) {
        const auto start = Clock::now();
        ctl.check();
        Round r;
        r.context = static_cast<int>(cache.committed());
        r.remaining = run.left();
        if (trace.size() % 16 == 0)
            pressure = memory_fraction();
        r.free_ratio = pressure;
        auto action = policy.decide({r.context, r.remaining, r.free_ratio});
        if (action.k < 0 || action.k > 64)
            throw std::logic_error("invalid policy action");
        r.requested = action.k;
        r.reason = action.reason;
        // 最后一格留给修正或奖励。候选不足时只送真实行，绝不填充虚构 token。
        int k = std::min({action.k, run.left() - 1, b.limits().batch - 1});
        Choices choices;
        if (k) {
            const auto t = Clock::now();
            choices = draft.propose(cache.history(), k, 1, ctl);
            r.draft_ms = elapsed_ms(t);
        }
        const View ids = choices.empty() ? View{} : View(choices.front().ids);
        if (ids.size() > static_cast<size_t>(k))
            throw std::logic_error("draft exceeds request");
        r.proposed = static_cast<int>(ids.size());
        r.match = choices.empty() ? 0 : choices.front().match;
        r.rows = 1 + r.proposed;
        auto t = Clock::now();
        const auto pred = cache.stage(ids, ctl);
        auto v = verify(b, ids, pred, run.left());
        r.verify_ms = elapsed_ms(t);
        t = Clock::now();
        cache.settle(v.accepted, v.next, ctl);
        r.rollback_ms = elapsed_ms(t);
        r.accepted = static_cast<int>(v.accepted);
        r.emitted = static_cast<int>(v.emitted());
        r.rejected = v.rejected;
        for (Token token : cache.history().last(v.emitted()))
            if (run.emit(token))
                break;
        r.wall_ms = elapsed_ms(start);
        policy.observe(r);
        trace.push_back(std::move(r));
        if (!run.result.stop.empty())
            break;
    }
    return run.finish();
}
} // namespace aspec
