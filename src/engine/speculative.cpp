// 输入一次请求、可替换草稿和策略，输出 ID 与每轮记录。基线不会调用这个循环。
// 例子是 K=2 且仅首个命中，三行只产生两个新 ID。修正属于下一轮的输入，不得重复发射。
// Handbook 第 96 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96
// 验证　build/debug/real_tests --gtest_filter=Real.FixedMatchesAndBatches
#include "adaptivespec/cache.hpp"
#include "adaptivespec/draft.hpp"
#include "adaptivespec/tree.hpp"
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
                   const Control& ctl, int width) {
    if (width < 1 || width > b.limits().sequences)
        throw std::invalid_argument("invalid tree width");
    Session run(b, req, ctl);
    ResetDraft guard{draft};
    draft.begin();
    Token first = run.start(&draft);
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
        if (trace.size() % 16 == 0) {
            pressure = memory_fraction();
            const double device = b.device_free_ratio();
            if (device >= 0)
                pressure = pressure < 0 ? device : std::min(pressure, device);
        }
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
            // 统一 KV 空间还要容纳旁支，按最坏的无共享情形限制宽度。
            int slots = std::min(b.limits().batch, b.limits().context - cache.computed()) - 1;
            int allowed = std::min(width, slots / k);
            choices = draft.propose(cache.history(), k, allowed, ctl);
            if (choices.size() > static_cast<size_t>(allowed))
                throw std::logic_error("too many paths");
            r.draft_ms = elapsed_ms(t);
        }
        for (const auto& c : choices)
            if (c.ids.size() > static_cast<size_t>(k))
                throw std::logic_error("draft exceeds request");
        if (choices.size() == 1) {
            // 决策 K 是上限。仅用当前草稿的历史匹配证据缩短候选，不读取未来 logits。
            r.match = choices.front().match;
            r.candidate = static_cast<int>(choices.front().ids.size());
            const int selected = policy.limit(r);
            if (selected < 0 || selected > r.candidate)
                throw std::logic_error("invalid policy cap");
            choices.front().ids.resize(selected);
        }
        auto t = Clock::now();
        Verdict v;
        size_t winner = 0;
        std::vector<size_t> accepted_rows;
        if (choices.size() > 1) {
            TokenTree tree(cache.history().back(), cache.computed(), choices);
            const auto pred = evaluate_tree(b, tree, ctl);
            auto picked = select_branch(b, choices, tree, pred, run.left());
            winner = picked.branch;
            v = picked.verdict;
            if (draft.needs_features())
                accepted_rows = tree.paths[winner];
            r.rows = static_cast<int>(tree.rows.size());
            r.verify_ms = elapsed_ms(t);
            t = Clock::now();
            keep_branch(b, static_cast<int>(winner));
            cache.adopt_path(choices[winner].ids);
        } else {
            const View ids = choices.empty() ? View{} : View(choices.front().ids);
            r.rows = 1 + static_cast<int>(ids.size());
            const auto pred = cache.stage(ids, ctl);
            v = verify(b, ids, pred, run.left());
            r.verify_ms = elapsed_ms(t);
            t = Clock::now();
        }
        r.proposed = choices.empty() ? 0 : static_cast<int>(choices[winner].ids.size());
        if (choices.size() > 1)
            r.candidate = r.proposed;
        r.match = choices.empty() ? 0 : choices[winner].match;
        cache.settle(v.accepted, v.next, ctl);
        r.rollback_ms = elapsed_ms(t);
        if (draft.needs_features() && run.left() > static_cast<int>(v.emitted()) && v.next &&
            !b.eog(*v.next)) {
            auto inject = Clock::now();
            if (cache.rebuilds() != 0)
                throw std::runtime_error("feature source invalidated by KV rebuild");
            if (accepted_rows.empty())
                for (size_t i = 0; i <= v.accepted; ++i)
                    accepted_rows.push_back(i);
            draft.consume(r.context - 1, std::span(accepted_rows).first(1 + v.accepted), ctl);
            r.draft_ms += elapsed_ms(inject);
        }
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
