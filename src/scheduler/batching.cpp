// 离线调度器独占统一 KV，按逻辑轮次接入新请求。结果拥有输出，借用的请求在返回前必须有效。
// 每轮 O(槽位数+本批行数) 组装行表，查找空槽按当前槽数扫描。所有输出与存活提示占主要业务内存。
// Handbook 第 126 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/126
// 验证　build/debug/unit_tests --gtest_filter=Batching.KvAdmission
#include "adaptivespec/batching.hpp"
#include <algorithm>
#include <optional>
namespace aspec {
namespace {
// 支持异常路径。任何回调或前向失败都终止本次离线实验，不复用部分成功的 KV。
struct Lease {
    Backend& b;
    explicit Lease(Backend& engine) : b(engine) { b.clear(); }
    ~Lease() { b.clear(); }
};
struct Plan {
    Tokens prompt;
    int capacity;
    int reserve() const { return static_cast<int>(prompt.size()) + capacity - 1; }
};
Plan prepare(Backend& b, const Request& r, SequenceResult& result) {
    if (r.max_tokens <= 0 || r.max_tokens > 131072 || r.prompt.empty())
        throw std::invalid_argument("invalid request");
    auto p = b.tokenize(r.prompt);
    if (p.empty() || p.size() >= static_cast<size_t>(b.limits().context))
        throw std::length_error("prompt capacity");
    result.prompt_tokens = static_cast<int>(p.size());
    auto cap = std::min(r.max_tokens, b.limits().context - result.prompt_tokens);
    result.ids.reserve(cap);
    return {std::move(p), cap};
}
bool emit(Backend& b, const Request& r, int cap, Token token, SequenceResult& out) {
    out.ids.push_back(token);
    if (r.emit)
        r.emit(token);
    if (b.eog(token))
        out.stop = "eos";
    else if (static_cast<int>(out.ids.size()) == cap)
        out.stop = cap == r.max_tokens ? "length" : "context";
    return !out.stop.empty();
}
int budget(Backend& b, const BatchLimits& l) {
    const auto cap = b.limits();
    if (l.slots < 1 || l.slots > cap.sequences || l.slots > cap.batch || l.chunk < 1 ||
        l.chunk > cap.batch)
        throw std::invalid_argument("invalid continuous batch limits");
    if (!l.kv_budget_bytes)
        return cap.context;
    const auto per = b.kv_bytes_per_token();
    if (!per)
        throw std::invalid_argument("missing KV size");
    return static_cast<int>(std::min<uint64_t>(cap.context, l.kv_budget_bytes / per));
}
struct Slot {
    size_t request;
    Plan plan;
    int position = 0;
};
} // namespace
BatchResult continuous(Backend& b, std::span<const Arrival> requests, BatchLimits l,
                       const Control& ctl) {
    const auto start = Clock::now();
    const auto before = b.stats();
    const int available = budget(b, l);
    if (requests.size() > 4096)
        throw std::length_error("too many offline requests");
    int previous = 0;
    for (const auto& q : requests) {
        if (q.arrival < previous || q.arrival > 100000000)
            throw std::invalid_argument("arrivals must be ordered");
        previous = q.arrival;
    }
    Lease lease(b);
    BatchResult result;
    result.sequences.resize(requests.size());
    std::vector<std::optional<Slot>> slots(l.slots);
    std::optional<Plan> pending;
    std::vector<Row> rows;
    rows.reserve(b.limits().batch);
    size_t next = 0;
    int active = 0, reserved = 0, step = 0;
    while (next < requests.size() || active) {
        ctl.check();
        if (!active)
            step = std::max(step, requests[next].arrival);
        const bool ongoing = active > 0;
        // FIFO 不越过队首，即使之后有更短的请求也不插队。按最坏占用预留，
        // 生成尾 token 为 pending，故长度 P+G 的序列最多实际写入 P+G-1 项。
        while (next < requests.size() && requests[next].arrival <= step && active < l.slots) {
            if (!pending)
                pending = prepare(b, requests[next].request, result.sequences[next]);
            if (pending->reserve() > available)
                throw std::length_error("single request exceeds KV budget");
            if (reserved + pending->reserve() > available)
                break;
            auto free = std::find(slots.begin(), slots.end(), std::nullopt);
            if (free == slots.end() || b.past(static_cast<int>(free - slots.begin())) != 0)
                throw std::logic_error("dirty slot");
            reserved += pending->reserve();
            result.peak_reserved = std::max(result.peak_reserved, reserved);
            result.sequences[next].first_step = step;
            *free = Slot{next++, std::move(*pending)};
            pending.reset();
            if (ongoing)
                ++result.joined;
            ++active;
        }
        if (!active)
            throw std::logic_error("admission stalled");
        result.max_live = std::max(result.max_live, active);
        result.shared_steps += active > 1;
        rows.clear();
        bool prefill = false, decode = false;
        // 每条活跃序列至少保留一行，按相同份额限制 prefill。一个物理 batch 可混合
        // 各序列的 prompt chunk 与上一轮的 pending。每组仅最后一行请求 logits。
        // 不同 sequence 的 position 分别从 0 开始，绝不能用 rows.size() 作为位置。
        const int quota = std::min(l.chunk, b.limits().batch / active);
        for (int id = 0; id < l.slots; ++id) {
            if (!slots[id])
                continue;
            auto& slot = *slots[id];
            auto& out = result.sequences[slot.request];
            if (slot.position < out.prompt_tokens) {
                prefill = true;
                int count = std::min(quota, out.prompt_tokens - slot.position);
                while (count--) {
                    auto token = slot.plan.prompt[slot.position];
                    rows.push_back({token, slot.position++, 1u << id, count == 0});
                }
            } else {
                decode = true;
                rows.push_back({out.ids.back(), slot.position++, 1u << id, true});
            }
        }
        result.mixed_steps += prefill && decode;
        auto predictions = b.run(rows, ctl);
        int computed = 0;
        for (const auto& s : slots)
            if (s)
                computed += s->position;
        if (computed > reserved)
            throw std::logic_error("KV reservation overrun");
        result.peak_computed = std::max(result.peak_computed, computed);
        size_t index = 0;
        for (int id = 0; id < l.slots; ++id) {
            if (!slots[id])
                continue;
            auto& slot = *slots[id];
            auto& out = result.sequences[slot.request];
            auto token = predictions.at(index++);
            // 未完成 prefill 的中间行只用于推进状态，不能提前输出这个临时预测。
            if (slot.position < out.prompt_tokens)
                continue;
            if (!emit(b, requests[slot.request].request, slot.plan.capacity, token, out))
                continue;
            out.last_step = step;
            if (!b.truncate(0, id) || b.past(id) != 0)
                throw std::runtime_error("slot release failed");
            reserved -= slot.plan.reserve();
            slots[id].reset();
            --active;
        }
        ++step;
    }
    result.latency_ms = elapsed_ms(start);
    result.work = b.stats() - before;
    return result;
}
BatchResult prefix_series(Backend& b, std::span<const Request> requests, const Control& ctl) {
    const auto start = Clock::now();
    const auto before = b.stats();
    Lease lease(b);
    BatchResult result;
    Tokens previous;
    for (const auto& r : requests) {
        ctl.check();
        auto& out = result.sequences.emplace_back();
        auto plan = prepare(b, r, out);
        // 单条前缀的精确 ID 匹配，O(min(P_old,P_new))。只缓存 prompt，不缓存采样结果。
        // [a,b,c] 与 [a,b,c] 完全相等时仍需重送 c，KV 并未保存预测第四项的 logits。
        const auto [end, unused] = std::ranges::mismatch(previous, plan.prompt);
        int keep = std::min(static_cast<int>(end - previous.begin()), out.prompt_tokens - 1);
        if (!keep || !b.truncate(keep)) {
            b.clear();
            keep = 0;
        }
        if (b.past() != keep)
            throw std::logic_error("prefix KV mismatch");
        out.reused = keep;
        Token pending = b.ingest(View(plan.prompt).subspan(keep), keep, ctl);
        while (!emit(b, r, plan.capacity, pending, out))
            pending = b.linear({&pending, 1}, b.past(), false, ctl).front();
        previous = std::move(plan.prompt);
        if (!b.truncate(out.prompt_tokens)) {
            previous.clear();
            b.clear();
        }
    }
    result.latency_ms = elapsed_ms(start);
    result.work = b.stats() - before;
    return result;
}
} // namespace aspec
