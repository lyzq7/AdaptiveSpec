#pragma once
#include "adaptivespec/engine.hpp"
namespace aspec {
// Handbook 74–82、125–128。研究接口与 HTTP 串行队列分开，输入由调用者持有。
// arrival 是可重复的逻辑迭代号，非墙钟毫秒。所有请求在一个推理线程内独占一个
// unified context。离开实验无条件清空共享 KV，不在用户间复用提示。
// 验证 build/debug/unit_tests --gtest_filter=Batching.* 以及 build/release/batch_bench。
struct Arrival {
    Request request;
    int arrival = 0;
};
struct SequenceResult {
    Tokens ids;
    std::string stop;
    int prompt_tokens = 0, first_step = 0, last_step = 0, reused = 0;
};
struct BatchResult {
    std::vector<SequenceResult> sequences;
    Counters work;
    int max_live = 0, joined = 0, mixed_steps = 0, shared_steps = 0, peak_reserved = 0,
        peak_computed = 0;
    double latency_ms = 0;
};
struct BatchLimits {
    int slots = 4;
    int chunk = 32;
    // 业务层准入上限。实际设备内存由模型上下文预分配，不能把这里的限额当作 malloc。
    // 0 表示最多用 backend.context。只按有效 KV 载荷估算，不包括工作区及对齐。
    uint64_t kv_budget_bytes = 0;
};
BatchResult continuous(Backend&, std::span<const Arrival>, BatchLimits = {}, const Control& ctl = {});
BatchResult prefix_series(Backend&, std::span<const Request>, const Control& ctl = {});
} // namespace aspec
