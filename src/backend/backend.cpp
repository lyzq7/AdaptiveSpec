// 把上层行表翻译为一次可审计的前向。scratch_ 由独占后端预留，返回值自己持有 ID。
// M 行涉及的路径成员合计 A，位置检查 O(M+A)，临时表固定 16 项。一个异常即可使整批失效。
// Handbook 第 123 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/123
// 验证　build/debug/unit_tests --gtest_filter=Backend.BoundsAndProtocol
#include "adaptivespec/backend.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace aspec {
void Control::check() const {
    if (stop.stop_requested())
        throw Interrupted(false);
    if (Clock::now() >= deadline)
        throw Interrupted(true);
}
void Limits::validate() const {
    if (context < 2 || context > 131072 || batch < 1 || batch > 4096 || batch > context ||
        sequences < 1 || sequences > 16 || threads < 1 || threads > 256 || gpu_layers < 0 ||
        gpu_layers > 1024)
        throw std::invalid_argument("invalid context/batch/sequences/threads/gpu_layers");
    if (hip_argmax && (sequences != 1 || !gpu_layers || flash))
        throw std::invalid_argument("hip_argmax requires a single sequence, GPU and non-Flash mode");
}
Counters Counters::operator-(const Counters& b) const {
    return {calls - b.calls, rows - b.rows, returned - b.returned, forward_ms - b.forward_ms,
            sample_ms - b.sample_ms};
}
Backend::Backend(Limits config) : limits_(config) {
    limits_.validate();
    scratch_.reserve(config.batch);
}
Tokens Backend::run(std::span<const Row> rows, const Control& ctl) {
    ctl.check();
    if (rows.empty() || rows.size() > static_cast<size_t>(limits_.batch))
        throw std::invalid_argument("invalid batch size");
    // 在任何写入之前核对所有分支。只查询本批涉及的序列，避免逐行扫描整份 KV。
    std::array<int, 16> expected;
    expected.fill(-1);
    size_t outputs = 0;
    const int vocab = vocab_size();
    for (auto row : rows) {
        if (row.pos < 0 || row.pos >= limits_.context || !row.mask || (row.mask >> limits_.sequences) ||
            row.token < 0 || row.token >= vocab)
            throw std::invalid_argument("invalid row");
        for (uint32_t mask = row.mask; mask; mask &= mask - 1) {
            const int s = std::countr_zero(mask);
            if (expected[s] < 0)
                expected[s] = past(s);
            if (row.pos != expected[s]++)
                throw std::logic_error("KV position discontinuity");
        }
        outputs += row.output;
    }
    if (!outputs)
        throw std::invalid_argument("no logits requested");
    const auto start = Clock::now();
    ++stats_.calls;
    stats_.rows += static_cast<int64_t>(rows.size());
    try {
        auto result = execute(rows, ctl);
        stats_.forward_ms += elapsed_ms(start);
        ctl.check();
        if (result.size() != outputs)
            throw std::logic_error("wrong output count");
        for (int s = 0; s < limits_.sequences; s++)
            if (expected[s] >= 0 && past(s) != expected[s])
                throw std::logic_error("backend KV length mismatch");
        stats_.returned += static_cast<int64_t>(result.size());
        return result;
    } catch (...) {
        // llama_process 取消时可能已完成若干 micro-batch，不能让下一请求观察半写入状态。
        clear();
        throw;
    }
}
Tokens Backend::linear(View ids, int position, bool all, const Control& ctl) {
    if (ids.empty() || ids.size() > static_cast<size_t>(limits_.batch) || position < 0 ||
        position > limits_.context - static_cast<int>(ids.size()))
        throw std::invalid_argument("invalid linear span");
    scratch_.clear();
    for (auto t : ids)
        scratch_.push_back({t, position++, 1, all});
    scratch_.back().output = true;
    return run(scratch_, ctl);
}
Token Backend::ingest(View ids, int position, const Control& ctl) {
    // 第 77 讲：分块限制临时激活峰值并提供取消点。每块只读最后一行，最终一块
    // 的结果才是整个 prompt 的下一个 token。不会把历史 token 再送一遍。
    if (ids.empty() || position < 0 || position > limits_.context ||
        ids.size() > static_cast<size_t>(limits_.context - position))
        throw std::invalid_argument("invalid prefill");
    Token last = -1;
    while (!ids.empty()) {
        const auto chunk = ids.first(std::min(ids.size(), static_cast<size_t>(limits_.batch)));
        last = linear(chunk, position, false, ctl).back();
        position += static_cast<int>(chunk.size());
        ids = ids.subspan(chunk.size());
    }
    return last;
}
} // namespace aspec
