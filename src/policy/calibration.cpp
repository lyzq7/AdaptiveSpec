// 标定把设备与线程配置变成短、长前缀的实测成本表。借用独占后端，退出前清空，不保存提示。
// 每个锚点做四种宽度各 1+R 次前向，排序 O(R log R)，额外保存 O(S+R) 个输入和样本。
// Handbook 第 62 讲　https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/62
// 验证　build/debug/unit_tests --gtest_filter=Policy.Calibration
#include "adaptivespec/adaptive.hpp"
#include <algorithm>
#include <cmath>
namespace aspec {
void Profile::validate() const {
    if (short_ctx <= 0 || long_ctx <= short_ctx || threads <= 0 || gpu_layers < 0)
        throw std::invalid_argument("missing device calibration");
    for (const auto& row : {short_ms, long_ms})
        for (double x : row)
            if (!std::isfinite(x) || x <= 0)
                throw std::invalid_argument("invalid batch timing");
}
double Profile::batch_cost(size_t arm, int context) const {
    const double t = std::clamp((double(context) - short_ctx) / (long_ctx - short_ctx), 0., 1.);
    return std::lerp(short_ms.at(arm), long_ms.at(arm), t);
}
Profile calibrate(Backend& b, int repeats, const Control& ctl) {
    // 第 62、68、72 讲。测的是本机完整前向（含采样）而不是理论 FLOP。
    // 两个锚点 × 4 种动作，先热身再轮转次序。用相同的 KV 前缀，测完还原，
    // 标定耗时单独报告，不让前一个真实请求充当下一个请求的训练输入。
    auto c = b.limits();
    if (c.context < 32 || c.batch < 9 || repeats < 1 || repeats > 31)
        throw std::invalid_argument("calibration bounds");
    struct Clean {
        Backend& b;
        ~Clean() { b.clear(); }
    } guard{b};
    Profile out{std::min(c.context / 4, 32), std::min(512, c.context - 9), c.threads, c.gpu_layers};
    out.kv_bytes = static_cast<int64_t>(b.kv_bytes_per_token());
    out.weight_bytes = static_cast<int64_t>(b.weights_bytes());
    const auto seed = b.tokenize("one two three four five six seven eight ");
    if (seed.empty())
        throw std::runtime_error("empty calibration seed");
    Tokens samples;
    for (int i = 0; i < out.long_ctx + 9; i++)
        samples.push_back(seed[i % seed.size()]);
    for (int context : {out.short_ctx, out.long_ctx}) {
        auto& dest = context == out.short_ctx ? out.short_ms : out.long_ms;
        b.clear();
        b.ingest(View(samples).first(context), 0, ctl);
        std::array<std::vector<double>, 4> costs;
        for (int pass = 0; pass <= repeats; ++pass) {
            for (int i = 0; i < 4; ++i) {
                const size_t arm = (i + pass) % 4;
                auto ids = View(samples).subspan(context, 1 + actions[arm]);
                auto t = Clock::now();
                b.linear(ids, context, true, ctl);
                if (pass)
                    costs[arm].push_back(std::max(elapsed_ms(t), 0.000001));
                if (!b.truncate(context))
                    throw std::runtime_error("calibration rollback failed");
            }
        }
        for (size_t i = 0; i < costs.size(); i++) {
            std::ranges::sort(costs[i]);
            dest[i] = costs[i][repeats / 2];
        }
    }
    out.validate();
    return out;
}
} // namespace aspec
