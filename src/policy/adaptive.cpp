#include "adaptivespec/adaptive.hpp"
#include <algorithm>
#include <cmath>

namespace aspec {
namespace {
size_t arm_id(int k) {
    auto it = std::ranges::find(actions, k);
    if (it == actions.end())
        throw std::invalid_argument("unknown adaptive action");
    return static_cast<size_t>(it - actions.begin());
}
} // namespace
void Adaptive::Window::add(double ms, int n) {
    const auto slot = count % tokens.size();
    sum_ms += ms - time[slot];
    sum_tokens += n - tokens[slot];
    time[slot] = ms;
    tokens[slot] = n;
    ema = count ? std::lerp(ema, ms / n, .32) : ms / n;
    ++count;
}
double Adaptive::Window::cost() const {
    return sum_tokens ? 0.55 * sum_ms / sum_tokens + 0.45 * ema : 0.;
}
Adaptive::Adaptive(Strategy strategy, Profile profile, Tuning tuning)
    : strategy_(strategy), profile_(profile), tuning_(tuning) {
    if (tuning.residence < 1 || tuning.explore_every < tuning.residence || tuning.cooldown < 1 ||
        !(tuning.hysteresis >= 0 && tuning.hysteresis < 1))
        throw std::invalid_argument("policy tuning");
    if (strategy == Strategy::Hardware)
        profile_.validate();
}
double Adaptive::base(int ctx) const {
    auto observed = windows_[0].cost();
    if (strategy_ != Strategy::Hardware)
        return observed;
    const auto measured = profile_.batch_cost(0, ctx);
    return observed > 0 ? std::lerp(measured, observed, .65) : measured;
}
double Adaptive::estimate(size_t a, int ctx) const {
    if (!a)
        return base(ctx);
    const auto actual = windows_[a].cost();
    if (strategy_ == Strategy::Cost)
        return actual;
    // 第 96 讲的几何级数只作先验。独立同分布通常不成立，故将实测成本逐渐
    // 纳入估计；这里用与 K=0 的相对倍率，消除标定与运行频率差异的一部分。
    double expected = 1, term = 1;
    for (int i = 0; i < actions[a]; i++) {
        term *= acceptance_;
        expected += term;
    }
    double projected = (base(ctx) * profile_.batch_cost(a, ctx) / profile_.batch_cost(0, ctx) +
                        draft_cost_ + rollback_cost_) /
                       expected;
    const double weight = std::min(.8, .16 * static_cast<double>(windows_[a].count));
    return std::lerp(projected, actual, weight);
}
Decision Adaptive::move_to(size_t arm, std::string_view why) {
    if (arm != current_)
        age_ = 0;
    current_ = arm;
    return {actions[arm], why};
}
Decision Adaptive::decide(Situation s) {
    const auto ctx = s.context;
    if (s.remaining < 2)
        return move_to(0, "budget");
    if (strategy_ == Strategy::Hardware && s.free_ratio >= 0 && s.free_ratio < .08) {
        until_ = round_ + tuning_.cooldown;
        return move_to(0, "pressure");
    }
    if (round_ < until_)
        return move_to(0, "cooldown");
    // 普通 decode 看不到接受率。到期主动试探，否则关闭后永远没有证据恢复。
    if (until_ > 0) {
        until_ = 0;
        last_probe_ = round_;
        return move_to(1, "recover");
    }
    if (round_ && age_ < tuning_.residence)
        return move_to(current_, "dwell");
    if (round_ - last_probe_ >= tuning_.explore_every) {
        last_probe_ = round_;
        do {
            probe_ = (probe_ + 1) % 4;
        } while (probe_ == current_);
        return move_to(probe_, "explore");
    }
    if (strategy_ == Strategy::Acceptance) {
        const size_t arm = acceptance_ >= .76 ? 3 : acceptance_ >= .46 ? 2 : acceptance_ >= .2 ? 1 : 0;
        return move_to(arm, "acceptance");
    }
    if (strategy_ == Strategy::Cost) {
        for (size_t i = 0; i < 4; i++)
            if (!windows_[i].count)
                return move_to(i, "sample");
    }
    size_t best = 0;
    for (size_t i = 1; i < 4; i++) {
        if (strategy_ == Strategy::Hardware && s.free_ratio >= 0 && s.free_ratio < .16 && i > 1)
            continue;
        if (estimate(i, ctx) < estimate(best, ctx))
            best = i;
    }
    if (round_ && current_ != best &&
        estimate(best, ctx) >= estimate(current_, ctx) * (1 - tuning_.hysteresis))
        return move_to(current_, "hysteresis");
    return move_to(best, strategy_ == Strategy::Hardware ? "calibrated" : "cost");
}
void Adaptive::observe(const Round& r) {
    if (r.emitted <= 0 || r.accepted < 0 || r.accepted > r.proposed || r.proposed > r.requested ||
        !(r.wall_ms >= 0) || !std::isfinite(r.wall_ms))
        throw std::invalid_argument("bad policy sample");
    const auto arm = arm_id(r.requested);
    ++round_;
    ++age_;
    // 空草稿实际跑了一行。既计入被选策略的真实代价，也能作为 K=0 的实测锚点。
    windows_[arm].add(r.wall_ms, r.emitted);
    if (!r.proposed) {
        if (arm)
            windows_[0].add(r.verify_ms, 1);
        return;
    }
    acceptance_ = std::lerp(acceptance_, double(r.accepted) / r.proposed, .33);
    draft_cost_ = std::lerp(draft_cost_, r.draft_ms, .30);
    rollback_cost_ = std::lerp(rollback_cost_, r.rollback_ms, .30);
    auto normal = base(r.context);
    const bool slow = normal > 0 && r.wall_ms / r.emitted > normal * 1.22;
    if (r.accepted == 0 || (strategy_ != Strategy::Acceptance && slow))
        ++bad_;
    else
        bad_ = 0;
    if (bad_ >= 3) {
        until_ = round_ + tuning_.cooldown;
        bad_ = 0;
    }
}
} // namespace aspec
