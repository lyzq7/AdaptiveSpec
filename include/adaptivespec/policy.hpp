#pragma once
#include "adaptivespec/backend.hpp"
#include <array>

namespace aspec {
// Handbook 62、68、70、72、96、130、131。时间均为毫秒。验证成本包含采样，
// wall_ms 还包括决策、索引、回滚与提交。成本目标以实际新增 token 为分母。
struct Round {
    int context{}, remaining{}, requested{}, proposed{}, rows{}, match{}, accepted{}, emitted{};
    double draft_ms{}, verify_ms{}, rollback_ms{}, wall_ms{}, free_ratio{};
    int candidate{}; // 草稿器提供的长度；经收益筛选后实际送入的长度是 proposed
    bool rejected{};
    std::string reason;
};
struct Situation {
    int context, remaining;
    double free_ratio; // MemAvailable/MemTotal。未知为 -1
};
struct Decision {
    int k;
    std::string_view reason;
};
class Policy {
  public:
    virtual ~Policy() = default;
    virtual Decision decide(Situation s) = 0;
    virtual int limit(const Round& candidate) const { return candidate.candidate; }
    virtual void observe(const Round&) {}
};
class Fixed final : public Policy {
    int length_;

  public:
    explicit Fixed(int k) : length_(k) {
        if (k < 0 || k > 64)
            throw std::invalid_argument("fixed k must be 0..64");
    }
    Decision decide(Situation) override { return {length_, "fixed"}; }
};
double memory_fraction();
} // namespace aspec
