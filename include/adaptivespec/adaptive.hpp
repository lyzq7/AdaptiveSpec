#pragma once
#include "adaptivespec/policy.hpp"
#include <array>
namespace aspec {
inline constexpr std::array<int, 4> actions{0, 2, 4, 8};
// 在同一进程、模型、线程数与运行设备上测四种批大小的中位数。上下文锚点之间
// 线性插值而非按硬件名字写死阈值；硬件策略没有标定就拒绝运行。
struct Profile {
    int short_ctx{}, long_ctx{}, threads{}, gpu_layers{};
    std::array<double, 4> short_ms{}, long_ms{};
    int64_t kv_bytes{}, weight_bytes{};
    void validate() const;
    double batch_cost(size_t arm, int context) const;
};
Profile calibrate(Backend& b, int repeats = 3, const Control& ctl = {});
enum class Strategy { Acceptance, Cost, Hardware };
struct Tuning {
    int residence = 3;
    int explore_every = 13;
    int cooldown = 5;
    double hysteresis = 0.07;
    bool gate = true;
    int min_match = 2; // 硬件策略对历史草稿所需的最短后缀，默认保持原规则。
};
// 一个请求一个策略实例，观测发生在提交后，决策只能看到过去的样本。
// 第 70、72、96、130、131 讲。每个动作保存最近 12 轮的总时长和有效产出，
// 样本既参与滑动窗口也进入 EWMA，应对温度、负载及提示风格变化。
class Adaptive final : public Policy {
  public:
    Adaptive(Strategy strategy, Profile profile = {}, Tuning tuning = {});
    Decision decide(Situation s) override;
    void observe(const Round& r) override;
    int limit(const Round& candidate) const override;

  private:
    struct Window {
        std::array<double, 12> time{};
        std::array<int, 12> tokens{};
        double sum_ms = 0, ema = 0;
        int sum_tokens = 0;
        size_t count = 0;
        void add(double ms, int n);
        double cost() const;
    };
    std::array<Window, 4> windows_;
    struct Evidence {
        double hits = 0, misses = 0;
    };
    std::array<Evidence, 4> evidence_{};
    Strategy strategy_;
    Profile profile_;
    Tuning tuning_;
    size_t current_ = 0, probe_ = 0;
    int age_ = 0, round_ = 0, until_ = 0, bad_ = 0, last_probe_ = 0;
    double acceptance_ = 0.62, draft_cost_ = 0, rollback_cost_ = 0;
    Decision move_to(size_t arm, std::string_view why);
    double estimate(size_t arm, int context) const;
    double base(int context) const;
};
} // namespace aspec
