# 12　用实际成本选择草稿长度

[← 回滚、截断与重新计算](11-kv-cache-rollback.md) · [源码索引](source-reading-guide.md) · [从线性因果到分支隔离 →](13-tree-attention.md)

配合 Handbook [第 62 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/62)、[第 70 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/70)、[第 71 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/71)、[第 72 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/72)、[第 96 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96)、[第 130 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/130)、[第 131 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/131) 阅读。

## 把选择 K 变成一个有反馈的决策

当 K=0 时只算 pending，产生普通的一项。K=2、4、8 对应最多 3、5、9 行 `[M,V]` 的预测。目标是控制每个有效输出的耗时。记第 t 轮的墙钟为 $T_t$，当轮真正发射的 ID 数为 $N_t$。两轮分别 10 ms 产生 1 项、20 ms 产生 4 项，总成本是 $(10+20)/(1+4)=6$ ms/token。直接平均 10 和 5 得到 7.5，会让产出少的轮次权重过高。

```mermaid
flowchart LR
  P[设备标定与上下文] --> D[decide 动作上限]
  M[内存和剩余预算] --> D
  D --> G[propose 得到 candidate]
  G --> L[limit 缩短或跳过]
  L --> V[验证 结算 发射]
  V --> R[Round 墙钟和有效输出]
  R --> O[observe] --> D
  R --> X[JSONL] --> Y[离线回放]
```

## 四个动作，三种决策依据

- **接受率**　`accepted/proposed` 按 0.33 平滑，初值 0.62。按 0.20、0.46、0.76 划成四个区间。未提出候选时没有新的接受率观测。
- **成本**　主动收集四个动作，再按 [Window::cost](../src/policy/adaptive.cpp) 选择。每个动作保存最近 12 个样本，总时长除以总输出占 55%，近期每轮单位成本的指数平滑占 45%。墙钟覆盖草稿、验证、结算和回调。
- **硬件感知**　[calibrate](../src/policy/calibration.cpp) 在同一个模型、线程与设备上用短、长两个前缀轮转测四种真实前向，首轮预热，随后取 3 轮中位数。按上下文线性插值，区间外取端点。空草稿的一行验证也提供普通成本参考。它不能准确外推到任意长上下文。

```cpp
ema = count ? std::lerp(ema, ms / n, .32) : ms / n;
```

对尚未充分观测的动作，令 $\alpha$ 为近期接受率。假设每步独立且同概率，得到暂时的预期产出 $E_K=1+\alpha+\dots+\alpha^K$。若 $\alpha=0.5$、K=2，则 $E_2=1.75$。本次 HIP 标定短上下文的 1 行约 5.58 ms，3 行约 7.74 ms。暂忽略其他成本，$7.74/1.75=4.42$ ms/token，值得试探。若仅首个条件极难命中，这个独立性假设就会失效。

[Adaptive::estimate](../src/policy/adaptive.cpp) 使用 `K=0` 的实测基线乘标定的相对倍率，加草稿与回滚的平滑成本，再除以期望产出。该估计与实测混合，实测权重为 $\min(0.8,0.16n)$。这些参数是启发式选择，未证明为最优。

## 何时切换和恢复

|事件|实现动作|
|---|---|
|只剩一个名额|直接选择 0，日志 `budget`|
|内存可用比已知且小于 8%|选择 0，延后恢复，日志 `pressure`|
|可用比小于 16%|硬件策略只允许 0、2，包括探索|
|连续三次有候选但未命中，或成本型观测比单步慢 22% 以上累计到阈值|冷却 5 轮，随后用 K=2 恢复观测|
|普通切换|至少驻留 3 轮，成本类判断保留 7% 滞回，达到 13 轮探测间隔后轮转探索|

[内存采样](../src/metrics/memory.cpp) 取可得的来宾、cgroup 和设备余量的较小值，每 16 轮更新。未知记 -1。它是调度信号，不能代替内存分配失败处理。`K=0` 不会释放已经分配的 KV 池。

## 区分动作和实际执行

`requested` 是动作上限，`candidate` 是当前可得数，`proposed` 是实际送入的候选数。对线性历史草稿，硬件策略还有 `limit`。使用匹配长度 2、3–4、5–7、8 及以上四组的衰减证据，先验权重为 5，只将首个被拒处记为失败。拒绝后的项依赖错误前缀，不能当成独立的失败样本。若预计节省不足 3% 可缩短或跳过。探索和恢复尝试保留一个短块。学习型草稿 match=0，不参与此判断。

开发消融另提供显式下限。以 `--mode hardware --min-match 3` 为例，后缀只匹配两项时，`candidate` 可以为 2，`proposed` 会强制为 0，包括探索轮。匹配至少三项才继续比较预计收益。这个选项仅供历史草稿，所有旧日志均按下限 2 回放。它降低误猜的同时，也可能放弃高命中候选，参见 [复测](experiments.md) 和 `Policy.OptionalMinimumSuffixIsStrict`。

[replay](../src/engine/runtime.cpp) 逐轮按日志重做决定和筛选，再喂入实际观测。它能发现实现或日志不一致，但无法回答当时选另一个 K 的真实时间。面试追问应包括冷启动标定的摊销、按动作采样的偏差、为什么保持停用会失去恢复信号，以及 [消融结果](experiments.md) 是否支持更复杂的判断。

## 在本机验证

`print s` 查看剩余容量与可用内存比。用 `break aspec::Adaptive::move_to` 和 `print why` 查看理由，`print age_`、`print until_` 区分驻留与冷却。下面将一次真实 trace 直接交给不加载模型的回放进程。

```bash
build/debug/unit_tests --gtest_filter=Policy.SlowsDownThenRecovers:Policy.CandidateValueUsesConditionalPrefix
gdb -q -ex 'break aspec::Adaptive::decide' -ex run --args build/debug/unit_tests --gtest_filter=Policy.SlowsDownThenRecovers:Policy.CandidateValueUsesConditionalPrefix
build/debug/aspec --config configs/cpu.json --prompt 'red green blue red green blue red green' --trace | build/debug/aspec --replay
```
