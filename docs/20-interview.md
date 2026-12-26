# 20　用实验回答面试追问

[← 从首个差异定位错误](19-debugging.md) · [源码索引](source-reading-guide.md)

配合 Handbook [第 68 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/68)、[第 70 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/70)、[第 74 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/74)、[第 96 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96)、[第 97 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/97)、[第 123 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/123)、[第 130 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/130)、[第 131 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/131) 阅读。

## 两分钟讲清楚自己的工程边界

先用一句话定义测试对象。一个 C++20 本地推理引擎在固定 Qwen3 GGUF 上自主控制生成、缓存、候选、一次多位置验证和反馈调度。底层模型图使用锁定版 llama.cpp。核心可验证目标是与同设备独立贪心按 ID 和停止原因一致。然后选一条失败记录和一张计时图，解释修复、代价和仍然存在的限制。

```mermaid
flowchart LR
  A[问题与参照] --> B[关键不变量]
  B --> C[真实失败] --> D[最小控制实验]
  D --> E[修复和回归] --> F[速度与限制]
```

## 白板题一　一次批验能省掉什么

写出 S=5、K=2、V=4。目标输入 `[X,A,B]`，分数 `[3,4]`，每个头的 attention score 为 `[3,8]`。若预测 `[A,C,Z]`，仅接受 A 并提交 C。保留 KV 长 $S+1+1=7$，逻辑长度 8。Z 读了错误的 B，不可信。若面试官把 C 改成结束符，最后一次发射仍计入 ID 统计，但不再开启新一轮。

[verify](../src/verifier/verify.cpp) 的关键两行能解释为何不需要再做一次修正前向。

```cpp
if (p[i] != d[i])
    return {i, p[i], true};
```

## 白板题二　接受率高就值得投机吗

单步 12 ms，K=4 时多产出 3 项被接受的草稿和 1 个目标项，但草稿加计算共 60 ms，成本为 15 ms/token，比单步更贵。可用 [Adaptive::observe](../src/policy/adaptive.cpp) 解释时钟、退化冷却与恢复探测。举一次自己的短上下文标定实测，说明冷启动标定能否在短请求内回本。

## 六个高频追问

|追问|值得展开的证据|
|---|---|
|为什么把 baseline 单写一遍|共享分词、后端与统计，接受和回滚逻辑独立，再用每步清空重算增强对照|
|发生拒绝后是否会泄漏错误状态|画出 committed、computed、staged、pending，展示 [KV 测试](../tests/unit/cache.cpp) 的强制失败|
|树形怎么保证不串读|给出兄弟位集与深度，修改一个分支并比较兄弟整行 logits|
|AVX2 为什么不只做 max|同时归约 ID 并稳定处理并列、NaN、尾部和非对齐输入|
|为什么 HTTP 并发没有自动批处理|请求线程只提交、有界排队和等待。实际混批在 [continuous](../src/scheduler/batching.cpp)，有独立的预算和隔离证据|
|模型越大就一定更快吗|拆开带宽、验证宽度、KV 读放大、特征注入和模型切换成本，按同一目标做实测|

## 实操面试的三次改动

1. 在本地测试副本增加 `[A,EOG,错误]`，验证 EOG 后无奖励。预期输出数为 2。
2. 向成本策略输入连续的慢样本，再恢复高接受，要求日志同时出现 `cooldown` 和 `recover`。检查冷却时是否还保留恢复机会。
3. 把历史表的字母表大小改成 1，先预测 scan 与 flat 谁占优，记录与预测相反的条件。修改实验用新的输出目录，保持冻结集结果可复查。

最后把结论限制在 [测试矩阵](FINAL_REPORT.md) 覆盖的范围。避免把单函数加速、开发集最佳样例或研究入口写成服务级吞吐承诺。[演示](DEMO.md) 与 [简历](RESUME.md) 提供可直接核对的版本。

## 在本机验证

`print r` 后解释 requested、proposed、accepted、emitted 的不同含义。如果调试成本很高，先运行合成的成本回归，再回到真实模型测试。

```bash
build/debug/real_tests --gtest_filter=Real.AdaptivePolicy
gdb -q -ex 'break aspec::Adaptive::observe' -ex run --args build/debug/real_tests --gtest_filter=Real.AdaptivePolicy
build/debug/unit_tests --gtest_filter=Policy.TrueEndToEndCostWins:Policy.SlowsDownThenRecovers
```
