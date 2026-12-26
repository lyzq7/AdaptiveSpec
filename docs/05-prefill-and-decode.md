# 05　首个 token 和后续 token

[← 因果可见性与矩阵形状](04-attention-and-mask.md) · [源码索引](source-reading-guide.md) · [KV 缓存的有效前缀 →](06-kv-cache.md)

配合 Handbook [第 68 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/68)、[第 70 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/70)、[第 72 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/72)、[第 77 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/77)、[第 124 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/124) 阅读。

## 两种不同的计算形状

给模型一段已经知道的提示，可以把多个位置一起送入下一层。在 prefill 中有较多行可复用同一张权重矩阵。贪心 decode 每次只有一行，仍需读取权重和这条序列已有的 K/V。设备擅长的矩阵形状、内存带宽以及启动开销都会改变两段的相对成本。

```mermaid
sequenceDiagram
  participant S as Session
  participant B as Backend
  S->>B: 前四行 pos 0 到 3
  B-->>S: 块尾预测丢弃
  S->>B: 末两行 pos 4 到 5
  B-->>S: 输出 a
  S->>B: 输入 a 在 pos 6
  B-->>S: 输出 b
  S->>B: 输入 b 在 pos 7
  B-->>S: 输出 c 随后结束
```

P=6、B=4、N=3 时，四次调用的输入行数是 4、2、1、1。逻辑 attention score 对应每个头的矩阵分别为 `[4,4]`、`[2,6]`、`[1,7]`、`[1,8]`。虽然首块也给出一个预测，提示的第 5 个 ID 已知，不能用猜测替代。

[Backend::ingest](../src/backend/backend.cpp) 借用原始 span，推进窗口不复制整个前缀。`linear` 将 `output` 仅标在末行。每次调用前后检查取消标志。DFlash2 有逐块取特征的专门路径，见 [Session::start](../src/engine/session.cpp)。

```cpp
const auto chunk = ids.first(std::min(ids.size(), static_cast<size_t>(limits_.batch)));
last = linear(chunk, position, false, ctl).back();
position += static_cast<int>(chunk.size());
ids = ids.subspan(chunk.size());
```

## 手算一条时序

假设请求到第一个 ID 用了 40 ms，随后两项在 58 ms 和 70 ms 发出，忽略末尾开销。TTFT 为 40 ms，TPOT 为 $(70-40)/(3-1)=15$ ms，总输出速率为 $3/0.070=42.86$ token/s。仅看 decode 的倒数是 66.67 token/s。两种分母回答不同问题。`N=1` 时本项目 `tpot_ms()` 返回 0 作为约定，分析分布时应标明没有后续步。

常见错误是把每轮生成多个 token 的墙钟时间直接当作每个 token 的单独交付延迟。投机能让多个 ID 在同一时刻发出。面试若问体验还要测什么，建议记录相邻回调间隔、队列时间和客户端接收时间。当前 end-to-end 引擎统计不覆盖网络。

## 在本机验证

观察 `print ids`、`print position` 与 `print limits_`。本测试有一次在执行中取消，继续至第二次分块请求再逐行 `next`。另用真实长上下文验证边界。

```bash
build/debug/unit_tests --gtest_filter=Baseline.LimitsEosAndInterrupt
gdb -q -ex 'break aspec::Backend::ingest' -ex run --args build/debug/unit_tests --gtest_filter=Baseline.LimitsEosAndInterrupt
build/debug/real_tests --gtest_filter=Real.ContextLimitAndRecovery
```
