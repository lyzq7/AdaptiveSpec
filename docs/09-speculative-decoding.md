# 09　一轮投机与一次目标前向

[← 从历史中猜测后续 token](08-ngram-draft.md) · [源码索引](source-reading-guide.md) · [只提交连续正确的前缀 →](10-token-verification.md)

配合 Handbook [第 27 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/27)、[第 68 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/68)、[第 96 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96)、[第 130 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/130) 阅读。

## 消除目标模型调用之间的等待

目标模型昂贵。若能先拿到可能的后续输入，就能在同一个批上计算一串条件预测。第 i 行可见过去和自己，因此只要这一行依赖的先前猜测全部正确，它的预测就有正确的前提。这正是[投机解码论文](https://arxiv.org/abs/2211.17192)讨论的并行验证思想。本文实现确定性的贪心特例，未实现随机采样的分布校正。

```mermaid
flowchart TD
  A[预填充并输出首个预测] --> B{结束}
  B -->|继续| C[策略给出 K]
  C --> D[在已确定历史上取候选]
  D --> E[一批送入 pending 和候选]
  E --> F[从第一行验证连续正确前缀]
  F --> G[截断物理 KV 写入逻辑结果]
  G --> H[发射与反馈] --> B
  B -->|是| I[清理并返回]
```

## 一次目标前向的证据

[speculative](../src/engine/speculative.cpp) 线性路径只调用一次 `cache.stage`，取回 `[k+1]` 个 ID。每个 ID 来自一行 `[V]`。在 [Llama::execute](../src/backend/llama.cpp) 先用循环填满 `llama_batch_ext`，随后只有一行 `llama_process`。参数预检保证不超过配置的 batch 和 ubatch。一次 API 前向内部仍会启动许多算子，不能当成一个 GPU kernel。

```cpp
r.rows = 1 + static_cast<int>(ids.size());
const auto pred = cache.stage(ids, ctl);
v = verify(b, ids, pred, run.left());
```

例子中 pending 是 A，猜测 B,C,D。一次输入 `[A,B,C,D]` 得到 `[B,C,X,Y]`。B 与 C 可提交，再提交 X。Y 依赖错误的 D，必须舍弃。只留下 A,B,C 的新 KV。下轮从 X 开始。若没有猜测，则输入 `[A]`，直接提交唯一返回项。

## 用归纳法检查正确性

假设进入某轮前已提交历史与基线相同，最后一个 ID 待算。第 0 行输入完全等同基线。只要前 i 个猜测逐个等于相应预测，第 i 行看到的序列也等同基线。遇到首个分歧时，该行预测仍有效，使用它修正即可。全收则最后一行多给一个可信预测。扣除 EOS / 预算边界，接受 a 个候选会新增 a+1 个输出，至少前进一个。浮点执行路径也可能改变输出，所以还要做 [全行数值回归](../tests/correctness/logits.py)。

若三轮分别新增 3、1、4 个输出，基线要 8 次后续调用，这里只要 3 次，但还支付了草稿、未接受行、KV 处理与采样成本。面试若问为什么速度可能下降，可举 $T_{verify}=24$ ms、其余 1 ms、仅产出 1 项，而单步只需 14 ms 的反例。减少 1 次 process 也不能据此断言性能翻倍。

## 在本机验证

用 `print draft` 检查真实候选。若是空的就 `continue`，直到有多行。进入 `aspec::Backend::run` 看 rows，回到外层看 `r.rows` 和 `r.emitted`。

```bash
build/debug/real_tests --gtest_filter=Real.FixedMatchesAndBatches
gdb -q -ex 'break aspec::KVCache::stage' -ex run --args build/debug/real_tests --gtest_filter=Real.FixedMatchesAndBatches
build/debug/unit_tests --gtest_filter=Spec.BatchCallAndEos:Spec.RandomRequestsAgainstBaseline
```
