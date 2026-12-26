# 06　KV 缓存的有效前缀

[← 首个 token 和后续 token](05-prefill-and-decode.md) · [源码索引](source-reading-guide.md) · [模型、分词与执行接口 →](07-inference-engine.md)

配合 Handbook [第 27 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/27)、[第 39 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/39)、[第 69 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/69)、[第 71 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/71)、[第 125 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/125) 阅读。

## 复用的前提

在全因果 decoder 中，位置 j 只看前 j+1 个输入。追加一个末尾 token，旧位置的 embedding 和位置不变。逐层归纳，旧位置的注意力输入集合、残差与逐位置 FFN 不变，K/V 也能保留。成立条件包括固定权重、相同位置编码和相同可见前缀。双向注意力、换适配器或改变前缀都可能破坏条件。有限精度与不同执行形状还需要单独检验。

```mermaid
flowchart LR
  A[prompt 已计算] --> B[首个预测 pending]
  B --> C[stage 输入 pending 与候选]
  C --> D[settle 保留正确部分]
  D --> E{还有输出预算}
  E -->|有| B
  E -->|结束| G[Session 清空]
```

## 两个独立的长度

[KVCache](../include/adaptivespec/cache.hpp) 自己拥有 `int32` ID 数组，实际 K/V 归后端。`committed()` 统计已确定 ID，包含提示。`computed()` 查询 [后端](../src/backend/llama.cpp) 的主序列最高位置加一。项目约束逻辑位置连续，最高位置不能反映任意稀疏缓存的实际分配量。

[KVCache::audit](../src/cache/cache.cpp) 令 C 为已确定数，L 为临时数组长度，p 为是否有末项待计算。

```cpp
const size_t expected = staged_ ? ledger_.size() : committed_ - static_cast<size_t>(pending_);
if (computed() != static_cast<int>(expected))
    throw std::logic_error("logical/physical KV mismatch");
```

|时刻|可见的已确定 ID|C|L|物理长度|
|---|---|---|---|---|
|提示 1,2,3 算完，预测 4|1,2,3,4|4|4|3|
|连同 4 暂存猜测 1,9,9|1,2,3,4|4|7|7|
|只对一个，修正为 2|1,2,3,4,1,2|6|6|5|

旧位置每层概念上有 `K,V:[S,Hkv,d]`。以 28 层、8 个 KV 头、头维 128、每元素 2 字节计算，一项 $2\times28\times8\times128\times2=114688$ 字节，为 112 KiB。2048 个位置是 224 MiB。上面的 7 个临时 ID 只有 28 字节有效载荷。重置复用的是预分配空间，进程 RSS 未下降不等价于 KV 泄漏。

**误区与面试追问**　只查长度能发现写错某个位置的向量吗？不能。`Real.RecomputeVsIncremental` 每次清空重算整个前缀再比较下一个 ID。`logits` 测试进一步比较全词表，覆盖相同前缀下的多种物理布局。

## 在本机验证

依次观察 `print committed_`、`print ledger_`、`print pending_`、`print staged_`。测试里主动清空真值存储后调用 audit，预期会捕获计数分歧。再用真实重算检查内容。

```bash
build/debug/unit_tests --gtest_filter=Cache.RollbackFallback
gdb -q -ex 'break aspec::KVCache::audit' -ex run --args build/debug/unit_tests --gtest_filter=Cache.RollbackFallback
build/debug/real_tests --gtest_filter=Real.RecomputeVsIncremental:Real.ManyRollbacksAndRebuild
```
