# 19　从首个差异定位错误

[← 读懂一次性能实验](18-benchmark.md) · [源码索引](source-reading-guide.md) · [用实验回答面试追问 →](20-interview.md)

配合 Handbook [第 27 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/27)、[第 69 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/69)、[第 85 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/85)、[第 125 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/125)、[第 131 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/131) 阅读。

## 从一条失败记录倒推

受限合批早期实验第 6 条输入的预期 ID 为 `…304,264,1992,1380…`，实际为 `…304,264,11051,13…`。第 10 项出现首次差异。只追查第 10 项，因为之后的两个前缀已经不同。原始记录保留在 `results/checks/batch-failure.txt`。不要先调小 K 来隐藏问题。

```mermaid
flowchart TD
  A[找到共同前缀和首个不同 ID] --> B{位置与所有权一致}
  B -->|否| C[检查 ledger 和序列位]
  B -->|是| D[固定输入 改变兄弟 token]
  D --> E{目标 logits 改变}
  E -->|是| F[查掩码或跨序列污染]
  E -->|否| G[固定逻辑位置 只平移物理槽]
  G --> H[核对归约顺序 量化与核选择]
  H --> I[全行探针和端到端回归]
```

## 四个控制变量实验

[logit_probe.cpp](../experiments/logit_probe.cpp) 在下一次前向之前拷出整行 `[151936]`，再做逐元素比较。每行两份 FP32 数组约 1.16 MiB。它只用于诊断。`path` 检查单路径和树，`sibling` 只替换旁支的一个 token，`shift` 先在其他序列插入 1、5、16、32、67 行，`decode` 则对比单步和多种批宽。后两类分别有 $3\times5=15$ 和 $7(2+3+5+8+9+16+24)=469$ 次比较，合计 486。

```cpp
double d = std::abs(double(ref[i]) - actual[i]);
if (!std::isfinite(d))
    throw std::runtime_error("non-finite logit");
max_err = std::max(max_err, d);
changed += d != 0;
```

曾经 `prefix=23,offset=5` 的 CPU 测试中，151936 个分数都不同，最大绝对误差约 0.194，两个 argmax 却同为 60。因此一次 top-1 通过并不能说明所有输入稳定。若两个候选原本为 1.0001 和 1.0000，一项下降 0.0002 就能翻转。

## 为什么物理移动会影响浮点结果

在有限精度中，$(10^8+1)-10^8$ 用 FP32 可能得到 0，但先算 $10^8-10^8$ 再加 1 得到 1。即使 padding 对应概率为 0，向量 lane 的分配与相加分组也会改变。后续激活量化可能把微小差异推过量化边界。只改 CPU 点积或只改归一化分母仍留下变化，两个位置都加宽累加后，此组平移对照为零。GPU 也要处理 Q8 矩阵路径和注意力归约。

**边界**　[logits.py](../tests/correctness/logits.py) 要求上述有限集合的全行零差异。这是同设备、同模型、指定形状的回归，不构成任意输入上的形式证明。面试追问是吞吐与稳定性如何取舍。应分别发布路径限制、差异案例、精度成本和默认开关，保留能复核的反例。

## 在本机验证

在 reset 断点用 `bt 8` 查清是谁触发异常，再用 `print committed_` 看待清空的状态。下面两条诊断命令只影响当前进程，前者启用上游 CPU 归约作为反例，后者使用默认修复。具体误差与指令集有关。

```bash
build/debug/unit_tests --gtest_filter=Cache.FaultLeavesCleanState
gdb -q -ex 'break aspec::KVCache::reset' -ex run --args build/debug/unit_tests --gtest_filter=Cache.FaultLeavesCleanState
ASPEC_CPU_NATIVE=1 ASPEC_SHIFT_ONLY=1 build/release/logit_probe
ASPEC_SHIFT_ONLY=1 build/release/logit_probe
```
