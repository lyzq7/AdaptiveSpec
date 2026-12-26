# 04　因果可见性与矩阵形状

[← 把 Transformer 拆成能单步检查的运算](03-transformer-basics.md) · [源码索引](source-reading-guide.md) · [首个 token 和后续 token →](05-prefill-and-decode.md)

配合 Handbook [第 26 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/26)、[第 27 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/27)、[第 28 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/28)、[第 39 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/39)、[第 96 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96) 阅读。

## 一张矩阵的方向

每一个 query 问一个问题，每个 key 参与打分，每个 value 提供被加权的内容。对单个头，已缓存 S 个位置，本次新增 M 行，维度 d。查询 $Q$ 有 $M$ 行，键和值各有 $S+M$ 行。

$$
Q:[M,d],\quad K,V:[S+M,d]
$$

每个新位置都要与所有键做点积，得到矩阵 $[M,S+M]$。加上形状相同的掩码 $A$ 后归一化，再乘 $V$，输出为 $[M,d]$。

$$
O=\operatorname{softmax}_{列}(QK^\top/\sqrt d + A)V
$$

这里沿每一行的 key 维做 softmax，同行权重和为 1。普通序列中 $A_{ij}=0$ 当 $j\le S+i$，否则为 $-\infty$。把 S=2、M=3 代进去。假设有效位置的分数全相等，V 的一个通道依次是 2、4、6、8、10。

|本次行|允许看的列，0 开始|该通道输出|
|---|---|---|
|0|0、1、2|4|
|1|0、1、2、3|5|
|2|0、1、2、3、4|6|

若在 softmax 之后才把末两项乘零，首行变成 $(2+4+6)/5=2.4$，分母错误。若把无效项的分数直接置 0，它们仍会提供 $\exp(0)=1$。这种错误会让早期预测受到未来行数量影响。

```mermaid
flowchart LR
  Q[新行 Q] --> Dot[Q 乘 K 转置]
  K[历史与新 K] --> Dot
  Dot --> Scale[除以根号 d] --> Mask[可见位置]
  Mask --> S[逐行 softmax] --> Out[加权汇总]
  V[历史与新 V] --> Out
```

## 从手算走进实现

[Reference.forward](../python/tree_reference.py) 为每个 KV 头显式生成两份视图对应的值。4 维头除以 2 即完成缩放。布尔可见性矩阵为 `[T,T]`，广播到所有头。

```python
scores = q @ k.repeat_interleave(2, dim=0).transpose(1, 2) / 2
weights = scores.masked_fill(~visible, -torch.inf).softmax(-1)
heads = weights @ v.repeat_interleave(2, dim=0)
```

[真实执行](../src/backend/llama.cpp) 填每个 token 的位置与序列集合，底层负责构造掩码。模型的逻辑 score 形状是 `[16,M,S+M]`，物理 KV 可能有暂时空洞、对齐与其他序列。单个分支可读的是共享的祖先与当前路径。树的行号较小不足以证明可见。树形例子见 [13](13-tree-attention.md)。

**面试追问**　能一次计算多个候选，为何普通贪心仍要串行？掩码解决已知输入的依赖约束。普通生成的下一个输入依赖当前预测，候选则提前提供了输入，因此可以同时算出多条条件预测。最终只留下条件正确的部分。

## 在本机验证

在 `print tree.rows` 中找两个位置相同的节点，手算它们的 mask 按位与。`print tree.paths` 区分物理行号与路径上的逻辑位置。再运行 Torch 中故意使用错误 tril 的反例。

```bash
build/debug/real_tests --gtest_filter=Real.BranchMask
gdb -q -ex 'break aspec::evaluate_tree' -ex run --args build/debug/real_tests --gtest_filter=Real.BranchMask
PYTHONPATH=python .venv/bin/python tests/correctness/tree_test.py Tree.test_invalid_or_cross_branch -v
```
