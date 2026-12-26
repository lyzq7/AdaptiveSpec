# 03　把 Transformer 拆成能单步检查的运算

[← 架构与所有权](02-architecture.md) · [源码索引](source-reading-guide.md) · [因果可见性与矩阵形状 →](04-attention-and-mask.md)

配合 Handbook [第 26 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/26)、[第 28 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/28)、[第 29 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/29)、[第 30 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/30)、[第 31 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/31)、[第 32 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/32)、[第 33 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/33)、[第 34 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/34)、[第 35 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/35)、[第 36 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/36)、[第 37 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/37)、[第 38 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/38)、[第 39 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/39) 阅读。

## 从 8 个 ID 到 8 组分数

先看 [Reference.forward](../python/tree_reference.py)。它用固定种子的 FP64 合成参数搭了两层小模型，用来查索引、掩码、残差和旋转位置。真实 Qwen3 权重与算子图由后端加载。两者尺寸和细节不同，参考模型只用于验证结构关系。

```mermaid
flowchart LR
  I[T 个整数] --> E[Embedding] --> X[残差流 X]
  X --> N[RMSNorm] --> A[GQA 与 RoPE] --> P[残差相加]
  X --> P
  P --> N2[RMSNorm] --> F[SwiGLU] --> Y[残差相加]
  P --> Y
  Y --> Z[下一层或归一化后投影]
```

|节点|参考形状|检查点|
|---|---|---|
|Embedding|`[64,16]` 查表得到 `[8,16]`|同一 ID 共享嵌入，位置信息稍后加入|
|Wq / Wk / Wv|`[16,16] / [16,8] / [16,8]`|Q 有 4 头，KV 有 2 头，头维均为 4|
|QK 和注意力|`[4,8,8]`，合头后 `[8,16]`|两路 Q 复用一组 K/V，参考用 repeat 便于阅读|
|门控前馈|`[8,16] → 两路 [8,32] → [8,16]`|逐位置运算不引入兄弟信息|
|输出投影|`[8,16] @ [16,64] → [8,64]`|每行独立对应下一个 token 的分数|

忽略偏置，小模型每层 QKV 与输出投影的参数是 $16(16+8+8)+16^2=768$，门控 FFN 是 $3\times16\times32=1536$。两层加独立词嵌入和输出投影，总计 $2(768+1536)+2\times64\times16=6656$ 个标量。这里归一化没有可学习的缩放参数。

## 三个手算点

1. 向量 $(3,4)$ 的均方根为 $\sqrt{12.5}$，忽略 $\epsilon$，RMSNorm 输出约 $(0.849,1.131)$。LayerNorm 还减去均值 3.5，结果约为 $(-1,1)$。参考代码采用前置 RMSNorm，原始向量可以沿残差继续传递。
2. RoPE 把一对通道当成平面向量。将 $(1,0)$ 旋转 $90^\circ$ 得到 $(0,1)$，长度不变。$R_i^\top R_j=R_{j-i}$ 让点积包含相对位置信息。真实实现的通道配对必须匹配训练配置。
3. 门控分支给出 0 时，$\operatorname{SiLU}(0)=0$，即使另一支输出 100，这条通道对降维的贡献仍为 0。残差旁路还在。

```python
heads = weights @ v.repeat_interleave(2, dim=0)
x = x + heads.transpose(0, 1).reshape(n, 16) @ wo
z = self.norm(x)
x = x + (F.silu(z @ wg) * (z @ wu)) @ wd
```

[greedy.cpp](../src/backend/greedy.cpp) 在输出层后只需 argmax。softmax 的分母对同一行候选相同，指数严格递增。稳定并列规则和非法数值检查仍需要显式实现。

容易犯的错误是拿隐藏维度 D 除以头数就当实际头维。项目的 0.6B 模型用元数据读 K/V 长度。面试追问可以改成把 KV 头从 2 改为 1，指出哪些权重和缓存减半，注意力分数图仍有 4 个查询头。

## 在本机验证

在模型出口检查 `print logits`，`step` 进入实际实现。GDB 在这里调 C++。想单步查看 Python 张量，用 `.venv/bin/python -m pdb python/tree_reference.py`，在 `Reference.forward` 的 `scores` 行检查 `q.shape`、`k.shape`。

```bash
build/debug/unit_tests --gtest_filter=Greedy.StableAndFinite
gdb -q -ex 'break aspec::greedy' -ex run --args build/debug/unit_tests --gtest_filter=Greedy.StableAndFinite
scripts/torch-test.sh
```
