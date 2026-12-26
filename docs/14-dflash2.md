# 14　学习型草稿与 DFlash2

[← 从线性因果到分支隔离](13-tree-attention.md) · [源码索引](source-reading-guide.md) · [从热点定位到异构内核 →](15-hardware-optimization.md)

配合 Handbook [第 96 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96)、[第 97 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/97)、[第 123 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/123)、[第 130 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/130) 阅读。

## 先确认权重和方法的来源

|路线|可以核对的来源|本仓库负责的部分|
|---|---|---|
|独立小模型|[投机解码](https://arxiv.org/abs/2211.17192) 与 [Qwen3-0.6B GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)|[Auxiliary](../src/draft/auxiliary.cpp) 核对每个 ID 的词表文本、属性和 EOG，单独维护草稿 KV，按首个分歧截断|
|DFlash|[第一代论文](https://arxiv.org/abs/2602.06036)、[作者仓库](https://github.com/z-lab/dflash)|用于理解从目标中间特征并行预测一个块。第一代未做本机单独复现|
|DFlash 2|[作者的第二代说明](https://inco.ai/blog/dflash2/)、[模型集合](https://huggingface.co/collections/incoai/dflash-2)|重点是并行生成候选和依据前一选择的条件转移。动态卷积和 selector 计算图由锁定版 llama.cpp 提供|
|本地可运行组合|[官方 1.7B 目标](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF)、[社区草稿](https://huggingface.co/rasyosef/Qwen3-1.7B-DFlash2)、[社区 GGUF](https://huggingface.co/oneiron-dev/Qwen3-1.7B-DFlash2-GGUF)|[DFlash](../src/draft/dflash.cpp) 检查元数据、提取和注入特征、撤销临时块。[walk_lattice](../src/draft/lattice.cpp) 取贪心路径和备选分支，目标验证自写|
|EAGLE、Medusa|[EAGLE 论文](https://arxiv.org/abs/2401.15077)与[代码](https://github.com/SafeAILab/EAGLE)，[Medusa 论文](https://arxiv.org/abs/2401.10774)与[代码](https://github.com/FasterDecoding/Medusa)|前者关注特征级草稿，后者用多个预测头并结合树验证。仅方法对照，没有在本机训练或运行两套模型|

独立小模型每轮可能需要一次新前缀计算和至多 K−1 次单步草稿前向。若前次猜中前缀，仍至少重新消费最后一个已知 token，因为旧的 logits 可能已被后续猜测覆盖。它要求 width=1。共享 ID 空间的前提不能仅凭两个模型名字判断。

## 实际数据流

```mermaid
flowchart LR
  X[目标分块 prefill] --> F[收集四层输入特征]
  F --> C[注入草稿长期状态]
  C --> D[pending 与七个 MASK]
  D --> S[条件分数表] --> L[单路径或多个分支]
  L --> T[因果目标一次验证] --> A[选中并截断]
  A -->|仅保留有效的目标行| F
  A --> O[提交并输出]
```

本地选用的 GGUF 在 [fetch.py](../scripts/fetch.py) 中锁为 `318bfc12` 开头的修订，目标隐藏宽 2048、28 层、词表 151936。草稿元数据 block=8、top=16、抽取层号 2、10、18、26。0.6B 目标隐藏宽为 1024，`Learned.RejectWrongPair` 要求拒绝该组合。以文件散列为准，不把尺寸相同当作任意模型都能兼容的保证。

- 每个抽取层提供 `[M,2048]`，从中按赢家路径取 T 行，拼成 `[T,8192]`。T=3 时中间 FP32 数据共 98,304 字节。跨块提示必须每块都读，新的目标前向会使旧指针失效。
- 草稿一次处理 `[pending,MASK×7]`。根据文件元数据设置草稿的因果性。读取当前锁定 [llama.cpp 实现](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/speculative.cpp) 的 `nextn` 缓冲，用 `[8,2048]` 步幅访问。每个有效行开头是 16 个 ID，接着是 `[16,16]` 的条件分数。K=3 也执行整块，只是取更短的目标候选。
- 目标批验仍用因果掩码。若接受两项，下一次要注入刚算过的 pending 和两项已接受 token 的行。修正项尚没有隐藏行。只要验证已足够结束，就省略下一轮特征注入。

```cpp
auto row = lattice.subspan(size_t(i) * stride, stride);
auto scores = row.subspan(top + prev * top, top);
int winner = greedy(scores);
```

## 手算一个分叉

设 top=2，第一步候选 10、11，分数 2.0、1.9。第二步候选 20、21，条件转移两行分别是 `[3,0]` 和 `[0,8]`。主路径为 10→20。第一步另选 11 后，第二步应切换到对应的行，得到 11→21。`prev` 是候选下标，若用词表 ID 11 当行号就越界。

本仓库将主路径上分差最小的位置优先改为次选，沿新条件重新走完后继，合并共享前缀再做真实树验证。复杂度 $O(WKC+K\log K)$，C 为 top。这个“Tree DFlash2”实验是项目自定义启发式。未核实存在与此规则相同的官方接口，也不声称复现其他[条件树研究](https://arxiv.org/abs/2612.38485)。详情和成本见 [实验报告](experiments.md)。

面试追问是为何树形更可能亏损。它增加了候选覆盖，同时增加目标行数和全词表取回，树的宽度受 batch 与 KV 容量限制。最终以同一 1.7B 基线的墙钟、有效输出和逐 ID 对齐结果判断。

## 在本机验证

先用 `print top`、`print stride`、`print width` 核对真实维度。随后 `break aspec::keep_branch` 可命中三分支实验。若只准备了 0.6B，先运行下方的 Lattice 单测，真实对照需要 `scripts/bootstrap.sh --learned` 和重新启用 Debug 学习型测试。

```bash
build/debug/learned_tests --gtest_filter=Learned.FeatureInjectionAndRollback
gdb -q -ex 'break aspec::walk_lattice' -ex run --args build/debug/learned_tests --gtest_filter=Learned.FeatureInjectionAndRollback
build/debug/unit_tests --gtest_filter=Lattice.ConditionalAndAlternatives
build/debug/learned_tests --gtest_filter=Learned.RejectWrongPair:Learned.Auxiliary
```
