# 15　从热点定位到异构内核

[← 学习型草稿与 DFlash2](14-dflash2.md) · [源码索引](source-reading-guide.md) · [内存、显存与准入 →](16-memory-management.md)

配合 Handbook [第 60 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/60)、[第 61 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/61)、[第 62 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/62)、[第 63 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/63)、[第 83 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/83)、[第 84 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/84)、[第 85 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/85)、[第 86 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/86)、[第 87 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/87)、[第 88 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/88)、[第 89 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/89)、[第 129 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/129)、[第 131 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/131) 阅读。

## 用数据流判断 CPU 上值得优化的部分

Qwen3 的一行 FP32 logits 有 151936 项，读一遍为 607744 字节。贪心只需找最大值与最早的并列 ID。[greedy](../src/backend/greedy.cpp) 使用运行时能力检测。AVX2 每次读两个 8 元素向量，先在各 lane 保留值与下标，横向合并后再看尾部。时间 $O(V)$，临时空间常数。只取最低 lane 会在 ID 7 与 8 同分时犯错。

```cpp
const auto x = _mm256_loadu_ps(scores.data() + i + j * 8);
const auto gt = _mm256_cmp_ps(x, maxima[j], _CMP_GT_OQ);
bad = _mm256_or_ps(bad, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
```

开发阶段 56 次交错请求中，两个版本的总采样时间从 196.57 降至 35.24 ms，整组引擎延迟从 15058.53 到 14984.64 ms。设该函数占比 $f=0.013$、局部加速 $s=5.58$，其余工作固定，Amdahl 上限估计 $1/((1-f)+f/s)\approx1.011$。小的整机差异容易被温度、后台负载淹没。不能把局部倍率写成模型加速。

## 同一算法换一种 GPU 布局

```mermaid
flowchart LR
  W[32 个 int8 与一个半精度 scale] --> L[wave32 各 lane 取数]
  X[FP32 激活的若干行] --> L
  L --> A[寄存器解量化与累加]
  A --> R[固定顺序的横向归约] --> O[写回结果]
  O --> K[QK] --> S[缩放 掩码 归一化] --> P[PV]
```

[stable_q8.cuh](../src/gpu/stable_q8.cuh) 针对 W `[N,D]`、X `[M,D]`、输出 `[M,N]`。32 个量化值配一个 FP16 scale，理想化每个权重 34/32 字节，仍需算元数据与非量化张量。一个 wave32 负责一行权重，按 M 选择 1、3、5 或 9 行 tile。解量化后直接乘加，避免物化完整 FP32 权重。D 维分工保持固定，减少切换形状时的数值差异。

仅把权重流量计入时，运算强度上界约 $2M/(34/32)$ FLOP/byte。M=1 和 5 约为 1.88 与 9.41。Roofline 上界 $P\le\min(P_{peak},I\cdot BW)$。激活、输出、KV 读取、tile 重载与同步都会降低实际效率。表里的 CPU 连续读吞吐也可能命中缓存，不能直接当显存带宽。

## 一次真实的精度取舍

[attention.cuh](../src/gpu/attention.cuh) 用固定分工算 QK 和 PV。按逻辑次序，每个查询头的 QK 为 `[M,d]×[d,S]`。掩码来自后端的真实序列关系。[masked_softmax.cuh](../src/gpu/masked_softmax.cuh) 融合缩放、偏置和归一化，分母与 PV 累加采用 FP64，输出仍是 FP32。CPU 也对相关路径做了[高精度归约](../src/backend/stable_reduction.hpp)。精度代价在于更多计算和较低的峰值吞吐。

此处执行设备是 AMD RX 9070 XT。HIP 使用的第三方源码树包含 `ggml-cuda` 目录名。实际测试设备、运行时和编译目标见 [实验报告](experiments.md)。CUDA、Tensor Core 和 Triton 仅用于教材对照。真实模型关闭 FlashAttention，原因是开发阶段观察到批形状变化后的 ID 分歧。

[hip.cpp](../benchmarks/hip.cpp) 单独检查数值、页锁定主机内存拷贝、流同步与 graph 启动。直接启动和图回放必须在同一流上清零、计数、读回。该图测试不等同于捕获完整推理序列。面试追问可以从为什么设备时间与墙钟不一致展开，检查预热、事件位置、同步点、不同流间依赖和计时中的数据搬运。

## 只回传贪心 ID 的独立实验

完整验证需要每个候选位置的预测，却不一定需要把每个位置的整行 logits 都搬到主机。单行词表有 151936 个 FP32，9 行需要 $9\times151936\times4=5469696$ 字节。若使用无状态贪心，9 个 int32 的有效载荷只有 36 字节。投影矩阵的计算量保持不变。实际总线还要承载元数据和同步，不能从字节比例推导时延比例。

[hip_top1_chain](../src/backend/top1.hpp) 通过已锁定的 llama_sampler_i 注册后端回调。`ggml_argmax` 依赖原 logits，设 `d->logits = nullptr` 只移除采样器的整行输出。若保留它，上游仍会执行整行回传。链由 `Llama` 持有到 context 释放后。每行 ID 通过 `llama_get_sampled_token_ith` 取回，另检查采样器返回的 logits 数确为零。`sample_ms` 在这条路径只计主机读取 ID 的区间，设备归约属于前向。比较两种实现要看完整时延。

[aspec_top1](../src/gpu/top1.cuh) 对每行启动 1024 个线程。每个线程按步长扫描，再做两级 wave32 归约。比较键为分数优先、并列选小 ID。例如第 31、32 列同为 9，后者在更小的 lane 中。只比较分数会让 lane 编号决定胜者。NaN 传播为无效标志，正无穷和全负无穷也会报错。单测通过随机行、跨 wave 并列、尾部和非有限数，并与主机端逐项核对。该选项只接受单序列、非 Flash、全层卸载，支持普通贪心与 K≤8 的线性历史草稿。

```bash
scripts/test.sh hip -R 'top1|kernels'
(source scripts/rocm-env.sh && build/hip/aspec --config configs/hip-top1.json --mode fixed --k 8 --prompt 'one two three one two three one two' --trace)
```

## 在本机验证

`print scores` 查看借用的分数行。GDB 中 `info functions avx2` 找到专门路径。再次启动前在 shell 里设置 `ASPEC_SCALAR=1` 作参考。GDB 在这里检查主机代码，HIP 核用独立数值对照和设备事件验证。

```bash
build/debug/unit_tests --gtest_filter=Greedy.RandomTailAndTies
gdb -q -ex 'break aspec::greedy' -ex run --args build/debug/unit_tests --gtest_filter=Greedy.RandomTailAndTies
ASPEC_SCALAR=1 build/debug/unit_tests --gtest_filter=Greedy.RandomTailAndTies
build/release/cpu_bench
```
