# AI Infra Handbook 与本机工程的逐讲对应

按 [教材原站](https://ai-infra-handbook.sunxiaohui2022.workers.dev/) 正文核对指定的 51 个标题。左侧链接回到各讲，项目的边界与测量均来自本仓库。教材示例的运行时间、硬件与工程版本不用于本机性能结论。

每个测试名链接到源文件。以 Real 开头的用例需要 0.6B GGUF，test_ 开头的是 PyTorch 结构参考，kernels 与 logits 分别是 HIP 核和整行数值检查。最后一列链接至实验归档说明或报告。标明理论的行不计入功能交付。

## Transformer 的结构与数值参照

|原文章节|理论要点|工程模块与实现边界|源码入口|可执行验证|结果与证据|
|---|---|---|---|---|---|
|[26 自注意力](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/26)|QK 缩放、逐行概率加权|参考注意力|[Reference.forward](../python/tree_reference.py)|[test_explicit_heads_against_grouped](../tests/correctness/tree_test.py)|[手动切前缀与矩阵计算逐项比较](03-transformer-basics.md)|
|[27 因果掩码](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/27)|单向因果、兄弟屏蔽|参考矩阵与模型位集|[evaluate_tree](../src/verifier/tree.cpp)|[Real.BranchMask](../tests/integration/real.cpp)|[改变旁支并核对其他路径](03-transformer-basics.md)|
|[28 多头注意力](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/28)|多个头并行后重新拼接|参考模型|[Reference.forward](../python/tree_reference.py)|[test_explicit_heads_against_grouped](../tests/correctness/tree_test.py)|[四个独立查询头对照](03-transformer-basics.md)|
|[29 残差连接](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/29)|残差通路保留输入|参考模型|[Reference.forward](../python/tree_reference.py)|[test_residual_and_gated_ffn](../tests/correctness/tree_test.py)|[屏蔽两个子层后只剩残差](03-transformer-basics.md)|
|[30 LayerNorm](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/30)|按特征维减均值再归一化|理论对照，当前用 RMSNorm|[手算对比](03-transformer-basics.md)|[test_block_parameters_and_rms](../tests/correctness/tree_test.py)|[只测 RMS，未实现独立 LayerNorm](03-transformer-basics.md)|
|[31 前馈网络](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/31)|逐位置先扩维再投影|参考 FFN|[Reference.forward](../python/tree_reference.py)|[test_residual_and_gated_ffn](../tests/correctness/tree_test.py)|[门控支路为零时前馈增量为零](03-transformer-basics.md)|
|[32 Transformer Block](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/32)|注意力、FFN、两次残差|两层小模型|[Reference.forward](../python/tree_reference.py)|[test_random_trees](../tests/correctness/tree_test.py)|[23 棵树与每条独立路径比较](03-transformer-basics.md)|
|[33 输出层](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/33)|词表投影与最大分数|自研稳定 argmax|[greedy](../src/backend/greedy.cpp)|[Greedy.RandomTailAndTies](../tests/unit/simd.cpp)|[2500 组长度和边界差分](experiments.md)|
|[34 前向传播](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/34)|嵌入至 logits 的计算顺序|参考前向和真实集成|[Llama::execute](../src/backend/llama.cpp)|[Real.IndependentGreedy](../tests/integration/real.cpp)|[前向次数公式与隔离检查](experiments.md)|
|[35 参数量与计算量](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/35)|参数分项及矩阵计算量|合成参数计数|[Reference.__init__](../python/tree_reference.py)|[test_block_parameters_and_rms](../tests/correctness/tree_test.py)|[小模型 6656 个标量](03-transformer-basics.md)|
|[36 Pre-Norm 与 RMSNorm](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/36)|子层之前的均方根归一化|参考 RMSNorm|[Reference.norm](../python/tree_reference.py)|[test_block_parameters_and_rms](../tests/correctness/tree_test.py)|[向量 3,4 和零向量解析值](03-transformer-basics.md)|
|[37 RoPE 旋转位置编码](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/37)|相对相位与位置编号|参考旋转|[rope](../python/tree_reference.py)|[test_rope_preserves_norm](../tests/correctness/tree_test.py)|[旋转前后逐头范数](03-transformer-basics.md)|
|[38 SwiGLU 与门控 FFN](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/38)|SiLU 门控与上投影相乘|参考门控|[Reference.forward](../python/tree_reference.py)|[test_explicit_heads_against_grouped](../tests/correctness/tree_test.py)|[显式 sigmoid 展开与 SiLU 核对](03-transformer-basics.md)|
|[39 MQA 与 GQA](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/39)|多查询头共享 KV|参考与 HIP GQA，MQA 理论|[aspec_attention_dot](../src/gpu/attention.cuh)|[test_explicit_heads_against_grouped](../tests/correctness/tree_test.py)|[4:2 参考与实际 16:8 分组](03-transformer-basics.md)|

## 设备和内存层级

|原文章节|理论要点|工程模块与实现边界|源码入口|可执行验证|结果与证据|
|---|---|---|---|---|---|
|[60 GPU 架构](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/60)|并行执行单元与分组归约|AMD wave32 实作|[aspec_q8_matmul](../src/gpu/stable_q8.cuh)|[kernels](../benchmarks/hip.cpp)|[不同 M 的真机耗时和 FP64 对照](experiments.md)|
|[61 存储层级](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/61)|寄存器、缓存与跨设备搬运|主机页锁定拷贝|[copies](../benchmarks/hip.cpp)|[kernels](../benchmarks/hip.cpp)|[双向拷贝按字节与事件计时](experiments.md)|
|[62 Roofline 模型](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/62)|算术强度与带宽上限|CPU 读取与 GPU 投影微测|[main](../benchmarks/cpu.cpp)|[Greedy.RandomTailAndTies](../tests/unit/simd.cpp)|[按大小统计有效 GB/s，未读取 PMU](experiments.md)|
|[63 低精度计算](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/63)|低精度存储与累加精度|Q8 块和 FP32 激活|[aspec_q8_matmul](../src/gpu/stable_q8.cuh)|[kernels](../benchmarks/hip.cpp)|[FP64 参考误差与全行回归](experiments.md)|

## 从提示到输出

|原文章节|理论要点|工程模块与实现边界|源码入口|可执行验证|结果与证据|
|---|---|---|---|---|---|
|[68 Prefill 与 Decode](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/68)|已知提示与未知后续的形状不同|独立解码|[baseline](../src/engine/baseline.cpp)|[Real.IndependentGreedy](../tests/integration/real.cpp)|[首步与后续调用数](experiments.md)|
|[69 KV Cache](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/69)|旧位置 KV 复用条件|逻辑提交和物理游标|[KVCache::audit](../src/cache/cache.cpp)|[Real.RecomputeVsIncremental](../tests/integration/real.cpp)|[中英提示逐步清空重算](experiments.md)|
|[70 TTFT、TPOT 与吞吐](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/70)|首项和后续有效项的分母|会话时钟|[Result::tpot_ms](../src/engine/session.cpp)|[Baseline.LimitsEosAndInterrupt](../tests/unit/cache.cpp)|[单项边界与正式表 TTFT、TPOT](BENCHMARK_REPORT.md)|
|[71 显存账本](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/71)|权重、KV、工作区分账|元数据估算与准入|[Llama::kv_bytes_per_token](../src/backend/llama.cpp)|[Real.Tokenizer](../tests/integration/real.cpp)|[每位置 114688 B，另报适配器峰值](experiments.md)|
|[72 推理成本模型](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/72)|边际成本和实际产出|硬件调度|[Adaptive::estimate](../src/policy/adaptive.cpp)|[Policy.TrueEndToEndCostWins](../tests/unit/policy.cpp)|[高接受但草稿过慢的反例](BENCHMARK_REPORT.md)|
|[73 解码策略](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/73)|贪心与其他采样的区别|贪心特例|[greedy_scalar](../src/backend/greedy.cpp)、[hip_top1_chain](../src/backend/top1.hpp)、[aspec_top1](../src/gpu/top1.cuh)|[Greedy.StableAndFinite](../tests/unit/backend.cpp)、[top1](../experiments/top1.py)|[并列、NaN、无穷边界和设备采样](experiments.md)|

## 服务、准入和调度

|原文章节|理论要点|工程模块与实现边界|源码入口|可执行验证|结果与证据|
|---|---|---|---|---|---|
|[74 Continuous Batching](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/74)|请求逐步加入和退出|离线真合批|[continuous](../src/scheduler/batching.cpp)|[Batching.JoinLeaveAndSlotReuse](../tests/unit/batching.cpp)|[记录 joined、mixed、shared_steps](experiments.md)|
|[75 PagedAttention](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/75)|物理 KV 与逻辑位置分离|分页仅理论，已测物理平移|[report](../experiments/logit_probe.cpp)|[logits](../tests/correctness/logits.py)|[15 个 shift 测试，不代表页表实现](experiments.md)|
|[76 Prefix Cache](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/76)|精确公共前缀复用|单前缀复用|[prefix_series](../src/scheduler/batching.cpp)|[Batching.PrefixOverlapAndUnavailability](../tests/unit/batching.cpp)|[完全重合仍重算末项](experiments.md)|
|[77 Chunked Prefill](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/77)|切块控制临时资源与延迟|分块提示和混合批|[Backend::ingest](../src/backend/backend.cpp)|[Real.ContextLimitAndRecovery](../tests/integration/real.cpp)|[1950 以上提示、超过十次预填充](experiments.md)|
|[78 调度与抢占](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/78)|准入与调度顺序|FIFO 与协作取消，无内核抢占|[Dispatcher::cancel](../src/scheduler/dispatcher.cpp)|[Dispatcher.DeadlinesDoNotWaitForHead](../tests/unit/dispatcher.cpp)|[等待超时不依赖队首先完成](experiments.md)|
|[79 多 LoRA 服务](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/79)|适配器路由和共享基座|理论扩展|[无多 LoRA 路由](LIMITATIONS.md)|—|[未运行多适配器实验](LIMITATIONS.md)|
|[80 约束解码](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/80)|逐步限制可选 ID|理论扩展|[无语法状态机](LIMITATIONS.md)|—|[JSON 工作负载不验证约束解码](LIMITATIONS.md)|
|[81 请求生命周期](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/81)|准入、运行、终态与回收|有界服务|[Dispatcher::finish](../src/scheduler/dispatcher.cpp)|[Dispatcher.CloseCompletesEveryPromise](../tests/unit/dispatcher.cpp)|[关闭后 future 与指标守恒](experiments.md)|
|[82 推理压测实践](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/82)|负载和分位时延|闭环客户端压测|[stress](../tests/integration/http_test.py)|[saturation](../tests/integration/http_test.py)|[并发生成、背压和取消记录](experiments.md)|

## 内核与启动成本

|原文章节|理论要点|工程模块与实现边界|源码入口|可执行验证|结果与证据|
|---|---|---|---|---|---|
|[83 算子融合](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/83)|融合减少中间读写|HIP 缩放、掩码与归一化|[aspec_masked](../src/gpu/masked_softmax.cuh)|[kernels](../benchmarks/hip.cpp)|[半精度和单精度 mask 参考](experiments.md)|
|[84 FlashAttention](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/84)|分块在线 softmax|FlashAttention 由上游提供，默认关|[Llama 构造](../src/backend/llama.cpp)|[Real.BranchMask](../tests/integration/real.cpp)|[开发期 Flash 路径出现 90 与 17 的差异](experiments.md)|
|[85 Decode 注意力 Kernel](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/85)|短查询对历史 K/V 归约|HIP 非融合 GQA|[aspec_attention_dot](../src/gpu/attention.cuh)|[logits](../tests/correctness/logits.py)|[检查批宽、分支和物理平移](experiments.md)|
|[86 CUDA 编程模型](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/86)|网格、线程块与流|HIP 等价实践，CUDA 未测|[commands](../benchmarks/hip.cpp)|[kernels](../benchmarks/hip.cpp)|[非阻塞流计数读回](experiments.md)|
|[87 矩阵乘法 Kernel 与 Tensor Core](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/87)|分片复用、矩阵投影|HIP 普通运算，未用 Tensor Core|[aspec_hip_matmul](../src/gpu/stable_q8.cuh)|[kernels](../benchmarks/hip.cpp)|[对 1、3、5、9 tile 进行验证](experiments.md)|
|[88 Triton 入门](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/88)|按块描述向量化操作|仅教材参考|[无 Triton 程序](15-hardware-optimization.md)|—|[同类算子用 HIP 实现](LIMITATIONS.md)|
|[89 CUDA Graph](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/89)|复用提交序列|HIP Graph 微实验|[commands](../benchmarks/hip.cpp)|[kernels](../benchmarks/hip.cpp)|[direct 与 graph 均校验 17952 次](experiments.md)|

## 投机与候选树

|原文章节|理论要点|工程模块与实现边界|源码入口|可执行验证|结果与证据|
|---|---|---|---|---|---|
|[96 投机解码](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96)|并行算条件预测和接受前缀|贪心投机状态机|[speculative](../src/engine/speculative.cpp)|[Spec.BatchCallAndEos](../tests/unit/speculative.cpp)|[5 行一次调用及结束符](experiments.md)|
|[97 EAGLE 与 Medusa](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/97)|特征级草稿、多头和树验证|EAGLE、Medusa 为文献参考，树为自研|[select_branch](../src/verifier/tree.cpp)|[Tree.TrieAndLongest](../tests/unit/tree.cpp)|[最长路径与兄弟隔离](experiments.md)|

## 从引擎组成到性能分析

|原文章节|理论要点|工程模块与实现边界|源码入口|可执行验证|结果与证据|
|---|---|---|---|---|---|
|[123 一个推理引擎的组成](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/123)|引擎各部件及控制关系|配置与引擎组装|[Runner::run](../src/engine/runtime.cpp)|[Runtime.RoundTrip](../tests/unit/runtime.cpp)|[五种路径序列化与回放](experiments.md)|
|[124 从权重文件到第一个 token](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/124)|从文件到首行预测|锁定后端与自研循环|[Session::start](../src/engine/session.cpp)|[Real.Tokenizer](../tests/integration/real.cpp)|[中英、代码、特殊字面文本往返](experiments.md)|
|[125 KV Cache](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/125)|按请求管理缓存状态|截断、回滚与重建|[KVCache::settle](../src/cache/cache.cpp)|[Real.ManyRollbacksAndRebuild](../tests/integration/real.cpp)|[0–3 个正确前缀重复回滚](experiments.md)|
|[126 Continuous Batching](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/126)|每步组成不同序列的批|离线多序列解码|[continuous](../src/scheduler/batching.cpp)|[Real.ContinuousAndPrefix](../tests/integration/real.cpp)|[真机多请求与独立解码对照](experiments.md)|
|[127 分页 KV 管理](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/127)|按块管理空闲容量|只有逻辑字节准入，未分页|[budget](../src/scheduler/batching.cpp)|[Batching.KvAdmission](../tests/unit/batching.cpp)|[8191、8192、16384 字节边界](experiments.md)|
|[128 前缀缓存](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/128)|前缀命中与回收|一个上次提示的 LCP|[prefix_series](../src/scheduler/batching.cpp)|[Real.ContinuousAndPrefix](../tests/integration/real.cpp)|[重复提示与完全不相关提示](experiments.md)|
|[129 权重量化](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/129)|量化权重加载与反量化|GGUF 上游加载，HIP 自研 Q8 投影|[aspec_q8_matmul](../src/gpu/stable_q8.cuh)|[kernels](../benchmarks/hip.cpp)|[Q8 权重与 FP64 参考，不提供权重量化工具](experiments.md)|
|[130 投机解码](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/130)|历史后缀草稿与一次批验|扫描、两种索引和前缀验证|[NGram::propose](../src/draft/ngram.cpp)|[Draft.RandomDifferential](../tests/unit/draft.cpp)|[8000 组候选差分与 405 条微测](experiments.md)|
|[131 时间花在哪里](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/131)|分段计时、优化前后比较|计时汇总和聚类自举|[aggregate](../benchmarks/analyze.py)|[Runtime.RoundTrip](../tests/unit/runtime.cpp)|[七模式、拆分、分类与逐输入表](BENCHMARK_REPORT.md)|

## 教材之外的工程工作

- [策略和回放](12-adaptive-scheduling.md) 组合第 70、72、96、130、131 讲的观察量。硬件实测、窗口加权、冷却、低内存限制、历史匹配筛选是项目的设计，测试见 [policy.cpp](../tests/unit/policy.cpp) 和 [runtime.cpp](../tests/unit/runtime.cpp)。
- [独立小模型与 DFlash2](14-dflash2.md) 借助第 96、97 讲的投机概念。第二代草稿的模型兼容、特征提取与条件分支构造来自额外研究和工程实现，测试见 [learned.cpp](../tests/integration/learned.cpp) 与 [lattice.cpp](../tests/unit/lattice.cpp)。
- [合批差异诊断](19-debugging.md) 联结第 27、69、85、126 讲。在真实模型上做物理位置平移，区分可见性错误和归约舍入。独立重放和完整测试命令见 [实验记录](experiments.md)。
