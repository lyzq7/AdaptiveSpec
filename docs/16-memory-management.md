# 16　内存、显存与准入

[← 从热点定位到异构内核](15-hardware-optimization.md) · [源码索引](source-reading-guide.md) · [请求并发、批处理与取消 →](17-concurrency.md)

配合 Handbook [第 39 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/39)、[第 69 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/69)、[第 71 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/71)、[第 75 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/75)、[第 76 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/76)、[第 125 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/125)、[第 127 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/127)、[第 128 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/128) 阅读。

## 像做嵌入式静态预算一样先列账

大块内存来自权重、预分配 KV、图与临时激活、批缓冲、可选草稿模型。C++ 的请求对象和 ID 账本只占其中一部分。权重的文件大小、mmap 的地址空间、实际驻留页、设备总显存是不同口径，不能把它们相加当成峰值。

[后端](../src/backend/llama.cpp) 从 GGUF 元数据取得层数 L、KV 头数和两个头维，缓存固定使用 FP16。给定 K `[L,S,Hkv,dk]`、V `[L,S,Hkv,dv]`，每位置的有效字节为

$$
b=2 L H_{kv}(d_k+d_v).
$$

0.6B 上 $b=114688$。上下文 4096 的理想 KV 容量 448 MiB。若误用 16 个 Q 头，账面就会多一倍。如果把 Q8_0 的权重格式套用到 KV，又会低估。工作区、对齐与图内的临时张量另算。

```mermaid
flowchart TD
  A[队首请求分词] --> B[按最大生成计算预留量]
  B --> C{单请求可容纳}
  C -->|否| E[返回长度错误]
  C -->|是| F{总预留和槽位允许}
  F -->|否| W[等待当前批释放]
  F -->|是| G[绑定空序列位]
  W --> F
  G --> D[逐批推进 统计物理占用]
  D --> H[截断到零 归还预留]
```

## 有限预算下的保守准入

[continuous](../src/scheduler/batching.cpp) 先将字节预算向下整除 b，再用配置 context 限制。每条长度 P 的提示最多生成 G 项，则预留 $P+G-1$。最后一个输出不必再交给模型。这个公式只用于离线贪心合批，树的旁支另需空间。

```cpp
int reserve() const { return static_cast<int>(prompt.size()) + capacity - 1; }
```

手算单测用 1024 字节/项，两个请求各 P=4、G=5。8191 字节只能放 7 项，连一条也放不下。8192 可串行放下，16384 可以同时放两条。峰值 `computed≤reserved≤available` 应在整个运行成立。这限制的是逻辑准入，llama.cpp 可能已为整个 context 分配物理内存。

## 复用哪一段才安全

[prefix_series](../src/scheduler/batching.cpp) 只看上一条提示的精确 ID 最长公共前缀。`[a,b,c]` 后再次输入 `[a,b,c]`，最多复用 2 项，需重算 c 取得 logits。若新输入 `[a,b,d,e]`，同样保留 2 项。老输出不会自动变成新提示的一部分。这里没有跨用户共享索引，没有实现页表、页替换或写时复制。

面试若要求迁移到 PagedAttention，先补齐逻辑块到物理页的映射、引用计数、尾块写时复制、支持页表间接访问的注意力核和回收协议。仅在上层给连续缓存起一个 page 编号无法完成这些工作。

## 在本机验证

本测试依次触发未知 KV 大小、预算不足和两种可准入容量。到可准入的运行时用 `print available`、`print reserved`、`print slots`。独立前缀实验可在 `aspec::prefix_series` 的 `keep` 计算之后观察。

```bash
build/debug/unit_tests --gtest_filter=Batching.KvAdmission
gdb -q -ex 'break aspec::continuous' -ex run --args build/debug/unit_tests --gtest_filter=Batching.KvAdmission
build/debug/unit_tests --gtest_filter=Batching.PrefixOverlapAndUnavailability:Batching.IsolationFuzz
build/debug/real_tests --gtest_filter=Real.ContinuousAndPrefix
```
