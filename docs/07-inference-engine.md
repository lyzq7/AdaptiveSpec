# 07　模型、分词与执行接口

[← KV 缓存的有效前缀](06-kv-cache.md) · [源码索引](source-reading-guide.md) · [从历史中猜测后续 token →](08-ngram-draft.md)

配合 Handbook [第 33 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/33)、[第 73 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/73)、[第 123 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/123)、[第 124 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/124)、[第 129 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/129) 阅读。

## 沿 C 接口搭出一条受控链路

[load_model](../src/backend/llama.cpp) 的返回值是 `unique_ptr<Backend>`。内部的 `Llama` 管理 mmap 模型、借用的词表、上下文和重复使用的批。程序启动只加载一次权重，JSONL 的多行输入可以共享权重。模型切换需重建上下文。加载时拒绝 encoder、混合、循环、滑窗等与连续前缀协议不符的架构。

```mermaid
flowchart LR
  A[GGUF 文件] --> M[model 与 vocab]
  M --> C[context 与统一 KV]
  M --> T[tokenize 两遍]
  T --> R[Row 集合]
  R --> P[llama_process]
  C --> P
  P --> S[synchronize] --> L[读取需要的 logits] --> G[greedy]
```

## 分词和采样是两个不同的问题

`llama_tokenize` 首次用空输出探测所需 ID 数。返回值为 -3 时分配 3 个 int32，共 12 字节。再用完全相同的参数写入并核对数量。对最小负整数取负会溢出，代码显式挡住。特殊 token 的文本当普通输入解析，当前 CLI 做原始补全。使用聊天模板会改变真实输入序列。

给 M=3、V=151936 的验证批，若每行都读出，FP32 分数占 $3\times151936\times4=1823232$ 字节。只取块末行减少了返回与主机采样的工作。位置编号 i 与第几个被选中的输出必须按锁定版本的 API 语义处理。

```cpp
const auto* p = llama_get_logits_ith(ctx_.get(), static_cast<int>(i));
require(p, "missing logits");
out.push_back(greedy({p, static_cast<size_t>(vocab_size())}));
```

这里的指针仅在后端管理的缓冲有效期间读取。下一次前向可能覆写它。[greedy](../src/backend/greedy.cpp) 只返回整数。并列取最小 ID，空输入报参数错，NaN、正无穷或全负无穷按数值故障处理。

## 用故障理解接口

[Backend::run](../src/backend/backend.cpp) 分三段执行，先查所有位置，再执行一次，最后核对输出行数与 KV 增量。将 `Fake::miss_write` 打开会让后端漏写。即使返回了貌似合理的预测，调用也必须失败并清空上下文。

面试追问常指向同步。GPU 启动返回不代表结果可读。项目在统计采样前显式 `llama_synchronize`，使等待成本落在前向内。`forward_ms` 仍包含采样时间，分析时不能将二者直接相加。

## 在本机验证

`print c` 检查线程、上下文和批大小。`break aspec::Backend::linear` 后 `continue`，第一次停下时看 `all` 与 `position`。`break aspec::greedy` 可观察 `logits` 的长度。

```bash
build/debug/real_tests --gtest_filter=Real.Tokenizer:Real.IndependentGreedy
gdb -q -ex 'break aspec::load_model' -ex run --args build/debug/real_tests --gtest_filter=Real.Tokenizer:Real.IndependentGreedy
build/debug/unit_tests --gtest_filter=Backend.BoundsAndProtocol:Greedy.StableAndFinite
```
