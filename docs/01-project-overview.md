# 01　一次补全究竟做了哪些工作

[← 从第 27 讲走到推理引擎](00-learning-roadmap.md) · [源码索引](source-reading-guide.md) · [架构与所有权 →](02-architecture.md)

配合 Handbook [第 68 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/68)、[第 70 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/70)、[第 73 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/73)、[第 123 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/123)、[第 124 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/124) 阅读。

## 先给读者一个可检验的承诺

给同一模型、量化、设备和执行配置输入同样的文本，先用独立贪心路径算出参照，再检查投机路径是否产生相同的 ID 序列与停止原因。这个承诺可在有限测试集上逐项检查。不同硬件或不同归约顺序的近似值可能跨过 argmax 的决策边界。

一次请求可以写成 $x_{t+1}=\arg\max_v f_\theta(x_{\le t})_v$。模型输出的是分数，解码器决定如何使用分数。假设输出为 `[-0.2,3.1,3.1,0]`，项目稳定地选较小下标 1。再把 1 追加至上下文才定义下一轮输入。若一次性对这四个分数排序并返回前三个，得到的是同一位置的三个备选。

```mermaid
flowchart TD
  A[prompt 文本] --> B[分词后 P 个 ID]
  B --> C[目标前向]
  C --> D[末行 V 个分数]
  D --> E[贪心 ID]
  E --> F{结束或预算用尽}
  F -->|否| G[已知新 ID 与历史 KV] --> C
  F -->|是| H[ID 列表和停止原因]
```

## 一条数据与两条控制路径

[Request 和 Result](../include/adaptivespec/engine.hpp) 分开表达输入、逐 token 回调和一次完整结果。`ids` 形状为 `[N]`。模型中间激活为 `[M,D]`，只对需要输出的 R 行读取 `[R,V]`。应用最终只保存 R 个预测 ID。单次推理可省去将全词表分数复制到长期历史。

[Session::emit](../src/engine/session.cpp) 的顺序决定了统计意义。

```cpp
const bool done = backend.eog(t);
result.ids.push_back(t);
if (!done)
    result.text += backend.piece(t);
if (result.ids.size() == 1)
    result.ttft_ms = elapsed_ms(begin_);
```

- 标记结束的 ID 仍参与 ID 对照和 token 计数。拼出的文本会剔除它。回调按 ID 发射，不能假设每个 piece 都是一段完整中文。
- [baseline](../src/engine/baseline.cpp) 每次消费一个已知 token。[speculative](../src/engine/speculative.cpp) 可让候选按因果约束一起计算，接受多少由目标决定。后者仍然在算目标模型的分数。
- `Runner` 负责把外部参数转换成具体策略。HTTP 在它前面加有界队列，研究入口另行测试多请求共用前向。底层矩阵图和 GGUF 由固定版本 llama.cpp 提供。

## 写下你的预测

给 `max_tokens=1` 且 prompt 装得进单批，固定 K=8 应有几次 target 调用、几轮猜测？答案是一次和零轮。用 `--trace` 验证。若把首次模型加载也算进 TTFT，冷启动与热推理会混在一起。面试中分别说明进程启动、请求排队、标定、首个 token 以及末个 token 的时钟起点。

## 在本机验证

`print t` 看真实 ID，`print result.ids.size()` 看发射前已有多少项。`finish` 后再看 `run.result.stop`。在第二个请求出现时检查前一请求是否遗留了状态。

```bash
build/debug/real_tests --gtest_filter=Real.Tokenizer:Real.IndependentGreedy
gdb -q -ex 'break aspec::Session::emit' -ex run --args build/debug/real_tests --gtest_filter=Real.Tokenizer:Real.IndependentGreedy
build/debug/aspec --mode fixed --k 8 --max-tokens 1 --prompt 'Hello' --trace
```
