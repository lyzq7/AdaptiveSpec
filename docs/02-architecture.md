# 02　架构与所有权

[← 一次补全究竟做了哪些工作](01-project-overview.md) · [源码索引](source-reading-guide.md) · [把 Transformer 拆成能单步检查的运算 →](03-transformer-basics.md)

配合 Handbook [第 69 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/69)、[第 81 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/81)、[第 123 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/123)、[第 125 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/125)、[第 126 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/126)、[第 130 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/130) 阅读。

## 先划出可变状态

把 `Backend` 当成只有一个写者的设备。模型权重可跨请求复用，上下文的 KV、批缓冲、取消标记和计数器都能变化。一个 `Runner` 顺序借用同一套对象。CLI 和服务入口负责选择何时把一个请求交给它。对模型的直接调用在进程内完成。

```mermaid
flowchart TD
  CLI[CLI / JSONL] --> R[Runner]
  HTTP[环回 HTTP] --> Q[Dispatcher 有界队列] --> W[独占 worker] --> R
  R --> B[独立 baseline]
  R --> S[speculative]
  S --> P[Policy 决策与反馈]
  S --> D[DraftGenerator]
  S --> K[KVCache 与 TokenTree]
  S --> V[verify 与 select_branch]
  B --> A[Backend 预检和计数]
  K --> A
  E[离线 continuous / prefix_series] --> A
  A --> L[llama.cpp + ggml]
  L --> CPU[CPU 或 HIP]
  R --> T[JSON 指标和 trace] --> O[replay 不加载模型]
```

## 依赖和所有权

|边界|谁持有谁|不可破坏的约束|
|---|---|---|
|`aspec_core`|[Session](../src/engine/session.hpp) 借用 Backend/Request/Control，持有 ID 和结果|异常退栈也清空 KV，调用方提供的回调不可重入|
|`aspec_llama`|[Llama](../src/backend/llama.cpp) 用带释放器的 unique_ptr 持有 model / context / batch|先释放 batch 再 context，vocab 视图不能活得比 model 久|
|草稿与策略|[Runner::run](../src/engine/runtime.cpp) 按请求构造策略、NGram，借用可选学习型草稿|测量 profile 随 Runner 缓存，短期统计随请求重置|
|`aspec_runtime`|[Dispatcher](../src/scheduler/dispatcher.cpp) 管理任务、deadline、promise 与工作线程|单个请求只能完成一次，网络线程不接触 KV|
|独立实验|[batching.cpp](../src/scheduler/batching.cpp) 持有请求槽位，借用后端|同一次 run 可有多个独立序列，槽位数和 HTTP 连接数相互独立|

## 可验证的后端协议

[Row](../include/adaptivespec/backend.hpp) 携带 token、逻辑位置、所属序列位集和是否读取输出。输入 `[M]` 行，输出 `[R]` 个预测，$R=\sum_i output_i$。物理计算涉及 `[R,V]` logits，应用层拿到稳定贪心 ID。对于序列 0 已有长度 5，序列 1 已有长度 2，表 `(pos=5,mask=1),(2,2),(6,1)` 把它们变为 7 和 3。全局行号和各序列位置有不同语义。

[Backend::run](../src/backend/backend.cpp) 在可能写入前为每条相关序列建立游标，返回后检查物理长度。复杂度与所有位集的置位数之和成正比，局部表最多 16 项。

```cpp
for (uint32_t mask = row.mask; mask; mask &= mask - 1) {
    const int s = std::countr_zero(mask);
    if (expected[s] < 0)
        expected[s] = past(s);
    if (row.pos != expected[s]++)
        throw std::logic_error("KV position discontinuity");
}
```

## 失效路径与扩展边界

参数错误在写入前拒绝。执行中止可能已经写入一部分 KV，`run` 在异常路径清空后端。正常拒绝只截断多算的尾部。目标后端不支持局部删除时，线性路径有完整重算兜底。学习型草稿依赖本轮的隐藏行，若源特征已失效则终止本次请求。详见 [设计决策](design-decisions.md)。

面试追问是如何接入新后端。先实现行可见性和位置协议、单次返回多个预测与可靠的 KV 查询，再用相同的缓存、故障注入和逐位置验证套件检查。一个只接受字符串并返回字符串的接口无法满足这些约束。

## 在本机验证

在构造行后查看 `print rows` 和 `bt 5`。用 `catch throw` 再 `continue` 观察故障注入进入 `clear`。测试故意抛出的异常由 GoogleTest 捕获。

```bash
build/debug/unit_tests --gtest_filter=Backend.BoundsAndProtocol:Cache.FaultLeavesCleanState
gdb -q -ex 'break aspec::Backend::run' -ex run --args build/debug/unit_tests --gtest_filter=Backend.BoundsAndProtocol:Cache.FaultLeavesCleanState
```
