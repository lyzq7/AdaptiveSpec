# 17　请求并发、批处理与取消

[← 内存、显存与准入](16-memory-management.md) · [源码索引](source-reading-guide.md) · [读懂一次性能实验 →](18-benchmark.md)

配合 Handbook [第 74 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/74)、[第 76 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/76)、[第 77 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/77)、[第 78 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/78)、[第 81 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/81)、[第 82 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/82)、[第 126 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/126) 阅读。

## 三个容易混淆的并行维度

|做法|谁在并发|一次模型调用里有什么|
|---|---|---|
|[HTTP 服务](../apps/server.cpp)|多个 socket 处理线程|单写者运行一个请求，FIFO 有界等待|
|[线性投机](../src/engine/speculative.cpp)|同一序列的多个候选位置|pending 和 k 个可能的后续位置|
|[continuous](../src/scheduler/batching.cpp)|按逻辑到达步接入多个活跃请求|一个物理批含不同序列的提示块、单步 decode|

示例有 4 个等待名额和 1 个工作者。在 A 推理且 B、C、D、E 都排队时，F 的生成请求立即返回 429。E 的截止时间即使早于 B，定时线程也能在 E 到期后先完成它。G 随后可用空位。真实排队时间进入 deadline。信号触发关闭后停止新准入，清空等待并请求中止活动推理。

```mermaid
stateDiagram-v2
  [*] --> Queued
  Queued --> Running
  Queued --> Cancelled
  Queued --> TimedOut
  Running --> Cancelled
  Running --> TimedOut
  Running --> Finished
  Running --> Failed
  Finished --> [*]
  Cancelled --> [*]
  TimedOut --> [*]
  Failed --> [*]
```

## 从 xv6 的睡眠唤醒看条件变量

[Dispatcher::loop](../src/scheduler/dispatcher.cpp) 在锁内检查条件并取出任务，再离开锁运行推理。循环等待带谓词，避免虚假唤醒后对空队列取 front。锁住模型的整个运行期会阻塞入队、取消与监控。

```cpp
changed_.wait(lock, [&] { return closed_ || !queue_.empty(); });
if (closed_)
    return;
running_ = job = queue_.front();
queue_.pop_front();
```

`Job` 由共享指针延长生命周期，`promise` 只能完成一次。取消排队任务直接移除，活动任务则先在锁内标记，再在锁外 `request_stop`，避免同步回调重入同一把锁。断连时使用 `id + serial`，防止旧连接误取消同名的新请求。显式 DELETE 只按 ID，建议客户端使用唯一 ID。

每个统计快照应满足 $submitted=completed+failed+timeouts+cancelled+active+depth$。被拒的满队、重号、非法请求没有成功准入，单独计数。活动取消是协作式的，不能保证立刻抢占一个已提交的 GPU kernel。

## 真实合批的判断办法

批上限 8、活跃序列 2、chunk=3，新提示最多取 3 行，旧序列只需 1 行 pending。此轮 M=4，两个末行带输出位，模型返回 2 个预测，逻辑分数 `[2,V]`。若第一条提示还没读完，忽略其块尾预测。`mixed_steps`、`joined`、每条序列的首尾步和最终 KV 清理均在 [batch_bench](../benchmarks/batch.cpp) 内核对或记录。这条离线实验不直接接收 HTTP 流量。

面试追问是短请求为什么可能被挡住。FIFO 保证顺序，严格的最坏字节预算导致队首等待，后方短单也等待。若采用可越过队首的策略，还要定义饥饿上限和每条序列的取消、资源归还时机。

## 在本机验证

`info threads` 和 `thread apply all bt 4` 查看提交者、工作线程和定时线程。`print job->serial` 关联一条请求。暂停所有线程仍消耗真实时间，期限敏感的测试请脱离 GDB 运行。

```bash
build/debug/unit_tests --gtest_filter=Dispatcher.FaultContainment
gdb -q -ex 'break aspec::Dispatcher::finish' -ex run --args build/debug/unit_tests --gtest_filter=Dispatcher.FaultContainment
build/debug/unit_tests --gtest_filter=Dispatcher.ParallelClientsIsolated:Dispatcher.DeadlinesDoNotWaitForHead:Batching.JoinLeaveAndSlotReuse
python3 tests/integration/http_test.py --build build/release --count 28
```
