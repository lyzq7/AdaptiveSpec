# 18　读懂一次性能实验

[← 请求并发、批处理与取消](17-concurrency.md) · [源码索引](source-reading-guide.md) · [从首个差异定位错误 →](19-debugging.md)

配合 Handbook [第 70 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/70)、[第 72 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/72)、[第 82 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/82)、[第 131 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/131) 阅读。

## 先给实验定一个可证伪的问题

在同一设备、GGUF、上下文、线程数、贪心规则和输入预算下，某策略能否保持每个 ID 和终止原因一致，同时缩短整组请求所需时间？对模型质量、跨硬件逐位一致和生产在线吞吐需要另立实验。

```mermaid
flowchart LR
  A[核对语料哈希] --> B[加载 标定 各模式预热]
  B --> C[每轮打乱输入 组内打乱模式]
  C --> D[检查行数 调用次数 ID 和 stop]
  D --> E[JSONL 含 trace]
  E --> F[回放动作与裁剪]
  E --> G[CSV 与 JSON 聚合]
  G --> H[按输入聚类自举和绘图]
```

[run.py](../benchmarks/run.py) 将 `[48 条,5 次,7 模式]` 变成长表 1680 行。每条 ID 是 `[N]`，每轮验证占 `[M,V]`，没有把整个词表分数写入性能文件。先按语料 ID 记下第一次 baseline 结果，重复的 baseline 也检查它。计时配对使用同一轮相同输入的 baseline。`diff` 出错会保留记录，拒绝产生正常通过的报告。

## 总和之比与倍率平均值

两条基线请求 100 和 900 ms，新策略用 50 和 1000 ms。倍率均值 $(2+0.9)/2=1.45$，跑完两条反而由 1000 变为 1050 ms。总加速比 $1000/1050=0.952$。本项目选后一口径。若每组生成 96 个 ID，速率分别是 96 和 91.43 token/s。

[analyze.py](../benchmarks/analyze.py) 的重采样单位是输入。固定种子，从输入对中有放回地抽取同等数量的输入 2000 次，保留一条输入的所有轮次。95% 区间取经验 2.5% 与 97.5% 分位。该区间反映当前语料下的抽样变化，不能代表所有请求分布。

```python
sample = rng.choices(pairs, k=len(pairs))
trials.append(sum(p[0] for p in sample) / sum(p[1] for p in sample))
```

## 按时钟边界读表

|观察量|计时或分母|
|---|---|
|TTFT|Session 起始到第一次记录 ID，含分词和 prefill|
|TPOT|合计 latency 减合计 TTFT，再除以所有首项以外的输出数|
|latency_ms / request_ms / ipc_ms|引擎会话 / Runner 调用含按需标定 / Python 写入读取整个响应|
|接受率 / 平均接受数|接受数除以已提出数 / 接受数除以有候选的批验次数|
|P50、P95、P99|样本中位数、至少 40 项和至少 100 项才展示后两者|
|CPU / GPU|进程 CPU 时长比，可超过 100% / 主机适配器最忙引擎采样，包含其他进程|

`forward_ms` 包含 `sample_ms`。验证时间还含判断等上层动作，不宜把嵌套区间堆叠。长提示下 prefill 可能占大头，即便 decode 提升，总倍率也可能接近 1。面试追问是如何排除调参污染，先看 [语料锁](../benchmarks/SHA256SUMS)、消融使用的 split 与冻结提交，再看 [正式结果](BENCHMARK_REPORT.md)。原设计 24 条仍缺失，当前替代集不可用于声称复现原始结果。

## 在本机验证

在 `Runner::run` 看 `task.mode`、`task.request.max_tokens`，再在 `aspec::Session::finish` 比较目标调用、输出和 trace 的长度。Debug 只用来理解计时边界。下面最后一行用单独的 Release 进程做 14 请求冒烟。

```bash
build/debug/unit_tests --gtest_filter=Runtime.RoundTrip
gdb -q -ex 'break aspec::Runner::run' -ex run --args build/debug/unit_tests --gtest_filter=Runtime.RoundTrip
scripts/benchmark.sh cpu --quick --repeats 1
```
