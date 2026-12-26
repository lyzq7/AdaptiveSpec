# 源码阅读指南

从第 27 讲出发，建议第一次阅读只画三个量的变化。已确定的 token 数 C，目标后端已经计算的长度 S，下一次送入的行数 M。读第二遍再加入耗时和内存。首次构建见 [README](../README.md)，详细练习见 [00 学习路线](00-learning-roadmap.md)。

## 第一次跟踪一条请求

```bash
build/debug/aspec --mode baseline --max-tokens 3 --prompt 'one two three' --stream
gdb -q --args build/debug/aspec --mode fixed --k 4 --max-tokens 12 --prompt 'red green blue red green blue red green' --trace
```

```gdb
set pagination off
break aspec::Session::start
break aspec::KVCache::stage
break aspec::verify
break aspec::KVCache::settle
run
```

`start` 时看 `print prompt`。`continue` 到 stage，看 `print draft`、`print committed_`、`print ledger_`。在 verify 看 `print d`、`print p`，自己先判断第几项开始不可用。`settle` 时对照 `print accepted` 和 `print next`。用 `finish` 返回调用者，观察 `r.rows`。没有匹配时仍会有一行，固定参数 K 是上界。

|顺序|源码与函数|要回答的问题|最小检查|
|---|---|---|---|
|1|[baseline](../src/engine/baseline.cpp)、[Session::emit](../src/engine/session.cpp)|输出最后一项为什么没有再执行一次|Real.IndependentGreedy|
|2|[Backend::ingest / linear / run](../src/backend/backend.cpp)|为什么一块里所有项都计算，但只返回末行|Backend.BoundsAndProtocol|
|3|[Llama::execute](../src/backend/llama.cpp)、[greedy](../src/backend/greedy.cpp)|谁持有原始 logits，它在什么时候失效|Real.Tokenizer、Greedy.RandomTailAndTies|
|4|[KVCache::stage / settle](../src/cache/cache.cpp)|物理尾部究竟应该删掉多少|Cache.RollbackFallback|
|5|[NGram::propose](../src/draft/ngram.cpp)|哈希冲突和重叠匹配会改变输出吗|Draft.RandomDifferential|
|6|[speculative](../src/engine/speculative.cpp)、[verify](../src/verifier/verify.cpp)|一次批验第一次拒绝后哪些行还能提交|Verify.ShiftAndBudget、Real.FixedMatchesAndBatches|

## 第二次读控制面

```mermaid
flowchart LR
  T[Task] --> R[Runner] --> D[decide] --> K[requested]
  K --> G[propose] --> C[candidate] --> L[limit] --> P[proposed]
  P --> A[settle 与 emit] --> F[observe]
  F --> D
  F --> S[trace 和 replay]
```

- 读取 [runtime.cpp](../src/engine/runtime.cpp) 的配置校验、`Runner::run` 和 `replay`。找出哪些字段来自 JSON，哪些来自硬件。将一个 trace 中的 reason 改掉，应在同一轮停止回放。
- 读 [calibration.cpp](../src/policy/calibration.cpp)、[memory.cpp](../src/metrics/memory.cpp) 与 [adaptive.cpp](../src/policy/adaptive.cpp)。从 `Window::add` 手算两次样本的成本。看 `Policy.SlowsDownThenRecovers` 理解关闭后仍要探索的原因。
- 看 [dispatcher.cpp](../src/scheduler/dispatcher.cpp) 的两个等待点。对照 [线程测试](../tests/unit/dispatcher.cpp) 的 Gate，画出排队超时早于活动任务结束的时序。
- 再读 [batching.cpp](../src/scheduler/batching.cpp) 的槽位准入、混合组行和退出。找出真正的跨请求 `b.run(rows)` 在哪里。HTTP 仍只有一条请求占用后端。

## 第三次读分支与硬件

|入口|刻意做的实验|看哪份证据|
|---|---|---|
|[Topology 与 Reference](../python/tree_reference.py)|把祖先矩阵换成普通下三角，观察兄弟串读|[tree_test.py](../tests/correctness/tree_test.py)|
|[TokenTree 与 keep_branch](../src/verifier/tree.cpp)|令路径 1 获胜，确认 0 接管后其他序列空了|Real.BranchMask|
|[DFlash::consume](../src/draft/dflash.cpp) 和 [walk_lattice](../src/draft/lattice.cpp)|先走两步 toy lattice，再观察真实模型的拼接与下一批行数|Lattice.ConditionalAndAlternatives、Learned.OnlyFreshFeatureRows|
|[Auxiliary::propose](../src/draft/auxiliary.cpp)|观察与目标的分歧前缀，为什么至少重送末项|Learned.Auxiliary|
|[logit_probe](../experiments/logit_probe.cpp)|保持位置相同只平移物理槽|[19 调试](19-debugging.md)|
|[CPU 归约](../src/backend/stable_reduction.hpp) 与 [HIP 矩阵](../src/gpu/stable_q8.cuh)|逐个定位 SIMD lane、tile、scale 与归约顺序|Reduction.NumericAndPadding、[HIP 微测](../benchmarks/hip.cpp)|

最后沿 [run.py](../benchmarks/run.py) → [audit.py](../benchmarks/audit.py) → [analyze.py](../benchmarks/analyze.py) → [plot.py](../benchmarks/plot.py) 画出指标来源。用每个提示的总时长重新计算一次加速比。找到性能退化的输入，比挑最快的一项更有助于解释系统。

## 自行修改后如何缩小回归范围

```bash
scripts/build.sh debug -DASPEC_PYTHON=ON -DASPEC_LEARNED=ON
build/debug/unit_tests --gtest_filter='Cache.*:Verify.*:Spec.*'
build/debug/real_tests --gtest_filter='Real.ManyRollbacksAndRebuild:Real.FixedMatchesAndBatches'
scripts/test.sh debug -L correctness
python3 scripts/check-docs.py --gdb
```

不要修改 `.deps/llama` 中生成后的代码。注入脚本会核对锁定版上游内容，真正的实现保存在项目的 src 目录。性能改动先用 `core-replacement` 或新的开发输入测量，在独立目录记录失败与改进。正式留出数据不可参与调参。
