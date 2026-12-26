# 10　只提交连续正确的前缀

[← 一轮投机与一次目标前向](09-speculative-decoding.md) · [源码索引](source-reading-guide.md) · [回滚、截断与重新计算 →](11-kv-cache-rollback.md)

配合 Handbook [第 27 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/27)、[第 33 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/33)、[第 73 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/73)、[第 96 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96)、[第 130 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/130) 阅读。

## 一行预测的是下一个位置

设 $d=[7,8,9]$，p 是目标对 `[pending,7,8,9]` 给出的四个 argmax。先看一组容易误判的结果。

|行|输入|预测 p|应比较的 d|处理|
|---|---|---|---|---|
|0|pending|7|7|接受|
|1|7|3|8|拒绝并修正为 3|
|2|8|9|9|已看到错误的 8，失效|
|3|9|5|无|沿错误前缀算出，失效|

分数为 `[4,V]`，预测为 `[4]`，候选为 `[3]`。不能拿 d[i] 与同一输入 token 算出来的 p[i+1] 比较。连续长度 a=1，已发出的 pending 不再发射。新增 ID 是 `[7,3]`。

```mermaid
flowchart TD
  A[检查 p 比 d 多一项] --> B{还有候选和预算}
  B -->|有| C{本行预测相同}
  C -->|不同| D[返回接受长度和修正项]
  C -->|相同| E{已结束}
  E -->|是| F[接受结束符 无后继]
  E -->|否| G[前进一格] --> B
  B -->|无| H{还有预算}
  H -->|有| I[取末行奖励或普通预测]
  H -->|无| J[仅返回已接受项]
```

[verify](../src/verifier/verify.cpp) 是独立函数。它借用两个 span，除查询 EOG 外不访问模型状态。扫描至首个错误或边界，额外空间常数。

```cpp
if (p[i] != d[i])
    return {i, p[i], true};
if (b.eog(d[i]))
    return {i + 1, std::nullopt, false};
```

## 改一个条件再推一次

|候选|预测|room|新增内容|
|---|---|---|---|
|空|3|1|普通预测 3|
|7,8|4,8,1|3|只给 4|
|7,8|7,8,1|3|7,8 以及奖励 1|
|7,8|7,8,1|2|7,8，不取奖励|
|7,E,9|7,E,9,1|4|7,E，到此为止|
|7,8|7,E,4|3|7,E，第二项是修正|

E 代表模型的任一 EOG。`accepted` 只数猜中的项，`emitted=accepted+next.has_value()`。最后一例在 `emit` 结束。`rejected` 记录首个不一致事件的布尔值，不能拿它直接当未接受候选数。

面试追问是如何支持随机温度采样。单看 argmax 一致无法保证分布正确，需保存目标和草稿概率并做相应接受与残差校正。项目接口特意限制为贪心，不宣称具备随机采样的分布等价性。

## 真模型何时停止

[边界实验](../tests/correctness/boundary.py) 用同一份 Qwen3-0.6B Q8_0。`REPEAT` 提示先前出现过一段完整回答，末尾再次出现相同的开头。分隔符按普通 UTF-8 文本分词。手算固定 K=8 的第一轮，然后再核对原始文件。

|位置|已提交长度|有效 KV 长度|原因|
|---|---:|---:|---|
|预填充结束并输出首项|69|68|68 项输入已计算，第一个预测待计算|
|验证批完成|69|77|一次送入 pending 和 8 个候选|
|前 7 项通过，第 8 项被拒|77|76|保留 pending 和 7 项，末项改用目标预测，修正项还没写入 KV|
|下一轮发出结束符|78|77|再算一次修正项，模型预测 EOG，随后会话清空缓存|

ID 数组的最后一个值是 151645。`Session::emit` 先记录这个 ID，再决定停止，不把控制标志拼进正文。把 `START` 的输出上限从 9 变成 10，前 9 项完全相同，第 10 项恰好是 EOG。因为代码先检查 EOG，停止原因从 `length` 变成 `eos`。这个优先级会影响按结束原因统计的完成率。

用下列命令在无模型环境核对归档。实际重跑和剩余一个槽位的情形见 [实验记录](experiments.md)。

```bash
python3 -B tests/correctness/boundary.py cpu --verify results/boundary/cpu
python3 -B tests/correctness/boundary.py hip --verify results/boundary/hip
```

## 在本机验证

用 `print d`、`print p` 和 `print room` 确认输入，`next` 走到第一次分歧，`finish` 观察返回的 `Verdict`。再次进入时是首位拒绝，接下来是全收。

在本机用 `python3 scripts/lab.py 10 --gdb`，第一次执行 `finish` 后看到 `accepted = 1`、`next` 的 `contained value = 3`、`rejected = true`。不要把 `accepted` 当成最终输出数。回到调用者时还要提交一个修正项，所以这一轮总共新增 2 项。想一次把剩余分支跑完，依次执行 `disable breakpoints`、`continue`、`quit`。

```bash
build/debug/unit_tests --gtest_filter=Verify.ShiftAndBudget
gdb -q -ex 'break aspec::verify' -ex run --args build/debug/unit_tests --gtest_filter=Verify.ShiftAndBudget
build/debug/unit_tests --gtest_filter=Spec.BatchCallAndEos
```
