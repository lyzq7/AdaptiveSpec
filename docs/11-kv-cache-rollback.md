# 11　回滚、截断与重新计算

[← 只提交连续正确的前缀](10-token-verification.md) · [源码索引](source-reading-guide.md) · [用实际成本选择草稿长度 →](12-adaptive-scheduling.md)

配合 Handbook [第 69 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/69)、[第 96 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96)、[第 125 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/125)、[第 130 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/130) 阅读。

## 先确定哪些数据仍然有效

此前逻辑长度 C=11，最后一项是 pending，所以实际 KV 长 10。投入 pending 与 K=4 个猜测后，实际长度 15。只有前 2 个正确。验证过程多算的行可以直接用来更新 KV，拒绝发生处以后的位置需要失效。

|阶段|保留物理位置|实际长度|逻辑已确定长度|
|---|---|---|---|
|初始|0..9|10|11|
|验证完成|0..14|15|11|
|截断尾部|0..12|13|结算中|
|提交修正项|0..12|13|14|

修正项位于逻辑位置 13，本轮输入里没有它。若误把保留长度写成 $C+a+1$，下一次就会在错误候选之后继续。若写成 $C+a-1$ 则少保留了一个本来正确的位置。每层删掉的逻辑切片为 `[2,Hkv,d]`，底层可能只撤销槽位的序列归属，不保证实际内存归零。

```mermaid
flowchart TD
  A[settle 计算 keep] --> B{物理长度已相等}
  B -->|正常且相等| F[改 ID 数组并审计]
  B -->|需修剪| C{truncate 成功且长度正确}
  C -->|是| F
  C -->|否| D[清空并重新输入可信前缀]
  D --> E{长度正确}
  E -->|是| F
  E -->|否| G[清空并抛错]
```

[KVCache::resize_kv](../src/cache/cache.cpp) 同时承担显式重建与截断失败的兜底。若 B=4，重建 13 项需要 $\lceil13/4\rceil=4$ 次前向。`force=true` 会主动重建，即使计数相等。异常时调用 `reset`，避免在半写状态继续。

```cpp
if (force || !backend_.truncate(static_cast<int>(keep)) ||
    computed() != static_cast<int>(keep)) {
    backend_.clear();
    if (keep)
        backend_.ingest(View(ledger_).first(keep), 0, ctl);
    ++rebuilds_;
}
```

## 如何写有说服力的回归

在 [Real.ManyRollbacksAndRebuild](../tests/integration/real.cpp) 先生成 22 个参照 ID，再循环构造 0、1、2、3 个正确项加一个故意错的尾部。每轮核对到首个错误为止的预测、逻辑长度与实际长度，间歇强制重建。单测额外注入后端返回 false、漏写与半途抛错。

面试追问是能否把上述兜底无条件用到带隐藏状态的草稿。重跑目标会覆盖上一批的特征缓冲。当前 DFlash2 在还需要注入特征却发生过重建时明确报告错误，由 RAII 清理会话。若想透明恢复，必须一起重建草稿特征历史。

## 在本机验证

观察 `print keep`、`print force` 和 `print rebuilds_`。在 `backend_.clear()` 处下断，确认不支持局部删除时走了 ingest。最后看真模型的多轮回滚。

```bash
build/debug/unit_tests --gtest_filter=Cache.RollbackFallback:Cache.FaultLeavesCleanState
gdb -q -ex 'break aspec::KVCache::resize_kv' -ex run --args build/debug/unit_tests --gtest_filter=Cache.RollbackFallback:Cache.FaultLeavesCleanState
build/debug/real_tests --gtest_filter=Real.ManyRollbacksAndRebuild
```
