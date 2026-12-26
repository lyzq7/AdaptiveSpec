# 08　从历史中猜测后续 token

[← 模型、分词与执行接口](07-inference-engine.md) · [源码索引](source-reading-guide.md) · [一轮投机与一次目标前向 →](09-speculative-decoding.md)

配合 Handbook [第 72 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/72)、[第 96 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96)、[第 130 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/130)、[第 131 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/131) 阅读。

## 像查找最近一次出现的字节串

草稿只读已确定的 token 历史，包括还没有 KV 的 pending。问最后两个或更多 ID 曾在何处出现，取当时的后继作为猜测。它不理解词义，也不需要第二份权重。没有匹配时给出空候选即可继续前向。

```mermaid
flowchart LR
  H[历史 ID] --> S[查最后两个 ID 的桶]
  S --> T[向前逐项比较]
  T --> B[长度 续写数 最近位置排序]
  B --> U[相同续写去重]
  U --> W[最多 W 条只读给验证器的候选]
```

历史 `[7,1,2,3,4,8,1,2,5,6,9,1,2,5,6,7,1,2]`，K=2。当前后缀为 `[7,1,2]`。位置 3 为下一项的那次匹配长度 3，给出 `[3,4]`。另两次匹配长度 2，均给出 `[5,6]`，去重只留一次。排序使用 `(matched,count,end)` 降序，count 是本次可以实际复制的数量。没有进行后继频数投票。

## 三个布局共用同一判定

[NGram::propose](../src/draft/ngram.cpp) 只保存位置。`h:[S]`，候选为最多 W 个长度不超过 K 的变长向量，进入线性验证的输入是 `[1+k]`。默认 order=8、最短 2。

|布局|维护|典型代价|
|---|---|---|
|Scan|逆序查找|无索引构建，最坏扫描 S 个位置|
|Map|64 位双 ID 键到位置数组|精确缩小搜索，但每个键可能单独分配|
|Flat|桶头和前驱各一块连续 uint32 数组|按倍数扩容，冲突后仍核对实际 token|

```cpp
for (; next_end_ < n; ++next_end_) {
    auto& head = heads_[bucket(next_end_)];
    previous_[next_end_] = std::exchange(head, static_cast<uint32_t>(next_end_));
}
```

合法 end 从 2 开始，可用 0 表示空链。end 严格小于 n 才有真实后继，当前后缀本身不能作为候选源。对增量 $\Delta$ 和访问桶长度 m，一般工作量约 $O(\Delta+m(order+WK))$，扩容另需重建。全重复时 m 可接近 S，可利用满分提前退出。索引总空间为 $O(S)$，32768 个槽位的两块数组合计 256 KiB。

## 哪些情况会让优化失效

- 极短历史、仅一次查询或连续相同 token，逆向扫描可能最先找到满分。看 [ngram_bench](../benchmarks/ngram.cpp) 的字母表大小和查询数，不要只挑长提示。
- 调用方须保证已索引内容不变。切换请求要 `reset`，相同长度的内容替换无法仅靠长度发现。
- 重叠命中合法，复制只限已知范围。把上轮被拒的猜测预先插入索引会产生虚假的长匹配。

面试时可以用随机差分证明替换的安全性。这里同一固定种子分四种字母表、四种 order，每种追加 500 次，逐项比较完整候选、顺序和匹配长度。微测 checksum 只作额外护栏。

## 在本机验证

先看 `print h` 和 `print k`，到多候选例子后用 `finish` 看返回顺序。切换 `--scan` 比较真实场景。独立微基准用 Release 编译，包含索引构建时间。

```bash
build/debug/unit_tests --gtest_filter=Draft.MultiCandidate:Draft.RandomDifferential
gdb -q -ex 'break aspec::NGram::propose' -ex run --args build/debug/unit_tests --gtest_filter=Draft.MultiCandidate:Draft.RandomDifferential
build/release/ngram_bench
```
