# 13　从线性因果到分支隔离

[← 用实际成本选择草稿长度](12-adaptive-scheduling.md) · [源码索引](source-reading-guide.md) · [学习型草稿与 DFlash2 →](14-dflash2.md)

配合 Handbook [第 27 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/27)、[第 37 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/37)、[第 69 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/69)、[第 96 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96)、[第 97 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/97)、[第 130 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/130) 阅读。

## 时间顺序不能描述分叉

历史已计算到位置 S−1，根是尚待计算的 X。草稿路径为 A,B 和 A,C 以及 D。共享前缀的相同节点只需要一行。每条路径分配一个序列位，祖先持有所有后代的位。位置由深度决定。稀疏的可见关系可以用节点路径集合表达。

```mermaid
flowchart TD
  X["X · pos S · 111"] --> A["A · S+1 · 011"]
  X --> D["D · S+1 · 100"]
  A --> B["B · S+2 · 001"]
  A --> C["C · S+2 · 010"]
```

若物理排列为 X,A,B,C,D，忽略历史列，则应有如下 `[5,5]` 可见矩阵。D 写在最后也只能看到 X 和自己。形状上分数每头为 `[5,S+5]`，输出为 `[5,V]`。

```text
       X A B C D
    X  1 0 0 0 0
    A  1 1 0 0 0
    B  1 1 1 0 0
    C  1 1 0 1 0
    D  1 0 0 0 1
```

[Topology](../python/tree_reference.py) 从单位矩阵开始，每个子节点合并父亲的整行，`position[child]=position[parent]+1`。FP64 合成双层模型将节点 logits 和单独执行根到节点的末行比较，固定样例最大绝对误差约 $2.55\times10^{-15}$。替换一个分支后，兄弟误差为 0，受影响子树最大变化约 3.16。只验证兄弟不变还可能遇到一个恒定输出的假模型，后一个断言正好排除这类情况。

## 三个 C++ 步骤

1. [TokenTree](../src/verifier/tree.cpp) 按 `(父行,token)` 建 trie，相同 ID 若来自不同父亲，不能在分叉后重新合并。上界 $1+WK$，遍历所有边并查有序表耗时 $O(WK\log(WK))$。
2. `evaluate_tree` 把已计算前缀共享给附加的序列 ID，一次 `b.run` 输入所有唯一节点。序列位集和 position 交给后端构造 mask。无需在应用层存储二次方矩阵。
3. `select_branch` 抽取路径上的预测，逐条复用线性 `verify`。例如 X 预测 A，A 预测 C，C 预测 Z。第一条仅命中 A，第二条命中 A,C，第三条为 0。选择第二条并把 Z 作为新的 pending。并列沿用先出现的路径。

```cpp
b.keep(winner);
if (winner != 0) {
    b.copy(winner, 0);
    if (!b.truncate(0, winner))
        throw std::runtime_error("cannot drop previous winner");
}
```

上述代码把主路径所有权移回 0，随后仍须 `KVCache::settle` 删除赢家中未被接受的尾部。若顺序反过来，唯一还持有祖先的序列可能被过早释放。

**面试追问**　同一棵树越宽就能得到更多有效 token 吗？通过的只有一条路径，行数、显存和采样成本却覆盖所有节点。`rows` 包含全部分支，日志里的 `proposed` 和 `accepted` 对应赢家。不能由赢家接受率单独推断整棵树的计算效率。

## 在本机验证

`print tree.paths` 后手动沿各路径取 `predictions`。`break aspec::keep_branch`，继续执行检查 `winner`，然后看测试里的 `b.kv[0]`。真模型测试会把一个兄弟改成 400 后重新求值。

```bash
build/debug/unit_tests --gtest_filter=Tree.TrieAndLongest
gdb -q -ex 'break aspec::select_branch' -ex run --args build/debug/unit_tests --gtest_filter=Tree.TrieAndLongest
scripts/torch-test.sh
build/debug/real_tests --gtest_filter=Real.BranchMask:Real.TreeDecode
```
