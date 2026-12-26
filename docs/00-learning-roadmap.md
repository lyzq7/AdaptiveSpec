# 00　从第 27 讲走到推理引擎

[源码索引](source-reading-guide.md) · [一次补全究竟做了哪些工作 →](01-project-overview.md)

配合 Handbook [第 27 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/27)、[第 34 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/34)、[第 68 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/68)、[第 96 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/96)、[第 123 讲](https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/123) 阅读。

你已经写过设备驱动和并发代码，可以先把推理当成一个有状态的循环。读到一个陌生张量时，先给每一维写出含义和生命周期。读到一个优化时，先找一个能让它出错的输入。

## 断网也能读讲义

在 Windows 直接打开交付目录的 `AdaptiveSpec-guide.html`。按 `/` 搜索讲义或源码文件。每页顶部的“本讲实验”提供 PowerShell 调试命令，点击源码名可打开带行号的本地副本。试着搜索 `verify.cpp`，对照第 10 篇，再在第 11 篇追踪 KV。读本中的“逐轮回放”链接到另一份离线页面，展示正式实验中的真实记录。编辑后要重新生成读本，日常改动请以 WSL 项目内的源文件为准。

## 用一条命令启动本讲实验

在仓库根目录运行下面的入口。编号对应本项目 00–20 篇讲义。省略编号列出全部断点，给出编号只显示命令。加 `--run` 执行该讲的测试，加 `--gdb` 则进入 GDB。这个入口从本讲末尾提取断点符号和测试名，不需要复制命令或安装编辑器插件。

```bash
python3 scripts/lab.py
python3 scripts/lab.py 10
python3 scripts/lab.py 10 --run
python3 scripts/lab.py 10 --gdb
```

第一次在 `aspec::verify` 停下时依次输入 `print d`、`print p` 和 `print room`。你会看到三个候选 `[7,8,9]`、四个预测 `[7,3,9,5]`、预算 4。先写出你认为能够提交的 ID，再用 `finish` 看返回结果。`disable breakpoints` 后执行 `continue` 可以跑完整个测试，`quit` 退出。对照[第 10 篇](10-token-verification.md)，解释为什么尾部那个相同的 9 无效。

VS Code 也可从 [WSL 指南](WSL.md) 打开项目实验工作区，在“终端 → 运行任务”里按讲义编号选择。首次使用需构建 Debug，涉及 GGUF 的实验还要准备对应权重，下面的示例使用本机已经安装的完整环境。

## 第一天的三个观察点

按 [README](../README.md) 准备模型与依赖，再运行下面的命令。仅走 C++ 主线可省略 Python 与学习型模型开关。打开两个终端，一个停在 GDB，一个看源码。调试用 Debug，计时用 Release。

```bash
scripts/build.sh debug -DASPEC_LEARNED=ON -DASPEC_PYTHON=ON
build/debug/aspec --mode baseline --prompt 'one two three' --max-tokens 3 --stream
```

1. 从 [baseline.cpp](../src/engine/baseline.cpp) 的 `baseline` 找到生成循环。预先猜一次运行会执行几次模型。
2. 在 [session.cpp](../src/engine/session.cpp) 的 `Session::start` 看 prefill 的返回值，在 `emit` 看终止顺序。把 ID 抄在纸上，文本渲染可能因 UTF-8 边界而延迟。
3. 在 [backend.cpp](../src/backend/backend.cpp) 找 `Backend::linear` 的 `output` 位。前向的行可以多于返回的预测。

```cpp
Token next = run.start();
int pos = run.result.prompt_tokens;
while (!run.emit(next)) {
    next = backend.linear(View{&next, 1}, pos++, false, ctl).front();
}
```

若提示长 P=5，批上限 B=4，生成 N=3 且没提前终止，则前向次数为 $\lceil P/B\rceil+N-1=4$。四次分别送入 4、1、1、1 个 ID。第 2 次结束时才有第一个可以对用户展示的预测。设词表宽 V，每块只需要一行 `[1,V]`，最后那个预测无需写回 KV。

```mermaid
flowchart LR
  A[字节与 ID] --> B[前向与因果性] --> C[KV 有效前缀]
  C --> D[独立基线] --> E[猜测与批验]
  E --> F[反馈调度] --> G[服务与测量]
  C --> H[树形可见性] --> E
```

## 按知识依赖安排六组实验

|顺序|先读|再动手|过关条件|
|---|---|---|---|
|1|第 26–39 讲，本文 03–04|在 Torch 参考里打印可见矩阵，改变一个兄弟的 ID|解释哪些 logits 行必须不变|
|2|第 68–73、123–125 讲，05–07|取 3 个输出，对每一步清空重算|写出逻辑长度和已计算长度的差|
|3|第 96、130 讲，08–11|故意把第二个候选改错，再制造全收|画出修正和奖励各自何时进入 KV|
|4|第 72、131 讲，12、18|回放 trace，把某次真实观测复制到单元测试里|解释一次切到 K=0 的原因|
|5|第 97 讲，13–14|比较逐路径与树形，再读取 selector 的转移行|区分分支并行、草稿双向和目标因果|
|6|第 60–63、74–89、126–129 讲，15–17、19–20|限额合批，注入取消，做配对实验|给出一个失败案例和一组可信计时|

常见误区是直接从 ggml 的模板循环开始。先确认要解释的是哪个 ID、哪条路径和第几次 process。面试追问可以从一个资源问题开始，若只生成一个 token，为什么大模型仍可能很慢？考虑权重首次映射、分词、所有 prompt 行与首次标定。

## 在本机验证

停在 `baseline` 后输入 `next` 两次，再用 `print run.result.prompt_tokens` 和 `print next` 看第一次前向。先用 `continue` 让测试完成，`quit` 退出。下面各篇命令从仓库根目录运行，GDB 之后的命令回到 shell 再执行。

```bash
build/debug/real_tests --gtest_filter=Real.IndependentGreedy
gdb -q -ex 'break aspec::baseline' -ex run --args build/debug/real_tests --gtest_filter=Real.IndependentGreedy
```
