# 七分钟项目演示

预先完成 `scripts/bootstrap.sh --full` 与 Debug 构建。演示时使用本机缓存的模型，关掉并行跑分任务。可从 [WSL 入口](WSL.md) 打开仓库。计时使用 Release，逐步调试使用 Debug。每段都留一个可现场检验的问题。

## 无模型演示备用入口

在 D 盘交付目录直接打开 `AdaptiveSpec-trace.html`。已嵌入 CPU、HIP 两组日志的公开字段，保持断网也能翻页。每轮点选柱子、拖动滑块或使用上一轮和下一轮，候选行、KV 数量与 48 个输出项会同步更新。输入可切换 48 条公开提示，选择任意 5 个测量轮次与 6 种投机策略，普通贪心始终作同设备配对基准。全组比值与单次时延分开显示。

默认是 CPU、扩展集英文、硬件感知、第 1 轮测量中的第 11 轮解码。现场请先让听众算出最后的 KV 长度。

1. 提示 14 项，已输出 18 项。已提交 32，KV 有效 31。
2. 批处理上一项和 8 个候选，物理 KV 暂时到 40。前 5 项一致。
3. 第 6 项草稿是 7177，目标给出 1140。丢弃第 6 到 8 项后，KV 剩 37。提交 1140 后逻辑长度 38。
4. 点上一轮观察全收，再点图中的第 1 轮观察无匹配。选中输出区对应位置，回到产生它的步骤。

耗时、K 和接受数量来自原始测量。被拒绝的候选 ID 来自同分词器和独立历史扫描，KV 数量按生命周期推导。生成器先检查公开语料和模型散列，再核对全部 ID、轮次与每轮候选。页面没有发送网络请求的代码。

```bash
# 本机已经有 results/final/cpu 与 hip 及相同的 0.6B 模型
python3 benchmarks/explorer.py --out results/trace-repro.html
```

可以在 WSL2 中调用已安装的 Windows Edge 做本机回归。脚本只在一次性目录创建测试副本与独立浏览器配置，断言默认案例、回退、全收、跳转、48 条输入的批宽与输出，并核对六个固定宽度下的布局。仅打开自己从公开记录生成的页面。

```bash
python3 tests/integration/viewer_test.py results/trace-repro.html --temp-root /mnt/d
```

## 0–1 分钟　用基线定目标

```bash
build/release/aspec --mode baseline --prompt 'one two three one two three one two' --max-tokens 16 --stream
```

指出 token 事件与最终数组一一对应。在 [baseline.cpp](../src/engine/baseline.cpp) 圈出循环。若只生成 1 项，prefill 以后不会再计算一次目标模型。

## 1–3 分钟　比较调用和输出

```bash
PYTHONPATH=python python3 - <<'PY'
from client import Client
p = "one two three one two three one two"
with Client("--threads",8,"--calibrate") as c:
    base = c.ask(prompt=p,max_tokens=48)
    for name in ("baseline", "fixed", "hardware"):
        out = c.ask(prompt=p,mode=name,k=4,max_tokens=48,trace=True)
        m = out["metrics"]
        assert (out["ids"],out["stop"]) == (base["ids"],base["stop"])
        print(name, "calls", m["target_calls"], "rows", m["target_rows"],
              "latency_ms", round(m["latency_ms"],2), "IDs OK")
        print([(r["requested"],r["proposed"],r["accepted"],r["reason"]) for r in out["trace"][:8]])
PY
```

先读实际行数和 ID，再讨论墙钟。单个重复例子用于解释行为，速度结论切到 [正式报告](BENCHMARK_REPORT.md)。如果自然语言这次没有匹配，再展示 `Spec.BatchCallAndEos` 中的固定验证批。

## 3–4 分钟　制造首个拒绝

```bash
gdb -q -ex 'break aspec::verify' -ex run --args build/debug/unit_tests --gtest_filter=Verify.ShiftAndBudget
```

在 GDB 中 `print d`、`print p`、`finish`。先让听众判断第二项 8 被拒时第三项 9 能否保留，再解释错误的条件前缀。输入 `quit` 离开调试器。切到 [回滚表](11-kv-cache-rollback.md) 说明为什么修正项是 pending。

## 4–5 分钟　观察树隔离与真实模型

```bash
.venv/bin/python python/tree_reference.py
build/release/real_tests --gtest_filter=Real.BranchMask:Real.ManyRollbacksAndRebuild
```

指出兄弟扰动和单路径最大误差，[DFlash2](14-dflash2.md) 则演示条件分数如何构造不同的候选。时间紧时预先打开 [实验记录](experiments.md)，不要把合成参考时间写成真实模型速度。

## 5–6 分钟　展示服务

先运行 `build/release/aspec_server --port 8080`，在第二个终端执行下列命令。

```bash
curl -sS http://127.0.0.1:8080/health
curl -sS -H 'Content-Type: application/json' -d '{"id":"demo","prompt":"int add(","max_tokens":8}' http://127.0.0.1:8080/generate
curl -sS http://127.0.0.1:8080/metrics
```

在首个终端按 Ctrl+C 查看终态指标。服务使用单模型线程。解释真正混批时展示 [batch_bench](../benchmarks/batch.cpp) 的 `mixed` 和 `shared_steps`。端口已被使用时选空闲端口并同步修改命令。

## 6–7 分钟　讲清楚失败和边界

同时展开总体对照、分类热图与动作轨迹。先说明独立留出和冷启动成本，再从代码补全或数学选一条表现较弱的记录解释开销。用 [精度案例](19-debugging.md) 收尾。明确 CPU 与 AMD HIP 经本机测试，CUDA 未验证，原设计的 24 条正文未随需求提供。

## 阅读版与源码同步

读本单独双击即可阅读，图表、源码、数学公式和流程图都内嵌。按 `/` 查篇名、正文或文件路径。可将页签定位在 `#00`、`#10`、`#12` 或 `#BENCHMARK_REPORT`。每个实验开头有调试命令。图源可以复制，部分长图另有纵向排版。点击外部教材和论文链接才访问对应网站。要一并展示逐轮回放，请保留同目录中的 `AdaptiveSpec-trace.html`。项目的 `results/guide.html` 对应同目录的 `trace.html`。

读本是可选的文档输出，不参与推理编译。重建使用 `--full` 创建的 Python 环境及本机 Windows Edge。第一次通过 [guide.py](../scripts/guide.py) 下载具有固定 SHA256 的 Mistune 3.1.3、Mermaid 11.12.2 和 KaTeX 0.16.22。仅在生成时用第三方排版库，自带读本链接在本机离线工作。源代码着色由锁定环境中的 Pygments 完成。下列示例使用新名称，避免覆盖随附的版本。

```bash
.venv/bin/python scripts/guide.py --fetch --out results/reader-preview.html
python3 tests/integration/guide_test.py results/reader-preview.html
```

已有缓存后可以省略 `--fetch`。生成过程中，Edge 用临时浏览器配置把 Mermaid 排成 SVG，把数学公式转换为 MathML，当前配置和扩展不参与。脚本检查公式和图片，拒绝未解析的输入，测试另外逐文件比较语法高亮前后的文字并在 7 个宽度遍历所有页面。源码和实验地址相对于读本生成时的快照，后续修改源文件不会自动更新已生成页面。
