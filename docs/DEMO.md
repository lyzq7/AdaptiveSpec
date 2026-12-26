# 七分钟项目演示

预先完成 `scripts/bootstrap.sh --full` 与 Debug 构建。演示时使用本机缓存的模型，关掉并行跑分任务。可从 [WSL 入口](WSL.md) 打开仓库。计时使用 Release，逐步调试使用 Debug。每段都留一个可现场检验的问题。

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
