# AdaptiveSpec

**面向异构硬件的自适应投机解码推理引擎**

Hardware-Aware Adaptive Speculative Decoding Engine

在本地 CPU 或 AMD HIP 上，用同一份 Qwen3 GGUF 比较普通贪心、固定长度和自适应投机解码。主线问题很具体。给定同一提示，能否在输出 ID 与停止原因保持一致的前提下，用更少的目标前向缩短总时间？

[离线读本、实验数据与预编译程序](delivery/README.md) · [学习入口](docs/00-learning-roadmap.md) · [源码导航](docs/source-reading-guide.md) · [接口](docs/API.md) · [七模式实测](docs/BENCHMARK_REPORT.md) · [最终验收](docs/FINAL_REPORT.md) · [局限](docs/LIMITATIONS.md)

## 本机实测摘要

CPU 与 GPU 分组在本机执行，使用 Qwen3-0.6B Q8_0、非 Flash、贪心和最多 48 个输出 ID。每组 48 条不同输入，7 种策略，交错 5 轮。共 3,360 次请求，其中 2,880 次投机与对应贪心逐 ID 和停止原因一致。版本、逐轮记录与置信区间见[七模式报告](docs/BENCHMARK_REPORT.md)。

|设备|贪心 token/s|硬件感知 token/s|总量比|独立留出比|减少目标调用|
|---|---:|---:|---:|---:|---:|
|Core Ultra 9 285H，8 线程|42.54|48.13|1.131×|1.170×|26.4%|
|RX 9070 XT，HIP，4 线程|147.89|165.30|1.118×|1.140×|28.7%|

总量比按贪心总时长除以策略总时长计算，不含加载和一次性标定。重复文本提升较大。GPU 的代码补全与数学推理略低于 1，区间均覆盖 1。CPU 固定 K=4、GPU 接受率策略的点估计各自最高。未取得原设计的 24 条正文，使用明确标记的替代开发集、独立留出集和扩展集。

![CPU 七模式对照与实际前向次数](docs/evidence/cpu/overview.png)

## 从读本进入源码

双击交付目录的 `AdaptiveSpec-guide.html`。第 00 篇从因果掩码和嵌入式工程经验出发。按 `/` 搜索，点击源码链接查看文件，展开“本讲实验”获取命令。直接访问 `AdaptiveSpec-guide.html#10` 可做一次拒绝修正手算。配套 `AdaptiveSpec-trace.html` 能逐轮核对真实批验和回滚。重建步骤见[演示方案](docs/DEMO.md)。

## 在已经安装好的本机上运行

Windows PowerShell 中可直接进入 Ubuntu 项目。若两个系统的账户名不同，先设置 `$env:WSL_USER`。下面的命令会实际调用 Linux 二进制。

```powershell
$env:WSL_UTF8='1'
$user = if ($env:WSL_USER) { $env:WSL_USER } else { $env:USERNAME }
& "$env:SystemRoot\System32\wsl.exe" -d Ubuntu -u $user --cd "/home/$user" --exec /bin/bash -lc 'cd ~/src/AdaptiveSpec && build/release/aspec --mode baseline --max-tokens 8 --prompt Hello'
```

在交付目录运行 `.\scripts\open-vscode.ps1 -Lab` 打开工作区。已信任的工作区可按 00–20 编号选择实验。VS Code 处于受限模式时，可以直接在独立 PowerShell 中执行 `.\scripts\wsl.ps1 'python3 scripts/lab.py 10 --gdb'`，在候选验证处停下。

从 Windows 的本地交付目录运行 `.\scripts\open-vscode.ps1` 可以打开 WSL 工作区。`.\scripts\wsl.ps1 'scripts/test.sh release'` 会运行已配置的 Release 套件。[本机访问与跨会话恢复](docs/WSL.md) 说明账户、路径和权限边界。

以下 Bash 片段均在仓库根目录执行，可以作为上方 PowerShell 调用中 `cd ~/src/AdaptiveSpec &&` 后的命令，或在 WSL 的 VS Code 终端使用。

```bash
build/release/aspec --config configs/cpu.json --mode fixed --k 4 \
  --prompt 'one two three one two three one two' --max-tokens 24 --trace
build/release/aspec --config configs/cpu.json --prompt 'red green blue red green' \
  --trace | build/release/aspec --replay
```

`--stream` 发送 token ID 事件，`--jsonl` 让权重驻留并逐行推理。硬件策略首次标定有额外开销，`--calibrate` 可把它放到启动阶段。命令行做原始文本补全。只想体验 CPU 时，无需 ROCm、独立草稿或 PyTorch。

## 不加载权重检查实验

当前 WSL 工作区已包含本机测量。在解压的源码目录中，先将证据包解压到同一根目录，使 `results/` 与 `benchmarks/` 并列。使用 CPython 3.14 标准库即可核对随附数据。验证原理、故障注入与另选结果目录见[实验记录](docs/experiments.md)。

```bash
python3 -B benchmarks/verify_delivery.py
python3 -B tests/correctness/evidence_test.py -v
```

## 从干净目录构建

实测环境为 WSL2 Ubuntu 26.04 x86-64。要求 C++20、CMake ≥3.25、Ninja、具有安全 tar 解压过滤器的 Python 3.11+、curl 和常用构建工具。可选的锁定 Python 全套环境针对 CPython 3.14 x86-64。网络用于首次拉取公开源码与模型。后续推理使用本地文件。

```bash
# 仅当系统缺编译工具时执行，这一步使用 sudo，其余项目操作都用普通账户
scripts/system-deps.sh
# 最小 CPU 安装，下载校验源码与 0.6B GGUF，构建并跑真模型测试
scripts/bootstrap.sh
# 加入 Torch 参考、统计分析、1.7B、0.6B 辅助和 DFlash2
scripts/bootstrap.sh --full
# 查看脱敏环境报告
python3 scripts/environment.py
```

`scripts/prepare.sh` 单独准备依赖，`scripts/build.sh release` 构建，`scripts/test.sh release` 测试。GoogleTest、cpp-httplib、nlohmann/json、llama.cpp 和三个 GGUF 的版本与 SHA256 在 [fetch.py](scripts/fetch.py)。CPU、HIP 分别安装到 `.deps/runtime-cpu` 与 `.deps/runtime-hip`。自写内核通过 [CPU](scripts/cpu-hook.py) 和 [HIP](scripts/hip-hook.py) 的受控注入点构建。[版本校验](scripts/backend_revision.py) 从已锁定的上游修订构建 `7b923e60af99-aspec` 标签。安装后用 `ggml_commit()` 读取共享库本身，避免抓到父仓库的提交号。依赖源码、ROCm SDK 与模型由脚本另行获取。预编译包内附 llama.cpp、ggml 运行库和许可。模型约 610 MiB、1.7 GiB、284 MiB，另需源码、构建和虚拟环境空间。

AMD 路径在可见 `/dev/dxg`、兼容主机驱动和 RX 9070 XT 的这台电脑上实测。ROCm SDK 使用单独的 `.venv-rocm`，未替换主机驱动。当前锁文件针对 gfx1201。NVIDIA CUDA 仅保留上游构建入口，未在本机验证。

```bash
scripts/bootstrap.sh --full --hip
source scripts/rocm-env.sh
build/hip/aspec --config configs/hip.json --mode fixed --k 4 --prompt '1, 2, 3,' --trace
```

## 三个值得单步查看的地方

|问题|实现|如何直接验证|
|---|---|---|
|一次处理多个猜测，何处截止|[投机状态机](src/engine/speculative.cpp)、[位置验证](src/verifier/verify.cpp)、[KV 事务](src/cache/cache.cpp)|`build/release/real_tests --gtest_filter=Real.FixedMatchesAndBatches:Real.ManyRollbacksAndRebuild`|
|如何决定此轮 K|[设备标定](src/policy/calibration.cpp)、[反馈调度](src/policy/adaptive.cpp)|`build/release/unit_tests --gtest_filter='Policy.*'` 和 `--trace / --replay`|
|多条路径如何共享祖先和隔离兄弟|[Torch 参考](python/tree_reference.py)、[真模型树](src/verifier/tree.cpp)、[条件草稿](src/draft/lattice.cpp)|`scripts/torch-test.sh` 和 `build/release/real_tests --gtest_filter=Real.BranchMask`|

目标图、分词和物理 KV 由锁定版 llama.cpp 提供。上层生成、历史索引、校验回滚、成本策略、树形批验和调度实验为本项目实现。DFlash2 使用社区草稿权重和第三方图，项目控制特征与候选路径。[设计决策](docs/design-decisions.md) 解释这些边界。

## 测试与实验

```bash
# 完整环境中分别跑以下实验，避免与其他重负载争用
scripts/test.sh release
scripts/quality.sh debug asan ubsan tsan coverage lint gdb
scripts/benchmark.sh cpu --quick --repeats 1
scripts/benchmark.sh cpu --repeats 5 --tokens 48
scripts/benchmark.sh hip --repeats 5 --tokens 48
PYTHONPATH=python .venv/bin/python experiments/learned.py
build/release/batch_bench
```

每次七模式评测生成独立目录，包含 manifest、逐轮 JSONL、CSV、JSON、动作回放、汇总和图表。正式集包含 24 条明确标记的替代输入、16 条独立留出和 8 条扩展。未找到原设计的 24 条正文，不能把替代结果当作原集结果。后续若取得原件可按 [实验说明](docs/experiments.md) 单独导入。所有实测都有具体适用条件，特别留意负载退化与启动成本。

[逐轮回放](docs/DEMO.md) 的生成器会核对公开输入、输出 ID、历史草稿与 KV 状态。保存了双设备正式日志后，可用 `python3 benchmarks/explorer.py --out results/trace.html` 生成离线页面。已安装环境也可以直接打开交付目录中的 `AdaptiveSpec-trace.html`。

## 本机服务

```bash
build/release/aspec_server --port 8080
# 另一个终端
curl -sS http://127.0.0.1:8080/health
curl -sS -H 'Content-Type: application/json' -d '{"id":"sample","prompt":"Hello","max_tokens":8}' http://127.0.0.1:8080/generate
```

只监听 `127.0.0.1`。计划使用硬件感知时可给服务加 `--calibrate`，在开放端口前完成一次性标定。HTTP 有界 FIFO、一个模型工作线程。独立 `batch_bench` 才执行真实的多请求混合前向与精确前缀复用。完整取消、超时、错误码和资源上限见 [API](docs/API.md)。

## 后续阅读

- [21 篇学习路线](docs/00-learning-roadmap.md)、[架构](docs/02-architecture.md)、[教材 51 讲映射](docs/handbook-map.md)
- [精度回归与定位](docs/19-debugging.md)、[硬件优化](docs/15-hardware-optimization.md)、[实验记录](docs/experiments.md)
- [七分钟演示](docs/DEMO.md)、[面试题](docs/20-interview.md)、[简历描述](docs/RESUME.md)
- [开发状态](docs/STATUS.md)、[任务清单](docs/TASKS.md)、[本地开发约定](AGENTS.md)、[手动触发 CI](.github/workflows/ci.yml)

工具和模型沿用各上游项目的许可条件。未随源码分发模型权重、系统字体、虚拟环境或构建产物。
