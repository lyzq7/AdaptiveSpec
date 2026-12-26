# 实验记录与复现命令

所有实测从本机 Windows PowerShell 指定 Ubuntu、项目所有者和主目录后运行，方式见 [WSL](WSL.md)。下方 Bash 片段从仓库根目录执行。测量时避免启动其他构建或推理。正式报告使用同一冻结提交的长驻 CLI，开发阶段的热点、失败与学习型实验单独列出，不能拼成一组速度排名。

## 机器与版本

|组件|实测条件|
|---|---|
|主机|Windows + WSL2，Ubuntu 26.04.1 LTS，Linux 6.18.58.1-microsoft-standard-WSL2|
|CPU|Intel Core Ultra 9 285H，WSL 16 个逻辑处理器，AVX2、FMA、F16C，来宾约 15 GiB 内存、4 GiB swap|
|GPU|AMD Radeon RX 9070 XT，gfx1201，wave32，ROCm 可见约 16191 MiB，WSL 的 /dev/dxg 可见。主机另有 Intel Arc 140T|
|工具链|GCC 15.2、Clang 21、CMake 4.2.3、Ninja 1.13.2、Git 2.53、Python 3.14、CPU PyTorch 2.14.1、ROCm SDK 10.2|
|模型|[0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) 与 [1.7B](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) 官方 Q8_0，另用[社区 DFlash2](https://huggingface.co/oneiron-dev/Qwen3-1.7B-DFlash2-GGUF)。逐文件修订和 SHA256 见 [fetch.py](../scripts/fetch.py)|
|后端|[llama.cpp 7b923e60](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf)，Release，本机 CPU 指令，禁用 CPU repack，FP16 KV，非 Flash|

ROCm 在隔离环境安装，参照 [AMD 安装文档](https://rocm.docs.amd.com/en/latest/install/rocm.html) 和 [WSL 指南](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html)。该机器的探测日志确认 0.6B 模型卸载 29/29 层，模型缓冲 604.15 MiB，2048 窗口的 GPU KV 224 MiB。正式评测使用 4096 窗口。主机计数器是适配器总量，不与上述模型缓冲混用。

```bash
python3 scripts/environment.py
scripts/bootstrap.sh --full
scripts/bootstrap.sh --full --hip
# 仅本次命令启用上游详细日志，检查实际卸载，不把路径写入公开证据
(source scripts/rocm-env.sh && ASPEC_LLAMA_VERBOSE=1 build/hip/aspec --config configs/hip.json --mode baseline --prompt Hello --max-tokens 1)
```

## 七模式对照

[正式报告](BENCHMARK_REPORT.md) 含计时口径、区间、分类与每组的汇总 CSV。两份 manifest 记录有效配置、模型、引擎与共享库的 SHA256。仓库后续增加了参数与特征行检查，保留原始测量目录以区分版本。复测使用不存在的目录，防止与旧结果混杂。

```bash
sha256sum -c benchmarks/SHA256SUMS
scripts/benchmark.sh cpu --out results/repro-cpu --repeats 5 --tokens 48
scripts/benchmark.sh hip --out results/repro-hip --repeats 5 --tokens 48
python3 benchmarks/audit.py results/repro-cpu results/repro-hip --replay-exe build/release/aspec
```

`raw.jsonl` 保存 ID、停止原因、每轮动作、设备标定、原始指标和时戳。`raw.csv` 与 `raw.json` 是同步展开的每请求指标。`differences.json` 保存首个偏差。`replay.jsonl` 为逐请求回放结果。`summary.json` 和 `breakdown.csv` 按总体、split、类别和单条输入拆分。`adapter.csv` 仅 AMD 组存在。发现差异时会保留原始记录并中止正常汇总。脚本只把无差异的组作为可比速度结果。

### 原始输入缺失时怎样处理

原始文档与确切 24 条未在工作区找到。替代集完全标明为 core-replacement。`holdout` 和 `extension` 独立保存，不按结果挑选条目。日后拿到原件时，把下方参数换成本地文件。支持每行一个 prompt、JSON 字符串数组、带 prompt 的 JSON 数组或 JSONL。导入器要求恰好 24 项，检查精确重合，默认权限 0600，拒绝覆盖。语义近似仍需人工判断。原始结果留在忽略目录。

```bash
python3 scripts/import-core.py /path/to/original.jsonl
scripts/benchmark.sh cpu --original .local/private/original.jsonl --repeats 5
```

### 策略开关消融

```bash
scripts/benchmark.sh cpu --ablation --repeats 3
scripts/benchmark.sh hip --ablation --repeats 3
```

仅替代开发集，24 条 × 3 种模式 × 3 轮，每设备 216 次。对照为普通解码、关闭筛选的硬件策略、开启筛选的硬件策略。CPU 相对贪心分别为 1.000、1.129、1.135×，HIP 为 1.000、1.071、1.081×。筛选开启相对关闭的总量比分别约 1.0048、1.0088×。增益小于 1%，未据此宣称稳定优势。每设备回放 144 份自适应日志。该开发期数据位于 `results/ablation`，其运行时版本以各自 manifest 为准。


## CPU 热点与反例

### 线程与有效带宽

```bash
mkdir -p results/micro
PYTHONPATH=python .venv/bin/python experiments/profile_cpu.py
build/release/cpu_bench >results/micro/cpu-repro.csv
build/release/ngram_bench >results/micro/ngram-repro.csv
```

分段时钟用于区分模型计算、贪心选择和草稿开销。主机未取得可用 PMU 数据，不能据此报告实际 cache miss 或 IPC 指令指标。[线程扫描](../experiments/profile_cpu.py) 用种子 303 轮转线程数，两个提示各三轮，每次最多 24 个新 ID。所有记录与相同提示的首个结果对照。读取实验另用 384 MiB 连续数组、预先建立的线程和屏障，排除首轮，按已读字节数计 GB/s。两列工作量不同，只用于发现并发拐点。

|线程|TPOT 中位数 ms|顺序读 GB/s 中位数|
|---:|---:|---:|
|1|41.37|14.60|
|2|29.72|28.58|
|4|19.30|44.25|
|6|16.08|60.03|
|8|13.23|68.61|
|12|12.86|76.82|
|16|1666.36|68.43|

16 线程的极端退化在本次来宾环境实际发生，单凭读带宽不足以解释。尚未分离异构核心调度、OpenMP 等待、宿主机抢占和电源状态的贡献。12 线程比 8 线程的 TPOT 低约 2.8%，正式测试用 8 线程留出资源。原始记录位于 `results/micro/threads.jsonl` 和 `cpu-v2.csv`。

### 从采样热点到端到端

[贪心选择](../src/backend/greedy.cpp) 用两个 AVX2 寄存器扫描连续 FP32，注意并列取较小 ID、NaN、全负无穷、非 16 倍尾部。`Greedy.RandomTailAndTies` 与标量逐组差分。

- [独立微测](../benchmarks/cpu.cpp) 每行 151936 项，11 轮交错。处理一行 480 次的中位总耗时从 71.012 到 4.772 ms。处理九行 53 次从 67.493 到 6.560 ms。微测复用同一数组，缓存条件与完整模型不同。
- 两套常驻真实模型各 6 线程，逐轮交换顺序。2 提示 × 2 模式 × 7 轮 × 2 实现共 56 次，输出一致。每实现 28 次采样合计从 196.57 到 35.24 ms，端到端从 15058.53 到 14984.64 ms。采样只占原总时间的 1.31%，整机观测差约 0.49%，不宜用微测倍数预估整机加速。详见 `results/micro/simd.jsonl`。

### 查找结构与分配

[三种索引](../src/draft/ngram.cpp) 的微测包含构建、增量维护、查询、结果复制和析构。种子 520，3 个字母表、3 种起始长度、3 种查询数、5 轮、3 个实现，共 405 行。135 组内校验和相同。另用单元测试检查候选内容、次序和分支去重。下表固定历史 32768，取 5 轮毫秒中位数。

|字母表|查询次数|倒序扫描|散列表节点|连续数组|
|---:|---:|---:|---:|---:|
|1|16|0.00191|0.15185|0.30986|
|1|256|0.02549|0.18009|0.32257|
|32|256|15.89560|0.65575|0.44381|
|4096|16|0.77737|2.27631|0.07012|
|4096|1024|52.50780|2.37707|0.10194|

如果全是同一个 ID，扫描很快就找到最长、最近且能给足 8 项的候选，建表开销占优。字母表较大时，数组索引跳过的无关位置更多。单独的 `cpu-v2.csv` 在历史 32768、256 次查询下，散列表与数组版的普通 C++ new 次数分别为 45063、680，累计申请 1160860、806280 字节。计数器只装在 `cpu_bench`，不覆盖上游 malloc、设备分配或进程峰值。扫描仍可用 `--scan` 对照。完整耗时在 `results/micro/indices.csv`。

## 从真模型首差到全词表对照

树的祖先可见性和数值一致性要分别查。首先运行 `scripts/torch-test.sh`。八节点、64 维、两层 FP64 实验对每个节点单独重算路径，最大绝对误差约 $2.55\times10^{-15}$。改动一支后另一支误差为 0，本支输出确实变化。详见 `results/checks/torch-tree.json` 和[参考实现](../python/tree_reference.py)。

早期 AMD 原生 Flash 树验证出现 17 与 90 的首差。禁用 Flash 后小测试可过，扩展到开发集的 168 个请求仍有 42 个偏差，进一步关闭融合仍有 40 个。采用未量化的 FP32 激活和固定归约的 Q8 权重乘后，开发集 ID 差异为 0，但整行仍有小偏差。继续统一 QK 和 PV 的归约后，旧 471 组对照全部相等。早期记录为 `results/checks/hip-test.txt`、`{dev,nofuse,stableq,stable}-hip-fa0.jsonl` 和 `*logits.csv`。

第二个反例来自真实多请求。CPU 的第 6 个受限合批请求在第 10 项得到 11051，独立基线为 1992。见 `results/checks/batch-failure.txt`。将相同逻辑历史平移到不同的物理 KV 起点，遮罩零项会令浮点加法分组变化。后续量化可能放大很小的误差。保留已落盘的失败用例后，分别切换内核，检查 15 组平移。表中记录整行存在差异的组数，即使 top-1 相同也计入。

|路径|不同组数|证据文件，位于 results/checks|
|---|---:|---|
|CPU 原始|8|shift-cpu-native.csv|
|CPU 只改点积|9|shift-dot.csv|
|CPU 只改归一化|6|shift-sum.csv|
|CPU 两处均用 FP64 累加|0|shift-both.csv|
|HIP 初版固定归约|13|hip-full-logits.csv|
|HIP 同时调整 PV 与掩码归一化|0|hip-precise-logits.csv|

最终探针覆盖 469 组线性位置、1 组逐路径、1 组兄弟隔离、15 组物理偏移。CPU 和 HIP 各 486 组，每组比较 151936 个 logits，`changed_logits`、`max_abs` 均为 0。此处比较同设备上的两种执行形状。额外单测 `Reduction.NumericAndPadding` 用 long double 参考值和 11 种长度、5 个偏移核验 CPU 归约。

```bash
scripts/test.sh release -R '^(logits|real)$'
scripts/test.sh hip -R '^(logits|real|kernels)$'
ASPEC_CPU_NATIVE=1 ASPEC_SHIFT_ONLY=1 build/release/logit_probe >results/checks/native-repro.csv
ASPEC_SHIFT_ONLY=1 build/release/logit_probe >results/checks/stable-repro.csv
(source scripts/rocm-env.sh && PYTHONPATH=python .venv/bin/python experiments/parity.py --device hip)
```

诊断环境变量只对单个命令设置。上游原生模式可用于观察偏差，不能用它覆盖正式配置。FP64 累加仍会舍入，本实验没有证明任意数值和长度都能位级一致。

## AMD GPU 分项测量

[HIP 微测](../benchmarks/hip.cpp) 在同一条非阻塞流上记录事件，使用独立参考检查 Q8、QK、PV 与掩码 softmax。共 28 个形状或操作 × 7 轮。首份加入掩码检查的完整记录 `results/micro/hip-precise-initial.csv` 最大绝对误差 $1.305\times10^{-6}$ 以内。`scripts/hip-test.sh` 将当前复测写入 `results/micro/hip.csv`。下表列首份记录的设备事件中位数。

|操作|规模|微秒|
|---|---|---:|
|Q8 乘|2051 输出 × 1024 输入，M=1 / 9|12.06 / 31.19|
|QK|上下文 2048，宽 128，M=1 / 9|11.80 / 73.22|
|PV|上下文 2048，宽 128，M=1 / 9|27.68 / 165.58|
|带掩码 softmax|773 列，M=9，掩码 FP32 / FP16|12.92 / 12.89|
|锁页传输 H2D / D2H|一行 FP32 全词表|236.51 / 236.37|
|锁页传输 H2D / D2H|九行 FP32 全词表|1699.86 / 1709.39|
|锁页传输 H2D / D2H|32 MiB|9946.26 / 9858.73|
|直接提交 / HIP Graph|32 个计数节点，折算每节点|2.129 / 2.234|

首次计数未通过，修正为同流清零、同流读回、显式同步。预热加 7 轮 × 80 次，每种方式准确执行 $32(1+7\times80)=17952$ 次。此最小图未观察到收益，未将图捕获接入主流程。传输测量说明减少整行回传值得继续研究，还需比较真实引擎的同步、拷贝与设备端采样成本。正式七模式使用主机 AVX2，另设独立设备采样实验。
