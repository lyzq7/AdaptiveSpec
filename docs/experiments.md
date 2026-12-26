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

### 后端版本如何确定

上游压缩包没有 `.git`。第一次洁净构建的 10 组测试全过，但 `ggml_commit()` 返回 `unknown`，在父目录是 Git 仓库时还会读到无关的父提交。已验证旧 CPU 与 HIP 库分别返回 `dcedbb5` 和 `e4ae47a`。这两个字符串不能当作 llama.cpp 来源。历史实验应使用 [源码锁](../scripts/fetch.py)、运行时二进制散列和各自 manifest。最新版本在校验原文件后跳过父目录 Git 探测，并对安装的库实读 `7b923e60af99-aspec`，后缀表示包含本仓库的改动。重新链接前后分别比较 CPU/HIP 的 llama、ggml-base、ggml-cpu 和设备库，所列文件中仅 ggml-base 的内容变化。旧报告保留原始指纹。

`python3 scripts/backend_revision.py --check .deps/runtime-cpu` 检查已安装 CPU 后端。HIP 对应 `.deps/runtime-hip`。新 CTest 目标 `backend_revision` 另测重复应用、跳过有本地改动的文件、拒绝未知原件和符号链接。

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

### 只把贪心 ID 传回主机

在正式评测完成后，按全词表回传的实测代价设计额外路径。第 73 讲讨论采样，第 61、86 讲用于理解内存与并行线程。自写的 [HIP 归约](../src/gpu/top1.cuh) 在 block 内按分数和 ID 二元比较，最终只输出 int32。该算子仅对项目自己的标签生效。通过 [采样器回调](../src/backend/top1.hpp) 标记唯一的输出，验证每行都有合法 ID 且后端 sampler 未提供 logits 数组。日志另行确认设备内核确实启动。详见[形状和并列规则](15-hardware-optimization.md)。

新增 720 行随机、跨线程并列、奇数列、NaN、正负无穷测试。微测加入 7 条设备计时后共 203 条。随后用 4 条输入 × 7 个解码模式 × 两种采样位置进行短测。另在提交 `4842d26` 单独运行下列计时对照。

```bash
(source scripts/rocm-env.sh && .venv/bin/python experiments/top1.py --out results/repro-top1 --repeats 4)
```

两边均为单序列、4 线程、同一 0.6B Q8_0 目标与二进制、上下文 4096、batch 256、非 Flash、最多 48 项，分别常驻和预热。冻结替代开发集 24 条 × 4 轮，每种模式 96 对，随机种子 73086。576 次请求与同提示主机贪心对齐，零 ID 和停止原因差异。设备侧实际发生 1191 次多位置批验。按输入聚类取 2000 次自举，主机采样总时长除以设备采样总时长。两组目标前向都在 HIP 上执行。

|模式|主机采样 token/s|HIP 采样 token/s|总量比|95% 区间|主机 / HIP 前向总数|
|---|---:|---:|---:|---:|---:|
|普通贪心|157.52|167.31|1.0621|1.047–1.083|4636 / 4636|
|固定 K=8|160.84|171.96|1.0692|1.052–1.093|3388 / 3388|
|硬件感知|167.52|174.15|1.0395|1.023–1.063|3642 / 3650|

固定 K=8 两边都计算 7288 行预测，普通模式两边也有相同的预测行数，自适应模式则会根据各自设备时延改变 K。原始数据位于 `results/final/top1`。该实验只取开发集，设备采样限制为单序列，与正式七模式的输入和序列数安排不同。加速比不能相乘。额外的解码图与约束仍需在更多模型验证，默认路径保持主机贪心。


## 学习型草稿与树形验证

[实验脚本](../experiments/learned.py) 使用 1.7B 目标模型、0.6B 独立辅助，以及社区 DFlash2 草稿。先验兼容性与论文来源见[第 14 篇](14-dflash2.md)。五个输入覆盖英文、中文、代码、数学与重复分块。目标上下文 512、batch 32、输出上限 32、CPU 6 线程或 HIP 4 线程。种子 825，预热后每轮随机交错提示与方法。每个设备 5 个提示 × 5 模式 × 3 轮 = 75 次，均与各自的贪心 ID 和停止原因一致。

```bash
PYTHONPATH=python .venv/bin/python experiments/learned.py --out results/repro-learned-cpu
(source scripts/rocm-env.sh && PYTHONPATH=python .venv/bin/python experiments/learned.py --exe build/hip/aspec --gpu-layers 99 --threads 4 --out results/repro-learned-hip)
```

|方法|CPU token/s|CPU 比值|CPU 前向|HIP token/s|HIP 比值|HIP 前向|
|---|---:|---:|---:|---:|---:|---:|
|独立贪心|21.59|1.000|483|127.50|1.000|483|
|独立辅助 K=3|21.49|0.995|168|91.09|0.714|168|
|DFlash2 K=3|23.04|1.067|210|124.41|0.976|210|
|DFlash2 K=7|19.99|0.926|180|115.78|0.908|180|
|DFlash2 树宽 3，K=7|15.02|0.696|168|86.00|0.675|171|

前向为每模式 15 次请求的目标调用总和，包含 prefill。独立辅助的每次平均草稿成本在 CPU 和 HIP 上分别为 584.45 和 191.35 ms。DFlash2 K=3 为 298.42 和 54.62 ms。K=7 只接受了 303/1002，K=3 接受 273/543。候选覆盖增加，却有更多没能转化成产出的验证行。树用多个分支争取更长的前缀，付出额外行与 KV 清理代价。树的接受项只按赢家计，所有分支的目标工作可核对 `target_rows`。

这是探索性小样本。CPU K=3 观察到收益，HIP 同样的选项略慢。开发阶段的 K=7 已与 K=3 做过缩短草稿的对照，不能只挑较快一轮汇报。复测数据为 `results/final/learned-{cpu,hip}` 的 `manifest.json`、`raw.jsonl`、`summary.csv` 和 `summary.json`。独立辅助与 DFlash2 各占一个进程，普通贪心和 DFlash2 使用同一目标实例，常驻成本、装载和多进程资源竞争需要单独考虑。

## 多请求调度、准入和前缀

[batch_bench](../benchmarks/batch.cpp) 在同一份常驻 0.6B 目标上依次比较四种执行方式。两个设备均按 8 个主机线程、context 2048、batch 128、4 个逻辑槽位运行。与七模式的 HIP 4 线程实验独立。固定 8 条请求，长短混合，含完全相同的提示和共用说明段。总计 901 个输入项、115 个输出项。每种模式先预热一轮，再轮转次序采集 4 轮。每轮均与独立贪心逐 ID、逐停止原因核对，返回后 4 条物理序列都应为空。

```bash
build/release/batch_bench >results/repro-batch-cpu.jsonl
(source scripts/rocm-env.sh && ASPEC_TEST_GPU=1 build/hip/batch_bench) >results/repro-batch-hip.jsonl
```

|方法|CPU 组耗时中位数 ms|CPU 比值|HIP 组耗时中位数 ms|HIP 比值|前向次数|目标输入行|
|---|---:|---:|---:|---:|---:|---:|
|独立顺序执行|4412.59|1.000|1061.67|1.000|121|1008|
|单前缀顺序复用|3020.26|1.461|812.95|1.306|118|567|
|384 项预算连续合批|4560.63|0.968|1003.72|1.058|58|1008|
|1536 项预算连续合批|4243.08|1.040|989.63|1.073|40|1008|

这里的比值取两组中位数之比。下表保留每一轮，便于观察运行环境的波动。单位是整组毫秒，排在同一列的模式按轮转顺序执行。

|设备与模式|第 1 轮|第 2 轮|第 3 轮|第 4 轮|
|---|---:|---:|---:|---:|
|CPU 顺序|5244.66|4688.95|4031.56|4136.22|
|CPU 前缀|3508.16|3199.72|2839.80|2840.80|
|CPU 受限|5056.23|5129.55|3783.91|4065.04|
|CPU 连续|5369.11|4299.28|3923.25|4186.89|
|HIP 顺序|1064.74|1058.59|1058.35|1067.45|
|HIP 前缀|811.88|814.01|821.61|809.28|
|HIP 受限|1006.77|1000.66|1008.49|998.96|
|HIP 连续|989.56|983.38|996.75|989.70|

- 顺序执行的工作量为 $901+115-8=1008$ 行，每条请求的最后一项不会写回 KV。精确前缀共命中 441 行，分三次复用 147、148、146 项。两份提示完全相同时仍计算最后一项以取下一步预测，详见 [prefix_series](../src/scheduler/batching.cpp)。
- 到达时间取请求下标整除 2 的逻辑步。连续合批每次按最多 32 项处理一个 prompt 分块。两种预算都有 6 个请求在其他序列未结束时加入。受限组同时最多 3 个请求、23 步混合 prefill 与 decode。宽松组最多 4 个、19 步混合。各序列使用独立位置和序列 ID。
- 以每个有效 KV 项 114688 字节计，受限组的已计算峰值 37961728 字节，预留峰值 40026112。宽松组分别为 72253440 和 75808768。这是逻辑预算。模型权重、工作区和后端预分配池另算，不能从这些数推断实际释放了等量显存。
- CPU 受限组慢于顺序，宽松组仅小幅改善，先前开发运行也出现过宽松组更慢。少做调用并不保证单行成本不变。四轮数据和合成到达只能用于分析这组工作负载，不代表线上吞吐或排队时延。复测原文在 `results/micro/batch-{cpu,hip}-precise.jsonl`，修正前的探索记录另存，不混入上表。

## 短后缀是否值得送验

正式比较结束后，只从 `core-replacement` 的三条代码补全中追查短匹配。HIP 既有记录中有 74 轮最长后缀刚好为 2，收益筛选已经拦下 19 轮，送验的 55 轮中只有 10 轮首项正确。由此提出一次新实验，只改变硬件策略允许的最短后缀，把 2 改成 3。它与每轮最多猜多少项的 K 是两个独立参数。`K=4`、`min_match=3` 的含义是至少找到 3 项相同的历史后缀，才考虑预测后面的最多 4 项。

`10eb671`，每设备 24 条替代开发输入，三种模式，每条交错三次，每次 48 项。两设备都先做预热。全部 432 次请求与各自贪心结果的 ID 和停止原因一致。新版解释器按日志重做了 CPU 的 5567 轮和 HIP 的 5282 轮决策。见 `results/match/{cpu,hip}` 与 `results/quality/match-audit.jsonl`。

|设备|匹配下限|token/s|相对同组贪心|95% 输入聚类区间|接受 / 提议|目标前向|
|---|---|---:|---:|---:|---:|---:|
|CPU|贪心|16.90|1.000|—|—|3477|
|CPU|2|16.59|0.982|0.839–1.163|644 / 1004|2833|
|CPU|3|18.63|1.102|0.984–1.264|557 / 759|2920|
|HIP|贪心|152.47|1.000|—|—|3477|
|HIP|2|156.95|1.029|0.968–1.113|786 / 1239|2691|
|HIP|3|160.96|1.056|0.998–1.140|700 / 998|2777|

CPU 复测期间，Windows 端其他程序也在大量占用处理器，实测一次采样约有 6.5 个逻辑核的负载来自 WSL 之外，末段还执行了短调试检查。这是共享主机下的观测，不能用两次贪心绝对时长的差反推算法退化。对同轮两种硬件策略直接配对，CPU 的下限 3 相对下限 2 为 1.123×，区间 0.975–1.273，72 对中只赢了 35 对。少数慢请求足以影响总时长。

HIP 直接配对为 1.026×，区间 1.010–1.045，72 对中赢了 52 对。限制短匹配减少了 241 项提议，也丢掉了 86 项可接受的预测，导致前向增加了 86 次。代码补全提议从 113 降至 33，接受从 20 降至 18，速度相对贪心从 0.898× 变为 0.983×。数学从 0.877× 到 0.945×，重复文本从 1.714× 到 1.689×。因此算力节约与有效预测损失必须一起衡量。每类只有三条开发输入，没有用留出集第二次筛选参数。保留默认 2，并提供 `--min-match 3` 供独立验证。

```bash
scripts/benchmark.sh cpu --match-ablation --repeats 3 --tokens 48 --out results/repro-match/cpu
scripts/benchmark.sh hip --match-ablation --repeats 3 --tokens 48 --out results/repro-match/hip
python3 benchmarks/audit.py results/repro-match/{cpu,hip} --replay-exe build/release/aspec
```

下例从随附证据复算两个策略的配对区间。若刚按上面的命令重跑，将目录换成 `results/repro-match`。`aggregate` 以提示为抽样单元，每次一起抽中同一提示的三轮测量。

```python
from pathlib import Path
from benchmarks.analyze import aggregate, read

for device in ("cpu", "hip"):
    meta, rows, _ = read(Path("results/match", device))
    ref = {(r["case"], r["repeat"]): r for r in rows if r["variant"] == "hardware"}
    pair = aggregate(ref, [r for r in rows if r["variant"] == "min3"])
    print(device, {k: pair[k] for k in ("speedup", "ci_low", "ci_high", "paired_wins")})
```

## 不用模型的整包核对

将证据压缩包中的 `results/` 放到**新解压**的源码根目录，或者把已有的证据目录作为 `--root` 参数传入。在本机原始工作区可以直接运行。不要将证据覆盖到自己的实验目录。

```bash
python3 -B benchmarks/verify_delivery.py
python3 -B tests/correctness/evidence_test.py -v
# 若已有本机 Release，可再用当前 C++ 决策器逐轮重放
python3 -B benchmarks/verify_delivery.py --replay-exe build/release/aspec
```

- [离线程序](../benchmarks/verify_delivery.py) 对准这一次交付。推荐使用同版本 CPython 3.14。它校验公开输入列表和散列、模型指纹、版本、策略参数、预期样本数、交错次序、三种原始格式、同设备 ID 和 stop、各分组汇总、图表副本和基准报告。另检查学习型实验、设备采样、服务、28 次入口快速检查、真实 EOG 与末端恢复、自有 C++ 核心行数和两份全词表探针输出。干净目录两份测试与工作区做逐字节对照。临时报告在系统临时目录中生成。
- 不指定可执行文件时核对的是日志和已保存的回放结果。指定 `--replay-exe` 才会让当前 C++ 引擎从头重做策略决策，两种方式都不加载权重。数值探针的原始 CSV 记录的是逐行比较的统计量，重新得到全部浮点数需要加载模型重做实验。
- [故障注入测试](../tests/correctness/evidence_test.py) 只改临时副本。覆盖原始文件多出一个字节、实验名与实际设置不符、总表正确但分类速度被改动、top-1 相同但 logits 不同、伪造结束标记并重算原始数据摘要，以及覆盖率分子不等于分文件之和。
- 早期 `results/ablation/hip/manifest.json` 明确记录 `dirty=true`。该轮用于探索筛选器，无法只凭 `4bcbc70` 还原全部工作区差异。它的模型和引擎散列、测量记录、次序与回放保留。正式七模式、设备端归约和短匹配实验均各有独立的 clean 提交。1.7B 对照记录了模型和二进制散列，未记录完整源码提交。

## 真实 HTTP 的排队与一次性标定

[服务](../apps/server.cpp) 固定监听 `127.0.0.1`。每轮先用协议错误、断连、取消、截止时间和队列饱和测试检查状态机。随后启动另一个 CLI 进程，为五个中英、代码、重复与数字提示生成独立贪心参考。关闭它后，向同一个服务实例发 30 波、每波 4 个并发请求，轮转七模式，每条最多生成 12 项。最后在一个运行、一个排队时停机。模型为 0.6B Q8_0，6 个 CPU 推理线程，队列上限 4，单模型工作线程。测试的八个 Python 线程只用来制造并发连接和额外饱和场景。

### 为什么第一条硬件请求会拖慢别的连接

第一轮 `stress` 的 120 个正常请求与参考逐项一致。客户端墙钟 P50、P95、P99 和最大值依次为 577.95、976.25、3657.76、4495.92 ms。按请求编号查找，序列号 17 是第一笔硬件感知请求，自身占用服务线程 3619.07 ms。紧接着的序列号 18 排队超过 4 秒。在锁外调用模型能让其他线程继续接单，但独占工作线程一次只能处理一个请求。

将标定移到端口开放前是一次可选改动。复测顺序为按需 A、预先 A、预先 B、按需 B，各自新启一个服务器进程。时间为毫秒，首笔指第一条硬件策略请求在模型线程内的服务时间。启动计时包含模型初始化，预先组另含标定。请求分位数不含启动。

|轮次|启动|标定|首笔|端到端 P50|P95|P99|最大值|排队 P99|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|按需 A|281.17|3343.81|3740.38|651.05|1232.26|4668.43|5247.32|4049.05|
|预先 A|3970.19|3713.31|256.30|740.17|1302.50|1607.30|1854.28|1167.92|
|预先 B|3939.72|3685.38|268.77|658.65|1103.19|1299.55|1372.88|955.92|
|按需 B|326.85|4150.93|4485.77|777.12|1748.43|5104.34|5534.13|4784.34|

预先组把首次等待移到进程启动阶段，对保持就绪的长驻实例有价值。按需 A 的 P50 和 P95 都小于预先 A。没有证据表明每一段时延都改善。如果只使用普通贪心，默认按需模式就不必标定。用户发送首条请求才启动服务时，还应把启动时间计入体验。每轮 120 项的 P99 受最慢一两笔影响明显，主机另有工作负载，无固定吞吐或时延保证。

五组各自都满足 `132 = 121 完成 + 8 取消 + 2 超时 + 1 失败`。121 中有协议阶段的一次成功，失败为有意触发的长度限制。被拒的重号和队满各 1 次，不进入已准入分母。停机后在途数和队列深度均为 0。共 600 个正常压测响应全部对齐。端到端减去排队与服务的最大残差 3.44 ms，包含本机连接、请求解析和响应处理。记录见 `results/service` 中五对 JSON 和 JSONL，核对见 `results/quality/extras-audit.jsonl`。服务端事件不记录用户正文，实验客户端只保存公开用例的输出和统计。

```bash
for tag in lazy-a warm-a warm-b lazy-b; do
  options=()
  if [[ $tag == warm* ]]; then options=(--calibrate); fi
  python3 tests/integration/http_test.py --build build/release --count 120 \
    "${options[@]}" --out "results/service/repro-$tag"
done
python3 benchmarks/verify_extras.py --service repro-lazy-a repro-warm-a repro-warm-b repro-lazy-b
```

复核脚本也读取随证据发布的学习型、合批与设备采样数据，若只复测 HTTP，直接运行循环即可。`--out` 不覆盖旧记录，下一次用不同前缀。

## 真实 EOG 和 4096 的最后一个位置

正式七模式的请求都到达 48 项上限。为触发其他停止分支，另建 [边界测试](../tests/correctness/boundary.py)。它只用于正确性与异常恢复，独立于开发、留出和扩展输入。CPU 用 6 线程，HIP 用 4 主机线程和 99 层上限。0.6B Q8_0、非 Flash、上下文 4096、分块 256。每个设备以一个进程顺序接收全部 JSONL，其中 4 次预期失败，故进程按约定返回 2。核对程序验证错误必须出现在指定位置，并要求后续请求成功。

|用例|输入项|输出上限|实际检查|每设备次数|
|---|---:|---:|---|---:|
|prefill-eog|36|64|第一项就是结束标志 151645，文本为空，无额外 decode|9|
|repeat-eog|68|64|真实重复前缀，K=8 时第一批 9 行，接受 7 项再修正|9|
|eog-on-budget|27|10|最后允许的一项恰为结束标志，优先报 eos|9|
|length|27|9|刚好少一个位置，停止原因为 length，与上一组前 9 项相同|9|
|last-ten|4086|64|16 次 prefill，输出 10 项，用尽上下文|9|
|last-slot|4095|64|16 次 prefill，恰好只剩 1 项，无额外 decode|4|
|no-room|4096|1|拒绝请求，错误码 context|4|
|after-errors|68|64|连续错误之后再运行，ID 与错误之前的 repeat-eog 相同|9|

九条路径包括正式七模式、固定 K=0、宽 3 的树。四条路径包括独立贪心、固定 K=8、硬件感知和宽 3 的树。K=0 可专门检查投机状态机的普通单步分支。测试抽样使用能稳定触发分支的公开文本，因此不能据此估计真实业务中 EOG 概率或推断性能。上表的 EOG 由模型预测，输入里的分隔符按普通文本处理。控制符 ID 计入生成条数，不追加到显示文本。见 [位置与拒绝手算](10-token-verification.md)。

每设备 62 条，36 条 eos、9 条 length、13 条 context、4 条预期拒绝。58 条成功中包含 7 条贪心对照。逐设备检查 ID 和停止原因。进一步按每轮校验剩余预算、验证行数、计算位置、总前向次数及首次拒绝，并用 C++ 回放自适应路径。原始应答与清单见 `results/boundary/{cpu,hip}`。复核见 `results/quality/boundary-audit.jsonl`。上下文边界运行时主机还有其他工作，因此各自记录的时延不作速度比较。

```bash
# 复核已有数据，不加载模型
python3 -B tests/correctness/boundary.py cpu --verify results/boundary/cpu
python3 -B tests/correctness/boundary.py hip --verify results/boundary/hip
# 另用已编译的程序实跑。使用新目录，每组会重新计算 13 次长提示
python3 -B tests/correctness/boundary.py cpu --out results/repro-boundary/cpu
source scripts/rocm-env.sh
python3 -B tests/correctness/boundary.py hip --out results/repro-boundary/hip
```
