# 本机进展
阶段：初始化。WSL2 Ubuntu 26.04.1，16 vCPU Core Ultra 9 285H（AVX2/FMA/AVX-VNNI），15 GiB 内存、4 GiB swap。主机有 RX 9070 XT 与 Arc 140T，未见 NVIDIA/CUDA。D 盘约 126 GiB 可用，不能按虚拟盘标称 1 TiB 分配。
已通过本人设备的 PowerShell 执行连接与工具安装。GCC 15.2、CMake 4.2.3、Ninja 1.13.2、Python 3.14、Git 2.53。官方模型校验通过。原工作目录与新 WSL 目录没有旧设计或 24 条原始输入。先按新需求和隔离替代集执行。
下一步：构建后端与基线；独立正确性验证优先。进行中和未完成项详见 TASKS.md。安装日志 .local/apt.log；原始实验统一放 results/。无性能结论。

## 基线
锁定 llama.cpp 7b923e60、GoogleTest 1.17、PyTorch 2.14.1 CPU。独立 baseline、Token 级回调、分块 prefill、按请求清空、计时完成。真实 Q8_0 的两条中英用例逐步重算与缓存解码相同；两次请求间无前缀串扰。results/checks/phase1.txt 记录 2 个 CTest 套件通过。注意当前接口使用 load_mode 和 llama_process，不使用旧版 use_mmap。下一步 KV 事务、候选与批量验证，配置和 CLI 随引擎接入。

## KV 完成
results/checks/phase2.txt 两套通过。ManyRollbacksAndRebuild 在真模型上以 0–3 正确前缀和错误尾部反复回滚，检查预测和物理长度。Fake 另注入 truncate 不支持、半写失败、取消、非法位置。下阶段 n-gram、批验和策略。

## N-gram 参考与索引
8,000 次随机差分查询、多候选去重、重叠匹配通过。results/micro/ngram.csv 含 270 条构建+查询计时，对照 checksum 相等。索引成本随上下文增长，不能假设普遍更快。下阶段单次批验与策略。

## 固定策略主线
results/checks/phase4.txt 通过。4 类真实提示 × 3 个 K 检查独立基线 ID、stop、实际 process 次数、行数；同时观察到接受和拒绝。已另行校验 1.7B 目标模型与适配 DFlash2 的社区草稿 GGUF。下一步基于实际观测的调度、CLI、回放。

## 自适应策略与 CLI
build/release/aspec 支持配置、JSONL、逐 token、三种自适应、固定 K 与独立基线。results/checks/policy.txt 含实测四动作与长短上下文时延，CPU 6 线程。results/checks/trace.jsonl 重复英文 48 token，8 轮验证、39 个接受、9 次总前向；K=2 切至 8，--replay 核对全部 8 轮。示例不代表整体速度；request_ms 包含首次标定，latency_ms 单独计推理。接下来 PyTorch 与真实树。

## 树形投机通过
results/checks/torch-tree.json（FP64 两层 GQA+RoPE，逐节点 max error 2.554e-15，兄弟误差 0），另 23 棵随机树。results/checks/tree.txt 包含真实三分支逐路径 ID 与变异、赢家转移、端到端比较。修正假后端测试中 pending 字符与输入后缀未对齐导致未触发分支的问题。后续学习型草稿。

## 学习型草稿与数据冻结
results/checks/phase7.txt 包括 unit、torch、learned、real 四套全过。DFlash2 社区草稿 318bfc12 + 官方 1.7B Q8_0，独立辅助为官方 0.6B。results/learned/{raw.jsonl,summary.json} 五输入三轮 75 次零 ID/停止原因差异。K3 汇总 1.104×、K7 0.981×、树 0.716×、小模型 1.049×，仅代表这组 CPU 配置，尚未证明跨设备收益。benchmark 数据 core-replacement 24、holdout 16、extension 8 已冻结为 benchmarks/SHA256SUMS，原版输入仍不可用。AMD ROCDXG 用户态探测可见 gfx1201，计划实测 HIP。
