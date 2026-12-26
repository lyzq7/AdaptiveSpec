# 本机进展
**当前状态**　2026-12-26，本机 CPU 与 AMD HIP 开发、干净源码复建、实测、回归和文档验收已完成。详细范围见 [验收报告](FINAL_REPORT.md)、[任务清单](TASKS.md) 和 [尚受限制的事项](LIMITATIONS.md)。本机可执行范围内没有正在修改的模块。下方为按时序保留的历史记录，早期“下一步”和阶段性数据以最新结论为准。

**GitHub 归档**　首次本地交付后，经用户授权将源码和学习资料发布到 GitHub。`delivery/` 保存冻结的实验数据和读本，工作目录 `results/` 仍供本机使用。模型留在本机，未触发远端 CI。

**恢复工作**　先检查 Git 状态，保留现有模型、测量和构建。运行 `python3 -B benchmarks/verify_delivery.py` 核对证据，或从 `python3 scripts/lab.py 10 --gdb` 进入第一个拒绝案例。Windows 本地交付目录为 `D:\AdaptiveSpec-delivery`，源码开发在 WSL 的 `~/src/AdaptiveSpec`。使用方法见 [本机访问](WSL.md)。下次有原版 24 条输入时，另开目录重新评测。CUDA 实机测试需要对应设备。服务仍为本机回环单工作线程，多请求连续合批为单独实验。

## 设备与启动记录
WSL2 Ubuntu 26.04.1，16 vCPU Core Ultra 9 285H（AVX2/FMA/AVX-VNNI），15 GiB 内存、4 GiB swap。主机有 RX 9070 XT 与 Arc 140T，未见 NVIDIA/CUDA。D 盘约 126 GiB 可用，不能按虚拟盘标称 1 TiB 分配。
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

## 异构初测
ROCm 10.2 隔离环境识别 RX 9070 XT (gfx1201)，模型日志 .local/hip-first.log 记录 29/29 层，KV 224 MiB。原生 HIP Flash 树路径末位为 17、单路径为 90，results/checks/hip-test.txt 留下失败。关闭 Flash 后真实套件通过，扩大到开发集仍有 42 个与基线不符；关闭融合仍有 40 个。自研 Q8 FP32 激活 + 固定归约使 24 条 × 7 模式完成对照，CPU 同样逐 ID/stop 正确。原始文件 results/checks/{dev-cpu,dev-hip,nofuse-hip,stableq-hip}-fa0.jsonl。数值探针 results/checks/*logits.csv 显示兄弟隔离成立但整行 logits 尚有偏差，继续排查注意力。CPU 测试 2500 组向量及边界通过，results/micro/cpu.csv 记录读取、申请和 argmax 单测。当前执行线程扫描并准备服务。

## 硬件优化与服务
推理线程 1/2/4/6/8/12/16 各 3 轮×2 输入（results/micro/threads.jsonl），TPOT 中位数分别 41.37/29.72/19.30/16.08/13.23/12.86/1666.36 ms。16 线程严重退化；正式 CPU 实验选 8 线程给调用者留余量。results/micro/simd.jsonl 交错 56 次输出一致，采样 196.57→35.24 ms，端到端 15058.53→14984.64 ms。两数组哈希替换逐节点分配，results/micro/indices.csv 405 条三实现校验相同，cpu-v2.csv 32K/256 查询普通 new 从 45063 次到 680 次。GPU 固定归约 Q8 和两处 GQA 点积接入后，results/checks/stable-logits.csv 471 组全行误差均为 0；仍需复测整套及 GPU 微测。
HTTP 只监听 IPv4 回环，独占线程、等待计时器、断连与主动取消、状态码、闭合统计。results/checks/dispatcher.txt 28 tests 通过，含 12×40 模拟并发。results/service/release.json 初测四客户端 28 个正确响应，含另行注入取消 8、超时 2、非法长度 1、背压及重号；关闭时队列为空，守恒。下一步 GPU 与多序列实验、全量公正评测。

## HIP 复测与调度消融
results/checks/hip-all.txt 三套通过（含 1.7B DFlash2），stable-hip-fa0.jsonl 168 条与基线一致，results/learned-hip/summary.json 五种模式 75 条零差异，K3 1.007×、K7 0.929×、辅助 0.797×、树 0.687×。results/micro/hip*.csv 四次独立 GPU 微测，FP64 参考最大误差 1.31e-6 内。首版非阻塞流的计数检查失败，改为同流清零与读回、显式同步后每轮 direct 和 HIP Graph 各 17952 次均正确。新增基于历史匹配分桶的条件收益筛选及逐轮回放，results/checks/gate.txt 31 项通过。正在用 24 条开发集进行开关对照。

## 跨请求与精度回归
results/checks/batch-failure.txt 保留 CPU 首次受限合批第六项的首个偏差；shift-cpu-native.csv 显示 15 组物理平移有 8 组整行变化。单改点积/归一化仍有 9/6 组。补齐两处 FP64 累加后 shift-both.csv 为 0。GPU 原始稳定路径平移 13 组微差，补齐 PV 与 masked softmax 后消失。results/checks/{cpu-full,hip-precise}-logits.csv 各 486 组全词表逐值比较相等。CPU post-reduction.txt 六套全过；已将数字探针加入 CTest。results/micro/batch-{cpu,hip}.jsonl 各四种调度、四轮、八请求，所有 ID 一致；121→40 次前向，CPU 4069→4095 ms，HIP 937→751 ms（HIP 为升级平移核之前的实测，需复测）。连续合批是独立研究入口，HTTP 仍是单工作线程。
开发用 results/ablation/{cpu,hip} 共 432 请求全部正确，288 条自适应日志已回放。筛选相对不筛选的改善不足 1%，仅作为探索依据。固定默认筛选开启，CPU 8 线程，HIP 4 线程 + 99 层上限，非 Flash，4096 上下文，batch=256，贪心最大 48。开始七模式、五轮同机交错比较，留出集与扩展集均未用于选择策略。
HIP 增补两个 mask 精度的独立参考后，results/checks/hip-precise.txt 五套全过，含 486 组真模型全词表、三类草稿与 196 条内核微测。当前冻结后运行目录 results/final/{cpu,hip}，未完成测量不作为最终结论。

## 第一份冻结结果与讲义
GPU 在 3fdacf8 的未改测量代码上完成 1680 条记录、零 ID/停止原因差异，720 条策略回放全部一致。results/final/hip/manifest.json 记录二进制校验和与标定，summary.json 测得基线 147.89、硬件策略 165.30、接受率策略 165.78 token/s。硬件策略按总时间 1.1177×，留出集 1.1399×。CPU 已以同一提交和同一语料哈希启动。学习文档 00–11 已写，依次覆盖执行架构、张量、贪心、历史查找、批验、回滚，示例将在 Debug 阶段核对。

## 学习路径与代码注释
完成 00–20 共 21 篇讲义及 handbook-map.md，51 个标题从各讲正文提取，重要模块增加原文链接、复杂度、所有权与复现入口。新增独立逐头 GQA、残差门控、归一化及参数量的 PyTorch 断言，待正式 CPU 测量结束后跑。GPU 图表已目视检查，代码补全与数学硬件策略分别 0.988×、0.991×，将拆分验证实际开销。下一步对配置和草稿特征的边界作回归，加固干净构建。

## 代码审查第一轮
CPU 第三轮已结束，零差异。新增特征行范围和前向代数检查，防止按 batch 容量误读末块。回放拒绝行间计数跳变、截断与超范围整数。构建入口记录独立后端源码指纹，清理下载缓存后仍能重取原始压缩包。新增 CLI、数值归约、性能不变量、GDB 和质量检查入口以及手动触发的 CI 配置。本机静态检查确认 21 个节选、用例名与 51 个章节链接，扩展代码的编译和执行在 CPU 评测后进行。独立核对 results/final/hip 的 JSON、JSONL、CSV、交错序列与 23408 轮回放计数均通过。

## 接口与 Windows 入口
README、API、DEMO、RESUME、WSL、源码指南、决策和限制已建立。RemoteSigned 会限制从共享路径直接运行 ps1，Windows 的 D 盘交付目录已放本地脚本，open-vscode.ps1 -CheckOnly 与 wsl.ps1 读取提交均成功，VS Code 1.151.1 和 WSL 扩展已确认。没有改全局策略或提交本机个人路径。学习型对照增补 sha256 与 summary.csv，复测写新目录。CPU 第五轮进行中。

## 正式配对结果与独立重算
两设备各 1680 条、零 ID 和停止原因差异，见 BENCHMARK_REPORT.md 与 docs/evidence。CPU 42.54→48.13 token/s，硬件策略 1.1314×，独立留出 1.1704×。HIP 147.89→165.30，1.1177×，留出 1.1399×。正式测量版本 3fdacf8，双侧基线分开。CSV、JSON、JSONL 交叉校验和固定种子顺序审计均通过。新 Release 重放旧日志，CPU 24206 轮、HIP 23408 轮意见完全相同，见 results/quality/replay-audit.jsonl。
CPU 的旧版外层 Bash 在 run.py 结束后因运行中改写脚本而在分析阶段报错。原始清单与完整散列先通过独立验证，再对同一记录执行 analyze、plot、report。未丢弃或更改任何测量。接下来单独用新入口重跑小集，避免改写正在运行的入口。当前 Release、Debug 和 TSan 验收中。

## 代码审查第二轮与断点核验
Release、Debug、ASan（含泄漏检查）初轮各 9 套通过，TSan 单元套件和 Dispatcher.* 15 次重复通过。新增公开树行表的边界与路径一致性检查，以及回放字节数和 ID 类型/上界检查，补充回归后单测、47614 轮回放与两份旧 schema 例子通过。clang-tidy 提示两个服务回调参数可改常量引用，修正后 lint 整体退出 0。GDB 对 21 个讲义断点均实际命中并正常跑完，详见 results/quality/gdb.json。已编写实验记录中的精度与热点部分，下一步补齐其余实测、全量链接和最终版本套件。

## 设备侧贪心与覆盖率诊断
9 行 FP32 全词表回传的微测促使增加独立实验。新增可选 --hip-argmax、后端 sampler、固定并列规则的 HIP 归约，保留原版测量默认值。新内核已在 29 层卸载模型日志中确认调用。720 行设备差分与 4 个提示 × 7 模式 × 2 路径共 56 条冒烟全通过，看到 68 个设备批验。正式三模式开发集对照待测。UBSan 已过首轮 9 套。首轮 gcovr 因负计数终止，弃用该次统计；开启 GCC 原子更新计数重新构建，未放宽解析或 85% 门槛。

## 逐步回放与交付前验证
新增 CLI 单独分词，独立扫描重建候选。results/quality/explorer.json 共 3360 次请求，94354 轮，41006 项被接受，9978 轮拒绝，10103 轮全收，74273 轮无草稿。results/trace.html 通过 Edge 的 320、390、492、711、930、1240 像素宽度断言，结果见 results/quality/viewer.jsonl。测试副本通过 iframe 控制实际可视宽度，绕开浏览器最小窗口宽度。HIP 端采样共 576 次开发集请求，3 个模式均正确，单独比较的总量比为 1.0621、1.0692、1.0395。1.7B 双侧各 75 次与独立贪心一致。
HTTP 首轮 120 个正常返回的所有 ID 与 stop 都通过。最慢的两笔分别在服务与等待中付出首个硬件标定的成本。正在验证可选的提前标定和完整 QA。

## 复核方法和服务长尾
benchmarks/verify_extras.py 复核固定随机次序、模型散列、JSON/CSV 汇总、树的工作量、准入、服务守恒和隔离。1.7B 真实树在 CPU/HIP 分别有 144/147 个多分支批次。开发集开关两份历史日志以新版可执行文件分别重放 5123/5232 轮成功。新增服务 --calibrate 标志，可在监听前完成 profile，保持默认按需标定。新增 CTest 预先标定与实例复用断言。并行启动 Release 与 UBSan 套件导致本机争用，Release 的默认 HTTP 28 个用例虽全对却用时 151 秒。后续以串行复测为准，禁止把并行 CI 压力下的计时作为性能报告。

## 预注册一次独立开发消融
服务新增预先标定后 Release、UBSan 两套各 10 个 CTest 均通过。首次干净目录已重建新 venv，模型与 Python 锁文件校验均成功。硬件策略的 HIP 代码补全开发样本有 74 轮后缀匹配 2 项，送验 55 轮，首项命中 10 轮；其余 19 轮由已有收益筛选跳过。为核查短匹配的因果贡献，增加可选的 min_match，只比较默认 2 和 3，同一贪心基准、同一替代开发集 24 条，每设备 3 轮、每次最多 48 项，不接触留出集，不更改正式默认值。

## 在 VS Code 或终端启动讲义
新增 scripts/lab.py、AdaptiveSpec.code-workspace 和 Windows 的 -Lab 入口。统一提取附录断点，只运行已知的 Debug 测试和有效过滤器。文档校验新增逐一核对正文标题指纹、讲号、98 处具体源码或测试引用和 4 个 VS Code 调试配置。PowerShell 已确认本地入口并读取第 10 篇。GDB 确认 d=[7,8,9]、p=[7,3,9,5]、room=4，结束时用例通过。GPU 三项后缀消融已测得 216 个正常结果，CPU 实验进行中。

## 短匹配与调试入口复测
results/match 共 432 条，零 ID 或停止原因差异，两设备共 10849 轮回放一致。HIP 下限 3 比默认 2 快 1.026 倍，开发集 72 对中胜 52 对。CPU 共享负载下胜 35 对，区间跨 1。保留默认 2 和原七模式冻结报告。Ubuntu 侧已安装 Microsoft C/C++ 1.36.0，新增 GDB/MI 实跑配置的校验。已对 10、11、12 命中和正常退出，00 随后端一起复验。

## 离线验收入口
新增 benchmarks/verify_delivery.py 与 4 条独立故障回归。4,224 条主实验与消融交叉核对通过，六个目录共 68,818 轮自适应记录，性能报告重建与源文件一致。早期 HIP 筛选器实验的 dirty 标志留在原处并明确披露。最新版 Debug 10 套均通过，ASan 和其余模式串行执行。

## 工作区与核心质量复验
WSL2 仍位于 D 盘。本机 VS Code 成功打开 Ubuntu 工作区的学习路线和 verify.cpp，当前受限模式保留。Ubuntu 端 C++ 扩展安装完成。4 个 GDB/MI 配置和 21 个命令行 GDB 断点全部命中并正常退出。未替使用者授权目录信任或实测受限模式下的 F5。
Release、Debug、ASan、UBSan 与 Coverage 各过 10 个 CTest；TSan 核心 41 项通过。核心行覆盖 1770/1868，函数 185/189，分支 2489/4293；加 apps 后行覆盖 2053/2190。clang-tidy 对纳入范围的代码未报需要处理的诊断，非项目头文件仍有被默认过滤的提示。WSL 登录 shell 在 set -e 下显式 exit 0 仍会因非交互的 clear_console 退出 1，用空操作复现。CTest 与脚本各自状态均已核实，无需修改账户的退出配置。正在从 8135c32 重建独立环境，HIP 复测并行进行。

## 独立交互调试
通过交付目录的 PowerShell 入口实跑交互 GDB。首次遇到外部符号服务确认，讲义程序改为在本次进程内关闭 debuginfod，再次启动直接命中。实测 finish 得到 accepted=1、next=3、rejected=true，继续后测试通过且终端退出码 0。VS Code 受限模式下仍可用该入口。

## 预标定对照与上游版本修复
四轮 A-B-B-A 各 120 条都通过，按需标定首条 hardware 服务时间 3740/4486 ms，预先标定后 256/269 ms。首轮压力实验和四轮完整复核共 600 条。见 results/quality/extras-audit.jsonl。
8135c32 在无 Git 的新目录重新编译，10 个 CTest 全部通过，但上游尝试从 Git 读取版本，打印 fatal，两套原工作区库甚至误取了父提交。新增构建元数据处理与 CTest。回归先在旧库报错，再在新库与两种设备共六项通过。仅 libggml-base.so 的文件散列改变。构建指纹使用固定的处理脚本。准备重新构建无 Git 的快照，并在加入版本探针后复测各配置。

## 最终回归与独立复建

de0697b 从无 Git 的干净源码重建 CPU 后端和完整 Python 环境，通过 11 个 CTest 目标。三套无模型配置各通过单测，Release 的 4 个性能守卫通过。当前工作区 Release、Debug、ASan、UBSan、Coverage 分别 11/11，HIP 10/10，TSan 检查了 41 个核心用例和 15 轮并发重复，静态检查退出 0。新统计核心行 1770/1868、函数 185/189、分支 2491/4293。结果见 results/quality。
4,224 条主测与消融、68,818 轮自适应、972 行全词表对照摘要、两设备的 1.7B、连续合批和 5 次 HTTP 压测经 verify_delivery.py 核对，已实跑 C++ 回放。文档静态检查与 21 个 GDB、4 组 MI 全部通过。正式评测只出现了长度上限，附加真模型 EOG 与 4096 末端用例独立执行。使用同一 ROCm 工具链独立复建 HIP 后端，准备核对交付快照。

## 离线讲义准备

交付读本由 scripts/guide.py 把当前说明、21 篇实验、测试与源码链接一起导出。首轮发现 470 像素下第 04 篇公式的后半需要横向滚动。拆开形状与公式后，320 和 470 像素各过 1,180 项断言，覆盖可打开的 84 份文本、完整源码复制内容以及 40 份嵌入图。最终验收后将从同一份干净源码再导出读本。

## 独立 GPU 复建、真实结束和恢复

另一份 de0697b 源码从空目录使用本机已有 ROCm 工具链重新编译 HIP 和所有自有程序，10 项 CTest 通过。CPU、HIP 各 486 行的数值探针输出与工作区同设备对应 CSV 逐字节相同。共享库本身有构建路径以及编译标识的差异，不能保证不同目录生成相同二进制。详见 results/quality/clean-hip.log 与 fresh-comparison.json。

results/boundary/{cpu,hip} 共 124 条，含首项结束、EOG 和预算相遇、剩 1 项的窗口、越界失败与之后的重复请求。每侧 36 次 eos、13 次 context、9 次 length、4 次没有可用空间的预期拒绝。每侧重放 98 轮自适应动作。5 个证据故障回归通过，错误结束符即使附带正确的文件摘要也会被识别。检查入口 python3 -B benchmarks/verify_delivery.py，所有结果在 results/quality/verify-delivery.log。

## 交付验收

75c8d6e 的干净 Git 工作区分别运行 scripts/benchmark.sh cpu 和 hip，参数 --quick --repeats 1 --tokens 24。两个设备各 14 条，24 个非基线结果逐 ID 和停止原因一致，回放 93 和 101 轮，证据见 results/quality/final-smoke.jsonl。入口快速检查和边界实验的两份可执行程序摘要逐设备对应。它们不计入正式速度报告。

离线读本已用 Edge 在 320–1440 像素之间共 7 个宽度测试，核对 36 个页面、84 个可打开的源码或配置、77 处公式、22 份流程图、12 份纵向图和 6 张性能图。见 results/quality/guide-test.jsonl 与 guide.json。双设备逐轮页见 results/trace.html。

交付采用单独的源码和证据清单。逐一检查当前与历史源码快照、脱敏日志、原始记录和内嵌资源。仅保留公开输入衍生数据，不打包模型、用户路径、未跟踪需求、虚拟环境、编译产物与 .git。复核入口见 FINAL_REPORT.md 和交付目录的 START-HERE.md。没有上传代码或启动远端 CI。

## 学习归档

`python3 -B benchmarks/verify_delivery.py --root delivery/results` 通过。冻结的 257 个文件包含 4,224 条矩阵记录、124 条边界记录、28 条快速检查和两组各 972 行的数值结果。48 份早期材料单独放入 `delivery/extra-runs/`。解压和发布前检查文件名、内容及归档摘要。

## CPU 预编译包

从 `921638b` 在独立目录编译，`NATIVE=OFF`，可执行程序查找 `$ORIGIN/../lib`，共享库查找 `$ORIGIN`。在 WSL2 Ubuntu 26.04 解压后通过 41 项单元、11 项真实模型、4 项草稿相关测试和 486 行 logits 对照。探针 CSV 与归档 Release 文件完全相同。用该 CLI 对 GitHub 新克隆的资料运行 `benchmarks/verify_delivery.py --root delivery/results --replay-exe ...`，68,818 轮矩阵决策重放及边界检查通过。

并行编译和两路 CPU 推理时，额外的 24 token 演示曾触发 60 秒超时。错开负载后相同配置与输入的 baseline 和 fixed K=4 逐 ID 一致，均以 length 停止，目标调用数分别为 24 和 6。此例不作为性能样本。

## AMD HIP 预编译包与双包复核

在相同源码版本上以 gfx1201 构建，去掉 HIP 共享库内的本机 SDK 路径。驱动与 SDK 由用户环境提供。解压后设置 `ASPEC_TEST_GPU=1` 运行真实模型与草稿相关测试，连同单元测试共 56 项通过。`tests/correctness/logits.py` 对比 486 行，结果文件与原 HIP 版一致。`configs/hip.json` 实际加载 99 层卸载配置，24 个 ID 和停止原因与基线相同，调用数 24 与 6。归档可用 HIP 版 CLI 重放。

高负载下 CPU 包 CLI 测试的一次 JSONL 返回缺少 ids。将 `OMP_WAIT_POLICY=PASSIVE` 仅用于测试进程后，两包均通过 `tests/integration/cli_test.py` 与 `tests/integration/http_test.py --count 12 --calibrate`。两次 HTTP 均为四客户端的默认服务配置，覆盖取消、超时、关闭和 12 项输出核对。归档不含模型、ROCm SDK、虚拟环境或本机凭据。
