# 本机进展
阶段：初始化。WSL2 Ubuntu 26.04.1，16 vCPU Core Ultra 9 285H（AVX2/FMA/AVX-VNNI），15 GiB 内存、4 GiB swap。主机有 RX 9070 XT 与 Arc 140T，未见 NVIDIA/CUDA。D 盘约 126 GiB 可用，不能按虚拟盘标称 1 TiB 分配。
已通过本人设备的 PowerShell 执行连接与工具安装。GCC 15.2、CMake 4.2.3、Ninja 1.13.2、Python 3.14、Git 2.53。官方模型校验通过。原工作目录与新 WSL 目录没有旧设计或 24 条原始输入。先按新需求和隔离替代集执行。
下一步：构建后端与基线；独立正确性验证优先。进行中和未完成项详见 TASKS.md。安装日志 .local/apt.log；原始实验统一放 results/。无性能结论。

## 基线
锁定 llama.cpp 7b923e60、GoogleTest 1.17、PyTorch 2.14.1 CPU。独立 baseline、Token 级回调、分块 prefill、按请求清空、计时完成。真实 Q8_0 的两条中英用例逐步重算与缓存解码相同；两次请求间无前缀串扰。results/checks/phase1.txt 记录 2 个 CTest 套件通过。注意当前接口使用 load_mode 和 llama_process，不使用旧版 use_mmap。下一步 KV 事务、候选与批量验证，配置和 CLI 随引擎接入。
