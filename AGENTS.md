# AdaptiveSpec 本地开发契约

- 恢复时先读本文件、docs/STATUS.md、docs/TASKS.md、docs/02-architecture.md、现有 AdaptiveSpec-*.md 和 git status。外部需求保存在未跟踪的 .local/request.txt，最新版优先。
- 所有 Linux 操作从本机 Windows PowerShell 经 WSL2 Ubuntu 的项目所有者启动。禁止云端代跑、远程容器、自动推送。项目根为 ~/src/AdaptiveSpec。PowerShell 入口见 scripts/wsl.ps1。当前会话坚持用户给定的显式发行版、账户和工作目录。不得将账号、凭据、机器路径、私有 prompt 或模型写入交付快照。
- 每个阶段更新 STATUS/TASKS 并留下命令、结果、限制。先正确性后加速。没有硬件就记录，不假装实测。调整调度器只使用开发集，冻结后再跑留出集。拒绝将替代语料称为原版。
- 明确单个上下文的独占所有权。不要在工作线程外触碰推理状态。对新模式比较逐 token ID 和 stop 原因，测真实 forward、回滚和端到端时间。
- C++20、中文解释不变量、清晰 RAII。修改代码后检查格式、单元/集成、真实模型、必要的 sanitizer。新增模块要维护 Handbook 对照与命令。
- 依赖、模型走校验和锁定，禁止直接执行下载脚本。构建和原始结果在未跟踪目录。不得修改系统驱动和长期安全设置。
