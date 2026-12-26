# 在本机继续开发

项目在 Ubuntu 的 `~/src/AdaptiveSpec`。WSL2 虚拟磁盘位于 Windows D 盘，源码、权重、本地工具环境、构建产物和结果都留在 Linux 文件系统。`/mnt/d` 是 Windows 文件系统的挂载点，和 Ubuntu 的主目录是不同入口。

## PowerShell 进入项目

以下两种脚本都用当前 Windows 账户名作为默认 Ubuntu 用户。若两个名字不同，在当前窗口将 `$env:WSL_USER` 设为实际 Ubuntu 用户名。不要在脚本、请求或日志里保存口令。已安装环境的常规构建与测试无需 sudo。

```powershell
$env:WSL_UTF8='1'
$user = if ($env:WSL_USER) { $env:WSL_USER } else { $env:USERNAME }
& "$env:SystemRoot\System32\wsl.exe" -d Ubuntu -u $user --cd "/home/$user" --exec /bin/bash -lc 'whoami && pwd && uname -sr'
& "$env:SystemRoot\System32\wsl.exe" -d Ubuntu -u $user --cd "/home/$user" --exec /bin/bash -lc 'cd ~/src/AdaptiveSpec && git status --short && build/release/aspec --help'
```

第一条输出 Linux 账户、主目录和内核就说明调用成功。若失败，执行 `wsl.exe -l -v` 核对发行版名、WSL 版本与运行状态。仅出现 NAT 下 localhost 代理未镜像警告时，仍要看退出码。它可能影响联网下载，已有模型的本地推理不需要代理。

从 D 盘交付目录或解压的 Windows 源码快照调用随附脚本，实际命令仍在 Ubuntu 项目内运行。本机的 RemoteSigned 策略会拦截直接从 WSL 共享路径运行的未签名脚本。D 盘本地副本已通过 -CheckOnly 检查，无须调整系统策略。

```powershell
.\scripts\wsl.ps1 'git log -1 --oneline'
.\scripts\wsl.ps1 'build/release/aspec --mode baseline --prompt Hello --max-tokens 8'
.\scripts\open-vscode.ps1 -CheckOnly
.\scripts\open-vscode.ps1
```

[VS Code 官方 WSL 说明](https://code.visualstudio.com/docs/remote/wsl) 给出了 Windows 端 `code --remote` 用法。若本机策略阻止执行脚本，可在交互窗口直接运行上方的原生命令及下面的命令，无须修改全局执行策略。

```powershell
code --remote wsl+Ubuntu "/home/$user/src/AdaptiveSpec"
```

Windows 资源管理器也能用 `\\wsl.localhost\Ubuntu\home` 浏览。CMake、GDB 和程序要从 Ubuntu 工作区运行，避免 Windows 的工具链误读 Linux 共享库。

## VS Code 实验工作区

在 PowerShell 的本地交付目录中执行。默认脚本打开源码文件夹，`-Lab` 打开 [AdaptiveSpec.code-workspace](../AdaptiveSpec.code-workspace)。两个入口都调用 Windows 端的 VS Code 和 Ubuntu 端的实际代码。

```powershell
.\scripts\open-vscode.ps1 -Lab -CheckOnly
.\scripts\open-vscode.ps1 -Lab
.\scripts\wsl.ps1 'python3 scripts/lab.py 10 --run'
```

在本机确认工作区能连接 Ubuntu 并打开 `verify.cpp`。首次打开时，VS Code 显示“受限模式”。此时仍可浏览源码，F5 和工作区任务可能被禁用。请先检查仓库，只有在确认信任来源时才通过顶部的“管理”选择信任当前工作区，不要扩大到主目录或所有项目。无需更改全局安全策略。若保持受限模式，请在独立 PowerShell 窗口运行以下命令。这个入口不依赖 VS Code 扩展。GDB 直接读取项目的 Debug 符号，讲义会话禁用自动下载符号，不改用户的 `.gdbinit`。

```powershell
.\scripts\wsl.ps1 'python3 scripts/lab.py 10 --gdb'
```

- 左下角应指向 WSL 的 Ubuntu。打开 [00 学习路线](00-learning-roadmap.md)，用 Ctrl+Shift+V 预览 Markdown。源码、测试与命令在同一工作区。
- Ctrl+Shift+B 在 Linux 中执行 Debug 构建。任务“运行讲义测试”和“在讲义断点停下”可选 00 到 20，启动前会增量构建。`scripts/lab.py` 与文档检查共用同一份命令提取逻辑，限定 Debug 测试程序、符号和过滤器。任务通过进程参数调用，无需 shell 拼接或调试扩展。
- “运行和调试”还提供四个 `cppdbg` 配置，使用 Linux 的 `/usr/bin/gdb`。它们对应 00 独立贪心、10 首次拒绝、11 回滚重建和 12 调度恢复。图形调试需要 Ubuntu 侧的 Microsoft C/C++ 扩展。每个配置预先指定讲义断点，F5 运行，F10 单步，Shift+F5 停止。若只做本机终端练习，可始终使用 `python3 scripts/lab.py 10 --gdb`。
- 00、01、04、07、09、20 使用 0.6B，14 还需要 1.7B 和社区草稿。准备命令见 [README](../README.md)。在没有模型的精简构建中，先选择 10、11、12、13 了解状态机和策略。

实际核对调试命令可在项目根执行 `python3 scripts/check-docs.py --gdb`。它用 GDB 的 MI 接口执行工作区的四组配置，逐一检查符号命中、测试通过和自然退出，再用普通 GDB 执行 21 篇讲义。它不模拟 VS Code 界面点击，扩展加载及文件夹信任状态仍由编辑器管理。

## 给另一段本地对话的交接文字

> 请先确认当前会话具有这台 Windows 电脑的本地 PowerShell 终端。按 docs/WSL.md 使用 wsl.exe 指定 Ubuntu、项目所有者和主目录，验证 whoami、pwd 和 uname，再进入 ~/src/AdaptiveSpec。先读 AGENTS.md、docs/STATUS.md、docs/TASKS.md、docs/02-architecture.md，检查 git status 和最近提交。禁止外部代跑与自动推送，优先使用现有构建和已下载的模型。不要输出个人路径、口令和私有提示。

其他对话能否访问取决于是否连接同一台设备、是否提供本机命令执行工具以及该会话的权限。给出目录本身不会赋予远程会话访问能力。若没有本地终端，就不能声称已读写这台 WSL。
