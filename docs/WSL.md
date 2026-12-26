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

## 给另一段本地对话的交接文字

> 请先确认当前会话具有这台 Windows 电脑的本地 PowerShell 终端。按 docs/WSL.md 使用 wsl.exe 指定 Ubuntu、项目所有者和主目录，验证 whoami、pwd 和 uname，再进入 ~/src/AdaptiveSpec。先读 AGENTS.md、docs/STATUS.md、docs/TASKS.md、docs/02-architecture.md，检查 git status 和最近提交。禁止外部代跑与自动推送，优先使用现有构建和已下载的模型。不要输出个人路径、口令和私有提示。

其他对话能否访问取决于是否连接同一台设备、是否提供本机命令执行工具以及该会话的权限。给出目录本身不会赋予远程会话访问能力。若没有本地终端，就不能声称已读写这台 WSL。
