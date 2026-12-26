param([Parameter(Mandatory=$true)][string]$Command)
$env:WSL_UTF8='1'
# 使用项目所有者的默认 Ubuntu 账户，可在本机显式指定 WSL_USER。
$user = if ($env:WSL_USER) { $env:WSL_USER } else { $env:USERNAME }
& "$env:SystemRoot\System32\wsl.exe" -d Ubuntu -u $user --cd "/home/$user" --exec /bin/bash -lc ("cd ~/src/AdaptiveSpec && " + $Command)
exit $LASTEXITCODE
