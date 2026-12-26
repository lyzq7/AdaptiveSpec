param([switch]$CheckOnly, [switch]$Lab)
$ErrorActionPreference = 'Stop'
$env:WSL_UTF8 = '1'
$user = if ($env:WSL_USER) { $env:WSL_USER } else { $env:USERNAME }
$code = (Get-Command 'code.cmd' -ErrorAction Stop).Source
$extensions = & $code --list-extensions
if ($LASTEXITCODE -ne 0 -or $extensions -notcontains 'ms-vscode-remote.remote-wsl') {
    throw 'Install the Microsoft WSL extension in this copy of VS Code.'
}
& "$env:SystemRoot\System32\wsl.exe" -d Ubuntu -u $user --cd "/home/$user" --exec /bin/bash -lc 'cd ~/src/AdaptiveSpec && test -f CMakeLists.txt && test -f AGENTS.md && test -f AdaptiveSpec.code-workspace'
if ($LASTEXITCODE -ne 0) { throw 'The Ubuntu project could not be opened.' }
if ($CheckOnly) { Write-Output 'VS Code, Remote WSL, and AdaptiveSpec found.'; exit 0 }
$target = "/home/$user/src/AdaptiveSpec"
if ($Lab) { $target += "/AdaptiveSpec.code-workspace" }
& $code --remote wsl+Ubuntu $target
exit $LASTEXITCODE
