#!/usr/bin/env bash
set -euo pipefail
# 在 Ubuntu 内安装编译、调试与覆盖率工具。只更新包索引，不做系统升级。
opts=(-o Acquire::ForceIPv4=true -o Acquire::Retries=3 -o Acquire::Languages=none -o Acquire::http::Timeout=25)
sudo -v
sudo apt-get "${opts[@]}" update
sudo apt-get "${opts[@]}" install --no-install-recommends -y \
    build-essential cmake ninja-build ccache git curl ca-certificates pkg-config \
    python3 python3-venv gdb clang clang-format clang-tidy llvm libomp-dev
g++ --version
cmake --version
ninja --version
