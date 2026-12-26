#!/usr/bin/env bash
# 使用 source，所有变动仅作用于当前 shell。官方 ROCm SDK 位于隔离 venv。
ASPEC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROCM_PATH=$("$ASPEC_ROOT/.venv-rocm/bin/python" -m rocm_sdk path --root) || return 1
export ROCM_PATH HIP_PATH="$ROCM_PATH" HIP_PLATFORM=amd
export PATH="$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-/usr/lib/wsl/lib}"
export HIPCXX="$ROCM_PATH/llvm/bin/clang++"
export DEVICE=hip
