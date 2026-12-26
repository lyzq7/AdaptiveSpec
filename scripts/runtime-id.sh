#!/usr/bin/env bash
# 依赖是一套独立构建的共享库，CMake 无法替它发现项目内的注入头文件已改变。
set -euo pipefail
cd "$(dirname "$0")/.."
device=${1:?cpu/hip/cuda}
files=(scripts/deps.sh scripts/fetch.py scripts/backend_revision.py scripts/cpu-hook.py src/backend/stable_reduction.hpp)
if [[ $device == hip ]];then
  files+=(scripts/hip-hook.py requirements-rocm.lock src/gpu/*.cuh)
fi
{
  printf '%s\n' "$device" "${NATIVE:-ON}" "${AMDGPU_TARGETS:-gfx1201}"
  sha256sum "${files[@]}"
} | sha256sum | cut -d' ' -f1
