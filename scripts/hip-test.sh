#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/rocm-env.sh
mkdir -p build/hip results/micro
"$HIPCXX" -std=c++20 -O3 -x hip "--rocm-path=$ROCM_PATH" --offload-arch="${AMDGPU_TARGETS:-gfx1201}" \
  -I.deps/llama/ggml/src -L"$ROCM_PATH/lib" -lamdhip64 benchmarks/hip.cpp -o build/hip/hip_bench
build/hip/hip_bench >results/micro/hip.csv.tmp
mv results/micro/hip.csv.tmp results/micro/hip.csv
echo "HIP checks passed, results/micro/hip.csv"
