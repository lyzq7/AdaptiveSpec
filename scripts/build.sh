#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-release}
if [[ "$mode" == hip ]]; then source scripts/rocm-env.sh; fi
if [[ "$mode" == cuda ]]; then export DEVICE=cuda; fi
device=${DEVICE:-cpu}
if [[ ! -f ".deps/runtime-$device/lib/libllama.so" ]]; then bash scripts/deps.sh; fi
cmake --preset "$mode" -DASPEC_DEVICE="$device" "${@:2}"
cmake --build --preset "$mode" -j "${JOBS:-5}"
