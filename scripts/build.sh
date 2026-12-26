#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-release}
case "$mode" in
  hip) source scripts/rocm-env.sh; device=hip ;;
  cuda) device=cuda ;;
  *) device=cpu ;;
esac
export DEVICE="$device"
if [[ ! -f ".deps/runtime-$device/lib/libllama.so" ]]; then bash scripts/deps.sh; fi
cmake --preset "$mode" -DASPEC_DEVICE="$device" "${@:2}"
cmake --build --preset "$mode" -j "${JOBS:-5}"
