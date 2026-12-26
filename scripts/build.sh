#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-release}
device=${DEVICE:-cpu}
if [[ ! -f ".deps/runtime-$device/lib/libllama.so" ]]; then bash scripts/deps.sh; fi
cmake --preset "$mode" -DASPEC_DEVICE="$device" "${@:2}"
cmake --build --preset "$mode" -j "${JOBS:-5}"
