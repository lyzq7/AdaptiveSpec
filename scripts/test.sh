#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-release}
if [[ "$mode" == hip ]]; then source scripts/rocm-env.sh; fi
if [[ ! -e build/$mode/build.ninja ]]; then
  bash scripts/build.sh "$mode"
else
  cmake --build --preset "$mode" -j "${JOBS:-5}"
fi
ctest --preset "$mode" "${@:2}"
