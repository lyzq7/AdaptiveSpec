#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-release}
case "$mode" in
  hip) source scripts/rocm-env.sh; device=hip ;;
  cuda) device=cuda ;;
  *) device=cpu ;;
esac
scripts/ensure-runtime.sh "$device"
if [[ ! -e build/$mode/build.ninja ]]; then
  bash scripts/build.sh "$mode"
else
  cmake --build --preset "$mode" -j "${JOBS:-5}"
fi
ctest --preset "$mode" "${@:2}"
