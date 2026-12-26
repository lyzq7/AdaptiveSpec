#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
device=${1:?cpu/hip/cuda}
case "$device" in
  hip) source scripts/rocm-env.sh; export JOBS=${JOBS:-3} ;;
  cpu|cuda) ;;
  *) echo "unknown device" >&2;exit 2 ;;
esac
root=".deps/runtime-$device"
signature=$(scripts/runtime-id.sh "$device")
if [[ ! -f "$root/lib/libllama.so" || ! -f "$root/.aspec-build-id" ||
      ! -f .deps/gtest/CMakeLists.txt || ! -f .deps/httplib/httplib.h ||
      ! -f .deps/json/single_include/nlohmann/json.hpp ||
      "$(cat "$root/.aspec-build-id" 2>/dev/null || true)" != "$signature" ]];then
  DEVICE="$device" scripts/deps.sh
fi
