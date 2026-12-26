#!/usr/bin/env bash
# scripts/benchmark.sh cpu --out results/repro --repeats 5
set -euo pipefail
cd "$(dirname "$0")/.."
device=${1:-cpu}
if [[ $# -gt 0 ]];then shift;fi
case "$device" in
 cpu) build=release ;;
 hip) build=hip;source scripts/rocm-env.sh ;;
 cuda) build=cuda ;;
 *) echo "usage: scripts/benchmark.sh [cpu|hip|cuda] [--quick] [--out DIR] [--repeats N]" >&2;exit 2 ;;
esac
scripts/ensure-runtime.sh "$device"
if [[ ! -f build/$build/build.ninja ]]; then
  scripts/build.sh "$build"
else
  cmake --build "build/$build" --target aspec -j "${JOBS:-5}"
fi
if [[ ! -x .venv/bin/python ]];then echo "Run scripts/prepare.sh --python first" >&2;exit 1;fi
out="results/bench/$device-$(date -u +%Y%m%dT%H%M%SZ)"
args=()
while [[ $# -gt 0 ]];do
  if [[ $1 == --out ]];then out=${2:?missing output directory};shift 2;else args+=("$1");shift;fi
done
.venv/bin/python benchmarks/run.py --device "$device" --out "$out" "${args[@]}"
.venv/bin/python benchmarks/audit.py "$out"
.venv/bin/python benchmarks/analyze.py "$out"
.venv/bin/python benchmarks/plot.py "$out"
echo "Results: $out"
