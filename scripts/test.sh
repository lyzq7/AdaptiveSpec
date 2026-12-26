#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-release}
if [[ ! -e build/$mode/unit_tests ]]; then bash scripts/build.sh "$mode"; fi
if [[ "$mode" == hip ]]; then source scripts/rocm-env.sh; fi
ctest --preset "$mode" "${@:2}"
