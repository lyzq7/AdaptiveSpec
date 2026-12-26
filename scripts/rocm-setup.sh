#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv-rocm
.venv-rocm/bin/pip install --no-deps --require-hashes -r requirements-rocm.lock
.venv-rocm/bin/python -m rocm_sdk init
source scripts/rocm-env.sh
rocminfo | grep -E "Marketing Name:|Name: +gfx"
