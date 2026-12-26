#!/usr/bin/env bash
# 缺省仅 CPU 与一个公开 0.6B 模型。所有安装均在项目目录，无 sudo。
set -euo pipefail
cd "$(dirname "$0")/.."
python=false
learned=false
accelerator=cpu
for arg in "$@"; do
  case "$arg" in
    --python) python=true ;;
    --learned) learned=true ;;
    --hip) accelerator=hip ;;
    --cuda) accelerator=cuda ;;
    --full) python=true; learned=true ;;
    --help) echo "scripts/prepare.sh [--python] [--learned] [--full] [--hip | --cuda]"; exit 0 ;;
    *) echo "invalid option $arg" >&2; exit 2 ;;
  esac
done
python3 scripts/fetch.py
python3 scripts/fetch.py --model target
if $learned; then
  python3 scripts/fetch.py --model large
  python3 scripts/fetch.py --model dflash2
fi
if $python; then
  python3 -c 'import sys;sys.exit("requirements.lock targets CPython 3.14 x86_64") if sys.version_info[:2]!=(3,14) else None'
  python3 -m venv .venv
  if ! .venv/bin/python scripts/verify-python.py --quiet; then
    .venv/bin/pip install --disable-pip-version-check -r requirements.lock
  fi
  .venv/bin/python scripts/verify-python.py
  .venv/bin/pip check
fi
export DEVICE="$accelerator"
if [[ "$accelerator" == hip ]]; then
  if [[ ! -x .venv-rocm/bin/python ]] || ! .venv-rocm/bin/python -m rocm_sdk path --root >/dev/null; then
    bash scripts/rocm-setup.sh
  fi
  source scripts/rocm-env.sh
  export JOBS=${JOBS:-3}
fi
if [[ "$accelerator" == cuda ]]; then command -v nvcc >/dev/null; fi
scripts/deps.sh
