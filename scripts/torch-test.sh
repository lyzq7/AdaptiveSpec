#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=python .venv/bin/python tests/correctness/tree_test.py -v
.venv/bin/python python/tree_reference.py
