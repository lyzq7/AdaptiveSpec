#!/usr/bin/env bash
# 一键准备依赖、校验权重、构建和测试。仅在用户显式请求相应开关时下载可选组件。
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" == --help ]]; then scripts/prepare.sh --help;exit;fi
mode=release
learned=OFF
python=OFF
for arg in "$@";do
 case "$arg" in
   --hip) mode=hip ;;
   --cuda) mode=cuda ;;
   --learned) learned=ON ;;
   --python) python=ON ;;
   --full) python=ON; learned=ON ;;
 esac
done
scripts/prepare.sh "$@"
scripts/build.sh "$mode" -DASPEC_LEARNED="$learned" -DASPEC_PYTHON="$python" -DASPEC_REAL=ON
scripts/test.sh "$mode"
