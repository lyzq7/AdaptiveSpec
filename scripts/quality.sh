#!/usr/bin/env bash
# 在准备好 --full 后运行。保留每个阶段的完整记录，任意断言失败时返回非零。
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/quality
if (( $# == 0 )); then set -- debug asan ubsan tsan coverage lint gdb; fi

run_suite() {
  local mode=$1
  case "$mode" in
    debug|release|asan|ubsan|coverage|hip)
      if [[ $mode == coverage && -d build/coverage ]]; then
        find build/coverage -type f -name '*.gcda' -delete
      fi
      scripts/build.sh "$mode" -DASPEC_PYTHON=ON -DASPEC_REAL=ON -DASPEC_LEARNED=ON
      # Sanitizer 针对项目自有代码，预编译的上游库不在这个覆盖范围内。
      export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
      export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
      scripts/test.sh "$mode"
      if [[ $mode == coverage ]];then
        mkdir -p results/quality/html
        local opts=(--root . --filter 'src/' --filter 'include/adaptivespec/' -j "${JOBS:-4}")
        .venv/bin/gcovr "${opts[@]}" build/coverage --txt results/quality/core.txt \
          --json-summary results/quality/core.json --html-details results/quality/html/index.html --print-summary --fail-under-line 85
        .venv/bin/gcovr "${opts[@]}" --filter 'apps/' build/coverage --txt results/quality/with-apps.txt \
          --json-summary results/quality/with-apps.json --print-summary
      fi
      ;;
    tsan)
      # 隔离模型、OpenMP 和设备库，仅检查自有调度、缓存、并发及故障注入路径。
      scripts/ensure-runtime.sh cpu
      cmake --preset tsan -DASPEC_LEARNED=OFF -DASPEC_REAL=OFF -DASPEC_PYTHON=OFF
      cmake --build --preset tsan --target unit_tests -j "${JOBS:-5}"
      TSAN_OPTIONS=halt_on_error=1 ctest --preset tsan -R '^unit$'
      ;;
    lint)
      find apps src include tests benchmarks experiments -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.cuh' \) -print0 | xargs -0 clang-format --dry-run --Werror
      .venv/bin/ruff check scripts benchmarks python tests experiments
      .venv/bin/ruff format --check scripts benchmarks python tests experiments
      for script in scripts/*.sh; do bash -n "$script"; done
      python3 scripts/check-docs.py --lessons-only
      if [[ ! -f build/debug/compile_commands.json ]]; then scripts/build.sh debug -DASPEC_LEARNED=ON; fi
      find src apps -type f -name '*.cpp' -print0 | sort -z | xargs -0 -P "${TIDY_JOBS:-2}" -n 1 clang-tidy -quiet -p build/debug
      ;;
    gdb)
      python3 scripts/check-docs.py --lessons-only --gdb
      ;;
    *) echo 'expected release/debug/asan/ubsan/tsan/coverage/hip/lint/gdb' >&2;return 2 ;;
  esac
}
for suite in "$@"; do
  [[ $suite =~ ^[a-z]+$ ]] || exit 2
  echo "Running $suite"
  (run_suite "$suite") 2>&1 | tee "results/quality/$suite.log"
done
