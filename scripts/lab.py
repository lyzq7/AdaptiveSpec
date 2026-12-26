#!/usr/bin/env python3
"""按讲义编号列出实验、运行测试或启动交互 GDB。仅接受仓库约定的 Debug 测试与符号。"""

import argparse
import os
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = re.compile(
    r"^gdb -q -ex 'break (aspec::[A-Za-z_:]+)' -ex run --args "
    r"(build/debug/(?:unit|real|learned)_tests) (--gtest_filter=[A-Za-z0-9_.:]+)$",
    re.MULTILINE,
)


def lesson_command(body):
    # 讲义是数据。只提取符号和过滤器，拒绝分号、重定向、任意程序或第二条命令。
    # 不使用 shell=True，不把正文交给 GDB 的命令脚本解释器。
    matches = LAB.findall(body)
    if len(matches) != 1:
        raise ValueError("expected one validated lesson command")
    symbol, program, tests = matches[0]
    return symbol, [program, tests]


def gdb_args(symbol, argv):
    return [
        "gdb",
        "-q",
        "-nx",
        # 项目 Debug 二进制已有本地符号，交互会话也无需询问或查询外部符号站。
        "-iex",
        "set debuginfod enabled off",
        "-iex",
        "set disable-randomization off",
        "-ex",
        f"break {symbol}",
        "-ex",
        "run",
        "--args",
        *argv,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "lesson",
        type=int,
        choices=range(21),
        nargs="?",
        help="00 到 20，省略时列出全部",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="运行本讲测试")
    action.add_argument("--gdb", action="store_true", help="在本讲断点停下")
    args = parser.parse_args()
    docs = sorted((ROOT / "docs").glob("[0-9][0-9]-*.md"))
    if [p.name[:2] for p in docs] != [f"{n:02d}" for n in range(21)]:
        parser.error("missing lesson or duplicate number")
    if args.lesson is None:
        if args.run or args.gdb:
            parser.error("请选择讲义编号")
        for path in docs:
            raw = path.read_text()
            symbol, _ = lesson_command(raw)
            print(f"{raw.splitlines()[0].lstrip('# ')}  ·  {symbol}")
        return
    path = docs[args.lesson]
    symbol, argv = lesson_command(path.read_text())
    cmd = gdb_args(symbol, argv)
    print(path.relative_to(ROOT), flush=True)
    if not (args.run or args.gdb):
        print(shlex.join(argv))
        print(shlex.join(cmd))
        return
    os.chdir(ROOT)
    if not os.access(argv[0], os.X_OK):
        parser.error("先运行 scripts/build.sh debug -DASPEC_REAL=ON -DASPEC_LEARNED=ON")
    if args.gdb:
        print("遇到断点后用 bt、info args、next、continue 与 quit。", flush=True)
    else:
        cmd = argv
    sys.stdout.flush()
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
