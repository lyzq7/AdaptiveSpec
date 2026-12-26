#!/usr/bin/env python3
"""本地核对章节、源码节选、链接与 GoogleTest 名称。可选 --gdb 实际运行每篇的断点。"""

import argparse
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
BASE = "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/"
EXPECTED = {*range(26, 40), *range(60, 64), *range(68, 90), 96, 97, *range(123, 132)}


def demand(ok, detail):
    if not ok:
        raise ValueError(detail)


def hit(bp, args):
    # 跟踪仓库自己的测试子进程。保持系统的地址随机化设置不变。
    demand(bp.startswith("aspec::") and re.fullmatch(r"aspec::[A-Za-z_:]+", bp), bp)
    demand(
        len(args) == 2
        and args[0] in {f"build/debug/{t}_tests" for t in ["unit", "real", "learned"]}
        and re.fullmatch(r"--gtest_filter=[A-Za-z0-9_.:]+", args[1]),
        args,
    )
    p = subprocess.run(
        [
            "gdb",
            "-q",
            "--batch",
            "-nx",
            "-iex",
            "set disable-randomization off",
            "-ex",
            f"break {bp}",
            "-ex",
            "run",
            "-ex",
            "bt 2",
            "-ex",
            "disable breakpoints",
            "-ex",
            "continue",
            "--args",
            *args,
        ],
        check=False,
        capture_output=True,
        text=True,
        env=dict(os.environ, LC_ALL="C"),
        cwd=ROOT,
        timeout=200,
    )
    demand(
        p.returncode == 0
        and re.search(r"Breakpoint 1(?:\.\d+)?, ", p.stdout)
        and "[  PASSED  ]" in p.stdout
        and "exited normally" in p.stdout,
        (bp, p.stdout[-1500:], p.stderr[-400:]),
    )


def compress(raw):
    return re.sub(r"\s+", "", raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gdb", action="store_true")
    parser.add_argument("--lessons-only", action="store_true")
    args = parser.parse_args()
    lessons = sorted(DOCS.glob("[0-9][0-9]-*.md"))
    demand([int(f.name[:2]) for f in lessons] == list(range(21)), "lesson count")
    chapter_map = (DOCS / "handbook-map.md").read_text()
    refs = list(map(int, re.findall(re.escape(BASE) + r"(\d+)", chapter_map)))
    demand(len(refs) == 51 and set(refs) == EXPECTED, "chapter links")
    unit_names = set()
    for test in (ROOT / "tests").rglob("*.cpp"):
        unit_names.update(
            ".".join(v)
            for v in re.findall(r"TEST(?:_F)?\((\w+),\s*(\w+)\)", test.read_text())
        )
    for name in re.findall(r"\[([A-Z]\w+\.\w+)\]\(\.\./tests/", chapter_map):
        demand(name in unit_names, name)
    sources = [
        compress(f.read_text())
        for sub in ["src", "python", "benchmarks", "experiments", "include"]
        for f in (ROOT / sub).rglob("*")
        if f.suffix in {".cpp", ".hpp", ".cuh", ".py"}
    ]
    checks = []
    for f in lessons:
        body = f.read_text()
        demand("```mermaid" in body and BASE in body and "面试" in body, f.name)
        blocks = re.findall(r"```(?:cpp|python)\n(.*?)\n```", body, re.DOTALL)
        demand(
            blocks and all(any(compress(b) in src for src in sources) for b in blocks),
            f"{f.name}: source snippet",
        )
        bp, cmd = re.search(
            r"gdb -q -ex 'break (.*?)' -ex run --args ([^\n]+)", body
        ).groups()
        argv = shlex.split(cmd)
        for name in argv[1].split("=")[1].split(":"):
            demand(name in unit_names, name)
        if args.gdb:
            hit(bp, argv)
        checks.append(
            {
                "lesson": f.name,
                "breakpoint": bp,
                "tests": argv[1].split("=")[1],
                "gdb_run": args.gdb,
            }
        )
        print(f.name, bp, "hit" if args.gdb else "linked", flush=True)
    if args.gdb:
        path = ROOT / "results/quality/gdb.json"
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(checks, indent=2) + "\n")
    if not args.lessons_only:
        pages = [ROOT / "README.md", ROOT / "AGENTS.md", *DOCS.rglob("*.md")]
        demand(len(pages) >= 34, "missing documentation")
        links = 0
        for f in pages:
            raw = re.sub(r"```.*?```", "", f.read_text(), flags=re.DOTALL)
            for link in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", raw):
                if "://" in link or link.startswith("#"):
                    continue
                path = (f.parent / link.split("#")[0]).resolve()
                demand(ROOT in path.parents and path.exists(), (f.name, link))
                links += 1
        print(f"{len(pages)} Markdown files, {links} local links")
    print(f"{len(refs)} chapters, {len(lessons)} source and test examples")


if __name__ == "__main__":
    main()
