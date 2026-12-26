#!/usr/bin/env python3
"""本地核对章节、源码节选、链接与 GoogleTest 名称。可选 --gdb 实际运行每篇的断点。"""

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from lab import gdb_args, lesson_command

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
BASE = "https://ai-infra-handbook.sunxiaohui2022.workers.dev/l/"
EXPECTED = {*range(26, 40), *range(60, 64), *range(68, 90), 96, 97, *range(123, 132)}


def demand(ok, detail):
    if not ok:
        raise ValueError(detail)


def workspace_profile(entry, sym, command, *, run):
    # setupCommands 交给命令解释器前验证整行，避免把工作区中任意文本作为调试命令执行。
    commands = [a["text"] for a in entry["setupCommands"]]
    demand(
        entry["type"] == "cppdbg"
        and entry["request"] == "launch"
        and entry["MIMode"] == "gdb"
        and entry["miDebuggerPath"] == "/usr/bin/gdb"
        and entry["cwd"] == "${workspaceFolder}"
        and entry["program"] == "${workspaceFolder}/" + command[0]
        and entry["args"] == command[1:]
        and commands
        == [
            "-enable-pretty-printing",
            "-gdb-set disable-randomization off",
            f"-break-insert -f {sym}",
        ],
        entry["name"],
    )
    if not run:
        return
    # 直接使用 C/C++ 扩展调用的 MI 模式。命中后移除断点，让测试跑到自然退出。
    p = subprocess.run(
        [entry["miDebuggerPath"], "-nx", "-q", "-i=mi2", "--args", *command],
        cwd=ROOT,
        env=dict(os.environ, LC_ALL="C"),
        input="\n".join(
            [*commands, "-exec-run", "-break-delete", "-exec-continue", "-gdb-exit", ""]
        ),
        text=True,
        capture_output=True,
        timeout=200,
        check=False,
    )
    stops = [s for s in p.stdout.splitlines() if s.startswith("*stopped,")]
    demand(
        p.returncode == 0
        and "^error" not in p.stdout
        and len(stops) == 2
        and 'reason="breakpoint-hit"' in stops[0]
        and f'func="{sym}' in stops[0]
        and 'reason="exited-normally"' in stops[1]
        and "[  PASSED  ]" in p.stdout,
        (sym, stops[:2], p.stdout[-600:], p.stderr[-400:]),
    )
    print(f"{entry['name']} {sym} GDB/MI hit, exited normally", flush=True)


def hit(bp, args):
    # 跟踪仓库自己的测试子进程。保持系统的地址随机化设置不变。
    driver = gdb_args(bp, args)
    end = driver.index("--args")
    p = subprocess.run(
        [
            driver[0],
            "--batch",
            *driver[1:end],
            "-ex",
            "bt 2",
            "-ex",
            "disable breakpoints",
            "-ex",
            "continue",
            *driver[end:],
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


def validate_handbook(body):
    # 2026-12-26 按指定的 51 个正文标题核对，按讲号排序，每条为“编号 空格 标题 换行”。
    # 教材改名时先重新读原章节。这里只做离线回归，不向站点请求或复制章节内容。
    headings = re.findall(r"\[(\d+) ([^\]]+)\]\(" + re.escape(BASE) + r"(\d+)\)", body)
    demand(
        len(headings) == 51 and all(a == b for a, _, b in headings),
        "chapter title / link mismatch",
    )
    canonical = "".join(
        f"{chapter} {name}\n"
        for chapter, name, _ in sorted(headings, key=lambda t: int(t[0]))
    )
    demand(
        hashlib.sha256(canonical.encode()).hexdigest()
        == "4dd8cd5b94fbe9b40587cca63478f94db0c48bb5465067bcd03805f08082ddcf",
        "chapter title changed",
    )
    symbols = 0
    for name, link in re.findall(r"\[([^\]]+)\]\((\.\./[^)]+)\)", body):
        path = (DOCS / link).resolve()
        demand(ROOT in path.parents and path.is_file(), link)
        if path.suffix not in {".py", ".cpp", ".hpp", ".cuh"}:
            continue
        if name == path.name:
            continue
        code = path.read_text()
        if name in {"kernels", "logits", "top1"}:
            demand(
                "add_test(NAME " + name + " " in (ROOT / "CMakeLists.txt").read_text(),
                name,
            )
        elif link.startswith("../tests/") and path.suffix == ".cpp" and "." in name:
            suite, case = name.split(".", 1)
            demand(re.search(rf"TEST(?:_F)?\({suite},\s*{case}\)", code), (name, link))
        elif path.suffix == ".py":
            method = name.split(".")[-1]
            demand(re.search(rf"\bdef {re.escape(method)}\s*\(", code), (name, link))
        else:
            symbol = name.split("::")[-1].split()[0]
            demand(re.search(rf"\b{re.escape(symbol)}\s*\(", code), (name, link))
        symbols += 1
    return symbols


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
    symbols = validate_handbook(chapter_map)
    unit_names = set()
    for test in (ROOT / "tests").rglob("*.cpp"):
        unit_names.update(
            ".".join(v)
            for v in re.findall(r"TEST(?:_F)?\((\w+),\s*(\w+)\)", test.read_text())
        )
    sources = [
        compress(f.read_text())
        for sub in ["src", "python", "benchmarks", "experiments", "include"]
        for f in (ROOT / sub).rglob("*")
        if f.suffix in {".cpp", ".hpp", ".cuh", ".py"}
    ]
    checks = []
    workspace = json.loads((ROOT / "AdaptiveSpec.code-workspace").read_text())
    opts = workspace["tasks"]["inputs"][0]["options"]
    demand(opts == [f.name[:2] for f in lessons], "VS Code lesson list")
    profiles = workspace["launch"]["configurations"]
    demand(len(profiles) >= 4, "missing launch profiles")
    for entry in profiles:
        lab = lessons[int(entry["name"][:2])]
        sym, command = lesson_command(lab.read_text())
        workspace_profile(entry, sym, command, run=args.gdb)

    for f in lessons:
        body = f.read_text()
        demand("```mermaid" in body and BASE in body and "面试" in body, f.name)
        blocks = re.findall(r"```(?:cpp|python)\n(.*?)\n```", body, re.DOTALL)
        demand(
            blocks and all(any(compress(b) in src for src in sources) for b in blocks),
            f"{f.name}: source snippet",
        )
        bp, argv = lesson_command(body)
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
    print(
        f"{len(refs)} chapters, {symbols} code/test references, {len(lessons)} source and test examples"
    )


if __name__ == "__main__":
    main()
