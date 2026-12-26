"""输出原始线程扫描与同机标量/向量化交替测试，勿与其他占用大量 CPU 的任务并跑。"""

import argparse
import contextlib
import json
import os
import random
import statistics
import time
from pathlib import Path

from client import ROOT, Client
from workloads import divergence

SEED = 303
PROMPTS = {
    "natural": "The next step in compiler optimization is",
    "repeat": "red green blue white red green blue white red green blue white red",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / time.strftime("results/profile-%Y%m%dT%H%M%SZ", time.gmtime()),
    )
    dest = parser.parse_args().out
    dest.mkdir(exist_ok=False, parents=True)
    rng = random.Random(SEED)
    threads = [1, 2, 4, 6, 8, 12, 16]
    refs = {}
    data = []
    with (dest / "threads.jsonl").open("w") as f:
        for trial in range(3):
            rng.shuffle(threads)
            for n in threads:
                with Client("--threads", n) as c:
                    c.ask(prompt="warm", max_tokens=8)
                    for name, prompt in PROMPTS.items():
                        r = c.ask(prompt=prompt, max_tokens=24)
                        if divergence(refs.setdefault(name, r), r):
                            raise RuntimeError(f"thread divergence {n} {name}")
                        row = {
                            "trial": trial,
                            "threads": n,
                            "prompt_id": name,
                            "out": r,
                        }
                        print(json.dumps(row), file=f, flush=True)
                        data.append(row)
    for n in sorted(threads):
        print(
            "threads",
            n,
            "median TPOT",
            round(
                statistics.median(
                    x["out"]["metrics"]["tpot_ms"] for x in data if x["threads"] == n
                ),
                3,
            ),
            flush=True,
        )
    data = []
    with contextlib.ExitStack() as stack, (dest / "simd.jsonl").open("w") as f:
        os.environ["ASPEC_SCALAR"] = "1"
        scalar = stack.enter_context(Client("--threads", 6))
        del os.environ["ASPEC_SCALAR"]
        fast = stack.enter_context(Client("--threads", 6))
        for process in [scalar, fast]:
            process.ask(prompt="warm", max_tokens=10)
        for trial in range(7):
            for name, prompt in PROMPTS.items():
                for mode in ["baseline", "fixed"]:
                    results = []
                    for process in [scalar, fast] if trial % 2 == 0 else [fast, scalar]:
                        r = process.ask(prompt=prompt, mode=mode, k=8, max_tokens=40)
                        row = {
                            "trial": trial,
                            "prompt_id": name,
                            "argmax": r["runtime"]["argmax"],
                            "out": r,
                        }
                        print(json.dumps(row), file=f, flush=True)
                        data.append(row)
                        results.append(r)
                    if divergence(*results):
                        raise RuntimeError("argmax output mismatch")
    for key in ("scalar", "avx2"):
        rows = [x["out"]["metrics"] for x in data if x["argmax"] == key]
        if not rows:
            continue
        print(
            key,
            len(rows),
            {
                k: sum(r[k] for r in rows)
                for k in ["latency_ms", "sample_ms", "logit_rows", "forward_ms"]
            },
        )


if __name__ == "__main__":
    main()
