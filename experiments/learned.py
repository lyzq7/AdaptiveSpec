#!/usr/bin/env python3
"""1.7B 同一目标；每轮交替次序，直对比 0.6B 辅助、社区 DFlash2 与自己的分支选择。"""

import argparse
import csv
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

from client import ROOT, Client

MODEL = "models/Qwen3-1.7B-Q8_0.gguf"
AUX = "models/Qwen3-0.6B-Q8_0.gguf"
DF = "models/qwen3-17b-dflash2-q4mix-d2t64k-hQ4_0.gguf"
CASES = {
    "prose": "The capital of France is",
    "math": "Question: A box holds 12 pens. Four boxes hold how many pens? Answer: Let's think step by step.",
    "code": "// Compute the sum of a vector of integers\nint sum(const std::vector<int>& nums) {\n    int total = 0;\n    for (",
    "chinese": "小明有五个苹果，又买了三个苹果。现在他一共有",
    "chunks": "red green blue, " * 12 + "red green",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument(
        "--out",
        type=Path,
        default=Path(time.strftime("results/learned-%Y%m%dT%H%M%SZ", time.gmtime())),
    )
    p.add_argument("--exe", default="build/release/aspec")
    p.add_argument("--gpu-layers", type=int, default=0)
    a = p.parse_args()
    if a.repeats < 1 or not 1 <= a.tokens <= 512:
        p.error("invalid repeats or token budget")
    a.out.mkdir(exist_ok=False, parents=True)

    def digest(path):
        with (ROOT / path).open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    manifest = {
        "repeats": a.repeats,
        "tokens": a.tokens,
        "gpu_layers": a.gpu_layers,
        "threads": a.threads,
        "batch": 32,
        "context": 512,
        "seed": 825,
        "sha256": {Path(k).name: digest(k) for k in [MODEL, AUX, DF, a.exe]},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rng = random.Random(825)
    opts = ["--model", MODEL, "--threads", a.threads, "--batch", 32, "--context", 512]
    opts.extend(["--gpu-layers", a.gpu_layers])
    rows = []
    with (
        Client(*opts, "--draft-model", AUX, exe=a.exe) as aux,
        Client(*opts, "--dflash2", DF, exe=a.exe) as df,
    ):
        plans = {
            "baseline": (df, "baseline", 0),
            "aux-k3": (aux, "fixed", 3),
            "dflash2-k7": (df, "fixed", 7),
            "dflash2-k3": (df, "fixed", 3),
            "dflash2-tree": (df, "tree", 7),
        }
        for client, mode, k in plans.values():
            client.ask(
                mode=mode, k=k, prompt="def double(x):\n    return", max_tokens=10
            )
        with (a.out / "raw.jsonl").open("w") as f:
            for repeat in range(a.repeats):
                cases = list(CASES.items())
                rng.shuffle(cases)
                for cid, prompt in cases:
                    names = list(plans)
                    rng.shuffle(names)
                    batch = {}
                    for i, name in enumerate(names):
                        client, mode, k = plans[name]
                        out = client.ask(
                            mode=mode,
                            k=k,
                            width=3,
                            prompt=prompt,
                            max_tokens=a.tokens,
                            trace=True,
                        )
                        out.update(name=name, case=cid, order=i, repeat=repeat)
                        print(json.dumps(out, ensure_ascii=False), file=f, flush=True)
                        batch[name] = out
                        rows.append(out)
                    for name, v in batch.items():
                        if (v["ids"], v["stop"]) != (
                            batch["baseline"]["ids"],
                            batch["baseline"]["stop"],
                        ):
                            raise ValueError(f"greedy mismatch {name}/{cid}/{repeat}")
                    print(repeat, cid, "IDs OK", flush=True)
    summary = {}
    for name in plans:
        group = [x for x in rows if x["name"] == name]
        elapsed = sum(x["metrics"]["latency_ms"] for x in group)
        summary[name] = {
            "n": len(group),
            "total_ms": elapsed,
            "speedup": summary.get("baseline", {}).get("total_ms", elapsed) / elapsed,
            "tokens_s": 1000 * sum(x["generated"] for x in group) / elapsed,
            "draft_ms": statistics.mean(x["metrics"]["draft_ms"] for x in group),
            "calls": sum(x["metrics"]["target_calls"] for x in group),
            "accepted": sum(x["metrics"]["accepted"] for x in group),
            "proposed": sum(x["metrics"]["proposed"] for x in group),
        }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (a.out / "summary.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", *summary["baseline"]])
        writer.writeheader()
        for key, stats in summary.items():
            writer.writerow({"variant": key, **stats})
    manifest.update(
        records=len(rows),
        mismatches=0,
        raw_sha256=hashlib.sha256((a.out / "raw.jsonl").read_bytes()).hexdigest(),
        finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
