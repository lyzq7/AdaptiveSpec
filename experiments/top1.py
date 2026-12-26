#!/usr/bin/env python3
"""独立比较同一 HIP 目标上的主机/设备贪心。只用冻结的开发集，无需重跑正式留出集。"""

import argparse
import contextlib
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "python"))
from analyze import ratio_ci
from client import Client
from run import check, digest, execute
from workloads import MODES, divergence, inputs

SEED = 73086
BINARY = ROOT / "build/hip/aspec"
ARGS = [
    "--sequences",
    1,
    "--context",
    4096,
    "--threads",
    4,
    "--gpu-layers",
    99,
    "--batch",
    256,
    "--calibrate",
]


def summary(folder, modes, repeats, cases, data):
    if len(data) != 2 * repeats * len(cases) * len(modes):
        raise ValueError("missing samples")
    out = []
    for mode in modes:
        rows = [x for x in data if x["mode"] == mode]
        ref = {(x["case"], x["repeat"]): x for x in rows if x["where"] == "host"}
        gpu = [x for x in rows if x["where"] == "gpu"]
        if len(ref) != len(cases) * repeats or len(gpu) != len(ref):
            raise ValueError("unpaired samples")
        if mode in ("baseline", "fixed8"):
            # 硬件策略会随实测批代价变化，不能要求它的轮数相同。
            for x in gpu:
                other = ref[x["case"], x["repeat"]]
                for k in ["target_calls", "target_rows", "logit_rows"]:
                    if other[k] != x[k]:
                        raise ValueError((mode, k, "work differs"))
        low, high = ratio_ci(ref, gpu)
        before = sum(x["latency_ms"] for x in ref.values())
        after = sum(x["latency_ms"] for x in gpu)
        tokens = sum(x["generated"] for x in gpu)
        out.append(
            {
                "mode": mode,
                "pairs": len(gpu),
                "generated_per_side": tokens,
                "host_ms": before,
                "gpu_ms": after,
                "speedup": before / after,
                "ci_low": low,
                "ci_high": high,
                "host_tps": 1000 * tokens / before,
                "gpu_tps": 1000 * tokens / after,
                "host_calls": sum(x["target_calls"] for x in ref.values()),
                "gpu_calls": sum(x["target_calls"] for x in gpu),
                "host_logit_rows": sum(x["logit_rows"] for x in ref.values()),
                "gpu_logit_rows": sum(x["logit_rows"] for x in gpu),
            }
        )
    (folder / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for name, values in [("summary", out), ("raw", data)]:
        with (folder / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=values[0])
            w.writeheader()
            w.writerows(values)
    print(json.dumps(out, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / time.strftime("results/top1-%Y%m%dT%H%M%SZ", time.gmtime()),
    )
    p.add_argument("--repeats", type=int, default=4)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("positive repeats required")
    if any(
        k.startswith("ASPEC_")
        for k in os.environ
        if k not in {"ASPEC_ROOT", "ASPEC_TEST_GPU"}
    ):
        p.error("unset diagnostic ASPEC_ overrides")
    cases = inputs("core-replacement")
    modes = ["baseline", "fixed8", "hardware"]
    repeats, tokens = args.repeats, 48
    if args.smoke:
        cases = [
            c
            for c in cases
            if c["category"] in {"zh", "long", "repeat", "completion"}
            and c["id"].endswith("-1")
        ]
        if len(cases) != 4:
            raise ValueError("missing smoke inputs")
        repeats, tokens = 1, 24
        modes = list(MODES)
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    git = (ROOT / ".git").exists()
    meta = {
        "seed": SEED,
        "repeats": repeats,
        "tokens": tokens,
        "modes": modes,
        "smoke": args.smoke,
        "cases": len(cases),
        "common_args": ARGS,
        "device_flag": "--hip-argmax",
        "source": execute(["git", "rev-parse", "HEAD"]) if git else None,
        "dirty": bool(execute(["git", "status", "--porcelain"])) if git else None,
        "binary_sha256": digest(BINARY),
        "model_sha256": digest(ROOT / "models/Qwen3-0.6B-Q8_0.gguf"),
        "hip_sha256": digest(ROOT / ".deps/runtime-hip/lib/libggml-hip.so"),
        "data_sha256": digest(ROOT / "benchmarks/data/core-replacement.jsonl"),
    }
    outputs = []
    refs = {}
    rng = random.Random(SEED)
    batches = 0
    raw = folder / "raw.jsonl"
    with contextlib.ExitStack() as stack, raw.open("w") as f:
        clients = {
            name: stack.enter_context(Client(*ARGS, *extra, exe=BINARY))
            for name, extra in [("host", []), ("gpu", ["--hip-argmax"])]
        }
        for mode in modes:
            warm = [
                c.ask(prompt="a b c a b c a b", max_tokens=12, **MODES[mode])
                for c in clients.values()
            ]
            if divergence(*warm):
                raise ValueError("warmup divergence")
        for repeat in range(repeats):
            order = list(cases)
            rng.shuffle(order)
            for idx, case in enumerate(order):
                pairs = [(name, mode) for name in clients for mode in modes]
                rng.shuffle(pairs)
                results = {}
                for name, mode in pairs:
                    out = clients[name].ask(
                        prompt=case["prompt"],
                        max_tokens=tokens,
                        trace=True,
                        **MODES[mode],
                    )
                    check(out)
                    if (out["runtime"]["argmax"] == "hip") != (name == "gpu"):
                        raise ValueError("wrong sampling path")
                    if name == "gpu":
                        batches += out["metrics"]["batched_calls"]
                    row = {
                        "case": case["id"],
                        "repeat": repeat,
                        "mode": mode,
                        "where": name,
                    }
                    print(
                        json.dumps({**row, "out": out}, ensure_ascii=False),
                        file=f,
                        flush=True,
                    )
                    outputs.append(
                        {
                            **row,
                            "generated": out["generated"],
                            **{
                                k: out["metrics"][k]
                                for k in (
                                    "latency_ms",
                                    "ttft_ms",
                                    "tpot_ms",
                                    "logit_rows",
                                    "target_rows",
                                    "target_calls",
                                )
                            },
                        }
                    )
                    results[name, mode] = out
                ref = refs.setdefault(case["id"], results["host", "baseline"])
                for key, out in results.items():
                    diff = divergence(ref, out)
                    if diff:
                        raise ValueError((case["id"], repeat, key, diff))
                print(
                    f"{repeat + 1}/{repeats} [{idx + 1}/{len(cases)}] {case['id']} ok",
                    flush=True,
                )
    if not batches:
        raise ValueError("no multi-row device verification")
    meta.update(
        records=len(outputs),
        mismatches=0,
        batched_gpu_calls=batches,
        raw_sha256=digest(raw),
    )
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    summary(folder, modes, repeats, cases, outputs)


if __name__ == "__main__":
    main()
