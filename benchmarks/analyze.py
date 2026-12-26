#!/usr/bin/env python3
"""按输入聚类自举，避免把同一条 prompt 的多轮测量当成不同样本。"""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


def percentile(xs, p):
    if not xs:
        return None
    ordered = sorted(xs)
    f = (len(xs) - 1) * p
    lo = math.floor(f)
    return ordered[lo] + (ordered[math.ceil(f)] - ordered[lo]) * (f - lo)


def ratio_ci(ref, rows, seed=552):
    per_prompt = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        pair = per_prompt[r["case"]]
        pair[0] += ref[r["case"], r["repeat"]]["latency_ms"]
        pair[1] += r["latency_ms"]
    if len(per_prompt) < 5:
        return [None, None]
    pairs = list(per_prompt.values())
    rng = random.Random(seed)
    trials = []
    for _ in range(2000):
        sample = rng.choices(pairs, k=len(pairs))
        trials.append(sum(p[0] for p in sample) / sum(p[1] for p in sample))
    return percentile(trials, 0.025), percentile(trials, 0.975)


def aggregate(ref, rows):
    def total(key):
        return sum(x[key] for x in rows)

    def avg(key):
        return total(key) / len(rows)

    lat = [x["latency_ms"] for x in rows]
    t0 = [x["ttft_ms"] for x in rows]
    n = len(rows)
    baseline = sum(ref[x["case"], x["repeat"]]["latency_ms"] for x in rows)
    attempts = total("batched_calls")
    proposed = total("proposed")
    generated = total("generated")
    gpu = [x for x in rows if x.get("gpu_samples", 0)]
    samples = sum(x["gpu_samples"] for x in gpu)
    low, high = ratio_ci(ref, rows)
    return {
        "n": n,
        "cases": len({x["case"] for x in rows}),
        "tokens": generated,
        "total_ms": sum(lat),
        "speedup": baseline / sum(lat),
        "ci_low": low,
        "ci_high": high,
        "paired_wins": sum(
            x["latency_ms"] < ref[x["case"], x["repeat"]]["latency_ms"] for x in rows
        ),
        "tokens_s": 1000 * generated / sum(lat),
        "ttft_ms": avg("ttft_ms"),
        "tpot_ms": (sum(lat) - sum(t0)) / (generated - n) if generated > n else None,
        "mean_ms": avg("latency_ms"),
        "p50_ms": statistics.median(lat),
        "p95_ms": percentile(lat, 0.95) if n >= 40 else None,
        "p99_ms": percentile(lat, 0.99) if n >= 100 else None,
        "request_ms": avg("request_ms"),
        "ipc_ms": avg("ipc_ms"),
        "prefill_ms": avg("prefill_ms"),
        "draft_ms": avg("draft_ms"),
        "verify_ms": avg("verify_ms"),
        "rollback_ms": avg("rollback_ms"),
        "sample_ms": avg("sample_ms"),
        "target_calls": total("target_calls"),
        "calls_per_request": avg("target_calls"),
        "rows": total("target_rows"),
        "accepted": total("accepted"),
        "proposed": proposed,
        "trimmed": total("trimmed"),
        "acceptance": total("accepted") / proposed if proposed else None,
        "mean_accepted": total("accepted") / attempts if attempts else None,
        "batched_calls": attempts,
        "switches": total("switches"),
        "rss_mib": max(x["rss_kib"] for x in rows) / 1024,
        "process_peak_mib": max(x["peak_rss_kib"] for x in rows) / 1024,
        "cpu_pct": sum(x["cpu_pct"] * x["latency_ms"] for x in rows) / sum(lat),
        "gpu_pct": sum(x["gpu_pct"] * x["gpu_samples"] for x in gpu) / samples
        if samples
        else None,
        "vram_mib": max((x["vram_mib"] for x in gpu), default=None),
        "gpu_samples": samples,
        "requests_with_gpu_samples": len(gpu),
        "mismatch": sum(not x["identical"] for x in rows),
    }


def read(path):
    manifest = json.loads((path / "manifest.json").read_text())
    rows = json.loads((path / "raw.json").read_text())
    variants = manifest["variants"]
    length = manifest["repeats"] * manifest["cases"] * len(variants)
    pairs = {(row["case"], row["repeat"], row["variant"]) for row in rows}
    if len(rows) != length or len(pairs) != length or manifest["records"] != length:
        raise ValueError("incomplete experiment")
    if (
        hashlib.sha256((path / "raw.jsonl").read_bytes()).hexdigest()
        != manifest["raw_sha256"]
    ):
        raise ValueError("raw file changed")
    if manifest["mismatches"] or any(not r["identical"] for r in rows):
        raise ValueError("token mismatch, inspect differences.json")
    ref = {(r["case"], r["repeat"]): r for r in rows if r["variant"] == "baseline"}
    expected = {(i, j, k) for i, j in ref for k in variants}
    if expected != pairs:
        raise ValueError("incomplete pairs")
    return manifest, rows, ref


def analyze(path):
    meta, rows, ref = read(path)
    groups = defaultdict(list)
    for row in rows:
        for scope, key in [
            ("total", "all"),
            ("split", row["split"]),
            ("category", row["category"]),
            ("case", row["case"]),
        ]:
            groups[scope, key, row["variant"]].append(row)
    summary = {k: {} for k in ("total", "split", "category", "case")}
    flat = []
    for (scope, key, name), group in sorted(groups.items()):
        metrics = aggregate(ref, group)
        summary[scope].setdefault(key, {})[name] = metrics
        flat.append(dict(scope=scope, group=key, variant=name, **metrics))
    (path / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (path / "breakdown.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    for name in meta["variants"]:
        x = summary["total"]["all"][name]
        print(
            meta["device"],
            name,
            x["n"],
            f"{x['tokens_s']:.2f} tok/s  {x['speedup']:.4f}x  CI",
            *[round(x[k], 3) if x[k] else None for k in ["ci_low", "ci_high"]],
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    for folder in p.parse_args().runs:
        analyze(folder)
