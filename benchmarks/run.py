#!/usr/bin/env python3
"""重复、分组配对、每组随机交错。测量与分析分开，原始输出永不因较慢而删除。"""

import argparse
import contextlib
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from client import Client
from telemetry import Adapter
from workloads import MODES, divergence, inputs


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "hip", "cuda"], default="cpu")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument("--threads", type=int)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--seed", type=int, default=20261226)
    p.add_argument("--out", type=Path, required=True)
    tests = p.add_mutually_exclusive_group()
    tests.add_argument(
        "--ablation", action="store_true", help="开发集三模式收益筛选消融"
    )
    tests.add_argument(
        "--match-ablation", action="store_true", help="仅开发集，对照双项和三项后缀下限"
    )
    p.add_argument("--quick", action="store_true", help="开发集两条输入供冒烟验证")
    p.add_argument("--original", type=Path, help="导入后本地未跟踪的 24 条原集")
    a = p.parse_args()
    if a.threads is None:
        a.threads = 8 if a.device == "cpu" else 4
    if a.repeats < 1 or not 1 <= a.tokens < a.context:
        p.error("invalid repeats or token budget")
    if a.original and (a.quick or a.ablation or a.match_ablation):
        p.error("original data is evaluation-only")
    if any(
        k in os.environ
        for k in [
            "ASPEC_CPU_NATIVE",
            "ASPEC_CPU_NATIVE_DOT",
            "ASPEC_CPU_NATIVE_SUM",
            "ASPEC_SCALAR",
            "ASPEC_HIP_NATIVE",
            "ASPEC_HIP_Q8_ONLY",
            "ASPEC_HIP_NATIVE_DOT",
            "ASPEC_HIP_NATIVE_SUM",
            "ASPEC_HIP_SHAPES",
            "ASPEC_LLAMA_VERBOSE",
        ]
    ):
        p.error("unset diagnostic overrides for benchmark")
    return a


def execute(cmd):
    return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()


def check(r):
    m = r["metrics"]
    ids = r["ids"]
    if (
        r["generated"] != len(ids)
        or not ids
        or r["stop"] not in ("length", "eos", "context")
    ):
        raise ValueError("invalid output size/stop")
    if r["mode"] == "baseline":
        calls = rows = len(ids) - 1
    else:
        trace = r["trace"]
        calls = len(trace)
        rows = sum(s["rows"] for s in trace)
        if any(
            s["rows"] != s["proposed"] + 1
            or not 0
            <= s["accepted"]
            <= s["proposed"]
            <= s["candidate"]
            <= s["requested"]
            for s in trace
        ):
            raise ValueError("invalid verification trace")
        if sum(s["emitted"] for s in trace) + 1 != len(ids):
            raise ValueError("token accounting")
    if (
        calls + m["prefill_calls"] != m["target_calls"]
        or rows + r["prompt_tokens"] != m["target_rows"]
    ):
        raise ValueError("forward accounting")
    if not 0 < m["ttft_ms"] <= m["latency_ms"] or m["peak_rss_kib"] < m["rss_kib"]:
        raise ValueError("metric accounting")


def get_data(a):
    if a.original:
        data = [json.loads(line) for line in a.original.read_text().splitlines()]
        if len(data) != 24 or len({v["id"] for v in data}) != 24:
            raise ValueError("expected 24 unique IDs")
        return [dict(item, split="original") for item in data]
    splits = (
        ["core-replacement"]
        if a.ablation or a.quick or a.match_ablation
        else ["core-replacement", "holdout", "extension"]
    )
    data = [dict(item, split=s) for s in splits for item in inputs(s)]
    if len({d["id"] for d in data}) != len(data):
        raise ValueError("duplicate workload id")
    return (
        [data[0], next(x for x in data if x["category"] == "repeat")]
        if a.quick
        else data
    )


def dump(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def main():
    a = args()
    dest = a.out.resolve()
    if a.original and (ROOT / "results") not in dest.parents:
        raise ValueError("original outputs must be in ignored results/")
    dest.mkdir(parents=True, exist_ok=False)
    data = get_data(a)
    variants = (
        MODES
        if not a.ablation
        else {
            "baseline": MODES["baseline"],
            "ungated": {"mode": "hardware", "gate": False},
            "hardware": MODES["hardware"],
        }
    )
    if a.match_ablation:
        variants = {
            "baseline": MODES["baseline"],
            "hardware": MODES["hardware"],
            "min3": {"mode": "hardware", "min_match": 3},
        }
    model = "models/Qwen3-0.6B-Q8_0.gguf"
    exe = f"build/{'release' if a.device == 'cpu' else a.device}/aspec"
    opts = [
        "--threads",
        a.threads,
        "--context",
        a.context,
        "--batch",
        256,
        "--model",
        model,
        "--gpu-layers",
        0 if a.device == "cpu" else 99,
        "--calibrate",
    ]
    git = (ROOT / ".git").exists()
    meta = {
        "device": a.device,
        "seed": a.seed,
        "repeats": a.repeats,
        "tokens": a.tokens,
        "threads": a.threads,
        "args": opts,
        "model_sha256": digest(ROOT / model),
        "engine_sha256": digest(ROOT / exe),
        "llama_sha256": digest(ROOT / f".deps/runtime-{a.device}/lib/libllama.so"),
        "cpu_kernels_sha256": digest(
            ROOT / f".deps/runtime-{a.device}/lib/libggml-cpu.so"
        ),
        "source": execute(["git", "rev-parse", "HEAD"]) if git else None,
        "dirty": bool(
            execute(
                [
                    "git",
                    "status",
                    "--porcelain",
                    "--",
                    "apps",
                    "include",
                    "src",
                    "benchmarks",
                    "configs",
                    "python",
                    "CMakeLists.txt",
                    "CMakePresets.json",
                ]
            )
        )
        if git
        else None,
        "variants": variants,
        "cases": len(data),
        "dataset_hash": hashlib.sha256(
            json.dumps(data, sort_keys=True).encode()
        ).hexdigest(),
        "warmup_per_variant": 1,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if a.device == "hip":
        meta["hip_sha256"] = digest(ROOT / ".deps/runtime-hip/lib/libggml-hip.so")
    dump(dest / "manifest.json", meta)
    rng = random.Random(a.seed)
    rows = []
    ref = {}
    failures = []
    sample = Adapter() if a.device == "hip" else contextlib.nullcontext()
    with (
        sample as adapter,
        Client(*opts, exe=exe) as client,
        (dest / "raw.jsonl").open("x") as raw,
    ):
        for v in variants.values():
            r = client.ask(
                prompt="one two three one two three one two three one",
                max_tokens=16,
                trace=True,
                **v,
            )
            check(r)
        meta["runtime"] = r["runtime"]
        meta["adapter_status"] = (
            adapter.error or "host adapter counters" if adapter else "not sampled"
        )
        meta["load_ms"] = next(
            (
                x["ms"]
                for x in client.events
                if isinstance(x, dict) and x.get("event") == "loaded"
            ),
            None,
        )
        dump(dest / "manifest.json", meta)
        for repeat in range(a.repeats):
            cases = data[:]
            rng.shuffle(cases)
            for idx, item in enumerate(cases):
                names = list(variants)
                rng.shuffle(names)
                batch = []
                for order, name in enumerate(names):
                    start = time.time_ns() / 1e6
                    t = time.perf_counter_ns()
                    result = client.ask(
                        prompt=item["prompt"],
                        trace=True,
                        max_tokens=a.tokens,
                        timeout_ms=180000,
                        **variants[name],
                    )
                    ipc_ms = (time.perf_counter_ns() - t) / 1e6
                    end = time.time_ns() / 1e6
                    if adapter:
                        result["metrics"].update(adapter.between(start, end))
                    check(result)
                    batch.append(
                        {
                            "case": item["id"],
                            "split": item["split"],
                            "category": item["category"],
                            "variant": name,
                            "repeat": repeat,
                            "order": order,
                            "group_order": idx,
                            "ipc_ms": ipc_ms,
                            "start_ms": start,
                            "end_ms": end,
                            "out": result,
                        }
                    )
                baseline = next(x["out"] for x in batch if x["variant"] == "baseline")
                reference = ref.setdefault(item["id"], baseline)
                for row in batch:
                    bad = divergence(reference, row["out"])
                    row["diff"] = bad
                    if bad:
                        failures.append([item["id"], repeat, row["variant"], bad])
                    row["speedup"] = (
                        baseline["metrics"]["latency_ms"]
                        / row["out"]["metrics"]["latency_ms"]
                    )
                    raw.write(
                        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    rows.append(row)
                raw.flush()
                print(
                    f"{a.device} {repeat + 1}/{a.repeats} [{idx + 1}/{len(cases)}] {item['id']} mismatches={len(failures)}",
                    flush=True,
                )
    if adapter:
        with (dest / "adapter.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_ms", "busiest_engine_pct", "dedicated_mib"])
            w.writerows(adapter.rows)
    flat = []
    for r in rows:
        v = r["out"]
        line = {
            k: r[k]
            for k in (
                "case",
                "split",
                "category",
                "variant",
                "repeat",
                "order",
                "group_order",
                "speedup",
                "ipc_ms",
            )
        }
        line.update({k: v[k] for k in ("prompt_tokens", "generated", "stop")})
        line.update(v["metrics"])
        line["identical"] = r["diff"] is None
        flat.append(line)
    with (dest / "raw.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    dump(dest / "raw.json", flat)
    dump(dest / "differences.json", failures)
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta.update(
        records=len(rows),
        mismatches=len(failures),
        raw_sha256=digest(dest / "raw.jsonl"),
    )
    dump(dest / "manifest.json", meta)
    # 一次重放全部自适应日志，不需要重新加载 GGUF。
    decisions = [
        r["out"] for r in rows if r["out"]["mode"] in ["hardware", "cost", "acceptance"]
    ]
    proc = subprocess.run(
        [str(ROOT / exe), "--replay"],
        check=False,
        input="".join(json.dumps(x) + "\n" for x in decisions),
        text=True,
        capture_output=True,
    )
    (dest / "replay.jsonl").write_text(proc.stdout)
    replayed = [json.loads(x) for x in proc.stdout.splitlines()]
    if (
        proc.returncode
        or len(decisions) != len(replayed)
        or any(
            not w["ok"] or w["verified_rounds"] != len(v["trace"])
            for v, w in zip(decisions, replayed)
        )
    ):
        raise RuntimeError("replay failed")
    print({"rows": len(rows), "mismatches": len(failures), "replayed": len(replayed)})
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
