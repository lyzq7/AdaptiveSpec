#!/usr/bin/env python3
"""在解压的证据目录复核学习型草稿、设备贪心、合批和本地服务。无需模型与加速卡。"""

import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

from analyze import percentile, ratio_ci
from audit import require
from run import ROOT, check, digest

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments"))
from fetch import MODELS
from learned import CASES
from workloads import MODES, inputs


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def load(folder):
    info = json.loads((folder / "manifest.json").read_text())
    raw = folder / "raw.jsonl"
    require(info["raw_sha256"] == digest(raw), str(raw))
    rows = lines(raw)
    require(len(rows) == info["records"] and info["mismatches"] == 0, "sample count")
    return info, rows


def verify_csv(path, rows):
    with path.open(newline="") as f:
        table = list(csv.DictReader(f))
    require(table == [{k: str(v) for k, v in r.items()} for r in rows], path.name)


def verify_metrics(saved, expected):
    require(saved.keys() == expected.keys(), "unexpected summary fields")
    for k, value in expected.items():
        if isinstance(value, float):
            require(math.isclose(value, saved[k], rel_tol=1e-12), k)
        else:
            require(value == saved[k], k)


def verify_ids(ref, case, x):
    require(x["ok"] and len(x["ids"]) == x["generated"] > 0, "generated")
    require(
        all(type(t) is int and 0 <= t < x["runtime"]["vocab_size"] for t in x["ids"]),
        "token",
    )
    result = (x["ids"], x["stop"], x["prompt_tokens"])
    require(ref.setdefault(case, result) == result, (case, "ID or stop mismatch"))


def verify_learned(folder, gpu):
    meta, rows = load(folder)
    require(
        all(meta["sha256"][file] == sha for _, _, file, sha in MODELS.values()),
        "model hash",
    )
    require(
        meta["seed"] == 825
        and meta["threads"] == (4 if gpu else 6)
        and meta["gpu_layers"] == (99 if gpu else 0),
        "learned config",
    )
    plans = {
        "baseline": ("baseline", "none", 0),
        "aux-k3": ("fixed", "auxiliary", 3),
        "dflash2-k7": ("fixed", "dflash2", 7),
        "dflash2-k3": ("fixed", "dflash2", 3),
        "dflash2-tree": ("tree", "dflash2", 7),
    }
    rng = random.Random(meta["seed"])
    ref = {}
    expected = []
    for repeat in range(meta["repeats"]):
        cases = list(CASES)
        rng.shuffle(cases)
        for key in cases:
            names = list(plans)
            rng.shuffle(names)
            expected.extend((key, repeat, i, name) for i, name in enumerate(names))
    tree_batches = 0
    for x, point in zip(rows, expected, strict=True):
        require(
            tuple(x[k] for k in ("case", "repeat", "order", "name")) == point,
            "learned schedule",
        )
        require(
            (x["mode"], x["draft"], x["k"]) == plans[x["name"]], "draft implementation"
        )
        require(
            all(
                x["runtime"][k] == meta[k]
                for k in ("threads", "batch", "context", "gpu_layers")
            ),
            "learned runtime",
        )
        require(x["generated"] <= meta["tokens"], "maximum output")
        verify_ids(ref, x["case"], x)
        if x["mode"] != "tree":
            check(x)
        else:
            # 树的 rows 还包含输掉的分支，不能用线性验证器的 rows == 1 + proposed。
            trace = x["trace"]
            m = x["metrics"]
            require(m["target_calls"] == m["prefill_calls"] + len(trace), "tree calls")
            require(
                m["target_rows"] == x["prompt_tokens"] + sum(r["rows"] for r in trace),
                "tree rows",
            )
            require(
                1 + sum(r["emitted"] for r in trace) == x["generated"], "tree emitted"
            )
            for r in trace:
                require(
                    0 <= r["accepted"] <= r["proposed"] < r["rows"] <= meta["batch"],
                    "branch",
                )
                tree_batches += r["rows"] > r["proposed"] + 1
    require(tree_batches > 0, "missing actual tree")
    summary = json.loads((folder / "summary.json").read_text())
    require(summary.keys() == plans.keys(), "learned modes")
    verify_csv(
        folder / "summary.csv", [{"variant": k, **v} for k, v in summary.items()]
    )
    baseline = sum(r["metrics"]["latency_ms"] for r in rows if r["name"] == "baseline")
    for name in plans:
        group = [r for r in rows if r["name"] == name]
        metrics = [r["metrics"] for r in group]
        duration = sum(m["latency_ms"] for m in metrics)
        verify_metrics(
            summary[name],
            {
                "n": len(group),
                "total_ms": duration,
                "speedup": baseline / duration,
                "tokens_s": 1000 * sum(r["generated"] for r in group) / duration,
                "draft_ms": statistics.mean(m["draft_ms"] for m in metrics),
                "calls": sum(m["target_calls"] for m in metrics),
                "accepted": sum(m["accepted"] for m in metrics),
                "proposed": sum(m["proposed"] for m in metrics),
            },
        )
    return {
        "records": len(rows),
        "tree_multi_path_batches": tree_batches,
        "sha256": meta["raw_sha256"],
    }


def verify_top1(folder):
    meta, rows = load(folder)
    modes = meta["modes"]
    require(
        modes == ["baseline", "fixed8", "hardware"]
        and not meta["smoke"]
        and meta["seed"] == 73086,
        "top1 config",
    )
    require(
        meta["model_sha256"] == MODELS["target"][3]
        and meta["data_sha256"]
        == digest(ROOT / "benchmarks/data/core-replacement.jsonl"),
        "top1 hashes",
    )
    rng = random.Random(meta["seed"])
    expected = []
    for rep in range(meta["repeats"]):
        cases = inputs("core-replacement")
        rng.shuffle(cases)
        for c in cases:
            pairs = [(place, mode) for place in ("host", "gpu") for mode in modes]
            rng.shuffle(pairs)
            expected.extend((c["id"], rep, site, mode) for site, mode in pairs)
    ref = {}
    multi = 0
    table = []
    for r, point in zip(rows, expected, strict=True):
        require(
            tuple(r[k] for k in ("case", "repeat", "where", "mode")) == point,
            "top1 schedule",
        )
        x = r["out"]
        require(all(x[k] == v for k, v in MODES[r["mode"]].items()), "top1 mode")
        site = r["where"]
        rt = x["runtime"]
        require(
            rt["argmax"] == ("avx2" if site == "host" else "hip")
            and rt["sequences"] == 1
            and rt["gpu_layers"] == 99
            and not rt["flash"],
            "sampler",
        )
        check(x)
        verify_ids(ref, r["case"], x)
        if site == "gpu":
            multi += x["metrics"]["batched_calls"]
        table.append(
            {
                **{k: v for k, v in r.items() if k != "out"},
                "generated": x["generated"],
                **{
                    k: x["metrics"][k]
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
    require(multi == meta["batched_gpu_calls"] > 0, "device batches")
    verify_csv(folder / "raw.csv", table)
    summary = json.loads((folder / "summary.json").read_text())
    verify_csv(folder / "summary.csv", summary)
    for mode, saved in zip(modes, summary, strict=True):
        host = {
            (r["case"], r["repeat"]): r
            for r in table
            if r["where"] == "host" and r["mode"] == mode
        }
        gpu = [r for r in table if r["where"] == "gpu" and r["mode"] == mode]
        if mode != "hardware":
            for r in gpu:
                paired = host[r["case"], r["repeat"]]
                require(
                    all(
                        r[k] == paired[k]
                        for k in ("logit_rows", "target_rows", "target_calls")
                    ),
                    "different fixed work",
                )
        lo, hi = ratio_ci(host, gpu)
        before = sum(r["latency_ms"] for r in host.values())
        after = sum(r["latency_ms"] for r in gpu)
        tokens = sum(r["generated"] for r in gpu)
        verify_metrics(
            saved,
            {
                "mode": mode,
                "pairs": len(gpu),
                "generated_per_side": tokens,
                "host_ms": before,
                "gpu_ms": after,
                "speedup": before / after,
                "ci_low": lo,
                "ci_high": hi,
                "host_tps": 1000 * tokens / before,
                "gpu_tps": 1000 * tokens / after,
                "host_calls": sum(r["target_calls"] for r in host.values()),
                "gpu_calls": sum(r["target_calls"] for r in gpu),
                "host_logit_rows": sum(r["logit_rows"] for r in host.values()),
                "gpu_logit_rows": sum(r["logit_rows"] for r in gpu),
            },
        )
    return {
        "records": len(rows),
        "multi_row_gpu_calls": multi,
        "sha256": meta["raw_sha256"],
    }


def verify_batch(path):
    rows = lines(path)
    modes = ["serial", "prefix", "limited", "continuous"]
    require(len(rows) == 16, "batch trials")
    timings = {k: [] for k in modes}

    def signature(r):
        return [(q["ids"], q["stop"], q["prompt_tokens"]) for q in r["requests"]]

    truth = signature(next(r for r in rows if r["mode"] == "serial"))
    require(len(truth) == 8, "batch request count")
    total = sum(len(q[0]) for q in truth)
    work = sum(len(q[0]) + q[2] - 1 for q in truth)
    for i, r in enumerate(rows):
        trial = i // 4
        name = r["mode"]
        require(
            name == modes[(trial + 1 + i % 4) % 4] and trial == r["trial"],
            "batch rotation",
        )
        require(signature(r) == truth and r["tokens"] == total, "batch output")
        require(
            r["rows"] + r["reused"] == work
            and sum(q["reused"] for q in r["requests"]) == r["reused"],
            "prefix accounting",
        )
        require((r["reused"] > 0) == (name == "prefix"), "prefix hits")
        if name in ("limited", "continuous"):
            limit = 384 if name == "limited" else 1536
            require(
                0 < r["peak_kv_bytes"] <= r["reserved_bytes"] <= 114688 * limit,
                "KV admission",
            )
            require(
                1 < r["peak_active"] <= 4
                and 0 < r["joined"] <= 7
                and 0 < r["mixed"] <= r["shared_steps"] <= r["calls"],
                "batch overlap",
            )
        require(math.isfinite(r["latency_ms"]) and r["latency_ms"] > 0, "batch time")
        timings[name].append(r["latency_ms"])
    medians = {name: statistics.median(t) for name, t in timings.items()}
    return {
        "samples": len(rows) * len(truth),
        "tokens_per_group": total,
        "median_ms": medians,
        "median_speedup": {name: medians["serial"] / t for name, t in medians.items()},
        "sha256": digest(path),
    }


def verify_http(stem):
    report = json.loads(Path(str(stem) + ".json").read_text())
    events = lines(Path(str(stem) + ".jsonl"))
    require(
        events[0]["event"] == "listening"
        and events[0]["address"] == "127.0.0.1"
        and events[-1]["event"] == "stopped",
        "service lifecycle",
    )
    state = report["metrics"]
    require(
        state == events[-1]["metrics"]
        and state["closed"]
        and not (state["depth"] or state["active"]),
        "service cleanup",
    )
    require(
        sum(state[k] for k in ("completed", "failed", "cancelled", "timeouts"))
        == state["submitted"],
        "service totals",
    )
    require(
        state["high_water"] == state["capacity"] == 4
        and min(
            state[k] for k in ("duplicates", "busy", "timeouts", "cancelled", "failed")
        )
        >= 1,
        "fault injection",
    )
    records = report["requests"]
    n = report["checked"]
    require(
        len(records) == n and n >= 100 and report["parallel_clients"] == 4,
        "stress population",
    )
    require(
        len({r["serial"] for r in records}) == n and state["completed"] == n + 1,
        "service serials",
    )
    ok = {
        e["serial"]: e for e in events if e["event"] == "request" and e["code"] == "ok"
    }
    require(len(ok) == n + 1, "request log")
    controls = {}
    extra = []
    for i, r in enumerate(records):
        require(
            r["index"] == i and r["variant"] == list(MODES)[i % len(MODES)],
            "stress rotation",
        )
        require(ok[r["serial"]]["status"] == 200, "HTTP 200")
        sig = (r["ids"], r["stop"])
        require(
            controls.setdefault(i % 5, sig) == sig and len(r["ids"]) == 12,
            "request isolation",
        )
        require(
            all(
                math.isfinite(r[k]) and r[k] >= 0
                for k in ("queue_ms", "service_ms", "wall_ms")
            ),
            "request timing",
        )
        extra.append(r["wall_ms"] - r["queue_ms"] - r["service_ms"])
    require(
        state["tokens"] == 8 + sum(len(r["ids"]) for r in records),
        "generated token total",
    )
    require(
        statistics.median(x["wall_ms"] for x in records) == report["p50_ms"],
        "wall median",
    )
    result = {
        "checked": n,
        "max_residual_ms": max(extra),
        "min_residual_ms": min(extra),
        "sha256": digest(Path(str(stem) + ".json")),
    }
    for k in ("wall_ms", "queue_ms", "service_ms"):
        result[k] = {
            name: percentile([x[k] for x in records], q)
            for name, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1))
        }
    if "precalibrated" in report:
        series = sorted(records, key=lambda x: x["serial"])
        first = next(r for r in series if r["variant"] == "hardware")
        ms = first["calibration_ms"]
        pre = report["precalibrated"]
        require(
            ms > 0
            and events[0]["device"]["calibration_ms"]
            == report["initial_calibration_ms"]
            == (ms if pre else 0),
            "startup",
        )
        for r in series:
            require(
                r["calibration_ms"]
                == (ms if pre or r["serial"] >= first["serial"] else 0),
                "calibration reuse",
            )
            require(
                r["service_ms"] >= r["request_ms"] >= r["latency_ms"] > 0,
                "nested timings",
            )
        if not pre:
            require(first["request_ms"] - first["latency_ms"] >= ms, "lazy calibration")
        result.update(
            precalibrated=pre,
            startup_ms=report["startup_ms"],
            calibration_ms=ms,
            first_hardware_ms=first["service_ms"],
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "results")
    p.add_argument(
        "--service",
        nargs="+",
        default=["stress"],
        help="service runs, without extension",
    )
    args = p.parse_args()
    root = args.root
    for device in ("cpu", "hip"):
        print(
            json.dumps(
                {
                    f"learned-{device}": verify_learned(
                        root / "final" / f"learned-{device}", device == "hip"
                    )
                }
            )
        )
        print(
            json.dumps(
                {
                    f"batch-{device}": verify_batch(
                        root / "micro" / f"batch-{device}-precise.jsonl"
                    )
                }
            )
        )
    print(json.dumps({"top1": verify_top1(root / "final/top1")}))
    for stem in args.service:
        print(json.dumps({stem: verify_http(root / "service" / stem)}))


if __name__ == "__main__":
    main()
