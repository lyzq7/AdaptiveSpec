#!/usr/bin/env python3
"""不加载模型，独立核对三种原始格式、逐 token、模式顺序、计数和回放文件。"""

import argparse
import csv
import json
import math
import random
import subprocess
from pathlib import Path

from analyze import read
from run import check


def require(ok, stage):
    if not ok:
        raise ValueError(f"invalid benchmark evidence: {stage}")


def audit(path, replay_exe=None):
    meta, table, ref = read(path)
    rows = [json.loads(line) for line in (path / "raw.jsonl").read_text().splitlines()]
    with (path / "raw.csv").open(newline="") as f:
        csv_rows = list(csv.DictReader(f))
    require(len(rows) == len(table) == len(csv_rows), "format lengths")
    require(not json.loads((path / "differences.json").read_text()), "differences")
    variants = meta["variants"]
    events = []
    keys = [
        "case",
        "split",
        "category",
        "variant",
        "repeat",
        "order",
        "group_order",
        "speedup",
        "ipc_ms",
    ]
    examples = {}
    observed = {}
    truth = {}
    for idx, (item, row, saved) in enumerate(zip(rows, table, csv_rows, strict=True)):
        v = item["out"]
        check(v)
        case = item["case"]
        opt = variants[item["variant"]]
        require(all(v[key] == value for key, value in opt.items()), (idx, "mode"))
        require(v["runtime"] == meta["runtime"], (idx, "runtime drift"))
        require(
            v["generated"] <= meta["tokens"]
            and all(
                type(t) is int and 0 <= t < meta["runtime"]["vocab_size"]
                for t in v["ids"]
            ),
            (idx, "ID bounds"),
        )
        require(item["diff"] is None and v["ok"], (idx, "response"))
        metrics = v["metrics"]
        require(
            all(x is None or math.isfinite(x) for x in metrics.values()),
            (idx, "non-finite metric"),
        )
        expected = {k: item[k] for k in keys}
        expected.update({k: v[k] for k in ("prompt_tokens", "generated", "stop")})
        expected.update(metrics)
        expected["identical"] = True
        require(row == expected, (idx, "JSON vs JSONL"))
        require(
            saved
            == {k: "" if val is None else str(val) for k, val in expected.items()},
            (idx, "CSV vs JSON"),
        )
        require(
            item["speedup"]
            == ref[case, item["repeat"]]["latency_ms"] / metrics["latency_ms"],
            (idx, "paired speed"),
        )
        order = item["repeat"], item["group_order"]
        require(examples.setdefault(order, case) == case, (idx, "order"))
        seen = observed.setdefault(order, [])
        require(item["order"] == len(seen), (idx, "variant position"))
        seen.append(item["variant"])
        if v["mode"] == "baseline":
            truth.setdefault(
                case,
                (
                    v["ids"],
                    v["stop"],
                    v["prompt_tokens"],
                    item["category"],
                    item["split"],
                ),
            )
        if v["mode"] in ["hardware", "acceptance", "cost"]:
            events.append(v)
    require(len(truth) == meta["cases"], "case count")
    for item in rows:
        v = item["out"]
        require(
            truth[item["case"]]
            == (
                v["ids"],
                v["stop"],
                v["prompt_tokens"],
                item["category"],
                item["split"],
            ),
            (item["case"], "token equality"),
        )
    rng = random.Random(meta["seed"])
    first = None
    for repeat in range(meta["repeats"]):
        # 由第一轮的置换反推清单顺序，再对其余轮次独立重演。
        positions = list(range(meta["cases"]))
        rng.shuffle(positions)
        if first is None:
            first = [None] * len(positions)
            for i, p in enumerate(positions):
                first[p] = examples[repeat, i]
        for i, p in enumerate(positions):
            names = list(variants)
            rng.shuffle(names)
            require(
                observed[repeat, i] == names and examples[repeat, i] == first[p],
                (repeat, i, "seed order"),
            )
    expected = [{"ok": True, "verified_rounds": len(v["trace"])} for v in events]
    replay = [
        json.loads(line) for line in (path / "replay.jsonl").read_text().splitlines()
    ]
    require(replay == expected, "original replay")
    if replay_exe is not None:
        proc = subprocess.run(
            [replay_exe.resolve(), "--replay"],
            text=True,
            input="".join(json.dumps(v) + "\n" for v in events),
            capture_output=True,
            check=True,
            timeout=120,
        )
        require(
            [json.loads(line) for line in proc.stdout.splitlines()] == expected,
            "new replay",
        )
    return {
        "device": meta["device"],
        "records": len(rows),
        "cases": len(truth),
        "matched_responses": len(rows) - len(ref),
        "replayed": len(events),
        "verified_rounds": sum(r["verified_rounds"] for r in replay),
        "current_exe_rechecked": replay_exe is not None,
        "raw_sha256": meta["raw_sha256"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--replay-exe", type=Path)
    args = p.parse_args()
    for folder in args.folders:
        print(json.dumps(audit(folder, args.replay_exe)))
