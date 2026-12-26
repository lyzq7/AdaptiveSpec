#!/usr/bin/env python3
"""在本机只读复核交付证据。仅需 Python 标准库，默认不启动任何推理程序。"""

import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from analyze import aggregate, read
from audit import audit, require
from report import generate
from run import MODES, ROOT
from verify_extras import (
    MODELS,
    inputs,
    verify_batch,
    verify_http,
    verify_learned,
    verify_top1,
)

SPLITS = {"core-replacement": 24, "holdout": 16, "extension": 8}
STUDIES = {
    "final": ("3fdacf8", MODES),
    "ablation": (
        "4bcbc70",
        {
            "baseline": MODES["baseline"],
            "ungated": {"mode": "hardware", "gate": False},
            "hardware": MODES["hardware"],
        },
    ),
    "match": (
        "10eb671",
        {
            "baseline": MODES["baseline"],
            "hardware": MODES["hardware"],
            "min3": {"mode": "hardware", "min_match": 3},
        },
    ),
}
SERVICES = ["stress", "lazy-a", "warm-a", "warm-b", "lazy-b"]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_matrix(folder, study, device, replay_exe):
    # 输入文件散列、case 到集合的归属及当时的顺序均要检查。自举时保留原测量顺序。
    spec = SPLITS if study == "final" else {"core-replacement": 24}
    prompts = [dict(it, split=s) for s in spec for it in inputs(s)]
    expected = {(it["id"], it["category"], it["split"]) for it in prompts}
    data_hash = hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()
    meta, rows, ref = read(folder)
    commit, variants = STUDIES[study]
    require(
        meta["source"].startswith(commit)
        and meta["variants"] == variants
        and meta["dirty"] is (study == "ablation" and device == "hip"),
        "study provenance",
    )
    require(Counter(r["split"] for r in prompts) == spec, "split sizes")
    require(len({r["prompt"] for r in prompts}) == len(prompts), "split collision")
    require(
        len(expected) == meta["cases"]
        and {(r["case"], r["category"], r["split"]) for r in rows} == expected
        and meta["dataset_hash"] == data_hash
        and meta["model_sha256"] == MODELS["target"][-1]
        and meta["device"] == device
        and meta["tokens"] == 48
        and meta["records"] == (1680 if study == "final" else 216),
        str(folder),
    )
    report = audit(folder, replay_exe)
    grouped = defaultdict(list)
    for row in rows:
        for key in ["total", "split", "category", "case"]:
            group = row[key] if key != "total" else "all"
            grouped[(key, group, row["variant"])].append(row)
    summary = defaultdict(dict)
    flat = []
    for (key, group, variant), items in sorted(grouped.items()):
        stats = aggregate(ref, items)
        summary[key].setdefault(group, {})[variant] = stats
        flat.append(
            {
                k: "" if v is None else str(v)
                for k, v in dict(
                    scope=key, group=group, variant=variant, **stats
                ).items()
            }
        )
    require(summary == load_json(folder / "summary.json"), f"{folder}/summary")
    with (folder / "breakdown.csv").open(newline="", encoding="utf-8") as stream:
        require(list(csv.DictReader(stream)) == flat, f"{folder}/breakdown")
    return report


def verify_logits(file):
    with file.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require(
        Counter(r["case"] for r in rows)
        == {"path": 1, "sibling": 1, "shift": 15, "decode": 469},
        file.name,
    )
    require(
        all(
            int(r["changed_logits"]) == 0
            and float(r["max_abs"]) == float(r["rmse"]) == 0.0
            and r["ref_top1"] == r["batch_top1"]
            for r in rows
        ),
        f"{file.name} values",
    )
    return len(rows)


def verify_coverage(path):
    cov = load_json(path)
    for name in ("line", "branch", "function"):
        for suffix in ("total", "covered"):
            key = name + "_" + suffix
            require(sum(it[key] for it in cov["files"]) == cov[key], key)
    covered, total = cov["line_covered"], cov["line_total"]
    require(0 < total and total * 0.85 <= covered <= total, "core coverage")
    require(round(100 * covered / total, 1) == cov["line_percent"], "gcovr ratio")
    return f"{covered}/{total}"


def verify_report(results):
    # 报告生成器写入新临时目录，杜绝重写已有原始证据或随代码分发的版本。
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        generate(results / "final", out)
        for path in out.rglob("*"):
            if not path.is_file():
                continue
            doc = ROOT / "docs" / path.relative_to(out)
            if path.suffix == ".png":
                require(path.read_bytes() == doc.read_bytes(), doc.name)
            else:
                require(
                    path.read_text(encoding="utf-8") == doc.read_text(encoding="utf-8"),
                    doc.name,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "results")
    p.add_argument(
        "--replay-exe", type=Path, help="另用指定的本机 CLI 重放全部自适应日志"
    )
    opts = p.parse_args()
    root = opts.root
    count = rounds = 0
    for study in ["final", "ablation", "match"]:
        for device in ["cpu", "hip"]:
            item = verify_matrix(root / study / device, study, device, opts.replay_exe)
            print(study, device, item["records"], "records OK", flush=True)
            count += item["records"]
            rounds += item["verified_rounds"]
    verify_report(root)
    total_logits = 0
    for device in ["cpu", "hip"]:
        label = "cpu-full" if device == "cpu" else "hip-precise"
        total_logits += verify_logits(root / "checks" / f"{label}-logits.csv")
        verify_learned(root / "final" / f"learned-{device}", device == "hip")
        verify_batch(root / "micro" / f"batch-{device}-precise.jsonl")
    verify_top1(root / "final/top1")
    for service in SERVICES:
        verify_http(root / "service" / service)
    print(
        json.dumps(
            {
                "matrix_requests": count,
                "adaptive_rounds": rounds,
                "cli_replay": opts.replay_exe is not None,
                "logit_rows": total_logits,
                "core_covered": verify_coverage(root / "quality/core.json"),
                "service_runs": len(SERVICES),
                "benchmark_report_matches": True,
            }
        )
    )


if __name__ == "__main__":
    main()
