#!/usr/bin/env python3
"""在本机只读复核交付证据。仅需 Python 标准库，默认不启动任何推理程序。"""

import argparse
import csv
import hashlib
import json
import sys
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

sys.path.insert(0, str(ROOT / "tests/correctness"))
from boundary import verify_boundary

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


def verify_clean(results):
    """独立目录的结果与当前 CTest 对照，逐字节比较汇总 CSV，不宣称库本身相同。"""
    q = results / "quality"
    builds = load_json(q / "fresh-comparison.json")
    require([item["device"] for item in builds] == ["cpu", "hip"], "fresh targets")
    require(
        (q / "clean-source.txt").read_text().strip()
        == "de0697b0b4f865b4e2372e4480de009337f3d689",
        "clean source",
    )
    count = 0
    for record in builds:
        device = record["device"]
        cpu = device == "cpu"
        tag = "release" if cpu else "hip"
        name, passed = ("clean-build.log", 11) if cpu else ("clean-hip.log", 10)
        log = (q / name).read_text()
        require(
            f"100% tests passed, 0 tests failed out of {passed}" in log
            and f"runtime-{device} ggml_commit() = 7b923e60af99-aspec" in log,
            "clean build log",
        )
        scratch = q / f"clean-{device}-logits.csv"
        current = results / "checks" / f"{tag}-logit-test.csv"
        raw = scratch.read_bytes()
        require(
            raw == current.read_bytes()
            and hashlib.sha256(raw).hexdigest() == record["logit_csv_sha256"],
            "fresh logits table",
        )
        checked = verify_logits(scratch)
        require(checked == record["logit_rows"], "fresh scores")
        count += checked
        expected = {"libggml-base.so", "libggml-cpu.so", "libggml.so", "libllama.so"}
        if not cpu:
            expected.add("libggml-hip.so")
        require(record["libraries"].keys() == expected, "clean libraries")
        for key, pair in record["libraries"].items():
            a, b = pair["workspace"], pair["clean"]
            require(
                all(
                    a[field] == b[field]
                    for field in (
                        "dynamic_symbols",
                        "hip_cuid_symbols",
                        "names_except_hip_cuid_sha256",
                        "text_bytes",
                    )
                )
                and a["hip_cuid_symbols"] == (150 if key == "libggml-hip.so" else 0),
                "fresh symbol inventory",
            )
    return count


def verify_smoke(results, replay_exe):
    # 快速检查与大样本结果分开，按可执行文件摘要确认边界测试和快速检查用同一版本。
    core = [dict(case, split="core-replacement") for case in inputs("core-replacement")]
    subset = [core[0], next(item for item in core if item["category"] == "repeat")]
    prompt_hash = hashlib.sha256(
        json.dumps(subset, sort_keys=True).encode()
    ).hexdigest()
    count = 0
    for device in ("cpu", "hip"):
        path = results / ("smoke-final-" + device)
        meta = load_json(path / "manifest.json")
        edge = load_json(results / "boundary" / device / "manifest.json")
        require(
            meta["source"] == "75c8d6e547b0b907fe51a89d696c9130072bfb41"
            and meta["dirty"] is False
            and meta["variants"] == MODES
            and meta["device"] == device
            and meta["tokens"] == 24
            and meta["repeats"] == 1
            and meta["model_sha256"] == MODELS["target"][-1]
            and meta["dataset_hash"] == prompt_hash
            and meta["engine_sha256"] == edge["engine_sha256"],
            "smoke build or dataset",
        )
        item = audit(path, replay_exe)
        require(
            item["cases"] == 2
            and item["matched_responses"] == 12
            and item["records"] == 14,
            "smoke result count",
        )
        count += item["records"]
    return count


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
    edges = [
        verify_boundary(root / "boundary" / side, side, opts.replay_exe)
        for side in ("cpu", "hip")
    ]
    for service in SERVICES:
        verify_http(root / "service" / service)
    print(
        json.dumps(
            {
                "matrix_requests": count,
                "adaptive_rounds": rounds,
                "cli_replay": opts.replay_exe is not None,
                "logit_rows": total_logits,
                "fresh_logit_rows": verify_clean(root),
                "core_covered": verify_coverage(root / "quality/core.json"),
                "service_runs": len(SERVICES),
                "boundary": edges,
                "smoke_requests": verify_smoke(root, opts.replay_exe),
                "benchmark_report_matches": True,
            }
        )
    )


if __name__ == "__main__":
    main()
