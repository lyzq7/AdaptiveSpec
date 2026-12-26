#!/usr/bin/env python3
"""从公开冻结日志生成可断网打开的逐轮回放。拒绝私有输入和不连续的轨迹。"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from audit import audit, require
from run import digest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from client import Client
from workloads import MODES, inputs

SPLITS = ["core-replacement", "holdout", "extension"]


def draft(h, k):
    """独立顺序扫描。先求最长公共后缀，再按可复制长度、出现位置挑出单一赢家。"""
    if not k:
        return 0, []
    best = (0, 0, 0)
    for end in range(2, len(h)):
        # 不用 C++ 的散列表。最多回看 8 项，同分时更靠后的 end 胜出。
        if h[end - 1] != h[-1] or h[end - 2] != h[-2]:
            continue
        span = 2
        while span < min(8, end) and h[end - 1 - span] == h[-1 - span]:
            span += 1
        best = max(best, (span, min(k, len(h) - end), end))
    span, count, end = best
    return span, list(h[end : end + count])


def trace(out, prompt, reasons, stats, suggest):
    ids = out["ids"]
    require(len(prompt) == out["prompt_tokens"], "prompt length")
    require(out["stop"] == "length", "expected frozen equal-length benchmark")
    if out["mode"] == "baseline":
        require(not out["trace"], "baseline cannot have a speculative trace")
        return []
    consumed = 1
    events = []
    for step, row in enumerate(out["trace"]):
        context = len(prompt) + consumed
        available = len(ids) - consumed
        require(
            row["context"] == context and row["remaining"] == available, "state gap"
        )
        k = min(row["requested"], available - 1, out["runtime"]["batch"] - 1)
        match, candidates = suggest(consumed, k)
        require(
            match == row["match"] and len(candidates) == row["candidate"],
            ("draft", step),
        )
        proposed = row["proposed"]
        require(
            type(proposed) is int and 0 <= proposed <= len(candidates),
            "proposed length",
        )
        accepted = 0
        while accepted < proposed and candidates[accepted] == ids[consumed + accepted]:
            accepted += 1
        require(
            row["rows"] == 1 + proposed
            and row["accepted"] == accepted
            and row["emitted"] == accepted + 1
            and row["rejected"] is (accepted < proposed),
            ("acceptance", step),
        )
        stats["rounds"] += 1
        stats["accepted"] += accepted
        stats["discarded"] += proposed - accepted
        stats["trimmed"] += len(candidates) - proposed
        stats["rejected_rounds"] += int(row["rejected"])
        stats["fallback_rounds"] += int(not proposed)
        stats["bonus_rounds"] += int(accepted == proposed and proposed > 0)
        reason = reasons.setdefault(row["reason"], len(reasons))
        # 数组布局由 viewer.js 的 unpack() 还原。时钟为 ms，不把裁剪的项计为已验证行。
        events.append(
            [
                row["requested"],
                proposed,
                accepted,
                match,
                reason,
                candidates,
                *[
                    round(row[x], 5)
                    for x in ("draft_ms", "verify_ms", "rollback_ms", "wall_ms")
                ],
                round(row["free_ratio"], 4),
            ]
        )
        consumed += accepted + 1
    require(consumed == len(ids), "truncated")
    return events


def memoized_draft(start, generated):
    @lru_cache(maxsize=512)
    def suggest(count, k):
        return draft(start + generated[:count], k)

    return suggest


def readings(folder, prompts, expected_model, reasons, stats):
    audit(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    require(
        meta["device"] == folder.name and meta["model_sha256"] == expected_model,
        "model or device",
    )
    require(
        meta["variants"] == MODES and meta["cases"] == 48 and meta["repeats"] == 5,
        "formal run",
    )
    records = {}
    rows = [json.loads(x) for x in (folder / "raw.jsonl").read_text().splitlines()]
    for key, prompt in prompts.items():
        cases = [r for r in rows if r["case"] == key]
        require(len(cases) == len(MODES) * meta["repeats"], key)
        ids = cases[0]["out"]["ids"]

        suggest = memoized_draft(prompt, ids)
        data = {k: [None] * meta["repeats"] for k in MODES}
        for sample in cases:
            out = sample["out"]
            require(
                out["ids"] == ids and out["generated"] == meta["tokens"], "output drift"
            )
            metrics = out["metrics"]
            seq = trace(out, prompt, reasons, stats, suggest)
            data[sample["variant"]][sample["repeat"]] = [
                round(metrics["latency_ms"], 5),
                metrics["target_calls"],
                metrics["target_rows"],
                round(metrics["ttft_ms"], 4),
                seq,
            ]
        require(all(all(samples) for samples in data.values()), "missing variant")
        records[key] = {"ids": ids, "runs": data}
    return meta, records


def build(root, exe):
    cases = [dict(x, split=split) for split in SPLITS for x in inputs(split)]
    model = ROOT / "models/Qwen3-0.6B-Q8_0.gguf"
    # 只接受仓库三份锁定的公开语料。即使外部日志含有文本或设备名，也不会复制到页面。
    with Client("--tokenize", "--model", model, exe=exe.resolve()) as proc:
        prompts = {row["id"]: proc.ask(prompt=row["prompt"])["ids"] for row in cases}
    require(len(prompts) == 48, "case count")
    payload = {"cases": cases, "devices": {}, "summaries": {}}
    metadata = []
    reasons = {}
    stats = Counter()
    expected = digest(model)
    public = hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    for name in ("cpu", "hip"):
        meta, data = readings(root / name, prompts, expected, reasons, stats)
        require(meta["dataset_hash"] == public, "public prompts")
        metadata.append(meta)
        payload["devices"][name] = data
        # 用原始指标重算全组比值，单例切换不能改变全组结论。
        totals = {
            k: sum(r[0] for pair in data.values() for r in pair["runs"][k])
            for k in MODES
        }
        payload["summaries"][name] = {
            k: round(totals["baseline"] / totals[k], 4) for k in MODES
        }
        stats["requests"] += meta["records"]
    for field in ["source", "dataset_hash", "repeats", "tokens"]:
        require(metadata[0][field] == metadata[1][field], field)
    payload.update(source=metadata[0]["source"][:7], stats=stats, reasons=list(reasons))
    for row in cases:
        row["length"] = len(prompts[row["id"]])
    return payload


def render(data):
    template = Path(__file__).with_name("viewer")
    page = (template / "index.html").read_text()
    for name, body in {
        "STYLE": (template / "theme.css").read_text(),
        "PROGRAM": (template / "viewer.js").read_text(),
        "DATA": json.dumps(
            data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).replace("<", r"\u003c"),
    }.items():
        tag = f"<!--{name}-->"
        require(page.count(tag) == 1, tag)
        page = page.replace(tag, body)
    return page


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "results/final")
    p.add_argument("--exe", type=Path, default=ROOT / "build/release/aspec")
    p.add_argument("--out", type=Path, default=ROOT / "results/trace.html")
    args = p.parse_args()
    if args.out.exists():
        p.error(f"refusing to replace {args.out}")
    data = build(args.root, args.exe)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        f.write(render(data))
    print(json.dumps(data["stats"]))
