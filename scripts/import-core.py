#!/usr/bin/env python3
"""无损导入用户原始 24 条输入，保存为本地忽略文件。不会用其调度策略参数。"""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_cases(path):
    data = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in data.splitlines() if line.strip()]
    if path.suffix.lower() == ".json":
        return json.loads(data)
    return data.splitlines()


def transfer(path, dest):
    entries = load_cases(path)
    if not isinstance(entries, list) or len(entries) != 24:
        raise ValueError(
            "expected exactly 24 cases (JSON array, JSONL, or one prompt per line)"
        )
    result = []
    for i, item in enumerate(entries, 1):
        prompt = item if isinstance(item, str) else item["prompt"]
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"invalid case {i}")
        category = (
            item.get("category", "unspecified")
            if isinstance(item, dict)
            else "unspecified"
        )
        if category not in {
            "zh",
            "en",
            "code",
            "completion",
            "repeat",
            "json",
            "math",
            "long",
        }:
            category = "unspecified"
        result.append(
            {"id": f"original-{i:02d}", "category": category, "prompt": prompt}
        )
    overlaps = {}
    for split in ("core-replacement", "holdout", "extension"):
        existing = {
            json.loads(row)["prompt"].strip()
            for row in (ROOT / f"benchmarks/data/{split}.jsonl")
            .read_text()
            .splitlines()
        }
        overlaps[split] = sum(r["prompt"].strip() in existing for r in result)
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with dest.open("x", encoding="utf8") as out:
        for row in result:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    dest.chmod(0o600)
    if [r["prompt"] for r in load_cases(dest)] != [r["prompt"] for r in result]:
        raise ValueError("round trip failed")
    return {
        "cases": len(result),
        "exact_overlap": overlaps,
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    options = parser.parse_args()
    destination = ROOT / ".local/private/original.jsonl"
    print(json.dumps(transfer(options.input, destination)))
