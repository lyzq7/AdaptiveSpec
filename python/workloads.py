"""固定公开开发集与测试集，保持每个输入在各策略间逐字相同。"""

import hashlib
import json

from client import ROOT

MODES = {
    "baseline": {"mode": "baseline"},
    "fixed2": {"mode": "fixed", "k": 2},
    "fixed4": {"mode": "fixed", "k": 4},
    "fixed8": {"mode": "fixed", "k": 8},
    "acceptance": {"mode": "acceptance"},
    "cost": {"mode": "cost"},
    "hardware": {"mode": "hardware"},
}


def inputs(split):
    filename = f"benchmarks/data/{split}.jsonl"
    registry = dict(
        line.split()[::-1]
        for line in (ROOT / "benchmarks/SHA256SUMS").read_text().splitlines()
    )
    data = (ROOT / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != registry[filename]:
        raise ValueError(f"input checksum mismatch: {filename}")
    return [json.loads(x) for x in data.splitlines()]


def divergence(ref, answer):
    for i, (a, b) in enumerate(zip(ref["ids"], answer["ids"])):
        if a != b:
            return {"offset": i, "expected": a, "observed": b}
    if ref["ids"] != answer["ids"] or ref["stop"] != answer["stop"]:
        return {
            "offset": min(len(answer["ids"]), len(ref["ids"])),
            "expected": ref["stop"],
            "observed": answer["stop"],
        }
    return None
