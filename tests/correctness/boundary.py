#!/usr/bin/env python3
"""真 GGUF 的停止边界与同进程恢复。独立于调参、留出集与速度评测，不要求跨设备 ID 相同。"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts"))
from audit import require
from fetch import MODELS
from run import MODES, digest

# 这些分隔符按普通 UTF-8 编码，不打开 parse_special。EOG 必须由模型自己预测。
START = (
    "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
END = START + "Hello! How can I assist you today?"
REPEAT = END + "<|im_end|>\n" + START
WINDOW = 4096
BATCH = 256
EOG = 151645
# 9 条生成路径。K=0 走投机状态机，对照对象始终是独立的 baseline。
PATHS = {
    **MODES,
    "off": {"mode": "fixed", "k": 0},
    "tree": {"mode": "tree", "width": 3, "k": 8},
}
SHORT = ("baseline", "fixed8", "hardware", "tree")
# 名称、输入、预期实际分词数、输出上限、停止原因、要执行的路径。
CASES = [
    ("prefill-eog", END, 36, 64, "eos", PATHS),
    ("repeat-eog", REPEAT, 68, 64, "eos", PATHS),
    ("eog-on-budget", START, 27, 10, "eos", PATHS),
    ("length", START, 27, 9, "length", PATHS),
    ("last-ten", " x" * 4086, 4086, 64, "context", PATHS),
    ("last-slot", " x" * 4095, 4095, 64, "context", SHORT),
    ("no-room", " x" * 4096, 4096, 1, "error", SHORT),
    ("after-errors", REPEAT, 68, 64, "eos", PATHS),
]


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True)


def plans():
    for name, text, count, limit, stop, variants in CASES:
        for mode in variants:
            request = dict(
                PATHS[mode],
                prompt=text,
                max_tokens=limit,
                trace=True,
                timeout_ms=180000,
            )
            yield name, mode, request, count, stop


def args_for(device):
    gpu = device == "hip"
    return [
        "--jsonl",
        "--threads",
        "4" if gpu else "6",
        "--context",
        str(WINDOW),
        "--batch",
        str(BATCH),
        "--gpu-layers",
        "99" if gpu else "0",
        "--sequences",
        "4",
        "--model",
        "models/" + MODELS["target"][2],
    ]


def capture(folder, device):
    binary = ROOT / ("build/hip/aspec" if device == "hip" else "build/release/aspec")
    model = ROOT / "models" / MODELS["target"][2]
    require(digest(model) == MODELS["target"][-1], "weight hash")
    options = args_for(device)
    folder.mkdir(parents=True, exist_ok=False)
    plan = list(plans())
    body = "".join(encode(q) + "\n" for _, _, q, _, _ in plan)
    completed = subprocess.run(
        [str(binary), *options],
        check=False,
        cwd=ROOT,
        input=body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=1200,
    )
    raw = folder / "raw.jsonl"
    raw.write_text(completed.stdout, encoding="utf-8")
    meta = {
        "device": device,
        "options": options,
        "engine_sha256": digest(binary),
        "model_sha256": digest(model),
        "raw_sha256": digest(raw),
        "requests_sha256": hashlib.sha256(body.encode()).hexdigest(),
        "records": len(plan),
        "returncode": completed.returncode,
    }
    (folder / "manifest.json").write_text(encode(meta) + "\n")
    # 一批 JSONL 中有合法的拒绝记录，进程按 CLI 协议返回 2，最后一组必须仍然成功。
    require(completed.returncode == 2, f"unexpected status {completed.returncode}")
    return binary


def verify_steps(result, request, name):
    """从首项由 prefill 生成这一事实重算位置、预算、物理前向行数和调用数。"""
    trace, m = result["trace"], result["metrics"]
    n, ids = result["prompt_tokens"], result["ids"]
    capacity = min(WINDOW - n, request["max_tokens"])
    chunks = (n + BATCH - 1) // BATCH
    require(m["prefill_calls"] == chunks, name + ": prefill")
    if result["mode"] == "baseline":
        require(not trace, name + ": reference trace")
        calls = rows = len(ids) - 1
    else:
        emitted = 1
        for step in trace:
            accepted, proposed = step["accepted"], step["proposed"]
            require(
                step["context"] == n + emitted
                and step["remaining"] == capacity - emitted
                and 0 <= accepted <= proposed <= step["candidate"] <= step["requested"]
                and proposed < step["remaining"]
                and 1 + proposed
                <= step["rows"]
                <= min(BATCH, WINDOW - step["context"] + 1)
                and step["emitted"] == accepted + 1
                and step["rejected"] == (accepted < proposed),
                name + ": pending / batch / budget",
            )
            # 本组草稿只复制历史的普通 ID，不可能在草稿内接受 EOG。
            # 所以每轮发出数量恰好是 accepted + 一项修正或奖励。
            if result["mode"] != "tree":
                require(step["rows"] == 1 + proposed, name + ": linear rows")
            emitted += step["emitted"]
        require(emitted == len(ids), name + ": emitted")
        calls = len(trace)
        rows = sum(s["rows"] for s in trace)
    require(
        m["target_calls"] == chunks + calls and m["target_rows"] == n + rows,
        name + ": target work",
    )


def verify_boundary(folder, device, replay_exe=None):
    manifest = json.loads((folder / "manifest.json").read_text())
    raw = folder / "raw.jsonl"
    plan = list(plans())
    inputs = "".join(encode(q) + "\n" for _, _, q, _, _ in plan)
    require(
        manifest["requests_sha256"] == hashlib.sha256(inputs.encode()).hexdigest()
        and manifest["device"] == device
        and manifest["options"] == args_for(device)
        and manifest["returncode"] == 2
        and manifest["model_sha256"] == MODELS["target"][-1]
        and manifest["raw_sha256"] == digest(raw),
        "boundary provenance",
    )
    records = [json.loads(s) for s in raw.read_text().splitlines()]
    require(len(plan) == manifest["records"] == len(records), "boundary count")
    refs, adaptive = {}, []
    totals = {key: 0 for key in ("context", "eos", "length", "error")}
    for (name, mode, request, n, stop), result in zip(plan, records, strict=True):
        totals[stop] += 1
        if stop == "error":
            require(result["ok"] is False and result["error"] == "context", name)
            continue
        dev = result["runtime"]
        ids = result["ids"]
        require(
            result["ok"] is True
            and result["mode"] == request["mode"]
            and result["k"] == request.get("k", 4)
            and result["prompt_tokens"] == n
            and dev["batch"] == BATCH
            and dev["context"] == WINDOW
            and dev["flash"] is False
            and dev["gpu_layers"] == (99 if device == "hip" else 0)
            and dev["threads"] == (4 if device == "hip" else 6),
            name + ": configuration",
        )
        require(
            result["stop"] == stop
            and len(ids) == result["generated"]
            and ids
            and all(type(i) is int and 0 <= i < dev["vocab_size"] for i in ids),
            name + ": stop or ids",
        )
        require(
            (ids[-1] == EOG) == (stop == "eos") and EOG not in ids[:-1],
            name + ": EOG position",
        )
        if stop == "context":
            require(len(ids) == WINDOW - n, name + ": capacity")
        if stop == "length" or name == "eog-on-budget":
            require(len(ids) == request["max_tokens"], name + ": length")
        if name == "prefill-eog":
            require(ids == [EOG] and not result["text"], "eog without decode")
        if mode == "baseline":
            refs[name] = ids
        require(ids == refs[name], name + ": baseline ids")
        verify_steps(result, request, name)
        if mode in ("hardware", "cost", "acceptance"):
            adaptive.append(result)
        if name == "repeat-eog" and mode == "fixed8":
            first = result["trace"][0]
            require(
                first["rows"] == 9 and first["accepted"] == 7 and first["rejected"],
                "real partial acceptance",
            )
    require(refs["repeat-eog"] == refs["after-errors"], "context contamination")
    require(refs["length"] + [EOG] == refs["eog-on-budget"], "termination priority")
    if replay_exe:
        text = "".join(encode(item) + "\n" for item in adaptive)
        proc = subprocess.run(
            [str(replay_exe), "--replay"],
            input=text,
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        require(
            [json.loads(s) for s in proc.stdout.splitlines()]
            == [{"ok": True, "verified_rounds": len(r["trace"])} for r in adaptive],
            "boundary replay",
        )
    return {
        "device": device,
        "records": len(records),
        "stops": totals,
        "replay": replay_exe is not None,
        "adaptive_rounds": sum(len(r["trace"]) for r in adaptive),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "hip"])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="采集到新目录，再复核和回放")
    action.add_argument(
        "--verify", type=Path, help="只读复核，默认无需模型或可执行文件"
    )
    parser.add_argument(
        "--replay-exe", type=Path, help="只读复核时额外指定本地回放程序"
    )
    args = parser.parse_args()
    if args.replay_exe and args.out:
        parser.error("--out 使用当前配置的回放程序")
    exe = capture(args.out, args.device) if args.out else args.replay_exe
    print(encode(verify_boundary(args.out or args.verify, args.device, exe)))
