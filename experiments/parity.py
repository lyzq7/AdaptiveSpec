"""开发集上定位首次偏差。失败记录保留下来，不替换输入或重抽样。"""

import argparse
import json
import re
import time

from client import ROOT, Client
from workloads import MODES, divergence, inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["hip", "cpu"], default="hip")
    ap.add_argument("--flash", action="store_true")
    ap.add_argument("--length", default=48, type=int)
    ap.add_argument(
        "--label", default=time.strftime("dev-%Y%m%dT%H%M%SZ", time.gmtime())
    )
    args = ap.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.label):
        ap.error("invalid label")
    hip = args.device == "hip"
    opts = ["--gpu-layers", 99, "--threads", 4] if hip else ["--threads", 6]
    if args.flash:
        opts.append("--flash")
    folder = ROOT / "results/checks"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{args.label}-{args.device}-fa{int(args.flash)}.jsonl"
    fails = 0
    with (
        path.open("x") as f,
        Client(
            *opts,
            "--calibrate",
            exe="build/hip/aspec" if hip else "build/release/aspec",
        ) as client,
    ):
        for item in inputs("core-replacement"):
            for name, mode in MODES.items():
                r = client.ask(
                    prompt=item["prompt"], **mode, max_tokens=args.length, trace=True
                )
                if name == "baseline":
                    ref = r
                bad = divergence(ref, r)
                if bad:
                    fails += 1
                    print(item["id"], name, bad, flush=True)
                print(
                    json.dumps(
                        {"id": item["id"], "variant": name, "diff": bad, "out": r},
                        ensure_ascii=False,
                    ),
                    file=f,
                    flush=True,
                )
    print(path.name, "differences", fails)
    return int(fails > 0)


if __name__ == "__main__":
    raise SystemExit(main())
