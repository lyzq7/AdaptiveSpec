"""不能只检查 argmax。固定工作量检查每一行的所有 logits。"""

import csv
import os
import subprocess
import sys
from pathlib import Path


def main():
    binary = Path(sys.argv[1]).resolve()
    device = sys.argv[2]
    os.environ.pop("ASPEC_SHIFT_ONLY", None)
    if device == "hip":
        os.environ["ASPEC_TEST_GPU"] = "1"
    path = Path("results/checks") / (binary.parent.name + "-logit-test.csv")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w") as f:
        subprocess.run([binary], stdout=f, check=True)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for case, n in {"path": 1, "sibling": 1, "shift": 15, "decode": 469}.items():
        group = [r for r in rows if r["case"] == case]
        if len(group) != n:
            raise ValueError((case, n, len(group)))
        for r in group:
            if (
                int(r["changed_logits"])
                or r["ref_top1"] != r["batch_top1"]
                or float(r["max_abs"]) != 0.0
            ):
                raise ValueError(r)
    print(f"{device}: {len(rows)} full-row comparisons passed")


if __name__ == "__main__":
    main()
