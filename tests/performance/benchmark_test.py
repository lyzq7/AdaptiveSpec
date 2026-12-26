"""性能护栏不要求某种硬件必然加速。检查总时间配对、分位样本量、漂移与真实批宽。"""

import csv
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
import analyze
import explorer
import run

BINARY = (
    Path(sys.argv.pop(1)).resolve()
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-")
    else ROOT / "build/release/ngram_bench"
)


class Performance(unittest.TestCase):
    def test_distribution_and_pairs(self):
        self.assertIsNone(analyze.percentile([], 0.95))
        self.assertAlmostEqual(analyze.percentile([2.0, 10.0], 0.95), 9.6)
        rows = [
            {"case": str(i), "repeat": n, "latency_ms": i + 1}
            for n in range(3)
            for i in range(6)
        ]
        ref = {
            (r["case"], r["repeat"]): {"latency_ms": r["latency_ms"] * 2} for r in rows
        }
        self.assertEqual(analyze.ratio_ci(ref, rows), (2.0, 2.0))
        self.assertEqual(analyze.ratio_ci(ref, rows[:4]), [None, None])

    def test_forward_accounting(self):
        result = {
            "generated": 3,
            "stop": "length",
            "ids": [2, 3, 4],
            "prompt_tokens": 4,
            "mode": "fixed",
            "trace": [
                {
                    "proposed": 2,
                    "requested": 4,
                    "candidate": 2,
                    "accepted": 1,
                    "emitted": 2,
                    "rows": 3,
                }
            ],
            "metrics": {
                "prefill_calls": 1,
                "target_calls": 2,
                "target_rows": 7,
                "ttft_ms": 1.0,
                "latency_ms": 2.0,
                "peak_rss_kib": 18,
                "rss_kib": 14,
            },
        }
        run.check(result)
        for name in ["target_calls", "target_rows", "prefill_calls", "peak_rss_kib"]:
            bad = json.loads(json.dumps(result))
            bad["metrics"][name] = 0
            with self.assertRaises(ValueError):
                run.check(bad)
        for name in ["emitted", "rows", "candidate", "requested"]:
            bad = json.loads(json.dumps(result))
            bad["trace"][0][name] = 0
            with self.assertRaises(ValueError):
                run.check(bad)

    def test_replayed_candidates_and_escaping(self):
        self.assertEqual(explorer.draft([1, 2, 3, 1, 2], 4), (2, [3, 1, 2]))
        self.assertEqual(explorer.draft([1, 2, 1, 2], 0), (0, []))
        self.assertEqual(explorer.draft([1, 2, 3], 2), (0, []))
        self.assertEqual(explorer.draft([1, 2, 3, 1, 2, 4, 1, 2], 2), (2, [4, 1]))
        original = "</script><p>cannot turn data into markup</p>"
        page = explorer.render({"label": original})
        self.assertNotIn(original, page)
        self.assertNotIn("<!--PROGRAM-->", page)
        self.assertNotIn("<!--STYLE-->", page)
        self.assertIn(r"\u003c/script>", page)
        self.assertIn("default-src 'none'", page)

    def test_three_indices(self):
        proc = subprocess.run(
            [BINARY], text=True, capture_output=True, check=True, timeout=120
        )
        rows = list(csv.DictReader(io.StringIO(proc.stdout)))
        self.assertEqual(len(rows), 405)
        groups = {}
        for row in rows:
            key = tuple(row[q] for q in ("trial", "alphabet", "history", "queries"))
            self.assertGreater(float(row["ms"]), 0.0)
            groups.setdefault(key, {})[row["implementation"]] = row["checksum"]
        self.assertEqual(len(groups), 135)
        for table in groups.values():
            self.assertEqual(set(table), {"scan", "map", "flat"})
            self.assertEqual(len(set(table.values())), 1)


if __name__ == "__main__":
    unittest.main()
