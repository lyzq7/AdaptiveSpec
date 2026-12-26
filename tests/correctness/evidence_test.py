"""仅对公开证据副本注入故障。运行时需要解压交付证据，无需模型、设备或构建产物。"""

import csv
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from verify_delivery import (
    load_json,
    verify_boundary,
    verify_coverage,
    verify_logits,
    verify_matrix,
)


class ArchivedEvidence(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.tmp = Path(scratch.name)

    def test_counts_must_support_coverage(self):
        data = load_json(ROOT / "results/quality/core.json")
        data["line_covered"] = data["line_total"]
        data["line_percent"] = 100.0
        file = self.tmp / "summary.json"
        file.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "line_covered"):
            verify_coverage(file)

    def test_correct_token_does_not_hide_different_logits(self):
        file = self.tmp / "logits.csv"
        with (ROOT / "results/checks/hip-precise-logits.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        rows[10]["changed_logits"] = "1"
        with file.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "values"):
            verify_logits(file)

    def test_hash_cannot_hide_wrong_stop_or_eog(self):
        target = self.tmp / "boundary"
        shutil.copytree(ROOT / "results/boundary/cpu", target)
        raw, manifest = target / "raw.jsonl", target / "manifest.json"
        data = raw.read_text().splitlines()
        row = json.loads(data[0])
        self.assertEqual(row["stop"], "eos")
        row["ids"][-1] = 17
        data[0] = json.dumps(row)
        raw.write_text("\n".join(data) + "\n")
        meta = load_json(manifest)
        # 模拟错误采集程序把错误结果和相应散列一起写入。仍要拒绝假 EOG。
        meta["raw_sha256"] = hashlib.sha256(raw.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "EOG position"):
            verify_boundary(target, "cpu")

    def test_raw_integrity_and_labels(self):
        folder = self.tmp / "match"
        shutil.copytree(ROOT / "results/match/cpu", folder)
        meta = folder / "manifest.json"
        original = meta.read_bytes()
        obj = load_json(meta)
        obj["variants"]["min3"]["min_match"] = 2
        meta.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError, "provenance"):
            verify_matrix(folder, "match", "cpu", None)
        meta.write_bytes(original)
        with (folder / "raw.jsonl").open("ab") as raw:
            raw.write(b"\n")
        with self.assertRaisesRegex(ValueError, "raw file changed"):
            verify_matrix(folder, "match", "cpu", None)

    def test_correct_total_does_not_hide_wrong_subgroup(self):
        folder = self.tmp / "match"
        shutil.copytree(ROOT / "results/match/hip", folder)
        file = folder / "summary.json"
        data = load_json(file)
        data["category"]["math"]["hardware"]["speedup"] *= 2.0
        file.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "summary"):
            verify_matrix(folder, "match", "hip", None)


if __name__ == "__main__":
    unittest.main()
