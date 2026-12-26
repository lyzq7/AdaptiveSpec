import json
import runpy
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
transfer = runpy.run_path(ROOT / "scripts/import-core.py")["transfer"]


class ImportTest(unittest.TestCase):
    def test_json_unicode_and_no_overwrite(self):
        data = [f"   问题 {i}\nUnicode 你好👋 " for i in range(24)]
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "input.json"
            dst = Path(folder) / "output.jsonl"
            src.write_text(json.dumps(data))
            report = transfer(src, dst)
            self.assertEqual(report["cases"], 24)
            self.assertEqual(
                [json.loads(s)["prompt"] for s in dst.read_text().splitlines()], data
            )
            self.assertRaises(FileExistsError, transfer, src, dst)
            src.write_text(json.dumps(data[:-1]))
            self.assertRaises(ValueError, transfer, src, dst)

    def test_no_exact_cross_split_duplicates(self):
        prompts = []
        for split, size in [
            ("core-replacement", 24),
            ("holdout", 16),
            ("extension", 8),
        ]:
            rows = [
                json.loads(s)
                for s in (ROOT / f"benchmarks/data/{split}.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual(len(rows), size)
            self.assertEqual(len({r["category"] for r in rows}), 8)
            prompts.extend(r["prompt"].strip() for r in rows)
        self.assertEqual(len(prompts), len(set(prompts)))


if __name__ == "__main__":
    unittest.main()
