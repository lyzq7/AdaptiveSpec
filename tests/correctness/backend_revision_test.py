"""后端版本来自固定上游源码。未知原件或被使用者修改的文件不能覆盖。"""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import backend_revision as revision

RUNTIME = Path(sys.argv.pop(1)).resolve()


class BackendRevision(unittest.TestCase):
    def test_actual_shared_library(self):
        revision.check(RUNTIME)

    def test_unknown_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "build-info.cmake"
            target.write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "unexpected upstream"):
                revision.apply(target, target.read_bytes())
            self.assertEqual(target.read_bytes(), b"unexpected")

    def test_repeat_and_preserve_local_edits(self):
        # 合成小文件只用来检查写入规则。真实 tar 包的散列在准备依赖时单独验证。
        original = (
            b'set(BUILD_NUMBER 0)\n# Look for git\nquery()\nset(BUILD_COMPILER "GNU")\n'
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(revision, "ORIGINAL", hashlib.sha256(original).hexdigest()),
        ):
            target = Path(tmp) / "build-info.cmake"
            target.write_bytes(original)
            revision.apply(target, original)
            projected = target.read_bytes()
            self.assertIn(revision.REVISION.encode(), projected)
            self.assertNotIn(b"query()", projected)
            self.assertTrue(projected.endswith(b'set(BUILD_COMPILER "GNU")\n'))
            marker = target.stat().st_ino
            revision.apply(target, original)
            self.assertEqual(target.stat().st_ino, marker)
            target.write_bytes(b"# local edit\n")
            with self.assertRaisesRegex(ValueError, "preserving"):
                revision.apply(target, original)
            self.assertEqual(target.read_bytes(), b"# local edit\n")
            link = Path(tmp) / "other.cmake"
            link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "symlink"):
                revision.apply(link, original)
            self.assertEqual(target.read_bytes(), b"# local edit\n")


if __name__ == "__main__":
    unittest.main()
