"""从已核验的源码包确定后端版本，避免把上层仓库的 Git 提交写进 ggml。"""

import argparse
import ctypes
import hashlib
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

from fetch import ARCHIVES, ROOT

# 后端含本项目的归约实现，短标签不能冒充未修改的上游库。
REVISION = ARCHIVES["llama"][1][:12] + "-aspec"
FILE = "cmake/build-info.cmake"
ORIGINAL = "d5cb300d2a3665eac85370617853a143a4f4a7884977f83d0635b18699f93eee"


def apply(target, original):
    if hashlib.sha256(original).hexdigest() != ORIGINAL:
        raise ValueError("unexpected upstream build-info.cmake")
    text = original.decode()
    begin = text.index("# Look for git")
    end = text.index("set(BUILD_COMPILER ", begin)
    # 压缩包没有 .git。保留上游对编译器与目标的探测，构建序号采用其默认 0。
    expected = (
        text[:begin] + f'set(BUILD_COMMIT "{REVISION}")\n\n' + text[end:]
    ).encode()
    if target.is_symlink():
        raise ValueError("unexpected symlink for build-info.cmake")
    current = target.read_bytes()
    if current == expected:
        return
    if current != original:
        raise ValueError("preserving local changes to build-info.cmake")
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(expected)
            stream.flush()
            tmp.chmod(target.stat().st_mode & 0o777)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)


def patch():
    # fetch.py 在安装流程前核对整包 SHA256。这里再固定将要修改的具体原件。
    with tarfile.open(ROOT / ".local/download/llama.tar.gz") as archive:
        member = next(
            m for m in archive if m.isfile() and m.name.partition("/")[2] == FILE
        )
        apply(ROOT / ".deps/llama" / FILE, archive.extractfile(member).read())


def check(runtime):
    # 查安装好的共享库本身。只有库返回的版本正确才允许写运行时构建指纹。
    lib = ctypes.CDLL(str((runtime / "lib/libggml-base.so").resolve(strict=True)))
    lib.ggml_commit.argtypes = []
    lib.ggml_commit.restype = ctypes.c_char_p
    actual = lib.ggml_commit()
    if actual != REVISION.encode():
        raise RuntimeError(f"ggml revision {actual!r}, expected {REVISION}")
    print(f"{runtime.name} ggml_commit() = {REVISION}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="检查指定的本地运行库")
    args = parser.parse_args()
    if args.check is None:
        patch()
    else:
        check(args.check)
