"""仅向固定 SHA 的两个下载文件加 HIP 分派点。未识别的修改一律中止。"""

from pathlib import Path
import hashlib
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / ".deps/llama/ggml/src/ggml-cuda"


def patch(file, sha, changes):
    p = SRC / file
    text = p.read_text()
    with tarfile.open(ROOT / ".local/download/llama.tar.gz") as archive:
        entry = next(
            m for m in archive if m.name.endswith("/ggml/src/ggml-cuda/" + file)
        )
        clean = archive.extractfile(entry).read()
    if hashlib.sha256(clean).hexdigest() != sha:
        raise ValueError(f"unexpected upstream {file}")
    out = clean.decode()
    for needle, repl in changes:
        if out.count(needle) != 1:
            raise RuntimeError(f"missing anchor in {file}")
        out = out.replace(needle, repl)
    if text == out:
        return
    if text != clean.decode():
        raise ValueError(f"preserving unrecognized edits in {file}")
    p.write_text(out)


anchor = "static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {"
patch(
    "mm.cu",
    "ac1629087419d8fb51ed9b066c956b686cb29ade16eb6d3f27e0a36e36f1745d",
    [
        (
            anchor,
            """
#ifdef GGML_USE_HIP
#include "aspec_stable_q8.cuh"
#endif
"""
            + anchor
            + """
#ifdef GGML_USE_HIP
    if (aspec_hip_matmul(ctx, src0, src1, dst)) return false;
#endif
""",
        )
    ],
)
anchor = "static bool ggml_cuda_fusion_disabled() {"
patch(
    "ggml-cuda.cu",
    "2b5fcde1aed2c6c5d3d4a60599b8269356b3326504fb020f95185adb0c8aebb1",
    [
        (
            anchor,
            anchor
            + """
#ifdef GGML_USE_HIP
    if (getenv("ASPEC_HIP_NATIVE") == nullptr) return true;
#endif
""",
        )
    ],
)
extra = SRC / "attention.cuh"
impl = ROOT / "src/gpu/attention.cuh"
if not extra.is_symlink():
    extra.symlink_to(impl)
if extra.resolve() != impl:
    raise ValueError("unexpected attention include")
header = SRC / "aspec_stable_q8.cuh"
target = ROOT / "src/gpu/stable_q8.cuh"
if not header.is_symlink():
    header.symlink_to(target)
if header.resolve() != target:
    raise ValueError("unexpected include path")
