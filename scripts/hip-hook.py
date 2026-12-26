"""仅向固定 SHA 的四个下载文件加 HIP 分派点。未识别的修改一律中止。"""

import hashlib
import tarfile
from pathlib import Path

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
head = (
    "void ggml_cuda_op_soft_max(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {"
)
point = "    const bool use_f16 = (src1 && src1->type == GGML_TYPE_F16);"
patch(
    "softmax.cu",
    "6ce9561f41823e5f8fae9f9058bcb9ed4d103cd62ed3f8997c9b097cf023d192",
    [
        (
            head,
            """
#ifdef GGML_USE_HIP
#include "aspec_masked_softmax.cuh"
#endif
"""
            + head,
        ),
        (
            point,
            """
#ifdef GGML_USE_HIP
    if (aspec_try_masked(ctx, dst, scale, max_bias)) return;
#endif
"""
            + point,
        ),
    ],
)
link = SRC / "aspec_masked_softmax.cuh"
masked = ROOT / "src/gpu/masked_softmax.cuh"
if not link.is_symlink():
    link.symlink_to(masked)
if link.resolve() != masked:
    raise ValueError("unexpected softmax include")

# 只有本项目标记为 aspec_top1 的张量使用固定并列规则，其余 GGML_OP_ARGMAX 走原路径。
sig = "void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {"
patch(
    "argmax.cu",
    "0992cbbe004a370d4f699b2144e7f673b594182657cf813053bad900cda14937",
    [
        (
            sig,
            '#ifdef GGML_USE_HIP\n#include "aspec_top1.cuh"\n#endif\n'
            + sig
            + """
#ifdef GGML_USE_HIP
    if (aspec_select_top1(ctx, dst)) return;
#endif
""",
        ),
    ],
)
link = SRC / "aspec_top1.cuh"
impl = ROOT / "src/gpu/top1.cuh"
if not link.is_symlink():
    link.symlink_to(impl)
if link.resolve() != impl:
    raise ValueError("unexpected top1 include")
