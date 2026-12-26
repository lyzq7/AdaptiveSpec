"""核对锁定的上游文件后，接入项目维护的注意力归约实现。保留原生分支用于消融。"""

import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / ".deps/llama/ggml/src/ggml-cpu"
p = folder / "vec.cpp"
with tarfile.open(ROOT / ".local/download/llama.tar.gz") as archive:
    entry = next(m for m in archive if m.name.endswith("/ggml/src/ggml-cpu/vec.cpp"))
    clean = archive.extractfile(entry).read()
if (
    hashlib.sha256(clean).hexdigest()
    != "b73e2596408b6695edfa179135c2393c2068b218de6a45bc55a80124e18c9c2c"
):
    raise ValueError("unexpected vec.cpp")
src = clean.decode()
src = src.replace(
    '#include "vec.h"', '#include "vec.h"\n#include "aspec_reduction.hpp"', 1
)
start = src.index("void ggml_vec_dot_f16_f32(")
at = src.index("    assert(nrc == 1);", start)
src = (
    src[:at]
    + """    if (n > 128 && nrc == 1 && !aspec_native_dot()) {
        *s = aspec_dot(x, y, n);
        return;
    }
"""
    + src[at:]
)
start = src.index("ggml_float ggml_vec_soft_max_f32(")
at = src.index("    return sum;\n}", start)
src = (
    src[:at]
    + """    if (!aspec_native_sum()) return aspec_denominator(y, n);
"""
    + src[at:]
)
if p.read_text() != src:
    if p.read_bytes() != clean:
        raise ValueError("preserving local changes to vec.cpp")
    p.write_text(src)
header = folder / "aspec_reduction.hpp"
impl = ROOT / "src/backend/stable_reduction.hpp"
if not header.is_symlink():
    header.symlink_to(impl)
if header.resolve() != impl:
    raise ValueError("unexpected stable reduction path")
