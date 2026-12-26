#!/usr/bin/env python3
"""只获取固定版本源码和公开模型。缓存必须通过 SHA256 校验才会复用。"""

import argparse
import hashlib
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    "llama": (
        "ggml-org/llama.cpp",
        "7b923e60af99239b876f33c192b736623ab573cf",
        "f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0",
    ),
    "gtest": (
        "google/googletest",
        "v1.17.0",
        "65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c",
    ),
    "json": (
        "nlohmann/json",
        "v3.12.0",
        "4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187",
    ),
    "httplib": (
        "yhirose/cpp-httplib",
        "v0.28.0",
        "ccb32f9832c906d571f61794f453223dbb724ba738265551e3cd28ca325b529d",
    ),
}
MODELS = {
    "dflash2": (
        "oneiron-dev/Qwen3-1.7B-DFlash2-GGUF",
        "318bfc12faa23bc1b434592ca22c9df1552d9fb3",
        "qwen3-17b-dflash2-q4mix-d2t64k-hQ4_0.gguf",
        "ab0bea0d40c34f8ebf13301d1d5095de69d3795c197e7f64d495b3abc0b4d76f",
    ),
    "large": (
        "Qwen/Qwen3-1.7B-GGUF",
        "90862c4b9d2787eaed51d12237eafdfe7c5f6077",
        "Qwen3-1.7B-Q8_0.gguf",
        "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a",
    ),
    "target": (
        "Qwen/Qwen3-0.6B-GGUF",
        "23749fefcc72300e3a2ad315e1317431b06b590a",
        "Qwen3-0.6B-Q8_0.gguf",
        "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
    ),
}


def check(path, sha):
    with path.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != sha:
            raise ValueError(
                f"{path.name}: checksum mismatch, inspect and remove the incorrect file before retrying"
            )


def download(url, path, sha):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        check(path, sha)
        return
    with TemporaryDirectory(dir=path.parent) as d:
        dest = Path(d) / "item"
        subprocess.run(
            [
                "curl",
                "-4",
                "-fsSL",
                "--retry",
                "4",
                "--connect-timeout",
                "20",
                "--max-time",
                "2400",
                "--proto",
                "=https",
                "-o",
                str(dest),
                url,
            ],
            check=True,
        )
        check(dest, sha)
        dest.rename(path)


def deps():
    dep = ROOT / ".deps"
    dep.mkdir(exist_ok=True)
    for name, (repo, ref, sha) in ARCHIVES.items():
        dest = dep / name
        path = ROOT / ".local/download" / f"{name}.tar.gz"
        # 两个后端补丁脚本均以锁定的原包作基底。清掉下载缓存后也要能重新准备。
        if not dest.exists() or name == "llama":
            download(f"https://codeload.github.com/{repo}/tar.gz/{ref}", path, sha)
        if dest.exists():
            if (dest / ".archive-id").read_text().strip() != sha:
                raise ValueError(
                    f"stale dependency {name}: move .deps/{name} away and retry"
                )
            continue
        if not hasattr(tarfile, "data_filter") or sys.version_info < (3, 11):
            raise SystemExit(
                "Python >= 3.11 with tarfile data_filter required (3.12+ recommended)"
            )
        with TemporaryDirectory(dir=dep) as d, tarfile.open(path) as archive:
            archive.extractall(d, filter="data")
            (tree,) = Path(d).iterdir()
            (tree / ".archive-id").write_text(sha + "\n")
            tree.rename(dest)
        print(name, ref, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS)
    args = ap.parse_args()
    if not args.model:
        deps()
        return
    repo, ref, file, sha = MODELS[args.model]
    download(
        f"https://huggingface.co/{repo}/resolve/{ref}/{file}",
        ROOT / "models" / file,
        sha,
    )
    print(file, sha)


if __name__ == "__main__":
    main()
