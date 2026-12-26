#!/usr/bin/env python3
"""无需 import torch 即可复核固定版本和已安装的 CPU wheel 来源。"""

import argparse
import json
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def errors():
    for spec in (ROOT / "requirements.lock").read_text().splitlines():
        try:
            if " @ " in spec:
                name, source = spec.split(" @ ", 1)
                url, sha = source.split("#sha256=")
                meta = json.loads(
                    distribution(name).read_text("direct_url.json") or "{}"
                )
                if (
                    meta.get("url") != url
                    or meta.get("archive_info", {}).get("hashes", {}).get("sha256")
                    != sha
                ):
                    yield f"{name} direct URL or hash differs"
            elif "==" in spec:
                name, version = spec.split("==", 1)
                if distribution(name).version != version:
                    yield f"{name} must be {version}"
            elif spec and not spec.startswith("#"):
                yield "unknown dependency declaration"
        except PackageNotFoundError as error:
            yield str(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    bad = list(errors())
    if not args.quiet:
        print("\n".join(bad) if bad else "requirements.lock verified")
    raise SystemExit(int(bool(bad)))
