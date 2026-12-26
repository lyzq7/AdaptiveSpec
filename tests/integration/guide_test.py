"""核对导出源码、所有本地链接、交互、图片解码、公式、响应布局。无需网络。"""

import argparse
import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from viewer_test import url, windows

ROOT = Path(__file__).resolve().parents[2]


def source_check(page):
    raw = re.search(
        r'<script type="application/json" id="data">(.*?)</script>', page, re.DOTALL
    )
    if not raw:
        raise ValueError("missing guide data")
    data = json.loads(raw[1])
    for name, markup in data["sources"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(name)
        text = html.unescape(re.sub("<[^>]*>", "", markup))
        if text.rstrip("\n") != path.read_text().rstrip("\n"):
            raise ValueError("stale or altered listing: " + name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("page", type=Path)
    ap.add_argument(
        "--edge",
        type=Path,
        default=Path(
            "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
        ),
    )
    ap.add_argument("--temp-root", type=Path, default=Path("/mnt/d"))
    ap.add_argument("--screens", type=Path)
    ap.add_argument(
        "--widths", nargs="+", type=int, default=[1440, 1140, 900, 740, 470, 390, 320]
    )
    args = ap.parse_args()
    page = args.page.read_text()
    source_check(page)
    test = Path(__file__).with_suffix(".js").read_text()
    if args.screens:
        args.screens.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=args.temp_root, prefix=".aspec-book-test-"
    ) as work:
        folder = Path(work)
        driver = folder / "driver.html"
        test_page = folder / "test.html"
        test_page.write_text(page.replace("</body>", f"<script>{test}</script></body>"))
        for width in args.widths:
            height = 1120 if width > 600 else 1420
            base = [
                str(args.edge),
                "--headless",
                "--disable-gpu",
                "--disable-background-networking",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-sync",
                "--disable-extensions",
                "--disable-component-update",
                "--no-pings",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                "--virtual-time-budget=25000",
                f"--window-size={max(width, 560)},{height}",
                "--user-data-dir=" + windows(folder / "profile"),
            ]
            if width in {1140, 390}:
                base.append("--force-dark-mode")

            def run_page(href, action, width=width, height=height, base=base):
                driver.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>WAIT</title>
<script>addEventListener("message",e=>{{document.title=e.data;}});</script></head>
<body style="margin:0"><iframe style="display:block;border:none" width="{width}" height="{height}" src="{href}"></iframe></body></html>""")
                r = subprocess.run(
                    [*base, action, url(driver)],
                    capture_output=True,
                    check=False,
                    timeout=90,
                )
                if r.returncode:
                    raise RuntimeError(r.stderr[-300:])
                return r.stdout.decode("utf-8", "replace")

            if args.screens:
                sample = folder / "sample.html"
                key = {
                    1440: "00",
                    1140: "10",
                    900: "BENCHMARK_REPORT",
                    740: "17",
                    470: "04",
                    390: "12",
                    320: "00",
                }.get(width, "10")
                sample.write_text(page)
                png = folder / "proof.png"
                run_page(sample.name + "#" + key, "--screenshot=" + windows(png))
                shutil.copyfile(png, args.screens / f"guide-{width}.png")
                png.unlink()
            dump = run_page(test_page.name, "--dump-dom")
            state = re.search("<title>(.*?)</title>", dump)
            ok = re.fullmatch(r"PASS\|(\d+)\|(\d+)", state[1]) if state else None
            if not ok or int(ok[1]) < 600 or int(ok[2]) != width:
                raise RuntimeError((width, state[1] if state else "no document"))
            print(
                json.dumps(
                    {
                        "width": width,
                        "assertions": int(ok[1]),
                        "dark": width in {1140, 390},
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
