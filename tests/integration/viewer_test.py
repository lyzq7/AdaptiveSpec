"""在 WSL2 调用本机 Edge 无头模式，独立配置目录，不启动服务器。用 iframe 固定 CSS 宽度。"""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote


def windows(path):
    return subprocess.check_output(
        ["wslpath", "-w", str(path.resolve())], text=True
    ).strip()


def url(path):
    return "file:///" + quote(windows(path).replace(chr(92), "/"), safe=":/")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("page", type=Path)
    p.add_argument("--temp-root", type=Path, default=Path("/mnt/d"))
    p.add_argument("--screens", type=Path)
    p.add_argument(
        "--edge",
        type=Path,
        default=Path(
            "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
        ),
    )
    args = p.parse_args()
    if not args.edge.is_file():
        p.error("Windows Edge required")
    source = args.page.read_text()
    test = Path(__file__).with_suffix(".js").read_text()
    if source.count("</body>") != 1:
        p.error("Invalid document")
    if args.screens:
        args.screens.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aspec-edge-", dir=args.temp_root) as work:
        folder = Path(work)
        screen = folder / "screen.html"
        screen.write_text(source)
        trial = folder / "controls.html"
        trial.write_text(
            source.replace("</body>", "<script>" + test + "</script></body>")
        )
        driver = folder / "qa.html"
        for width in (1240, 930, 711, 492, 390, 320):
            height = 2170 if width < 641 else 1640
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
                f"--window-size={max(width + 30, 580)},{height + 10}",
                "--user-data-dir=" + windows(folder / "profile"),
            ]
            if width in (930, 492):
                base.append("--force-dark-mode")

            def show(file, *extra, width=width, height=height, base=base):
                driver.write_text(f"""<!doctype html><html><head><meta charset="utf-8"><title>test</title>
<script>addEventListener('message', e=>{{document.title=e.data;}});</script></head>
<body style="margin:0"><iframe style="border:0" width="{width}" height="{height}" src="{file.name}"></iframe></body></html>""")
                proc = subprocess.run(
                    [*base, *extra, url(driver)],
                    check=False,
                    capture_output=True,
                    timeout=60,
                )
                if proc.returncode:
                    raise RuntimeError(proc.stderr[-450:])
                return proc.stdout.decode("utf-8", "replace")

            if args.screens:
                png = folder / "proof.png"
                show(screen, "--screenshot=" + windows(png))
                shutil.copyfile(png, args.screens / f"demo-{width}.png")
                png.unlink()
            result = show(trial, "--dump-dom")
            status = re.search("<title>(.*?)</title>", result, re.DOTALL)
            success = (
                re.fullmatch(r"QA-PASS-(\d+)-(\d+)", status[1]) if status else None
            )
            if not success or int(success[2]) != width or int(success[1]) < 200:
                raise RuntimeError((width, status[1] if status else "no result"))
            print(
                json.dumps(
                    {
                        "width": width,
                        "assertions": int(success[1]),
                        "dark_requested": width in (930, 492),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
