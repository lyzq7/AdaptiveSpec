"""经 Windows 主机计数器采样。一张 AMD 卡，按物理引擎汇总运行时间取最大值。"""

import shutil
import subprocess
import threading
import time
from pathlib import Path


class Adapter:
    def __init__(self):
        self.rows = []
        self.proc = None
        self.ready = threading.Event()
        self.error = None

    def __enter__(self):
        ps = shutil.which("powershell.exe")
        if not ps:
            self.error = "Windows PowerShell unavailable"
            return self
        script = Path(__file__).resolve().parents[1] / "scripts/gpu-counters.ps1"
        self.proc = subprocess.Popen(
            [ps, "-NoProfile", "-NonInteractive", "-Command", script.read_text()],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd="/mnt/c/Windows",
        )

        def consume():
            for line in self.proc.stdout:
                try:
                    stamp, pct, vram = map(int, line.split(b","))
                except ValueError:
                    continue
                self.rows.append((stamp, pct / 1000, vram / 2**20))
                self.ready.set()
            if not self.rows:
                self.error = "adapter counters unavailable"
            self.ready.set()

        self.reader = threading.Thread(target=consume, daemon=True)
        self.reader.start()
        self.ready.wait(9)
        if not self.rows:
            self.error = "no Windows GPU samples"
        return self

    def __exit__(self, *_):
        if self.proc is None:
            return
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        self.reader.join(2)
        self.proc.stdout.close()
        self.proc.stderr.close()

    def between(self, begin_ms, end_ms):
        """仅统计落入请求区间的计数器读数，过短请求返回空值。"""
        rows = [r for r in list(self.rows) if begin_ms <= r[0] <= end_ms]
        return {
            "gpu_samples": len(rows),
            "gpu_pct": sum(r[1] for r in rows) / len(rows) if rows else None,
            "vram_mib": max((r[2] for r in rows), default=None),
        }


if __name__ == "__main__":
    with Adapter() as gpu:
        begin = time.time_ns() / 1e6
        time.sleep(1.5)
        print(gpu.error, gpu.between(begin, time.time_ns() / 1e6))
        if gpu.error and gpu.proc and gpu.proc.poll() is not None:
            print(gpu.proc.stderr.read(500).decode(errors="replace"))
