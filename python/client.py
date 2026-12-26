"""本机长驻 CLI 的单请求驱动。无 shell 拼接，无远端模型调用。"""

import json
import subprocess
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Client:
    def __init__(self, *options, exe="build/release/aspec"):
        self.argv = [str(ROOT / exe), "--jsonl", *map(str, options)]
        self.proc = None
        self.events = []

    def __enter__(self):
        self.proc = subprocess.Popen(
            self.argv,
            text=True,
            encoding="utf-8",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=ROOT,
        )

        def drain():
            for line in self.proc.stderr:
                try:
                    self.events.append(json.loads(line))
                except ValueError:
                    self.events.append(line.rstrip())

        self.reader = threading.Thread(target=drain, daemon=True)
        self.reader.start()
        return self

    def __exit__(self, *_):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=10)
        self.reader.join(3)
        self.proc.stdout.close()
        self.proc.stderr.close()

    def ask(self, **q):
        self.proc.stdin.write(json.dumps(q, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            self.reader.join(1)
            raise RuntimeError(
                f"engine exited {self.proc.poll()}, events {self.events[-6:]}"
            )
        out = json.loads(line)
        if not out.get("ok"):
            raise RuntimeError(out)
        return out
