"""真实本机 HTTP 协议、重载、取消、超时、断连、重启前清理和逐 token 隔离。"""

import argparse
import http.client
import json
import queue
import socket
import statistics
import subprocess
import sys
import threading
import time
from concurrent import futures
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from client import Client
from workloads import MODES, divergence


class LocalServer:
    def __init__(self, build, calibrate):
        self.calibrate = calibrate
        self.events = []
        self.started = queue.Queue()
        self.build = build

    def __enter__(self):
        command = [self.build / "aspec_server", "--port", "0"]
        if self.calibrate:
            command.append("--calibrate")
        start = time.perf_counter()
        self.proc = subprocess.Popen(
            command,
            cwd=ROOT,
            stderr=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            text=True,
        )

        def read():
            for line in self.proc.stderr:
                try:
                    event = json.loads(line)
                except ValueError:
                    print(line.rstrip(), file=sys.stderr)
                    continue
                self.events.append(event)
                if event.get("event") == "listening":
                    self.started.put(event)
            self.started.put(None)

        self.reader = threading.Thread(target=read, daemon=True)
        self.reader.start()
        try:
            result = self.started.get(timeout=30)
            if not result or result["address"] != "127.0.0.1":
                raise RuntimeError(self.events[-3:])
            self.startup_ms = (time.perf_counter() - start) * 1000
            self.initial_ms = result["device"]["calibration_ms"]
            check(
                (self.initial_ms > 0) == self.calibrate
                and ("profile" in result["device"]) == self.calibrate,
                result,
            )
            self.port = result["port"]
            self.until(lambda: self.call("GET", "/health")[0] == 200)
        except BaseException:
            self.stop()
            raise
        return self

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self.reader.join(3)
        self.proc.stderr.close()

    def __exit__(self, *_):
        self.stop()

    def call(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            hdr = {"Content-Type": "application/json", **(headers or {})}
            if isinstance(body, dict):
                body = json.dumps(body).encode()
            conn.request(method, path, body=body, headers=hdr)
            r = conn.getresponse()
            return r.status, json.loads(r.read())
        finally:
            conn.close()

    def post(self, item):
        return self.call("POST", "/generate", item)

    def metrics(self):
        return self.call("GET", "/metrics")[1]

    def until(self, cond):
        start = time.monotonic()
        while time.monotonic() - start < 10:
            try:
                if cond():
                    return
            except ConnectionRefusedError:
                pass
            time.sleep(0.008)
        raise AssertionError(self.events[-3:])


def check(cond, detail):
    if not cond:
        raise AssertionError(detail)


def protocol(srv):
    basic = {"prompt": "sensitive-sentinel", "id": "sample", "max_tokens": 8}
    cases = [
        (400, b"{"),
        (400, {}),
        (400, dict(basic, id="__!")),
        (400, dict(basic, bad=4)),
        (400, dict(basic, mode="wrong")),
        (400, dict(basic, nested={"k": 1})),
        (400, b'{"prompt":"a","id":"a","id":"b"}'),
        (413, dict(basic, prompt="x" * 35000)),
        (422, dict(basic, max_tokens=257)),
        (422, dict(basic, prompt="word " * 3000)),
    ]
    for expected, body in cases:
        code, res = srv.post(body)
        check(code == expected and not res["ok"], (expected, code, res))
    for hdr, expected in [
        ({"Content-Type": "text/plain"}, 415),
        ({"Origin": "https://example.invalid"}, 403),
        ({"Host": "example.invalid"}, 403),
    ]:
        code, res = srv.call("POST", "/generate", basic, hdr)
        check(code == expected, (code, res))
    check(srv.call("DELETE", "/requests/missing")[0] == 404, "missing")
    check(srv.call("GET", "/unknown")[0] == 404, "unknown route")
    code, res = srv.post({**basic, "timeout_ms": 1, "max_tokens": 256})
    check(code == 504 and res["error"] == "timeout", (code, res))
    check(srv.post(basic)[0] == 200, "recovery")


LONG = {"id": "head", "prompt": "A B C D " * 60, "max_tokens": 256, "timeout_ms": 30000}


def saturation(srv, pool):
    head = pool.submit(srv.post, LONG)
    srv.until(lambda: srv.metrics()["active"] == 1)
    check(srv.post(LONG)[0] == 409, "duplicate")
    code, res = srv.post(dict(LONG, id="timeout", timeout_ms=25))
    check(code == 504 and res["service_ms"] == 0, (code, res))
    waiters = [pool.submit(srv.post, dict(LONG, id=f"waiting{i}")) for i in range(4)]
    srv.until(lambda: srv.metrics()["depth"] == 4)
    code, res = srv.post(dict(LONG, id="excess"))
    check(code == 429 and res["error"] == "busy", (code, res))
    for i, job in enumerate(waiters):
        check(srv.call("DELETE", f"/requests/waiting{i}")[0] == 202, "queued cancel")
        check(job.result()[0] == 409, "queued response")
    check(srv.call("DELETE", "/requests/head")[0] == 202, "active cancel")
    check(head.result()[1]["error"] == "cancelled", "cancelled")
    before = srv.metrics()["cancelled"]
    with socket.create_connection(("127.0.0.1", srv.port), timeout=5) as sock:
        doc = json.dumps(dict(LONG, id="disconnect")).encode()
        header = f"POST /generate HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\nContent-Type: application/json\r\nContent-Length: {len(doc)}\r\n\r\n"
        sock.sendall(header.encode() + doc)
        srv.until(lambda: srv.metrics()["active"] == 1)
    srv.until(lambda: srv.metrics()["cancelled"] == before + 1)
    check(srv.metrics()["active"] == 0, "disconnect cleanup")


def stress(srv, pool, count, build):
    prompts = [
        "The next number is 1, 2, 3,",
        "白日依山尽，",
        "int main() {",
        "x y x y x y x",
        "End of a long day.",
    ]
    with Client("--threads", 6, exe=build / "aspec") as c:
        refs = [c.ask(prompt=p, max_tokens=12) for p in prompts]

    def one(i):
        name = list(MODES)[i % len(MODES)]
        item = {
            "id": f"client_{i}",
            "prompt": prompts[i % len(prompts)],
            "max_tokens": 12,
            **MODES[name],
        }
        start = time.perf_counter()
        code, r = srv.post(item)
        ms = 1000 * (time.perf_counter() - start)
        check(code == 200 and r["id"] == item["id"], (code, r))
        check(not divergence(refs[i % len(refs)], r), f"cross-request mismatch {i}")
        return {
            "index": i,
            "variant": name,
            "wall_ms": ms,
            "queue_ms": r["queue_ms"],
            "service_ms": r["service_ms"],
            "calibration_ms": r["runtime"]["calibration_ms"],
            "request_ms": r["metrics"]["request_ms"],
            "latency_ms": r["metrics"]["latency_ms"],
            "ids": r["ids"],
            "stop": r["stop"],
            "serial": r["serial"],
        }

    # 四个并发客户端，单模型工作线程。更大的突发由 saturation 测试独立覆盖。
    seen = []
    for offset in range(0, count, 4):
        seen.extend(pool.map(one, range(offset, min(count, offset + 4))))
    check(len({r["serial"] for r in seen}) == count, "duplicate serial")
    # 同一实例最多标定一次，数值随实例保留，不能把每个响应的值重复相加。
    times = {r["calibration_ms"] for r in seen if r["calibration_ms"] > 0}
    if srv.calibrate:
        check(all(r["calibration_ms"] == srv.initial_ms for r in seen), times)
    else:
        ordered = sorted(seen, key=lambda r: r["serial"])
        ready = False
        for record in ordered:
            ready |= record["variant"] == "hardware"
            check((record["calibration_ms"] > 0) == ready, record["index"])
    check(len(times) <= 1, times)
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=Path, default=ROOT / "build/release")
    ap.add_argument("--count", type=int, default=28)
    ap.add_argument("--calibrate", action="store_true", help="profile before listening")
    ap.add_argument("--out", type=Path, help="result stem (new .json and .jsonl files)")
    args = ap.parse_args()
    if not 1 <= args.count <= 100000:
        ap.error("--count must be 1..100000")
    if args.out and any(
        Path(str(args.out) + ext).exists() for ext in (".json", ".jsonl")
    ):
        ap.error("--out exists")
    build = args.build.resolve()
    with (
        LocalServer(build, args.calibrate) as srv,
        futures.ThreadPoolExecutor(8) as pool,
    ):
        protocol(srv)
        saturation(srv, pool)
        rows = stress(srv, pool, args.count, build)
        busy = pool.submit(srv.post, LONG)
        srv.until(lambda: srv.metrics()["active"] == 1)
        waiting = pool.submit(srv.post, dict(LONG, id="closing"))
        srv.until(lambda: srv.metrics()["depth"] == 1)
        srv.proc.terminate()
        check(busy.result()[0] == 409 and waiting.result()[0] == 409, "shutdown")
    check(srv.proc.returncode == 0, ("server exit", srv.proc.returncode))
    check("sensitive-sentinel" not in str(srv.events), "log leak")
    metrics = srv.events[-1]["metrics"]
    check(metrics["closed"] and not metrics["depth"] and not metrics["active"], metrics)
    check(
        metrics["submitted"]
        == sum(metrics[x] for x in ("completed", "failed", "cancelled", "timeouts")),
        metrics,
    )
    check(
        metrics["high_water"] == 4
        and metrics["busy"] >= 1
        and metrics["duplicates"] >= 1,
        metrics,
    )
    result = {
        "parallel_clients": 4,
        "startup_ms": srv.startup_ms,
        "initial_calibration_ms": srv.initial_ms,
        "precalibrated": args.calibrate,
        "checked": len(rows),
        "p50_ms": statistics.median(x["wall_ms"] for x in rows),
        "metrics": metrics,
    }
    print(json.dumps(result))
    label = build.name + ("-precalibrated" if args.calibrate else "")
    stem = args.out or ROOT / "results/service" / label
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ending, body in [
        (".json", json.dumps(dict(result, requests=rows), indent=2) + "\n"),
        (".jsonl", "".join(json.dumps(r) + "\n" for r in srv.events)),
    ]:
        with Path(str(stem) + ending).open("x" if args.out else "w") as report:
            report.write(body)


if __name__ == "__main__":
    main()
