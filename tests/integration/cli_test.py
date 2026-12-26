"""检查真实 CLI 的输入合并、逐项输出和错误恢复。所有模型均来自本地目录。"""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

EXE = Path(sys.argv[1]).resolve()
ROOT = Path(__file__).resolve().parents[2]


def run(*args, data="", expect=0):
    proc = subprocess.run(
        [str(EXE), *args],
        check=False,
        input=data,
        text=True,
        capture_output=True,
        cwd=ROOT,
        timeout=90,
    )
    if proc.returncode != expect:
        raise RuntimeError(
            (args, proc.returncode, proc.stderr[-500:], proc.stdout[-250:])
        )
    return [json.loads(x) for x in proc.stdout.splitlines()]


def check(condition, info):
    if not condition:
        raise AssertionError(info)


def main():
    with TemporaryDirectory() as d:
        path = Path(d) / "config.json"
        config = json.loads((ROOT / "configs/cpu.json").read_text())
        config["request"].update(mode="fixed", max_tokens=17, prompt="wrong")
        path.write_text(json.dumps(config))
        prompt = "one two three one two three one"
        rows = run(
            "--mode",
            "baseline",
            "--config",
            str(path),
            "--max-tokens",
            "7",
            "--prompt",
            prompt,
            "--stream",
        )
        baseline = rows[-1]
        check(
            [e["id"] for e in rows[:-1] if e["event"] == "token"] == baseline["ids"],
            rows,
        )
        check(
            baseline["mode"] == "baseline" and 0 < baseline["generated"] <= 7, baseline
        )
        tokens = run("--tokenize", "--prompt", prompt)[0]
        check(
            len(tokens["ids"]) == tokens["tokens"] == baseline["prompt_tokens"], tokens
        )
        check(all(type(x) is int and x >= 0 for x in tokens["ids"]), tokens)
        run("--stream", "--tokenize", "--prompt", prompt, expect=1)
        run("--replay", "--tokenize", expect=1)
        run("--mode", "cost", "--min-match", "3", "--prompt", prompt, expect=1)
        data = [
            {"prompt": prompt, "max_tokens": 7, "mode": "hardware", "trace": True},
            {"prompt": "", "mode": "bad"},
            [],
            {"prompt": prompt, "max_tokens": 7, "mode": "fixed", "k": 4, "trace": True},
            {"prompt": prompt, "mode": "tree", "width": 5},
        ]
        lines = "".join(json.dumps(j) + "\n" for j in data) + "{\n"
        result = run(
            "--config",
            str(path),
            "--jsonl",
            "--scan",
            "--no-gate",
            data=lines,
            expect=2,
        )
        check(len(result) == 6, result)
        for i in [0, 3]:
            check(
                (result[i]["ids"], result[i]["stop"])
                == (baseline["ids"], baseline["stop"]),
                i,
            )
            check(
                not result[i]["indexed"]
                and not result[i]["gate"]
                and result[i]["trace"],
                i,
            )
        for i in [1, 2, 4, 5]:
            check(result[i].get("error") == "invalid", result[i])
        replay = run("--replay", data=json.dumps(result[0]) + "\n")
        check(
            replay == [{"ok": True, "verified_rounds": len(result[0]["trace"])}], replay
        )
        path.write_text('{"bad":true}')
        run("--config", str(path), expect=1)
        run("--no-such-flag", "yes", expect=1)
        run("--mode", expect=1)
        run("--threads", "1.2", "--prompt", prompt, expect=1)
        run("--model", str(Path(d) / "missing.gguf"), "--prompt", prompt, expect=1)
        print(
            "CLI stream, JSONL recovery, config precedence, replay and invalid inputs passed"
        )


if __name__ == "__main__":
    main()
