#!/usr/bin/env python3
"""读取已完成的两套正式评测，重算总表并生成带图的 Markdown 报告。不会修改原始数据。"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from shutil import copyfile

from analyze import aggregate, read
from audit import audit, require
from workloads import MODES

NAMES = {
    "baseline": "贪心",
    "fixed2": "固定 2",
    "fixed4": "固定 4",
    "fixed8": "固定 8",
    "acceptance": "接受率",
    "cost": "实测成本",
    "hardware": "硬件感知",
}
TYPES = {
    "zh": "中文问答",
    "en": "英文问答",
    "code": "代码生成",
    "completion": "代码补全",
    "repeat": "重复文本",
    "json": "结构化 JSON",
    "math": "数学推理",
    "long": "长上下文",
}
SPLITS = {
    "core-replacement": "替代 24 条",
    "holdout": "独立留出 16 条",
    "extension": "扩展 8 条",
}


def fmt(v, d=2):
    return "—" if v is None else f"{v:.{d}f}"


def interval(m):
    if m["ci_low"] is None:
        return "—"
    return f"{m['ci_low']:.3f}–{m['ci_high']:.3f}"


def table(head, items):
    def line(xs):
        return "|" + "|".join(map(str, xs)) + "|"

    return "\n".join(
        [
            line(head),
            line(["---"] + ["---:" for _ in head[1:]]),
            *(line(r) for r in items),
        ]
    )


def load(folder):
    report = audit(folder)
    meta, rows, ref = read(folder)
    require(
        meta["variants"] == MODES and meta["cases"] == 48 and meta["repeats"] >= 5,
        "expected complete seven-mode evaluation",
    )
    summary = json.loads((folder / "summary.json").read_text())
    for variant in NAMES:
        data = [r for r in rows if r["variant"] == variant]
        require(
            summary["total"]["all"][variant] == aggregate(ref, data),
            "total aggregation",
        )
    raw = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
    traces = [
        r for row in raw if row["variant"] == "hardware" for r in row["out"]["trace"]
    ]
    return meta, rows, summary, report, traces


def device(folder, output):
    label = folder.name.upper()
    meta, rows, summary, report, traces = load(folder)
    whole = summary["total"]["all"]
    baseline, hw = whole["baseline"], whole["hardware"]
    winner = max(whole, key=lambda name: whole[name]["speedup"])
    runtime = meta["runtime"]
    calib = runtime["calibration_ms"]
    saving = baseline["mean_ms"] - hw["mean_ms"]
    amortization = (
        f"在后续负载保持同一混合比例的假设下，按均值差估算约需 {math.ceil(calib / saving)} 条请求才能摊平一次标定。"
        if saving > 0
        else "总体未节省时间，因此不能给出标定回本次数。"
    )
    profile = runtime["profile"]
    body = [
        f"## {label} 数据",
        f"{meta['threads']} 个推理线程，加载事件 {meta['load_ms']:.1f} ms，首次标定 {calib:.1f} ms。硬件策略和贪心每次平均相差 {saving:.2f} ms，正值表示节省。{amortization}这是估算，不含首次文件缓存和其他启动波动。",
        f"按整组总时长，点估计最高的是{NAMES[winner]}，为 {whole[winner]['speedup']:.4f}×。下表区间均对贪心计算，不能用点估计的微小差异断言两个自适应方法有显著优劣。",
        f"![{label} 总体对照](evidence/{folder.name}/overview.png)",
        "### 请求耗时与产出",
        "时延以毫秒计。每种模式 "
        + str(hw["n"])
        + " 次。配对胜场为比同轮同提示的贪心耗时更短的次数。",
        table(
            [
                "模式",
                "加速比",
                "95% 区间",
                "胜场",
                "token/s",
                "TTFT",
                "TPOT",
                "均值",
                "P50",
                "P95",
                "P99",
            ],
            [
                [
                    NAMES[k],
                    fmt(m["speedup"], 4),
                    interval(m),
                    "—" if k == "baseline" else m["paired_wins"],
                    *(
                        fmt(m[q])
                        for q in (
                            "tokens_s",
                            "ttft_ms",
                            "tpot_ms",
                            "mean_ms",
                            "p50_ms",
                            "p95_ms",
                            "p99_ms",
                        )
                    ),
                ]
                for k in NAMES
                for m in [whole[k]]
            ],
        ),
        "### 成本与实际工作量",
        "阶段耗时为每请求均值，单位 ms。前向总数含 prefill。接受均值只在实际有候选的轮次上计算。贪心的验证列用扣除 prefill 的后续前向近似。采样属于前向的子区间。",
        table(
            [
                "模式",
                "预填充",
                "草稿",
                "验证",
                "结算",
                "采样",
                "目标调用",
                "输入行",
                "接受/提出",
                "接受率",
                "接受均值",
                "切换",
            ],
            [
                [
                    NAMES[k],
                    *(
                        fmt(m[q], 3)
                        for q in (
                            "prefill_ms",
                            "draft_ms",
                            "verify_ms",
                            "rollback_ms",
                            "sample_ms",
                        )
                    ),
                    m["target_calls"],
                    m["rows"],
                    f"{m['accepted']}/{m['proposed']}" if m["proposed"] else "—",
                    f"{m['acceptance']:.1%}" if m["acceptance"] is not None else "—",
                    fmt(m["mean_accepted"]),
                    m["switches"],
                ]
                for k in NAMES
                for m in [whole[k]]
            ],
        ),
        "### 进程、设备和边界时间",
        "CPU 按进程累计时间除以墙钟，100% 对应一个满载逻辑处理器。RSS 是采样最大值，峰值按进程高水位。GPU 为主机 AMD 适配器最忙物理引擎均值，显存为整卡专用内存最大采样，包含桌面和其他进程。无读数保留空白。IPC 含本地 JSONL 管道和序列化。",
        table(
            [
                "模式",
                "CPU %",
                "RSS MiB",
                "峰值 MiB",
                "GPU %",
                "显存 MiB",
                "GPU 样本数",
                "采到请求数",
                "Runner ms",
                "IPC ms",
            ],
            [
                [
                    NAMES[k],
                    *(
                        fmt(m[q], 1)
                        for q in (
                            "cpu_pct",
                            "rss_mib",
                            "process_peak_mib",
                            "gpu_pct",
                            "vram_mib",
                        )
                    ),
                    m["gpu_samples"],
                    m["requests_with_gpu_samples"],
                    fmt(m["request_ms"]),
                    fmt(m["ipc_ms"]),
                ]
                for k in NAMES
                for m in [whole[k]]
            ],
        ),
        "### 按数据集与类别拆分",
        "每组使用各自的同轮贪心作 1.000 基准，末列为硬件感知策略的区间。各类别只有 6 条不同输入，分类结果主要用于排查差异。",
        table(
            ["范围", *[NAMES[k] for k in NAMES if k != "baseline"], "硬件 95% 区间"],
            [
                [
                    name,
                    *(fmt(data[k]["speedup"], 3) for k in NAMES if k != "baseline"),
                    interval(data["hardware"]),
                ]
                for key, groups in (("split", SPLITS), ("category", TYPES))
                for g, name in groups.items()
                for data in [summary[key][g]]
            ],
        ),
        f"![{label} 分类热图](evidence/{folder.name}/categories.png)",
        "### 较慢输入的成本在哪里",
        "下表给出硬件感知策略的候选利用率。多算行是相对基线额外送入目标的行数，按请求平均。验证差是两种模式的平均后续验证耗时之差，正值表示投机该段更慢。不同 prefill 时长和系统波动也会影响总时间。",
        table(
            [
                "类别",
                "加速比",
                "接受/提出",
                "裁剪数",
                "多算行/次",
                "验证差 ms",
                "预填充占比",
            ],
            [
                [
                    name,
                    fmt(m["speedup"], 3),
                    f"{m['accepted']}/{m['proposed']}",
                    m["trimmed"],
                    fmt((m["rows"] - b["rows"]) / m["n"]),
                    fmt(m["verify_ms"] - b["verify_ms"]),
                    f"{m['prefill_ms'] / m['mean_ms']:.1%}",
                ]
                for g, name in TYPES.items()
                for m in [summary["category"][g]["hardware"]]
                for b in [summary["category"][g]["baseline"]]
            ],
        ),
        "### 决策轨迹与可复核文件",
        table(
            ["标定前缀", "K=0", "K=2", "K=4", "K=8"],
            [
                [profile[c + "_ctx"], *(fmt(v, 3) for v in profile[c + "_ms"])]
                for c in ("short", "long")
            ],
        ),
        "单位为一次校准前向的 ms，批宽为 K+1。下列动作只统计硬件感知模式，包含因没有匹配而只用一行的轮次。",
        table(
            ["请求动作 K", "轮次", "有候选轮次", "接受项", "实际新增项"],
            [
                [
                    k,
                    len(group),
                    sum(r["proposed"] > 0 for r in group),
                    sum(r["accepted"] for r in group),
                    sum(r["emitted"] for r in group),
                ]
                for k in (0, 2, 4, 8)
                for group in [[r for r in traces if r["requested"] == k]]
            ],
        ),
        "理由分布为 "
        + "、".join(
            f"`{why}` {count}"
            for why, count in Counter(r["reason"] for r in traces).most_common()
        )
        + "。",
        f"![{label} 单次请求动作](evidence/{folder.name}/timeline.png)",
        f"对照 {report['records']} 条，其中非基线 {report['matched_responses']} 条。未见 ID 或停止原因差异。三个自适应模式共回放 {report['replayed']} 条、{report['verified_rounds']} 轮。[运行清单](evidence/{folder.name}/manifest.json) 和 [按输入、分组与策略的统计](evidence/{folder.name}/breakdown.csv) 可直接查看。",
    ]
    deck = output / "evidence" / folder.name
    deck.mkdir(parents=True, exist_ok=True)
    for filename in [
        "overview.png",
        "categories.png",
        "timeline.png",
        "manifest.json",
        "breakdown.csv",
    ]:
        if filename.endswith(".csv"):
            (deck / filename).write_text((folder / filename).read_text())
        else:
            copyfile(folder / filename, deck / filename)
    return body, meta, summary, report, rows


def explain(name, summary):
    groups = summary["category"]
    high = max(TYPES, key=lambda k: groups[k]["hardware"]["speedup"])
    fastest = groups[high]["hardware"]
    sentences = [
        f"{name.upper()} 硬件策略收益最高的类别是{TYPES[high]}，达到 {fastest['speedup']:.3f}×。"
    ]
    for k, category in TYPES.items():
        a = groups[k]["hardware"]
        if a["speedup"] >= 1:
            continue
        b = groups[k]["baseline"]
        gain = b["calls_per_request"] - a["calls_per_request"]
        diff = a["verify_ms"] - b["verify_ms"]
        pre = a["prefill_ms"] - b["prefill_ms"]
        sentences.append(
            f"{category}为 {a['speedup']:.3f}×（区间 {interval(a)}），提出 {a['proposed']} 项、接受 {a['accepted']} 项，每请求平均少调用 {gain:.2f} 次，验证耗时差 {diff:+.2f} ms，预填充差 {pre:+.2f} ms。"
        )
    return "".join(sentences)


def generate(p, out):
    info = {device_id: device(p / device_id, out) for device_id in ("cpu", "hip")}
    cpu, hip = info["cpu"][1], info["hip"][1]
    for k in ("repeats", "tokens", "model_sha256", "dataset_hash", "source", "seed"):
        require(cpu[k] == hip[k], k)
    for _, m, _, _, _ in info.values():
        require(
            m["dirty"] is False and m["runtime"]["flash"] is False, "frozen benchmark"
        )
    counts = Counter(r["stop"] for _, _, _, _, rows in info.values() for r in rows)
    prompt = [r["prompt_tokens"] for _, _, _, _, rows in info.values() for r in rows]
    body = [
        "# AdaptiveSpec 七模式性能报告",
        "## 先读结论",
        table(
            [
                "设备",
                "贪心 token/s",
                "硬件感知 token/s",
                "加速比",
                "95% 区间",
                "独立留出",
                "留出 95% 区间",
                "目标前向减少",
            ],
            [
                [
                    name.upper(),
                    fmt(b["tokens_s"]),
                    fmt(h["tokens_s"]),
                    fmt(h["speedup"], 4),
                    interval(h),
                    fmt(t["speedup"], 4),
                    interval(t),
                    f"{1 - h['target_calls'] / b['target_calls']:.1%}",
                ]
                for name, (_, _, s, _, _) in info.items()
                for b, h, t in [
                    (
                        s["total"]["all"]["baseline"],
                        s["total"]["all"]["hardware"],
                        s["split"]["holdout"]["hardware"],
                    )
                ]
            ],
        ),
        "加速比大于 1 代表比同设备贪心快。区间覆盖 1 时不能据此认定有稳定收益或退化。详细分解见各设备的分类表。若只跑一次，先考虑加载与标定开销。",
        explain("cpu", info["cpu"][2]),
        explain("hip", info["hip"][2]),
        "## 实验约定",
        f"- 本地 CPU 与 HIP 分组，硬件信息见 [实验记录](experiments.md)。正式冻结提交 `{cpu['source']}`，两份 manifest 中计时相关源文件均为 clean。后续的文档、审计和输入边界修订单独验收。",
        f"- Qwen3-0.6B Q8_0、FP16 KV、非 Flash、上下文 {cpu['runtime']['context']}、批上限 {cpu['runtime']['batch']}、{cpu['runtime']['argmax']} 贪心。提示长度 {min(prompt)}–{max(prompt)} 个 ID，最多输出 {cpu['tokens']} 项。GPU 请求卸载 {hip['runtime']['gpu_layers']} 层上限，实际驻留见设备日志。整组停止原因计数为 "
        + "、".join(f"{key} {n}" for key, n in counts.items())
        + "。",
        f"- 每设备 48 个输入 × 7 组 × {cpu['repeats']} 轮。两套共 {cpu['records'] + hip['records']} 条。每种模式先预热一次，随机种子 {cpu['seed']}。先打乱提示，再在每个提示内部交错模式。每条结果与同设备该提示第一次基线对齐，重复基线也校验。不同硬件不作逐位一致承诺。",
        "- 24 条 core-replacement 为替代开发集，16 条 holdout 与 8 条 extension 独立冻结。[输入散列](../benchmarks/SHA256SUMS) 在运行前校验。未取得原设计的 24 条正文。筛选器消融只用替代开发集，正式留出结论单列呈现。",
        "- 加速比为同轮同提示的贪心总 latency_ms 除以策略总 latency_ms。吞吐量为总 ID 数除以总引擎时间。含分词、提示、解码、回调与策略，排除加载、启动标定、序列化和网络。TTFT 为请求均值，TPOT 按所有后续项加权。",
        "- 各提示的多轮合为一个聚类，种子 552 有放回重采样 2000 次，取总量比的经验 2.5% 和 97.5% 分位。P95 至少 40 次、P99 至少 100 次才报告。不同提示的数量为 48。主机功耗、温度与系统后台负载未锁定。区间不能消除这类系统误差。",
    ]
    for data in info.values():
        body += data[0]
    body += [
        "## 复核",
        "详细操作与负向实验见 [实验记录](experiments.md)。本地忽略目录 `results/final/{cpu,hip}` 和证据压缩包包含 raw.jsonl、raw.json、raw.csv、differences.json、replay.jsonl、summary.json、breakdown.csv。JSONL 保存 ID、输出、决策、设备信息和各段计时。GPU 另有 adapter.csv。由 [独立审计器](../benchmarks/audit.py) 将三份原始表示逐项核对，并重演交错次序。",
        "```bash\npython3 benchmarks/audit.py results/final/cpu results/final/hip --replay-exe build/release/aspec\npython3 benchmarks/report.py --root results/final --out results/report-preview\n```",
    ]
    (out / "BENCHMARK_REPORT.md").write_text("\n\n".join(body) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/final"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    generate(args.root, args.out)
