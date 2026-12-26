#!/usr/bin/env python3
"""读取已验收的实测记录生成图表。只读取系统字体，不分发字体文件。"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

INK = "#142D46"
BLUE = "#3775B3"
TEAL = "#008373"
GOLD = "#DE7B37"
MUTED = "#526B81"
LINE = "#D7E4EB"
PALETTE = {
    "baseline": "#72869A",
    "hardware": TEAL,
    "fixed2": "#7EA2CB",
    "fixed4": "#6693BE",
    "fixed8": "#477FAE",
    "cost": "#755DA3",
    "acceptance": "#4E5E8C",
    "ungated": "#536A9F",
    "min3": "#B26526",
}
FONT = Path("/mnt/c/Windows/Fonts/msyh.ttc")
zh = FONT.exists()
if zh:
    for name in ["msyh.ttc", "msyhbd.ttc"]:
        f = FONT.parent / name
        if f.exists():
            font_manager.fontManager.addfont(f)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams.update(
    {
        "axes.unicode_minus": False,
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.edgecolor": LINE,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def tr(cn, en):
    return cn if zh else en


def name(k):
    return {
        "baseline": "Greedy",
        "hardware": tr("硬件感知", "Hardware"),
        "acceptance": tr("接受率", "Acceptance"),
        "cost": tr("实测成本", "Cost"),
        "ungated": tr("关闭筛选", "Gate off"),
        "min3": tr("后缀 ≥ 3", "Match ≥ 3"),
    }.get(k, k.replace("fixed", "K = "))


def title(fig, headline, desc):
    fig.text(0.055, 0.935, headline, fontsize=19, weight="bold", va="top")
    fig.text(0.056, 0.865, desc, color=MUTED, fontsize=11, va="top")


def save(fig, path, note):
    fig.text(0.055, 0.042, note, color=MUTED, fontsize=9.5)
    fig.savefig(path, dpi=156)
    plt.close(fig)


def overview(dest, manifest, data):
    methods = list(manifest["variants"])
    metrics = [data["total"]["all"][k] for k in methods]
    speed = np.array([m["speedup"] for m in metrics])
    calls = [m["calls_per_request"] for m in metrics]
    throughput = [m["tokens_s"] for m in metrics]
    height = np.arange(len(methods))
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.4, 6.5), gridspec_kw={"width_ratios": [1.26, 1]}
    )
    fig.subplots_adjust(left=0.16, right=0.93, top=0.725, bottom=0.163, wspace=0.23)
    tag = manifest["device"].upper()
    title(
        fig,
        f"{tag}   /   "
        + tr("端到端收益与目标模型调用", "End-to-end speed and target work"),
        f"Qwen3-0.6B  ·  Q8_0     |     {manifest['cases']} "
        + tr("条输入", "prompts")
        + f"   ×   {manifest['repeats']} "
        + tr("轮", "repeats")
        + f"     |     {manifest['threads']} "
        + tr("线程", "threads")
        + "     |     "
        + tr("最多生成", "up to")
        + f" {manifest['tokens']} tokens",
    )
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LINE, alpha=0.75)
        ax.set_ylim(len(methods) - 0.5, -0.5)
        ax.tick_params(length=0, pad=9)
        ax.spines["left"].set_visible(False)
    left.set_yticks(height, [name(k) for k in methods])
    right.set_yticks([])
    left.axvline(1, ls="--", color=MUTED, lw=1.15)
    edges = [m["ci_low"] or m["speedup"] for m in metrics]
    ends = [m["ci_high"] or m["speedup"] for m in metrics]
    span = max(0.15, max(ends) - min(edges))
    left.set_xlim(min(edges) - span * 0.2, max(ends) + span * 0.32)
    left.set_title(
        tr("相对普通解码的加速比", "Speedup vs greedy"),
        loc="left",
        weight="bold",
        pad=15,
        fontsize=12,
    )
    right.set_title(
        tr(
            "每请求前向次数   /   吞吐量 (tok/s)",
            "Calls per request  /  throughput (tok/s)",
        ),
        loc="left",
        weight="bold",
        pad=15,
        fontsize=12,
    )
    right.set_xlim(0, max(calls) * 1.30)
    for i, k in enumerate(methods):
        color = PALETTE[k]
        s = speed[i]
        left.plot(
            [edges[i], ends[i]],
            [i, i],
            lw=3,
            color=color,
            alpha=0.7,
            solid_capstyle="round",
        )
        left.plot(s, i, "o", color=color, ms=10, markeredgecolor="white")
        left.text(
            ends[i] + span * 0.05,
            i,
            f"{s:.3f}×",
            va="center",
            color=color,
            fontsize=10.5,
            weight="bold",
        )
        right.barh(i, calls[i], color=color, height=0.54)
        right.text(
            calls[i] - 0.02 * max(calls),
            i,
            f"{calls[i]:.1f}",
            color="white",
            ha="right",
            va="center",
            weight="bold",
            fontsize=10,
        )
        right.text(
            max(calls) * 1.26,
            i,
            f"{throughput[i]:.1f}",
            ha="right",
            va="center",
            color=color,
            weight="bold",
        )
    save(
        fig,
        dest / "overview.png",
        tr(
            "加速比按成对总时长计算。横线为按输入聚类的 95% 自举区间。调用次数含预填充，标定和模型加载另计。",
            "Paired total latency ratio. Bars show prompt-clustered 95% intervals. Calls include prefill. Calibration and model loading excluded.",
        ),
    )


def heatmap(dest, manifest, data):
    methods = [k for k in manifest["variants"] if k != "baseline"]
    cats = [
        k
        for k in ("zh", "en", "code", "completion", "repeat", "json", "math", "long")
        if k in data["category"]
    ]
    if len(cats) < 3:
        return
    cn = {
        "zh": "中文问答",
        "en": "英文问答",
        "code": "代码生成",
        "completion": "代码补全",
        "repeat": "重复文本",
        "json": "结构化 JSON",
        "math": "数学推理",
        "long": "长上下文",
    }
    mat = np.array(
        [[data["category"][cat][k]["speedup"] for k in methods] for cat in cats]
    )
    fig, ax = plt.subplots(figsize=(11.2, 7.4))
    fig.subplots_adjust(left=0.20, right=0.93, top=0.716, bottom=0.153)
    title(
        fig,
        manifest["device"].upper()
        + "   /   "
        + tr("不同负载上的加速比", "Speedup by workload"),
        tr(
            "每格使用该类全部配对请求。橙色低于基线，青色高于基线。",
            "All paired trials in each category. Orange is slower, teal is faster.",
        ),
    )
    cmap = LinearSegmentedColormap.from_list(
        "relative", ["#BF512B", "#FFEBDD", "#FAFBFC", "#A2DDD0", "#00736B"]
    )
    ax.imshow(
        mat,
        aspect="auto",
        cmap=cmap,
        norm=TwoSlopeNorm(
            vmin=min(0.86, mat.min()), vcenter=1.0, vmax=max(1.35, mat.max())
        ),
    )
    ax.set_xticks(range(len(methods)), [name(k) for k in methods])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(cats)), [tr(cn[k], k) for k in cats])
    ax.tick_params(length=0, pad=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, row in enumerate(mat):
        for j, s in enumerate(row):
            ax.text(
                j,
                i,
                f"{s:.3f}×",
                va="center",
                ha="center",
                color="white"
                if s > max(1.35, mat.max()) * 0.87 or s < min(0.86, mat.min()) + 0.025
                else INK,
                weight="bold",
            )
    for i in range(len(cats) + 1):
        ax.axhline(i - 0.5, color="white", lw=2)
    for j in range(len(methods) + 1):
        ax.axvline(j - 0.5, color="white", lw=2)
    save(
        fig,
        dest / "categories.png",
        tr(
            "包含预填充，短输出和长提示会稀释解码阶段的收益。不同输入集的独立结果见 breakdown.csv。",
            "Includes prefill. Short outputs and long prompts dilute decode improvements. See breakdown.csv for each split.",
        ),
    )


def timeline(dest, manifest, rows):
    traces = [r for r in rows if r["variant"] == "hardware" and r["out"]["trace"]]
    if not traces:
        return
    # 按切换次数选择有教学价值的一条，展示决策，不用它单独宣传速度。
    row = max(
        traces,
        key=lambda r: (
            r["out"]["metrics"]["switches"],
            r["out"]["metrics"]["proposed"],
        ),
    )
    t = row["out"]["trace"]
    x = np.arange(1, len(t) + 1)
    fig, (a, b) = plt.subplots(2, 1, figsize=(12.4, 6.9), sharex=True)
    fig.subplots_adjust(left=0.108, right=0.94, top=0.69, bottom=0.17, hspace=0.24)
    title(
        fig,
        manifest["device"].upper()
        + "   /   "
        + tr("一次请求内的动态调度", "Adaptive dispatch within a request"),
        f"{row['case']}     ·     "
        + tr("第 ", "repeat ")
        + str(row["repeat"] + 1)
        + tr(
            " 轮    ·    按切换次数选例，不用于总体性能估计",
            "   ·   selected for switches, not aggregate speed",
        ),
    )
    for ax in [a, b]:
        ax.grid(axis="y", color=LINE)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0, pad=6)
    a.step(
        x,
        [v["requested"] for v in t],
        where="mid",
        label=tr("策略 K", "Requested K"),
        color=BLUE,
        lw=2,
    )
    a.bar(
        x,
        [v["proposed"] for v in t],
        color="#B0CEDC",
        width=0.68,
        label=tr("验证候选", "Proposed"),
    )
    a.bar(
        x,
        [v["accepted"] for v in t],
        color=TEAL,
        width=0.45,
        label=tr("接受", "Accepted"),
    )
    a.set_ylabel("Tokens")
    a.set_yticks([0, 2, 4, 6, 8])
    a.legend(
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        frameon=False,
        borderaxespad=0,
    )
    b.plot(
        x,
        [v["wall_ms"] / v["emitted"] for v in t],
        marker="o",
        ms=4,
        lw=1.8,
        color=GOLD,
    )
    b.set_ylabel("ms / token")
    b.set_xlabel(tr("解码轮次", "Decoding round"))
    b.set_xlim(0.5, len(t) + 0.5)
    b.set_ylim(bottom=0)
    b.set_xticks(x[:: max(1, len(x) // 14)])
    save(
        fig,
        dest / "timeline.png",
        tr(
            "实际收益按本轮发出的 token 数计。候选为空时，目标模型只处理上一个已提交的 token。",
            "Cost uses emitted tokens. With no candidate the target processes only the pending token.",
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    d = p.parse_args().run
    meta = json.loads((d / "manifest.json").read_text())
    data = json.loads((d / "summary.json").read_text())
    rows = [json.loads(x) for x in (d / "raw.jsonl").read_text().splitlines()]
    overview(d, meta, data)
    heatmap(d, meta, data)
    timeline(d, meta, rows)


if __name__ == "__main__":
    main()
