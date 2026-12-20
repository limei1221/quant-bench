"""Plot throughput, TTFT and TPOT vs request rate for each model.

Usage: python3 bench/plot_bench.py
Reads  results/bench/summary.csv
Writes results/bench/{throughput,ttft,tpot}.png
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.join(os.path.dirname(__file__), "..")
RATES = ["1", "4", "8", "16", "24", "32", "inf"]
MODELS = [
    ("bf16", "Qwen3-8B (BF16)", "#257de0"),
    ("w4a16_asym_awq", "Qwen3-8B-W4A16-ASYM-AWQ", "#f47230"),
    ("w8a8", "Qwen3-8B-W8A8-Dynamic-Per-Token", "#00b894"),
    ("fp8_block", "Qwen3-8B-FP8-Block", "#f2a600"),
]

rows = list(csv.DictReader(open(os.path.join(ROOT, "results/bench/summary.csv"))))
data = {(r["model"], r["rate"]): r for r in rows}
x = range(len(RATES))  # evenly spaced, since inf has no position on a numeric axis


def plot(name, title, ylabel, series, log=False, ylim=None):
    """series: list of (csv column, linestyle, legend label)."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for label, model, color in MODELS:
        for col, style, _ in series:
            ax.plot(x, [float(data[(label, r)][col]) for r in RATES], color=color, linewidth=2,
                    linestyle=style, marker="o", markersize=6, markeredgecolor="white",
                    markeredgewidth=1.5)

    ax.set_xticks(list(x), RATES)
    ax.set_xlabel("Request rate (req/s)", color="#666666")
    ax.set_ylabel(ylabel, color="#666666")
    ax.set_title(title, loc="left", color="#191919")
    if log:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#666666", length=0)

    handles = [Line2D([], [], color=c, linewidth=3, label=m)
               for _, m, c in MODELS]
    if len(series) > 1:
        handles += [Line2D([], [], color="#666666", linewidth=2, linestyle=s, label=lbl)
                    for _, s, lbl in series]
    ax.legend(handles=handles, frameon=False, loc="upper left")

    out = os.path.join(ROOT, f"results/bench/{name}.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


plot("throughput", "Qwen3-8B serving throughput on one H100", "Output throughput (tok/s)",
     [("output_tok_s", "-", "")], ylim=(0, 7500))
plot("ttft", "Time to first token (log scale)", "TTFT (ms)",
     [("p50_ttft_ms", "-", "p50"), ("p99_ttft_ms", "--", "p99")], log=True)
plot("tpot", "Time per output token", "TPOT (ms)",
     [("p50_tpot_ms", "-", "p50"), ("p99_tpot_ms", "--", "p99")], ylim=(0, 55))
