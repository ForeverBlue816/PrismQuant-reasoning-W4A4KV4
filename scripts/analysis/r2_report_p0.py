#!/usr/bin/env python3
"""Round 2, P0: tables (markdown) and the onset histogram from runs/round2/p0/p0.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXP = Path(__file__).resolve().parents[2]
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def histogram(report: dict, out: Path) -> None:
    names = ["M1 MATH-500 FlatQuant", "M1 AIME-120 FlatQuant"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), dpi=160, sharey=False)
    for ax, name, color in zip(axes, names, COLORS):
        run = report["runs"][name]
        counts = run["onset_histogram_1k"][:16] + [sum(run["onset_histogram_1k"][16:])]
        ax.bar(range(len(counts)), counts, width=0.82, color=color, zorder=3)
        for x, y in enumerate(counts):
            if y:
                ax.annotate(str(y), (x, y), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7, color=INK)
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels([str(k) for k in range(16)] + ["16+"], fontsize=7)
        ax.set_xlabel("collapse onset (thousand generated tokens)", color=MUTED, fontsize=9)
        ax.set_title(f"{name}: {run['collapsed']} collapsed traces, median {run['onset_median']:,.0f}",
                     fontsize=9.5, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel("traces", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(out)


def tables(report: dict) -> str:
    runs = report["runs"]
    lines = ["| Run | Traces | Without a boxed answer | Collapsed | Onset median | Onset IQR | Onset in 3K-6K | "
             "Correlation of onset with BF16 length (Pearson / Spearman) |", "|---|---|---|---|---|---|---|---|"]
    for name, run in runs.items():
        if run["collapsed"]:
            pearson, spearman = run.get("corr_onset_bf16_length_pearson"), run.get("corr_onset_bf16_length_spearman")
            corr = "n/a" if pearson is None or pearson != pearson or run["collapsed"] < 20 else f"{pearson:+.2f} / {spearman:+.2f}"
            lines.append(f"| {name} | {run['n']} | {run['no_boxed_answer']} | {run['collapsed']} | {run['onset_median']:,.0f} | "
                         f"{run['onset_q1']:,.0f} - {run['onset_q3']:,.0f} | {100 * run['share_3k_6k']:.0f}% | {corr} |")
        else:
            lines.append(f"| {name} | {run['n']} | {run['no_boxed_answer']} | 0 | | | | |")
    onset = "\n".join(lines)
    bins = [cell["bin"] for cell in next(iter(runs.values()))["accuracy_by_bf16_length"]]
    lines = ["| Run | " + " | ".join(bins) + " |", "|---|" + "---|" * len(bins)]
    for name, run in runs.items():
        cells = [f"{cell['correct']}/{cell['n']}" if cell["n"] else "" for cell in run["accuracy_by_bf16_length"]]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    by_length = "\n".join(lines)
    lines = ["| Run | Traces under 12,000 tokens | Hesitation words per 1,000 tokens |", "|---|---|---|"]
    for name, run in runs.items():
        lines.append(f"| {name} | {run['hesitation_traces']} | {run['hesitation_per_1k_tokens']:.1f} |")
    return onset, by_length, "\n".join(lines)


if __name__ == "__main__":
    data = json.loads((EXP / "runs/round2/p0/p0.json").read_text())
    (EXP / "plots").mkdir(exist_ok=True)
    histogram(data, EXP / "plots/r2_p0_onset_histogram.png")
    parts = tables(data)
    (EXP / "runs/round2/p0/tables.md").write_text("\n\n".join(parts) + "\n")
    print("\n\n".join(parts))
