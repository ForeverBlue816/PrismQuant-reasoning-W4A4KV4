#!/usr/bin/env python3
"""E2 plot: mean KL(p_BF16 || p_quant) per position bucket, one figure per model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3, fixed order
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", nargs="+", required=True, help="LABEL=summary.json")
    parser.add_argument("--title", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=160)
    labels = None
    loaded = [(spec.split("=", 1)[0], json.loads(Path(spec.split("=", 1)[1]).read_text())["buckets"]) for spec in args.series]
    for position, (label, buckets) in enumerate(loaded):
        labels = [bucket["bucket"] for bucket in buckets]
        xs = [index for index, bucket in enumerate(buckets) if bucket["mean_kl"] is not None]
        ys = [buckets[index]["mean_kl"] for index in xs]
        ax.plot(xs, ys, marker="o", linewidth=2, markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                color=COLORS[position], label=label, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        for x, y in zip(xs, ys):  # value labels in text ink; the mark carries the series color
            others = [other[x]["mean_kl"] for _, other in loaded if other is not buckets and other[x]["mean_kl"] is not None]
            above = all(y >= other for other in others)   # the label goes on the outer side of the point
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                        xytext=(0, 9 if above else -15), ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("position in the generated trace (tokens)", color=MUTED)
    ax.set_ylabel("mean KL(p_BF16 || p_quant), nats", color=MUTED)
    ax.set_title(args.title, fontsize=11, color=INK, loc="left")
    ax.set_ylim(bottom=0)
    ax.margins(x=0.08, y=0.18)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
