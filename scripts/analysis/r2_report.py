#!/usr/bin/env python3
"""Round 2, P1-P4: figures and markdown tables from the per-checkpoint summaries.

    python scripts/analysis/r2_report.py            # reads runs/round2/measure/*/summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EXP = Path(__file__).resolve().parents[2]
ROOT = EXP / "runs/round2/measure"
COLORS = ["#257de0", "#f47230", "#00b894", "#8e5bd9", "#d4a017", "#e0457b", "#4a4a4a"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LABELS = {"m1_prismquant_c0": "M1 C0", "m1_prismquant_c1": "M1 C1", "m1_prismquant_rtn": "M1 RTN weights",
          "m1_prismquant_sym": "M1 symmetric activations", "m2_prismquant_c0": "M2 C0"}
FIGURES = {"p1_m1": ["m1_prismquant_c0", "m1_prismquant_c1", "m1_prismquant_rtn", "m1_prismquant_sym"],
           "p1_m2": ["m2_prismquant_c0"]}
TITLES = {"p1_m1": "M1 PrismQuant", "p1_m2": "M2 PrismQuant"}
# accuracy and hesitation on the 100-problem subset: graded runs of round 1
SUBSET_RUNS = {"BF16": "e1/m1_bf16", "m1_prismquant_c0": "e1/m1_prismquant_c0", "m1_prismquant_c1": "e3/m1_prismquant_c1",
               "m1_prismquant_rtn": "ablation/m1_rtn_weights", "m1_prismquant_sym": "ablation/m1_act_per_token"}


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def load() -> dict:
    return {path.parent.name: json.loads(path.read_text()) for path in sorted(ROOT.glob("*/summary.json"))}


def curves(data: dict, key: str, names: list[str], out: Path) -> None:
    names = [name for name in names if name in data and "p1a" in data[name]]
    if not names:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), dpi=160)
    for name, color in zip(names, COLORS):
        bins = data[name]["p1a"]["bins"]
        axes[0].plot([b["low"] / 1000 + 0.5 for b in bins], [b["mean_kl"] for b in bins], marker="o", markersize=4,
                     linewidth=1.8, color=color, label=LABELS.get(name, name), zorder=3)
        if "p1b" in data[name]:
            rows = data[name]["p1b"]
            axes[1].plot([r["mean_offset"] / 1000 for r in rows], [r["mean_kl"] for r in rows], marker="o", markersize=5,
                         linewidth=1.8, color=color, label=LABELS.get(name, name), zorder=3)
    axes[0].set_xlabel("position in the BF16 trace (thousand generated tokens)", color=MUTED, fontsize=9)
    axes[0].set_title(f"{TITLES[key]}: (a) long BF16 traces", fontsize=10, color=INK, loc="left")
    axes[1].set_xlabel("tokens of earlier turns before the target (thousands)", color=MUTED, fontsize=9)
    axes[1].set_title("(b) the same 16 targets at different offsets", fontsize=10, color=INK, loc="left")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_ylabel("mean KL(p_BF16 || p_quant), nats", color=MUTED, fontsize=9)
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, labelcolor=INK, loc="lower center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def heatmaps(data: dict, out: Path) -> None:
    names = [name for name in LABELS if name in data and "p3" in data[name]]
    if not names:
        return
    fig, axes = plt.subplots(2, len(names), figsize=(3.1 * len(names), 9.0), dpi=160, squeeze=False)
    for column, name in enumerate(names):
        p3 = data[name]["p3"]
        centers = [f"{c // 1000}K" for c in p3["centers"]]
        rho = np.array(p3["per_layer"]["rho"]).T                           # [layers, bins]
        gap = (np.array(p3["per_layer"]["entropy_q"]) - np.array(p3["per_layer"]["entropy_fp"])).T
        for row, (values, cmap, low, high, title) in enumerate((
                (rho, "Blues_r", 0.88, 1.0, "slope rho_attn"), (gap, "RdBu_r", -0.35, 0.35, "attention entropy, quantized - BF16 (nats)"))):
            ax = axes[row][column]
            image = ax.imshow(values, aspect="auto", cmap=cmap, vmin=low, vmax=high)
            for (y, x), value in np.ndenumerate(values):
                ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if (value < 0.935 if row == 0 else abs(value) > 0.22) else INK)
            ax.set_xticks(range(len(centers)))
            ax.set_xticklabels(centers, fontsize=8)
            ax.set_yticks(range(0, values.shape[0], 4))
            ax.tick_params(colors=MUTED, length=0, labelsize=8)
            ax.set_title(f"{LABELS[name]}\n{title}", fontsize=8.5, color=INK, loc="left")
            if column == 0:
                ax.set_ylabel("layer", color=MUTED, fontsize=9)
            if row == 1:
                ax.set_xlabel("query position", color=MUTED, fontsize=9)
            for side in ax.spines.values():
                side.set_visible(False)
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7, length=0)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def tables(data: dict) -> str:
    parts = []
    for key, names in FIGURES.items():
        names = [name for name in names if name in data and "p1a" in data[name]]
        if not names:
            continue
        bins = max((data[name]["p1a"]["bins"] for name in names), key=len)
        lines = [f"**{TITLES[key]}, P1(a): mean / median KL and top-1 agreement by position**", "",
                 "| Position | " + " | ".join(LABELS[name] for name in names) + " | BF16 entropy | " +
                 " | ".join(f"entropy, {LABELS[name]}" for name in names) + " |", "|---|" + "---|" * (2 * len(names) + 1)]
        for k, b in enumerate(bins):
            cells, entropies = [], []
            for name in names:
                rows = data[name]["p1a"]["bins"]
                cells.append(f"{rows[k]['mean_kl']:.3f} / {rows[k]['median_kl']:.3f} / {100 * rows[k]['top1_agreement']:.0f}%" if k < len(rows) else "")
                entropies.append(f"{rows[k]['entropy_quant']:.2f}" if k < len(rows) else "")
            lines.append(f"| {b['bin']} ({b['traces']}) | " + " | ".join(cells) + f" | {b['entropy_bf16']:.2f} | " + " | ".join(entropies) + " |")
        parts.append("\n".join(lines))
        with_b = [name for name in names if "p1b" in data[name]]
        if with_b:
            lines = [f"**{TITLES[key]}, P1(b): mean KL on the target tokens / top-1 agreement by offset**", "",
                     "| Offset (tokens before the target) | " + " | ".join(LABELS[name] for name in with_b) + " |",
                     "|---|" + "---|" * len(with_b)]
            for k, row in enumerate(data[with_b[0]]["p1b"]):
                lines.append(f"| {row['offset_nominal']:,} | " + " | ".join(
                    f"{data[name]['p1b'][k]['mean_kl']:.3f} / {100 * data[name]['p1b'][k]['top1_agreement']:.0f}%" for name in with_b) + " |")
            parts.append("\n".join(lines))
    names = [name for name in LABELS if name in data and "p3" in data[name]]
    if names:
        lines = ["**P3: attention statistics by query position (mean over layers and heads)**", "",
                 "| Checkpoint | Position | rho_attn | residual variance / BF16 score variance (median over heads) | "
                 "entropy BF16 | entropy quantized | mass on BF16's top-8 keys (BF16 / quantized) | attention output norm / BF16 |",
                 "|---|---|---|---|---|---|---|---|"]
        for name in names:
            p3 = data[name]["p3"]
            for b, center in enumerate(p3["centers"]):
                lines.append(f"| {LABELS[name]} | {center:,} | {p3['per_bin']['rho'][b]:.3f} | {p3['relative_residual_median'][b]:.3f} | "
                             f"{p3['per_bin']['entropy_fp'][b]:.2f} | {p3['per_bin']['entropy_q'][b]:.2f} | "
                             f"{p3['per_bin']['top8_mass_fp'][b]:.2f} / {p3['per_bin']['top8_mass_q'][b]:.2f} | "
                             f"{np.mean(p3['output_norm_ratio'][b]):.2f} |")
        parts.append("\n".join(lines))
        lines = ["**P3: normalization-layer inputs and the output temperature**", "",
                 "| Checkpoint | cosine at the final norm, by position (1K / 2K / 4K / 8K / 12K) | mean cosine over all norm inputs | "
                 "c0, c1 at the final norm | tau | 1 / rho (final norm) |", "|---|---|---|---|---|---|"]
        for name in names:
            n = data[name]["p3"]["norm_inputs"]
            lines.append(f"| {LABELS[name]} | " + " / ".join(f"{row[-1]:.3f}" for row in n["cosine_by_bin"]) +
                         f" | {np.mean(n['cosine']):.3f} | {n['c0'][-1]:.3g}, {n['c1'][-1]:.3g} | "
                         f"{data[name]['tau_vs_final_rho']['tau']:.3f} | {data[name]['tau_vs_final_rho']['one_over_rho']:.3f} |")
        parts.append("\n".join(lines))
    for name in FIGURES["p1_m1"]:
        if name in data and "p4" in data[name]:
            p4 = data[name]["p4"]
            lines = [f"**P4: {LABELS[name]}**", "",
                     "| Positions | Share of positions | Share of total KL | Mean KL | Median KL | Top-1 disagreement | "
                     "Hesitation-token mass, BF16 | Hesitation-token mass, quantized |", "|---|---|---|---|---|---|---|---|"]
            for g in p4["by_bf16_probability_of_next_token"] + p4["by_line_start"] + [p4["all"]]:
                label = g["group"] if not g["group"][0] in "><0" else f"BF16 probability of its token {g['group']}"
                lines.append(f"| {label} | {100 * g['share']:.1f}% | {100 * g['share_of_total_kl']:.1f}% | {g['mean_kl']:.4f} | "
                             f"{g['median_kl']:.4f} | {100 * g['top1_disagreement']:.1f}% | {g['hesitation_mass_bf16']:.4f} | "
                             f"{g['hesitation_mass_quant']:.4f} |")
            parts.append("\n".join(lines))
    parts.append(summary_table(data))
    return "\n\n".join(part for part in parts if part)


def subset_stats(directory: str) -> dict:
    """Accuracy, hesitation words per 1,000 tokens (traces under 12,000 tokens) and length on the 100-problem subset."""
    import gzip
    import re
    import statistics
    pattern = re.compile(json.loads((EXP / "runs/round2/p0/p0.json").read_text())["hesitation_regex"], re.IGNORECASE)
    subset = set(json.loads((EXP / "configs/m1_ablation_subset_seed0_100.json").read_text())["indices"])
    rows = [row for row in map(json.loads, gzip.open(EXP / "runs" / directory / "graded_traces.jsonl.gz", "rt"))
            if row["idx"] in subset]
    short = [row for row in rows if row["n_tokens"] < 12000]
    return {"n": len(rows), "correct": sum(bool(row["correct"]) for row in rows),
            "hesitation": 1000 * sum(len(pattern.findall(row["output"])) for row in short) / sum(row["n_tokens"] for row in short),
            "median_tokens": statistics.median(row["n_tokens"] for row in rows),
            "at_limit": sum(row["n_tokens"] >= 32768 for row in rows)}


def summary_table(data: dict) -> str:
    names = [name for name in FIGURES["p1_m1"] if name in data and "p3" in data[name] and "p4" in data[name]]
    if not names:
        return ""
    lines = ["**A4: the four M1 checkpoints side by side**", "",
             "| Checkpoint | cosine at the final norm (rho) | 1 / rho | tau | mean rho_attn | mean cosine over all norm inputs | "
             "c0 share of the orthogonal error (mean over norms) | KL where BF16 gives its token p < 0.5 | mean KL | "
             "hesitation words per 1,000 tokens | accuracy (100 problems) | median tokens |", "|---|" + "---|" * 11]
    base = subset_stats(SUBSET_RUNS["BF16"])
    lines.append(f"| BF16 | 1 | 1 | 1 | 1 | 1 | | 0 | 0 | {base['hesitation']:.1f} | {base['correct']} | {base['median_tokens']:,.0f} |")
    for name in names:
        entry, stats = data[name], subset_stats(SUBSET_RUNS[name])
        norms = entry["p3"]["norm_inputs"]
        uncertain = next(g for g in entry["p4"]["by_bf16_probability_of_next_token"] if g["group"] == "<0.5")
        lines.append(f"| {LABELS[name]} | {norms['cosine'][-1]:.4f} | {1 / norms['cosine'][-1]:.4f} | {entry['p1a']['tau']:.3f} | "
                     f"{entry['p3']['rho_attn_mean']:.4f} | {np.mean(norms['cosine']):.4f} | {100 * np.mean(norms['c0_share'][1:]):.0f}% | "
                     f"{uncertain['mean_kl']:.3f} | {entry['p1a']['mean_kl']:.3f} | {stats['hesitation']:.1f} | {stats['correct']} | "
                     f"{stats['median_tokens']:,.0f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    summaries = load()
    (EXP / "plots").mkdir(exist_ok=True)
    for figure, members in FIGURES.items():
        curves(summaries, figure, members, EXP / f"plots/r2_{figure}_kl.png")
    heatmaps(summaries, EXP / "plots/r2_p3_attention.png")
    text = tables(summaries)
    (EXP / "runs/round2/measure/tables.md").write_text(text + "\n")
    print(text)
