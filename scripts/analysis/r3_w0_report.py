"""Round 3, W0(a) and W0(b): tables and the weight histogram from runs/round3/w0/w0_m1.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP = Path(__file__).resolve().parents[2]
INK, MUTED, GRID, BLUE, ORANGE = "#1f2328", "#6b7280", "#e5e7eb", "#257de0", "#f47230"
SITES = {"r1": "R1: output of the block's first RMSNorm", "r2_v": "R2: v_proj output, per head", "r4": "R4: down_proj input"}


def main():
    report = json.loads((EXP / "runs/round3/w0/w0_m1.json").read_text())
    w = report["w"]
    text = ["**W0(a): w_t = 1 - sum_i p_t(i)^2 on the C1 calibration tokens "
            f"({report['sequences']} x {report['length']:,} = {report['sequences'] * report['length']:,} positions)**", "",
            "| mean | std | 10% | 25% | median | 75% | 85% | 90% | 95% | 99% | positions with w < 0.01 | w < 0.1 | w > 0.5 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
            f"| {w['mean']:.3f} | {w['std']:.3f} | " + " | ".join(f"{w['quantiles'][q]:.4f}" for q in ("10", "25", "50", "75", "85", "90", "95", "99"))
            + f" | {100 * w['share_below_0.01']:.1f}% | {100 * w['share_below_0.1']:.1f}% | {100 * w['share_above_0.5']:.1f}% |", "",
            "| Top positions by w | " + " | ".join(w["weight_share_of_top_positions"]) + " |", "|---|" + "---|" * 6,
            "| share of the total weight | " + " | ".join(f"{100 * v:.1f}%" for v in w["weight_share_of_top_positions"].values()) + " |", "",
            "| Position in the sequence (1,024-token blocks) | " + " | ".join(f"{i}-{i + 1}K" for i in range(len(w["mean_by_position_1k"]))) + " |",
            "|---|" + "---|" * len(w["mean_by_position_1k"]),
            "| mean w | " + " | ".join(f"{v:.3f}" for v in w["mean_by_position_1k"]) + " |", "",
            "**W0(b): unweighted S against decision-weighted S_w at the rotation sites**", "",
            "| Site | layer | k | principal angles between the top-k eigenspaces: mean / median / max (degrees) | angles above 10 / above 45 degrees | "
            "relative Frobenius difference | same, both at unit trace | trace S_w / trace S | energy of S_w in the top-k space of S / in its own |",
            "|---|---|---|---|---|---|---|---|---|"]
    for row in report["sites"]:
        layer = "all layers pooled (what R1 uses)" if row["layer"] == "pooled" else f"{row['layer']} ({row['depth']})"
        text.append(f"| {SITES[row['site']]} | {layer} | {row['rank']} | {row['principal_angle_mean_deg']:.1f} / "
                    f"{row['principal_angle_median_deg']:.1f} / {row['principal_angle_max_deg']:.1f} | "
                    f"{row['angles_above_10_deg']} / {row['angles_above_45_deg']} | {row['relative_frobenius']:.3f} | "
                    f"{row['relative_frobenius_unit_trace']:.3f} | {row['trace_ratio_weighted_over_plain']:.2f} | "
                    f"{100 * row['weighted_energy_in_plain_space']:.1f}% / {100 * row['top_k_energy_share_weighted']:.1f}% |")
    (EXP / "runs/round3/w0/tables.md").write_text("\n".join(text) + "\n")
    counts = np.array(w["histogram_20_bins_0_1"], float)
    centers = (np.arange(20) + 0.5) / 20
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=160)
    ax.bar(centers, 100 * counts / counts.sum(), width=0.045, color=BLUE, label="share of positions")
    ax.bar(centers, 100 * counts * centers / (counts * centers).sum(), width=0.02, color=ORANGE, label="share of total weight (bin centre x count)")
    ax.set_xlabel("w_t = 1 - sum p_t(i)^2", color=MUTED, fontsize=9)
    ax.set_ylabel("%", color=MUTED, fontsize=9)
    ax.set_title("Decision weight on the C1 calibration tokens (M1, BF16)", loc="left", fontsize=10, color=INK)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(EXP / "plots/r3_w0_weights.png")
    print("\n".join(text))


if __name__ == "__main__":
    main()
