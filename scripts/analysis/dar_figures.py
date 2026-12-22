#!/usr/bin/env python3
"""Figures of results_dar.md (CPU only).

  dar_figures.py fig1     W / A / K attribution, activation entries, rotation swap controls   -> plots/dar_fig1_attribution.png
  dar_figures.py fig2     future distortion by distance after one error                        -> plots/dar_fig2_future.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dar_report import mean_ci  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160, "savefig.bbox": "tight"})
SWAPS = [("all sites", "g1id", "g1haar"), ("R1 only (residual stream)", "g1r1id", "g1r1haar"), ("R2 only (V, per head)", "g1r2id", "g1r2haar"),
         ("R4 only (down_proj input)", "g1r4id", "g1r4haar")]


def per_sequence(root: Path, key: str) -> dict[str, float]:
    ids = json.loads((root / "meta.json").read_text())["sequences"]
    return {i: float(np.load(root / f"{i}.npz")[key].mean()) for i in ids if (root / f"{i}.npz").exists()}


def bars(ax, labels, values, intervals, color, xlabel, fmt="{:.4f}"):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.56, color=color, zorder=2)
    for yi, v, (lo, hi) in zip(y, values, intervals):
        ax.plot([lo, hi], [yi, yi], color=INK, lw=1, zorder=3)
        ax.text(max(hi, v) + 0.012 * ax.get_xlim()[1], yi, fmt.format(v), va="center", ha="left", color=INK, fontsize=8)
    ax.set_yticks(y, labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(length=0)


def fig1() -> None:
    root = EXP / "runs/dar/wak/m1_dev32"
    kl = {name: per_sequence(root, f"kl_{name}") for name in
          ("W4A4K4", "W4A4Kf", "W4AfK4", "W4AfKf", "WfA4K4", "WfA4Kf", "WfAfK4", "WfAfKf", "A_qkv", "A_o", "A_gateup", "A_down")}
    ids = list(kl["W4A4K4"])
    cell = {name: np.array([kl[name][i] for i in ids]) for name in kl}
    v = lambda w, a, k: cell[f"W{'4' if w else 'f'}A{'4' if a else 'f'}K{'4' if k else 'f'}"]      # noqa: E731
    shapley = {}
    for f, label in enumerate(("W4 (weights)", "A4 (activations)", "K4 (key cache)")):
        total = 0
        for others in ((0, 0), (0, 1), (1, 0), (1, 1)):
            on, off = [None] * 3, [None] * 3
            rest = [i for i in range(3) if i != f]
            for index, value in zip(rest, others):
                on[index] = off[index] = value
            on[f], off[f] = 1, 0
            weight = 1 / 3 if sum(others) in (0, 2) else 1 / 6
            total = total + weight * (v(*on) - v(*off))
        shapley[label] = total
    swaps = []
    for label, identity, haar in SWAPS:
        row = []
        for tag in (identity, haar):
            run = EXP / f"runs/dar/wak/m1_swap_{tag}"
            if (run / "DONE").exists():
                other = per_sequence(run, "kl_W4A4K4")
                row.append(mean_ci(np.array([other[i] - kl["W4A4K4"][i] for i in ids])))
            else:
                row.append(None)
        swaps.append((label, row))
    have_swaps = all(r is not None for _l, row in swaps for r in row)
    fig, axes = plt.subplots(1, 3 if have_swaps else 2, figsize=(13.5 if have_swaps else 9, 2.9), gridspec_kw={"wspace": 0.75})
    stats = [mean_ci(x) for x in shapley.values()]
    axes[0].set_xlim(0, 0.027)
    bars(axes[0], list(shapley), [s[0] for s in stats], [(s[1], s[2]) for s in stats], BLUE, "Shapley share of the KL gap (nats)")
    axes[0].set_title(f"a  Which quantizer: C0 KL {cell['W4A4K4'].mean():.4f}, only V4 left {cell['WfAfKf'].mean():.4f}", loc="left", fontsize=9, color=INK)
    entries = [("gate / up input (R1)", "A_gateup"), ("q / k / v input (R1)", "A_qkv"), ("o_proj input (R2)", "A_o"), ("down_proj input (R4)", "A_down")]
    stats = [mean_ci(cell["W4A4K4"] - cell[key]) for _l, key in entries]
    axes[1].set_xlim(0, 0.0165)
    bars(axes[1], [l for l, _k in entries], [s[0] for s in stats], [(s[1], s[2]) for s in stats], BLUE, "KL removed when this entry's A4 is switched off")
    axes[1].set_title("b  Which activation entry (rotation acting on it)", loc="left", fontsize=9, color=INK)
    if have_swaps:
        ax = axes[2]
        y = np.arange(len(swaps))[::-1]
        for offset, column, color, name in ((0.19, 0, BLUE, "identity"), (-0.19, 1, ORANGE, "Haar")):
            values = [row[column] for _l, row in swaps]
            ax.barh(y + offset, [s[0] for s in values], height=0.34, color=color, zorder=2, label=name)
            for yi, s in zip(y + offset, values):
                ax.plot([s[1], s[2]], [yi, yi], color=INK, lw=1, zorder=3)
                ax.text(max(s[2], s[0], 0) + 0.02 * max(v[0] for v in values), yi, f"{s[0]:+.4f}", va="center", ha="left", color=INK, fontsize=8)
        ax.set_yticks(y, [l for l, _r in swaps])
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("KL of the control minus KL of C0 (GPTQ redone in the control's basis)")
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(length=0)
        ax.legend(frameon=False, loc="lower right", fontsize=8)
        ax.set_title("c  Which rotation: replaced by identity or Haar", loc="left", fontsize=9, color=INK)
    fig.suptitle(f"M1, W4A4KV4, {len(ids)} development sequences, teacher forcing; bars = mean over sequences, lines = 95% interval", x=0.01, ha="left", fontsize=8, color=MUTED, y=1.04)
    out = EXP / "plots/dar_fig1_attribution.png"
    fig.savefig(out)
    print(out, {k: float(x.mean()) for k, x in shapley.items()})


def fig2(model: str = "m1") -> None:
    """a: how long one C0 error lasts (d_k / d_0, 256 steps). b: pairs of candidate errors at the same point whose size
    ||e||^2 and immediate effect D0 agree within 10%; the member the gradient probe calls more sensitive against the
    other one, ratio of d_k by distance (the probe never sees the measured d_k)."""
    import dar_select
    sites = [("down", "down_proj input (R4)"), ("gateup", "gate / up input (R1)"), ("qkv", "q / k / v input (R1)")]
    colors = [BLUE, ORANGE, AQUA]
    bins = [(0, 0), (1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw={"wspace": 0.3})
    note = []
    for (site, label), color in zip(sites, colors):
        got = dar_select.probe_scores(model, site)
        if got is None:
            continue
        run, scores = got
        noise = dar_select.noise_of(model, site)
        c0 = run["rows"].index("c0")
        curves = []
        for x in run["long"]:
            for li, layer in enumerate(run["layers"]):
                if noise["usable"].get(layer):
                    d = x[:, li, c0]
                    curves.append(d[:, 1:] / d[:, :1])
        if curves:
            curve = np.median(np.concatenate(curves), axis=0)
            ks = np.arange(1, curve.shape[0] + 1)
            edges = np.unique(np.round(np.geomspace(1, 256, 25)).astype(int))
            xs = [np.sqrt(a * b) for a, b in zip(edges[:-1], edges[1:])]
            ys = [curve[(ks >= a) & (ks < b)].mean() for a, b in zip(edges[:-1], edges[1:])]
            axes[0].plot(xs, ys, color=color, lw=2, label=label)
        cands = [i for i, n in enumerate(run["rows"]) if i >= 2 and not n.startswith("mask")]
        per_seq = []
        pairs = 0
        for i, seq in enumerate(run["ids"]):
            d_all = np.load(run["root"] / f"{seq}.npz")["d_main"]                      # [position, layer, row, k]
            logs = []
            for li, layer in enumerate(run["layers"]):
                if not noise["usable"].get(layer) or layer not in scores:
                    continue
                e2, d0, dp = run["e2"][i][:, li], run["d0"][i][:, li], run["dp"][i][:, li]
                for p in range(e2.shape[0]):
                    if dp[p, c0] < 10 * noise["noise"]:
                        continue
                    for a in range(len(cands)):
                        for b in range(a + 1, len(cands)):
                            ra, rb = cands[a], cands[b]
                            if abs(np.log(e2[p, ra] / e2[p, rb])) > dar_select.TOL or abs(np.log(d0[p, ra] / d0[p, rb])) > dar_select.TOL:
                                continue
                            sa, sb = scores[layer][i][p, ra - 2], scores[layer][i][p, rb - 2]
                            hi, lo = (ra, rb) if sa > sb else (rb, ra)
                            logs.append([np.log(d_all[p, li, hi, x:y + 1].mean() / d_all[p, li, lo, x:y + 1].mean()) for x, y in bins])
            if logs:
                per_seq.append(np.mean(logs, axis=0))
                pairs += len(logs)
        if per_seq:
            per_seq = np.array(per_seq)
            stats = [mean_ci(per_seq[:, j]) for j in range(len(bins))]
            x = np.arange(len(bins))
            axes[1].plot(x, [np.exp(s[0]) for s in stats], color=color, lw=2, marker="o", ms=5, label=label)
            axes[1].fill_between(x, [np.exp(s[1]) for s in stats], [np.exp(s[2]) for s in stats], color=color, alpha=0.15, lw=0)
            note.append(f"{label}: {pairs} pairs, {len(per_seq)} sequences")
            print(site, pairs, len(per_seq), [f"{np.exp(s[0]):.2f} [{np.exp(s[1]):.2f}, {np.exp(s[2]):.2f}]" for s in stats])
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("distance k after the error (tokens)")
    axes[0].set_ylabel("d_k / d_0, median")
    axes[0].set_title("a  One C0 error: effect on later predictions relative to the current one", loc="left", fontsize=9, color=INK)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].axhline(1, color=MUTED, lw=0.8)
    axes[1].set_xticks(np.arange(len(bins)), ["0"] + [f"{a}-{b}" for a, b in bins[1:]])
    axes[1].set_xlabel("distance k after the error (tokens)")
    axes[1].set_ylabel("d_k ratio: probe-sensitive / other")
    axes[1].set_title("b  Two errors of equal size and equal current effect (within 10%)", loc="left", fontsize=9, color=INK)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(length=0)
    fig.suptitle(f"{model.upper()}, float backbone, one real A4 error at one position; construction sequences. " + "; ".join(note) + ". Band = 95% interval over sequences",
                 x=0.01, ha="left", fontsize=8, color=MUTED, y=1.04)
    out = EXP / f"plots/dar_fig2_future_{model}.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    {"fig1": fig1, "fig2": fig2}[sys.argv[1]](*sys.argv[2:])
