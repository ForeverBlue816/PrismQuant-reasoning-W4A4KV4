#!/usr/bin/env python3
"""Round 2, P1-P4: aggregate the teacher-forcing measurements of one checkpoint (CPU only).

    python scripts/analysis/r2_summarize.py runs/round2/measure/m1_flatquant [more dirs]

Writes summary.json (and per-head CSVs for the attention pass) next to the measurements.
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

P_GROUPS = [(0.99, 1.01, ">0.99"), (0.9, 0.99, "0.9-0.99"), (0.5, 0.9, "0.5-0.9"), (-1, 0.5, "<0.5")]


def best_tau(taus: np.ndarray, mean_kl: np.ndarray) -> float:
    """Grid minimum refined with a parabola through its neighbours."""
    k = int(mean_kl.argmin())
    if 0 < k < len(taus) - 1:
        a, b, c = mean_kl[k - 1], mean_kl[k], mean_kl[k + 1]
        if a - 2 * b + c > 0:
            return float(taus[k] + 0.5 * (taus[1] - taus[0]) * (a - c) / (a - 2 * b + c))
    return float(taus[k])


def position_bins(files: list[str], taus) -> dict:
    data = [np.load(path) for path in files]
    longest = max(int(d["kl"].shape[0]) for d in data)
    rows = []
    for low in range(0, longest, 1000):
        part = [d for d in data if d["kl"].shape[0] > low]
        cat = lambda key: np.concatenate([d[key][low:low + 1000] for d in part])     # noqa: E731
        kl = cat("kl")
        row = {"bin": f"{low // 1000}-{low // 1000 + 1}K", "low": low, "traces": len(part), "tokens": int(kl.size),
               "mean_kl": float(kl.mean()), "median_kl": float(np.median(kl)),
               "mean_of_trace_means": float(np.mean([d["kl"][low:low + 1000].mean() for d in part])),
               "top1_agreement": float(cat("agree").mean()), "entropy_bf16": float(cat("entropy_bf16").mean()),
               "entropy_quant": float(cat("entropy_quant").mean())}
        if taus is not None and "kl_tau" in data[0].files:
            row["tau"] = best_tau(taus, cat("kl_tau").mean(0))
        rows.append(row)
    out = {"bins": rows, "n_traces": len(data), "mean_kl": float(np.concatenate([d["kl"] for d in data]).mean())}
    if taus is not None and "kl_tau" in data[0].files:
        curve = np.concatenate([d["kl_tau"] for d in data]).mean(0)
        out.update({"tau": best_tau(taus, curve), "kl_at_tau_grid": curve.tolist(), "taus": taus.tolist(),
                    "kl_at_tau_1": float(curve[int(np.argmin(np.abs(taus - 1.0)))]), "kl_at_best_tau": float(curve.min())})
    return out


def decision_points(files: list[str]) -> dict:
    data = [np.load(path) for path in files]
    cat = lambda key: np.concatenate([d[key] for d in data])     # noqa: E731
    kl, agree, p_next, blank = cat("kl"), cat("agree"), cat("p_bf16_next"), cat("after_blank_line")
    h_ref, h_q = cat("hesitation_bf16"), cat("hesitation_quant")

    def group(mask, label):
        return {"group": label, "share": float(mask.mean()), "positions": int(mask.sum()),
                "mean_kl": float(kl[mask].mean()), "median_kl": float(np.median(kl[mask])),
                "share_of_total_kl": float(kl[mask].sum() / kl.sum()),
                "top1_disagreement": float(1 - agree[mask].mean()),
                "hesitation_mass_bf16": float(h_ref[mask].mean()), "hesitation_mass_quant": float(h_q[mask].mean())}
    by_p = [group((p_next > low) & (p_next <= high), label) for low, high, label in P_GROUPS]
    by_line = [group(blank, "first token after a blank line"), group(~blank, "all other positions")]
    return {"by_bf16_probability_of_next_token": by_p, "by_line_start": by_line, "all": group(np.ones_like(blank), "all")}


def offsets(directory: Path, meta: dict, name: str) -> list[dict]:
    rows = {}
    for entry in meta["sequences"][name]:
        path = directory / f"{entry['id']}.npz"
        if path.exists():
            d = np.load(path)
            rows.setdefault(entry["offset_nominal"], []).append(
                (float(d["kl"].mean()), float(d["agree"].mean()), entry["offset"], float(np.median(d["kl"]))))
    return [{"offset_nominal": offset, "targets": len(v), "mean_offset": float(np.mean([x[2] for x in v])),
             "mean_kl": float(np.mean([x[0] for x in v])), "median_of_target_means": float(np.median([x[0] for x in v])),
             "top1_agreement": float(np.mean([x[1] for x in v]))} for offset, v in sorted(rows.items())]


def attention(directory: Path) -> dict:
    d = np.load(directory / "attention.npz")
    stats = [str(s) for s in d["attention_stats"]]
    table = d["attention"]                                   # [bins, layers, heads, stats], means over queries
    centers = [int(c) for c in d["centers"]]
    with open(directory / "attention_per_head.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["position_bin", "layer", "head", *stats])
        for b, center in enumerate(centers):
            for layer in range(table.shape[1]):
                for head in range(table.shape[2]):
                    writer.writerow([center, layer, head, *[f"{value:.6g}" for value in table[b, layer, head]]])
    per_layer = {stat: table[..., k].mean(-1).tolist() for k, stat in enumerate(stats)}     # [bins][layers]
    per_bin = {stat: table[..., k].mean((1, 2)).tolist() for k, stat in enumerate(stats)}
    relative = table[..., stats.index("sigma2")] / np.maximum(table[..., stats.index("var_fp")], 1e-30)    # per head
    sums = d["norm_sums"]                                    # [bins, norms, (n, cos, slope, r, y, rr, ry)]
    names = [str(s) for s in d["norm_stats"]]
    n, cos, slope, r, y, rr, ry = (sums[..., names.index(key)] for key in names)

    def regression(n, r, y, rr, ry):
        mean_r, mean_y = r / n, y / n
        c1 = (ry / n - mean_r * mean_y) / np.maximum(rr / n - mean_r ** 2, 1e-30)
        return (mean_y - c1 * mean_r), c1
    c0, c1 = regression(n.sum(0), r.sum(0), y.sum(0), rr.sum(0), ry.sum(0))
    norms = {"cosine_by_bin": (cos / n).tolist(), "cosine": (cos.sum(0) / n.sum(0)).tolist(),
             "slope": (slope.sum(0) / n.sum(0)).tolist(), "c0": c0.tolist(), "c1": c1.tolist(),
             "mean_rms2": (r.sum(0) / n.sum(0)).tolist(), "mean_perp": (y.sum(0) / n.sum(0)).tolist(),
             "c0_share": (c0 / np.maximum(y.sum(0) / n.sum(0), 1e-30)).tolist(),
             "order": "index 2l = input of layer l's first norm, 2l+1 = input of its second norm, last = final norm"}
    with open(directory / "norm_inputs.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["norm_index", "cosine", "slope", "c0", "c1", "mean_rms2", "mean_perp_over_d"])
        for k in range(sums.shape[1]):
            writer.writerow([k, *[f"{norms[key][k]:.6g}" for key in ("cosine", "slope", "c0", "c1", "mean_rms2", "mean_perp")]])
    weights = d["queries"] / d["queries"].sum()
    pooled = np.tensordot(weights, table, axes=1)            # [layers, heads, stats], all query positions
    return {"centers": centers, "queries": d["queries"].tolist(), "per_layer": per_layer, "per_bin": per_bin,
            "rho_attn_mean": float(pooled[..., stats.index("rho")].mean()),
            "rho_attn_by_head": pooled[..., stats.index("rho")].tolist(),
            "relative_residual_median": np.median(relative.reshape(relative.shape[0], -1), axis=1).tolist(),
            "relative_residual_by_layer": np.median(relative, axis=-1).tolist(),
            "output_norm_ratio": d["output_norm_ratio"].tolist(), "norm_inputs": norms}


def summarize(directory: Path) -> dict:
    meta = json.loads((directory / "meta.json").read_text())
    taus = np.array(meta["taus"])
    out = {"name": directory.name, "command": meta["command"], "quantized": meta["quantized"]}
    for name in meta["sequences"]:
        sub = directory / name
        files = sorted(glob.glob(str(sub / "*.npz")))
        files = [path for path in files if not path.endswith("attention.npz")]
        if not files:
            continue
        if name.endswith("p1b"):
            out["p1b"] = offsets(sub, meta, name)
        else:
            out["p1a"] = position_bins(files, taus)
            out["p4"] = decision_points(files)
            if (sub / "attention.npz").exists():
                out["p3"] = attention(sub)
                final_cos = out["p3"]["norm_inputs"]["cosine"][-1]
                out["tau_vs_final_rho"] = {"tau": out["p1a"].get("tau"), "final_norm_cosine": final_cos,
                                           "one_over_rho": 1 / final_cos}
    (directory / "summary.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        result = summarize(Path(arg))
        print(arg, {key: (value if not isinstance(value, (dict, list)) else "...") for key, value in result.items()})
