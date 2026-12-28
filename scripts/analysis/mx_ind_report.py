#!/usr/bin/env python3
"""Stage B tables and the gate of configs/mx_independent/prereg.json. Questions are the resampling unit (2,000 resamples,
seed 20261226); every resample recomputes the quantile of each site. Only the largest tokens of a site are needed for
P95 and above, so each question keeps its own top values. Usage: mx_ind_report.py construction|confirmation"""
import json, sys
from pathlib import Path
import numpy as np
import torch
EXP = Path(__file__).resolve().parents[2]
MODES = ("ceil6", "stats8", "mid7", "mse3", "ordered", "lane")
SEED, B = 20261226, 2000


def upper_quantiles(columns, counts, weights, levels, keep=.25):
    """columns: per question values of one site and series. Weighted by question multiplicity: smallest value v with
    (weight of tokens > v) <= (1 - level) * total. Returns [resamples, levels]."""
    values = np.concatenate(columns); owner = np.repeat(np.arange(len(columns)), counts)
    if not values.any():      # 0.qkv
        return np.zeros((len(weights), len(levels)))
    size = max(int(len(values) * keep), 1)
    top = np.argpartition(-values, size - 1)[:size]
    top = top[np.argsort(-values[top], kind="stable")]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cumulative = torch.cumsum(torch.as_tensor(weights, device=device)[:, torch.as_tensor(owner[top], device=device)].int(), dim=1, dtype=torch.int32)
    total = weights @ counts
    out = np.empty((len(weights), len(levels)))
    for k, level in enumerate(levels):
        first = (cumulative.double() > torch.as_tensor((1 - level) * total, device=device)[:, None])
        assert first[:, -1].all()
        out[:, k] = values[top][first.int().argmax(1).cpu().numpy()]
    return out


def ci(draws):      # first row = the sample itself
    return [float(draws[0]), *map(float, np.percentile(draws[1:], [2.5, 97.5]))]


def main():
    name = sys.argv[1]
    root = EXP / f"runs/mx_ind/local/{name}"
    meta = json.loads(next(iter(sorted(root.glob("meta.*.json")))).read_text())
    series, sites = meta["series"], [f"{l}.{e}" for l, e in meta["sites"]]
    reports = [json.loads(p.read_text()) for p in sorted(root.glob("[0-9]*.json"), key=lambda p: int(p.stem))]
    data = [np.load(root / f"{r['idx']}.npy") for r in reports]
    n, counts = len(reports), np.array([r["tokens"] for r in reports])
    draw = np.random.default_rng(SEED).integers(0, n, (B, n))
    weights = np.vstack([np.ones(n, int), np.stack([np.bincount(row, minlength=n) for row in draw])])
    at = {s: i for i, s in enumerate(series)}
    levels = (.99, .95, .999)
    # The input of 0.qkv comes from BF16 embeddings and a BF16 norm only: x' = x, D_delta = 0 for every encoder, no ratio.
    zero = sites.index("0.qkv")
    assert all(not d[zero, at[s]].any() for d in data for s in series if s.split(":")[0] in ("dd", "da", "noswitch"))
    moved = np.arange(len(sites)) != zero

    def geo(a, b):      # [sites, resamples]; a site without any perturbation is left out of the ratios of D_delta
        keep = b.any(axis=1)
        assert (~keep).sum() <= 1      # only 0.qkv
        return np.exp(np.mean(np.log(a[keep]) - np.log(b[keep]), axis=0))
    result = {"set": name, "questions": n, "tokens": int(counts.sum()), "sites": len(sites), "limit_hits": sum(r["hit_limit"] for r in reports),
              "token_quantiles_per_question": np.percentile(counts, [0, 25, 50, 75, 100]).tolist(), "checks": [json.loads(p.read_text()) for p in sorted(root.glob("checks.*.json"))]}
    quant, mean = {}, {}
    wanted = [s for s in series if s.split(":")[0] in ("dd", "da", "noswitch") and not (s.startswith("da:ceil6"))] + [f"d0:{m}" for m in MODES]
    for s in wanted:
        quant[s] = np.stack([upper_quantiles([d[k, at[s]] for d in data], counts, weights, levels) for k in range(len(sites))])      # [sites, resamples, levels]
    total = weights @ counts
    for s in series:
        for tag, first in (("", 0), (":without_position0", 1)):
            sums = np.stack([d[:, at[s], first:].sum(-1, dtype=np.float64) for d in data])      # [questions, sites]
            mean[s + tag] = (weights @ sums / (total - first * weights.sum(1))[:, None]).T
    table = {}
    for m in (*MODES, "noswitch"):
        row = {}
        for up in ("mid7", "ceil6"):
            s, ref = (f"noswitch:{up}" if m == "noswitch" else f"dd:{up}:{m}"), f"dd:{up}:mid7"
            for k, level in enumerate(levels):
                row[f"dd_p{level * 100:g}:{up}"] = ci(geo(quant[s][..., k], quant[ref][..., k]))
            row[f"dd_mean:{up}"] = ci(geo(mean[s], mean[ref]))
        if m != "noswitch":
            row["da_p99:mid7"] = ci(geo(quant[f"da:mid7:{m}"][..., 0], quant["da:mid7:mid7"][..., 0]))
            row["d0_mean"] = ci(geo(mean[f"d0:{m}"], mean["d0:mid7"]))
            row["d0_mean_without_position0"] = ci(geo(mean[f"d0:{m}:without_position0"], mean["d0:mid7:without_position0"]))
            row["d0_p99"] = ci(geo(quant[f"d0:{m}"][..., 0], quant["d0:mid7"][..., 0]))
            row["dd_p99_by_entry"] = {e: float(geo(quant[f"dd:mid7:{m}"][i, :1, 0], quant["dd:mid7:mid7"][i, :1, 0])[0]) for e in ("qkv", "o", "gateup", "down")
                                      for i in [[k for k, x in enumerate(sites) if x.endswith("." + e) and k != zero]]}
        table[m] = row
    result["ratio_to_mid7"] = table
    events = {}
    for up in ("mid7", "ceil6"):
        for e in ("all", "qkv", "o", "gateup", "down"):
            chosen = [ev[up] for r in reports for site, ev in zip(sites, r["events"]) if e == "all" or site.endswith("." + e)]
            add = lambda key: sum(c[key] for c in chosen)      # noqa: E731
            hist = np.sum([c["n_hist"] for c in chosen], axis=0)
            events[f"{up}:{e}"] = {"band": add("band") / add("blocks"), "exponent_changed": add("exponent_changed") / add("blocks"), "max_moved_to_another_element": add("max_changed") / add("blocks"),
                                   "peers_changed_per_block": add("peers_changed") / add("blocks"), "peers_changed_per_switched_block": add("peers_changed_in_switched") / max(add("exponent_changed"), 1),
                                   "mean_bf16_steps_of_the_maximum": add("max_steps_sum") / add("blocks"), "n_in_band_mean": float((hist * np.arange(33)).sum() / hist.sum()),
                                   "n_in_band_quantiles": [int(np.searchsorted(np.cumsum(hist) / hist.sum(), q)) for q in (.05, .5, .95)]}
        rel = np.concatenate([d[:, at[f"rel:{up}"], 1:].ravel()[::17] for d in data])
        events[f"{up}:relative_perturbation"] = np.percentile(rel, [5, 50, 95]).tolist()
    result["events"] = events
    share = {}
    for up in ("mid7", "ceil6"):
        base = mean[f"dd:{up}:mid7"][:, 0]
        share[up] = {k: float(np.mean(mean[f"{k}:{up}"][moved, 0] / base[moved])) for k in ("peer", "rest", "cross")}
        tail = []
        for k in np.flatnonzero(moved):
            v = np.concatenate([d[k, at[f"dd:{up}:mid7"]] for d in data]); mask = v >= quant[f"dd:{up}:mid7"][k, 0, 0]
            tail.append([np.concatenate([d[k, at[f"{c}:{up}"]] for d in data])[mask].sum() / v[mask].sum() for c in ("peer", "rest", "cross")])
        share[up + ":tokens_at_or_above_p99"] = dict(zip(("peer", "rest", "cross"), np.mean(tail, 0).tolist()))
    result["share_of_dd_mid7"] = share
    cases = list(next(iter(reports[0]["perturb"].values())))
    result["perturbation_p99_ratio_to_mid7"] = {}
    for c in cases:
        q = {m: np.array([np.quantile(np.concatenate([r["perturb"][s][c][m] for r in reports]), .99) for s in reports[0]["perturb"]]) for m in MODES}
        ok = q["mid7"] > 0
        result["perturbation_p99_ratio_to_mid7"][c] = {m: float(np.exp(np.mean(np.log(np.maximum(q[m][ok], 1e-300) / q["mid7"][ok])))) for m in MODES} | {"sites": int(ok.sum())}
    o = table["ordered"]
    gate = {"dd_p99": o["dd_p99:mid7"], "d0_mean": o["d0_mean"], "tail_10_percent_lower": o["dd_p99:mid7"][0] <= .90, "interval_below_1": o["dd_p99:mid7"][2] < 1,
            "d0_within_2_percent": o["d0_mean"][0] <= 1.02,
            "dominated_by": [m for m in ("stats8", "mse3") if table[m]["dd_p99:mid7"][0] < o["dd_p99:mid7"][0] and table[m]["d0_mean"][0] < o["d0_mean"][0]],
            "ceiling_noswitch": table["noswitch"]["dd_p99:mid7"]}
    gate["passed"] = bool(gate["tail_10_percent_lower"] and gate["interval_below_1"] and gate["d0_within_2_percent"] and not gate["dominated_by"])
    result["gate"] = gate
    out = EXP / "runs/mx_ind/report"; out.mkdir(parents=True, exist_ok=True)
    (out / f"local_{name}.json").write_text(json.dumps(result, indent=1))
    f = lambda c: f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]"      # noqa: E731
    lines = [f"# Stage B, {name}: ratio to mid7, geometric mean over {len(sites)} sites (D_delta: 111, without 0.qkv, whose input has no perturbation)", "", f"{n} questions, {counts.sum()} tokens; checks {json.dumps(result['checks'])}", "",
             "| encoder | D_delta P99 (mid7 upstream) | D_delta P99 (ceil6 upstream) | D_delta P99.9 | D_delta mean | D_0 mean | D_0 mean without position 0 |", "|---|---|---|---|---|---|---|"]
    for m, r in table.items():
        lines.append(f"| {m} | {f(r['dd_p99:mid7'])} | {f(r['dd_p99:ceil6'])} | {f(r['dd_p99.9:mid7'])} | {f(r['dd_mean:mid7'])} | " + (f"{f(r['d0_mean'])} | {f(r['d0_mean_without_position0'])} |" if "d0_mean" in r else "– | – |"))
    lines += ["", "Gate: " + json.dumps(gate), "", "Events: " + json.dumps(events, indent=1), "", "Shares: " + json.dumps(share, indent=1), "", "Perturbations: " + json.dumps(result["perturbation_p99_ratio_to_mid7"], indent=1)]
    (out / f"local_{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


main()
