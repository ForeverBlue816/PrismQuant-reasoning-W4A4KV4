#!/usr/bin/env python3
"""Existence, selection and blind test of the single-perturbation measurement (configs/dar/freeze.json sections 5.3,
6.1 and 8, amendment 2). CPU only.

  dar_select.py exist  <model>            matched pairs and predictors on construction + selection, every site
  dar_select.py select <model>            strategies choose on the selection set -> runs/dar/select/<model>_policy.json
  dar_select.py blind  <model>            the frozen choices scored on the blind test, gate of section 8

Tracks: r4 = one R4 per target layer (site down); r1 = one global R1 (sites gateup and qkv, summed).
Runs are read from runs/dar/perturb/<model>_<site>_<set>[_shuf<k>].
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dar_report import ci, draws, fmt, mean_ci, ratio_ci, table  # noqa: E402

RUNS, OUT, SEL = EXP / "runs/dar/perturb", EXP / "runs/dar/report", EXP / "runs/dar/select"
POOL = ["c0", "f:all", "f:early", "f:late", "f:qa", "f:qb", "f:gnow", "f:gfut"]
TRACKS = {"r4": ["down"], "r1": ["gateup", "qkv"]}
SHIFTS = (1, 5, 11)
TOL = np.log(1.1)


def load(model: str, site: str, name: str):
    root = RUNS / f"{model}_{site}_{name}"
    if not (root / "DONE").exists():
        return None
    meta = json.loads((root / "meta.json").read_text())
    rows, layers = meta["rows"], meta["layers"]
    ids = meta["sequences"]
    data = [np.load(root / f"{i}.npz") for i in ids]
    d = [x["d_main"] for x in data]                                   # [position, layer, row, k]
    return {"rows": rows, "layers": layers, "ids": ids, "t": [x["t_main"] for x in data],
            "d0": [x[..., 0] for x in d], "dp": [x[..., 1:65].mean(-1) for x in d], "e2": [x["e2_main"] for x in data],
            "seg": [np.stack([x[..., a:b + 1].mean(-1) for a, b in ((1, 8), (9, 32), (33, 64))], -1) for x in d],
            "long": [x["d_long"] for x in data if "d_long" in x.files]}


def noise_of(model: str, site: str) -> dict:
    name = {"down": "selftest2", "gateup": "selftest_gateup", "qkv": "selftest_qkv"}[site]
    report = json.loads((OUT / f"perturb_{name}.json").read_text())
    return {"noise": report["noise"], "usable": {int(k): v["usable"] for k, v in report["layers"].items()}}


def per_sequence(run, metric: str, layer_index: int, names: list[str]) -> np.ndarray:
    """[sequence, candidate]: mean over the positions of a sequence."""
    cols = [run["rows"].index(n) for n in names]
    return np.stack([x[:, layer_index][:, cols].mean(0) for x in run[metric]])


def choose(e2, d0, dp) -> dict:
    """Arrays [sequence, candidate], candidate 0 = C0 and the pool order = tie order."""
    m_e2, m_d0, m_dp = e2.mean(0), d0.mean(0), dp.mean(0)
    feasible = m_d0 <= 1.05 * m_d0[0]
    pick = lambda values, mask: int(np.flatnonzero(mask)[np.argmin(values[mask])])      # noqa: E731
    everything = np.ones_like(feasible)
    return {"C0": 0, "Local": pick(m_e2, everything), "Now": pick(m_d0, everything), "Local_c": pick(m_e2, feasible),
            "Now_c": pick(m_d0, feasible), "Future": pick(m_dp, feasible), "feasible": feasible.tolist(),
            "mean_e2": m_e2.tolist(), "mean_d0": m_d0.tolist(), "mean_dp": m_dp.tolist()}


def units(model: str, track: str, name: str, pool_only: bool = True):
    """Decision units of a track: r4 -> one per target layer; r1 -> one for the whole model (layers and sites summed).
    Each unit: label, candidate names, arrays e2 / d0 / dp [sequence, candidate]."""
    runs = {site: load(model, site, name) for site in TRACKS[track]}
    if any(run is None for run in runs.values()):
        return None
    first = runs[TRACKS[track][0]]
    names = [n for n in POOL if n in first["rows"]] if pool_only else first["rows"][2:]
    out = []
    usable = {site: noise_of(model, site)["usable"] for site in TRACKS[track]}
    if track == "r4":
        for index, layer in enumerate(first["layers"]):
            if usable["down"].get(layer):
                out.append({"label": f"layer {layer}", "names": names, **{m: per_sequence(first, m, index, names) for m in ("e2", "d0", "dp")}})
    else:
        total = {m: 0 for m in ("e2", "d0", "dp")}
        parts = []
        for site, run in runs.items():
            for index, layer in enumerate(run["layers"]):
                if usable[site].get(layer):
                    parts.append(f"{site}@{layer}")
                    for m in total:
                        total[m] = total[m] + per_sequence(run, m, index, names)
        out.append({"label": "global R1 (" + ", ".join(parts) + ")", "names": names, **total})
    return out, first["ids"]


# ------------------------------------------------------------------------------------------------ existence -----
def exist(model: str) -> None:
    text = [f"# Does the direction of an error change the future beyond its size? ({model}, construction + selection)\n",
            "Cell = one sequence, layer, position. Matched pair = two candidates of a cell whose ||e||^2 and whose D0 both differ by at most 10%. "
            "Cells whose C0 D+ is below 10 x the self-test noise are dropped. e = the error at the module output in residual coordinates.\n"]
    result = {}
    for site in ("down", "gateup", "qkv"):
        runs = [r for r in (load(model, site, s) for s in ("construction", "selection")) if r is not None]
        if not runs:
            continue
        info = noise_of(model, site)
        rows, layers = runs[0]["rows"], runs[0]["layers"]
        cands = rows[2:]
        cols = [rows.index(n) for n in cands]
        seqs = [(r, i) for r in runs for i in range(len(r["ids"]))]
        text.append(f"\n## Site {site}: {len(seqs)} sequences, candidates {', '.join(cands)}\n")
        body, pair_rows, res = [], [], {}
        for li, layer in enumerate(layers):
            if not info["usable"].get(layer):
                continue
            logs = {"all": [], "matched": []}
            by_pair = {pair: [] for pair in combinations(range(len(cands)), 2)}
            cells = kept = 0
            covered = set()
            spread_all = []
            for s, (r, i) in enumerate(seqs):
                e2, d0, dp = (r[m][i][:, li][:, cols] for m in ("e2", "d0", "dp"))
                per = {pair: [] for pair in by_pair}
                for p in range(e2.shape[0]):
                    cells += 1
                    if dp[p, 0] < 10 * info["noise"]:
                        continue
                    kept += 1
                    spread_all.append(np.log(dp[p].max() / dp[p].min()))
                    for a, b in by_pair:
                        value = np.log(dp[p, a] / dp[p, b])
                        logs["all"].append(abs(value))
                        if abs(np.log(e2[p, a] / e2[p, b])) <= TOL and abs(np.log(d0[p, a] / d0[p, b])) <= TOL:
                            logs["matched"].append(abs(value))
                            per[(a, b)].append(value)
                            covered.add(s)
                for pair, values in per.items():
                    if values:
                        by_pair[pair].append(float(np.mean(values)))
            stable = []
            for (a, b), values in by_pair.items():
                if len(values) >= 8:
                    m, lo, hi = mean_ci(values)
                    share = float(np.mean(np.sign(values) == np.sign(m)))
                    stable.append((abs(m), cands[a], cands[b], len(values), m, lo, hi, share))
            clear = [x for x in stable if x[5] > 0 or x[6] < 0]
            matched = np.array(logs["matched"]) if logs["matched"] else np.zeros(1)
            body.append([layer, cells, kept, len(logs["matched"]), len(covered), float(np.exp(np.median(matched))), float(np.exp(np.quantile(matched, 0.9))),
                         float(np.exp(np.median(logs["all"]))) if logs["all"] else None, float(np.exp(np.median(spread_all))) if spread_all else None,
                         f"{len(clear)} of {len(stable)}"])
            res[str(layer)] = {"cells": cells, "kept": kept, "matched_pairs": len(logs["matched"]), "sequences_covered": len(covered),
                               "median_ratio_matched": float(np.exp(np.median(matched))), "p90_ratio_matched": float(np.exp(np.quantile(matched, 0.9))),
                               "candidate_pairs_with_interval_excluding_zero": len(clear), "candidate_pairs_tested": len(stable)}
            for x in sorted(clear, reverse=True)[:6]:
                pair_rows.append([layer, f"{x[1]} / {x[2]}", x[3], f"{fmt(float(np.exp(x[4])))} [{fmt(float(np.exp(x[5])))}, {fmt(float(np.exp(x[6])))}]", x[7]])
        text.append(table(["layer", "cells", "above resolution", "matched pairs", "sequences with a matched pair", "matched pairs: median larger/smaller D+",
                           "90th percentile", "all pairs: median larger/smaller D+", "median largest/smallest D+ over the candidates of a cell",
                           "candidate pairs (>= 8 sequences) whose mean log ratio excludes zero"], body))
        if pair_rows:
            text.append("\nCandidate pairs with a systematic difference at matched size and matched D0 (largest first, at most 6 per layer; ratio of D+ with 95% interval over sequences):\n\n"
                        + table(["layer", "pair", "sequences", "D+ ratio at matched ||e||^2 and D0", "share of sequences with the sign of the mean"], pair_rows))
        # predictors: log D+ from layer, relative position, log ||e||^2, log D0; then + candidate (per layer); folds = sequences
        X, y, group, extra = [], [], [], []
        usable_layers = [li for li, layer in enumerate(layers) if info["usable"].get(layer)]
        for s, (r, i) in enumerate(seqs):
            span = r["t"][i].max() - r["t"][i].min() + 1
            for li in usable_layers:
                e2, d0, dp = (r[m][i][:, li][:, cols] for m in ("e2", "d0", "dp"))
                for p in range(e2.shape[0]):
                    if dp[p, 0] < 10 * info["noise"]:
                        continue
                    for c in range(len(cands)):
                        onehot = [float(li == u) for u in usable_layers]
                        X.append(onehot + [(r["t"][i][p] - r["t"][i].min()) / span, np.log(e2[p, c]), np.log(d0[p, c])])
                        extra.append([float(li == u and c == k) for u in usable_layers for k in range(1, len(cands))])
                        y.append(np.log(dp[p, c]))
                        group.append(s)
        X, y, group, extra = np.array(X), np.array(y), np.array(group), np.array(extra)
        if len(y):
            scores = {}
            for label, features in (("size and D0", X), ("size, D0 and candidate", np.hstack([X, extra]))):
                pred = np.zeros_like(y)
                for fold in range(4):
                    test = group % 4 == fold
                    coef, *_ = np.linalg.lstsq(features[~test], y[~test], rcond=None)
                    pred[test] = features[test] @ coef
                scores[label] = float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
                scores[label + " (residual sd of log D+)"] = float(np.std(y - pred))
            res["predictors"] = scores
            text.append("\nOut-of-fold fit of log D+ (4 folds over sequences): " + "; ".join(f"{k}: {fmt(v)}" for k, v in scores.items()) + ".\n")
        long = [x for r in runs for x in r["long"]]
        if long:
            c0 = rows.index("c0")
            body = []
            for li, layer in enumerate(layers):
                if not info["usable"].get(layer):
                    continue
                d = np.concatenate([x[:, li, c0] for x in long])
                body.append([layer] + [float(np.median(d[:, a:b + 1].mean(-1) / d[:, 0])) for a, b in ((1, 8), (9, 32), (33, 64), (65, 128), (129, 256))])
            text.append("\nC0 error at the quartile points, 256 steps: median of mean d_k over a range of k, relative to D0.\n\n"
                        + table(["layer", "k 1-8", "9-32", "33-64", "65-128", "129-256"], body))
        result[site] = res
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"exist_{model}.md").write_text("\n".join(text))
    (OUT / f"exist_{model}.json").write_text(json.dumps(result, indent=1, default=float))
    print("\n".join(text))


# ------------------------------------------------------------------------------------------------ selection -----
def select(model: str) -> None:
    text = [f"# Selection of static rotations on the selection set ({model})\n",
            "Mean over the positions of a sequence, then over sequences. Future: smallest D+ among the candidates whose mean D0 is at most 1.05 x C0's. Ties: C0, then the pool order.\n"]
    policy = {"model": model, "tracks": {}}
    for track in TRACKS:
        got = units(model, track, "selection")
        if got is None:
            continue
        unit_list, ids = got
        policy["tracks"][track] = {"sequences": ids, "units": {}}
        text.append(f"\n## Track {track}\n")
        for unit in unit_list:
            names = unit["names"]
            picks = choose(unit["e2"], unit["d0"], unit["dp"])
            body = [[n, picks["mean_e2"][i] / picks["mean_e2"][0], picks["mean_d0"][i] / picks["mean_d0"][0], picks["mean_dp"][i] / picks["mean_dp"][0],
                     ci(ratio_ci(unit["dp"][:, i], unit["dp"][:, 0])), str(picks["feasible"][i]),
                     ", ".join(k for k in ("C0", "Local", "Now", "Local_c", "Now_c", "Future") if picks[k] == i)] for i, n in enumerate(names)]
            text.append(f"\n### {unit['label']}: C0 mean D0 {fmt(picks['mean_d0'][0])}, mean D+ {fmt(picks['mean_dp'][0])}\n\n" + table(
                ["candidate", "||e||^2 / C0", "D0 / C0", "D+ / C0", "D+ / C0 [95% over sequences]", "feasible", "chosen by"], body))
            entry = {k: names[picks[k]] for k in ("C0", "Local", "Now", "Local_c", "Now_c", "Future")}
            entry["strongest_immediate"] = min(("Local_c", "Now_c"), key=lambda k: picks["mean_dp"][picks[k]])
            entry["numbers"] = {k: picks[k] for k in ("mean_e2", "mean_d0", "mean_dp", "feasible")}
            entry["names"] = names
            shuffled = []
            for shift in SHIFTS:
                got_s = units(model, track, f"selection_shuf{shift}")
                if got_s is None:
                    continue
                match = [u for u in got_s[0] if u["label"] == unit["label"]]
                if match:
                    ps = choose(match[0]["e2"], match[0]["d0"], match[0]["dp"])
                    shuffled.append({"shift": shift, "choice": names[ps["Future"]], "mean_dp_ratio": (np.array(ps["mean_dp"]) / ps["mean_dp"][0]).tolist()})
            entry["Shuffle"] = shuffled
            if shuffled:
                text.append("Shuffle (errors of another sequence at the position of the same rank): " + "; ".join(
                    f"shift {s['shift']}: {s['choice']} (D+ / C0 of the candidates: {', '.join(fmt(v) for v in s['mean_dp_ratio'])})" for s in shuffled) + ".\n")
            policy["tracks"][track]["units"][unit["label"]] = entry
        same = all(len({e[k] for k in ("Local_c", "Now_c", "Future")}) == 1 for e in policy["tracks"][track]["units"].values())
        policy["tracks"][track]["all_rules_choose_the_same"] = same
        text.append(f"\nAll rules choose the same rotation in every unit of this track: {same}.\n")
    SEL.mkdir(parents=True, exist_ok=True)
    (SEL / f"{model}_policy.json").write_text(json.dumps(policy, indent=1, default=float))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"select_{model}.md").write_text("\n".join(text))
    print("\n".join(text))


# --------------------------------------------------------------------------------------------------- blind -----
def blind(model: str) -> None:
    policy = json.loads((SEL / f"{model}_policy.json").read_text())
    text = [f"# Blind test of the frozen choices ({model})\n",
            "Primary metric: sum over the units of a track of the mean D+ of the chosen candidate, per sequence; ratio of the means over sequences, 95% interval by paired bootstrap over sequences.\n"]
    result = {}
    for track, spec in policy["tracks"].items():
        got = units(model, track, "blind_test")
        if got is None:
            continue
        unit_list, ids = got
        index = draws(len(ids))
        strategies = ["C0", "Local", "Now", "Local_c", "Now_c", "Future"]
        total = {m: {s: 0 for s in strategies} for m in ("dp", "d0", "e2")}
        shuffle_total = {}
        for unit in unit_list:
            entry = spec["units"][unit["label"]]
            for s in strategies:
                c = unit["names"].index(entry[s])
                for m in total:
                    total[m][s] = total[m][s] + unit[m][:, c]
            for sh in entry.get("Shuffle", []):
                shuffle_total[sh["shift"]] = shuffle_total.get(sh["shift"], 0) + unit["dp"][:, unit["names"].index(sh["choice"])]
        strongest = {}
        for unit in unit_list:
            strongest[unit["label"]] = spec["units"][unit["label"]]["strongest_immediate"]
        immediate = sum(unit["dp"][:, unit["names"].index(spec["units"][unit["label"]][strongest[unit["label"]]])] for unit in unit_list)
        body = [[s, ci(ratio_ci(total["e2"][s], total["e2"]["C0"], index)), ci(ratio_ci(total["d0"][s], total["d0"]["C0"], index)),
                 ci(ratio_ci(total["dp"][s], total["dp"]["C0"], index)), "; ".join(f"{u}: {spec['units'][u][s]}" for u in spec["units"])] for s in strategies]
        body.append(["strongest immediate control", "", "", ci(ratio_ci(immediate, total["dp"]["C0"], index)), "; ".join(f"{u}: {strongest[u]}" for u in strongest)])
        for shift, values in shuffle_total.items():
            body.append([f"Shuffle shift {shift}", "", "", ci(ratio_ci(values, total["dp"]["C0"], index)), ""])
        f_c0 = ratio_ci(total["dp"]["Future"], total["dp"]["C0"], index)
        f_im = ratio_ci(total["dp"]["Future"], immediate, index)
        shuffle_ratios = [float(v.mean() / total["dp"]["C0"].mean()) for v in shuffle_total.values()]
        gate = {"future_at_least_5pct_below_c0": f_c0[0] <= 0.95, "future_at_least_5pct_below_strongest_immediate": f_im[0] <= 0.95,
                "interval_against_strongest_immediate_below_one": f_im[2] < 1.0,
                "future_below_median_shuffle": bool(shuffle_ratios) and f_c0[0] < float(np.median(shuffle_ratios)),
                "all_rules_choose_the_same": spec.get("all_rules_choose_the_same")}
        gate["selectable"] = bool(gate["future_at_least_5pct_below_c0"] and gate["future_at_least_5pct_below_strongest_immediate"]
                                  and gate["interval_against_strongest_immediate_below_one"] and gate["future_below_median_shuffle"] and not gate["all_rules_choose_the_same"])
        result[track] = {"sequences": len(ids), "future_over_c0": f_c0, "future_over_strongest_immediate": f_im, "shuffle_over_c0": shuffle_ratios, "gate": gate,
                         "c0_mean_dplus": float(total["dp"]["C0"].mean()), "c0_mean_d0": float(total["d0"]["C0"].mean())}
        text.append(f"\n## Track {track}: {len(ids)} sequences, C0 mean D+ {fmt(float(total['dp']['C0'].mean()))}\n\n" + table(
            ["strategy", "||e||^2 / C0", "D0 / C0", "D+ / C0", "choices"], body)
            + f"\nFuture / strongest immediate control: {ci(f_im)}.\n\n```json\n{json.dumps(gate, indent=1)}\n```\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"blind_{model}.md").write_text("\n".join(text))
    (OUT / f"blind_{model}.json").write_text(json.dumps(result, indent=1, default=float))
    print("\n".join(text))


if __name__ == "__main__":
    {"exist": exist, "select": select, "blind": blind}[sys.argv[1]](sys.argv[2] if len(sys.argv) > 2 else "m1")
