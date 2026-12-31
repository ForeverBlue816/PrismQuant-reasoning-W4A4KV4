#!/usr/bin/env python3
"""Report of the state tasks (section 2B). CPU, seconds.

  rm_state.py --model m2 --programs data/mechanism/dev_*.jsonl --runs runs/mechanism/dev_bf16_m2 --out runs/mechanism/report/dev_m2.json

Per pass, family and distance, over the matched pairs (update: old value v is wrong, w is right; hold: v is right, w is
the alternative):
  margin_update = logp(w) - logp(v), margin_hold = logp(v) - logp(w)
  m = logp(old) - logp(alternative); bias = (m_hold + m_update) / 2, separation = (m_hold - m_update) / 2
  the 2 x 3 table P(old | alternative | other) from the probabilities at T = 1 and under the sampling settings, and its
  conditional mutual information with equal weight on update and hold
  p_other_match: probability of the digit most recently read from another variable near the last read of the probed one,
  different from v and w (the matched distractor)
The unit of the bootstrap is the program (10,000 resamples).

`natural` repeats this for every other re-read of the programs (no matched design): the last read value is old when the
variable was written since (update) and right otherwise (hold; its alternative is the matched digit). `temperature`: per pass and
cell, the temperature on the ten digits that minimises the log loss of the right digit, and that loss."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
BANDS = ("short", "medium", "long")
FIELDS = ("p_old", "p_alt", "p_other", "p_match", "s_old", "s_alt", "s_other", "s_match", "m", "right", "ent")


def matched_distractor(reads, k, v, w):
    """Value read from another variable closest (in text) to the last read of the probed variable, not v or w."""
    var, last = reads[k]["var"], None
    for j in range(k - 1, -1, -1):
        if reads[j]["var"] == var:
            last = j
            break
    order = sorted((j for j in range(k) if reads[j]["var"] != var and reads[j]["value"] not in (v, w)), key=lambda j: abs(j - last))
    return reads[order[0]]["value"]


def collect(programs, folders, by_file=False, natural=False):
    """rows: one per probe and pass."""
    table, passes = [], None
    for program in programs:
        name = program["name"]
        files = [Path(f) / f"{name}.npz" for f in folders]
        if not all(f.exists() for f in files):
            continue
        data = {}
        for f in files:
            for key, value in np.load(f).items():
                if key in data and key.endswith("bf16") and not np.array_equal(data[key], value):
                    data["bf16_differs"] = True
                data.setdefault(key, value)
        names = [k[5:] for k in data if k.startswith("logp_")]
        passes = names if passes is None else [p for p in passes if p in names]
        reads = program["reads"]
        for k, r in enumerate(reads):
            if bool(r["probe"]) == natural or r["previous"] is None:
                continue
            before = max(j for j in range(k) if reads[j]["var"] == r["var"])
            if natural:
                hold = r["value"] == r["previous"]
                if hold != (r["writes"] == 0) or k < 12:                     # written back to the same value: neither case
                    continue
                v = r["previous"]
                w = matched_distractor(reads, k, v, v) if hold else r["value"]
                span = int(data["pos"][k] - data["pos"][before])
                pair = {"band": BANDS[0 if span < 128 else 1 if span < 1024 else 2], "x_first": False}
            else:
                pair = program["pairs"][r["probe"]["pair"]]
                v, w = pair["v"], pair["w"]
                hold = r["probe"]["kind"] == "hold"
            d = matched_distractor(reads, k, v, w)
            entry = {"family": name.rsplit("_", 1)[0] if by_file else program["family"], "program": name, "band": BANDS.index(pair["band"]), "hold": hold, "first": pair["x_first"] != hold,
                     "distance": int(data["pos"][k] - data["pos"][before]), "seen": r["seen"]}
            for p in names:
                entry[f"digits_{p}"] = data[f"logp_{p}"][k][:10].astype(float)
                entry["answer"] = v if hold else w
                lp, sp = data[f"logp_{p}"][k][:10].astype(float), data[f"samp_{p}"][k][:10].astype(float)
                q = np.exp(lp)
                entry[p] = (q[v], q[w], 1 - q[v] - q[w], q[d], sp[v], sp[w], 1 - sp[v] - sp[w], sp[d], lp[v] - lp[w],
                            float(data[f"top_{p}"][k] == data["cands"][k][v if hold else w]), float(data[f"ent_{p}"][k]))
            table.append(entry)
    return table, passes


def information(update, hold):
    """Bits between {update, hold} (1/2 each) and {old, alternative, other}. update, hold: (..., 3)."""
    mid = (update + hold) / 2
    part = lambda p: np.where(p > 0, p * np.log2(np.where(p > 0, p, 1) / np.where(mid > 0, mid, 1)), 0).sum(-1)  # noqa: E731
    return (part(update) + part(hold)) / 2


CONTRASTS = (("allfloat", "bf16"), ("w4only", "allfloat"), ("a4only", "allfloat"), ("kv4only", "allfloat"), ("a_qkv", "allfloat"),
             ("a_gateup", "allfloat"), ("c0", "no_qkv"), ("c0", "no_gateup"), ("c0_c256", "c0"), ("bf16_c256", "bf16"))


def fit_temperature(rows, p):
    """Temperature on the ten digits that minimises the log loss of the right digit, update and hold weighted alike."""
    lp = np.array([r[f"digits_{p}"] for r in rows])
    y, hold = np.array([r["answer"] for r in rows]), np.array([r["hold"] for r in rows])
    grid = np.exp(np.linspace(np.log(0.25), np.log(8), 141))
    loss = []
    for t in grid:
        z = lp / t
        z = z - np.logaddexp.reduce(z, axis=1, keepdims=True)
        n = -z[np.arange(len(y)), y]
        loss.append((n[hold].mean() + n[~hold].mean()) / 2)
    return float(grid[int(np.argmin(loss))]), float(min(loss))


def summarize(rows, passes, resamples=10000, seed=20261231):
    programs = sorted({r["program"] for r in rows})
    index = {p: i for i, p in enumerate(programs)}
    n = len(programs)
    total = np.zeros((len(passes), 2, n, len(FIELDS)))
    count = np.zeros((2, n))
    for r in rows:
        i, h = index[r["program"]], int(r["hold"])
        count[h, i] += 1
        for a, p in enumerate(passes):
            total[a, h, i] += r[p]
    draw = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=resamples).astype(float)
    draw = np.concatenate([np.ones((1, n)), draw])                      # row 0 is the estimate itself
    cell = np.einsum("bn,ahnf->bahf", draw, total) / np.maximum(np.einsum("bn,hn->bh", draw, count), 1e-9)[:, None, :, None]
    u, h = cell[:, :, 0], cell[:, :, 1]
    f = {name: k for k, name in enumerate(FIELDS)}
    out = {"stale_T1": 100 * u[..., f["p_old"]], "correct_update_T1": 100 * u[..., f["p_alt"]], "other_update_T1": 100 * u[..., f["p_other"]],
           "match_update_T1": 100 * u[..., f["p_match"]], "false_update_T1": 100 * h[..., f["p_alt"]], "correct_hold_T1": 100 * h[..., f["p_old"]],
           "other_hold_T1": 100 * h[..., f["p_other"]],
           "stale_samp": 100 * u[..., f["s_old"]], "correct_update_samp": 100 * u[..., f["s_alt"]], "match_update_samp": 100 * u[..., f["s_match"]],
           "false_update_samp": 100 * h[..., f["s_alt"]], "correct_hold_samp": 100 * h[..., f["s_old"]],
           "margin_update": -u[..., f["m"]], "margin_hold": h[..., f["m"]],
           "bias": (u[..., f["m"]] + h[..., f["m"]]) / 2, "separation": (h[..., f["m"]] - u[..., f["m"]]) / 2,
           "top1_update": 100 * u[..., f["right"]], "top1_hold": 100 * h[..., f["right"]], "entropy": (u[..., f["ent"]] + h[..., f["ent"]]) / 2,
           "stale_minus_match_T1": 100 * (u[..., f["p_old"]] - u[..., f["p_match"]]),
           "stale_minus_match_samp": 100 * (u[..., f["s_old"]] - u[..., f["s_match"]]),
           "info_T1": information(u[..., :3], h[..., :3]), "info_samp": information(u[..., 4:7], h[..., 4:7])}
    result = {"programs": n, "pairs": int(count[0].sum()), "passes": {}}
    for a, p in enumerate(passes):
        result["passes"][p] = {}
        for key, value in out.items():
            low, high = np.quantile(value[1:, a], [0.025, 0.975])
            e = {"value": round(float(value[0, a]), 4), "low": round(float(low), 4), "high": round(float(high), 4)}
            if p != "bf16":
                d = value[:, a] - value[:, passes.index("bf16")]
                low, high = np.quantile(d[1:], [0.025, 0.975])
                e["minus_bf16"] = {"value": round(float(d[0]), 4), "low": round(float(low), 4), "high": round(float(high), 4)}
            result["passes"][p][key] = e
    result["contrasts"] = {}
    for a, b in CONTRASTS:
        if a in passes and b in passes:
            row = result["contrasts"][f"{a} - {b}"] = {}
            for key, value in out.items():
                d = value[:, passes.index(a)] - value[:, passes.index(b)]
                low, high = np.quantile(d[1:], [0.025, 0.975])
                row[key] = {"value": round(float(d[0]), 4), "low": round(float(low), 4), "high": round(float(high), 4)}
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--programs", nargs="+", required=True)
    cli.add_argument("--runs", nargs="+", required=True)
    cli.add_argument("--out")
    cli.add_argument("--by-file", action="store_true", help="one block per program file instead of per family")
    cli.add_argument("--contrasts", action="store_true", help="also print the contrasts between passes")
    cli.add_argument("--natural", action="store_true")
    cli.add_argument("--pool", action="store_true", help="add a block over all families")
    cli.add_argument("--show", nargs="*", default=["top1_update", "top1_hold", "stale_T1", "match_update_T1", "false_update_T1", "margin_update", "margin_hold", "info_T1"])
    cli = cli.parse_args()
    programs = [json.loads(line) for pattern in cli.programs for path in sorted(glob.glob(str(EXP / pattern))) for line in open(path)]
    rows, passes = collect(programs, [EXP / r for r in cli.runs], cli.by_file, cli.natural)
    report = {"passes": passes, "families": {}}
    if cli.pool:
        rows += [{**r, "family": "pooled", "program": r["family"] + r["program"]} for r in rows]
    for family in sorted({r["family"] for r in rows}):
        report["families"][family] = {}
        for b in (*range(3), None):
            part = [r for r in rows if r["family"] == family and (b is None or r["band"] == b)]
            if not part:
                continue
            cell = summarize(part, passes)
            cell["median_distance"] = int(np.median([r["distance"] for r in part]))
            report["families"][family]["all" if b is None else BANDS[b]] = cell
            cell["temperature"] = {p: fit_temperature(part, p) for p in passes}
            for name, row in cell["contrasts"].items() if cli.contrasts else ():
                print(f"{family:14s} {'all' if b is None else BANDS[b]:6s} n{cell['pairs']} {name:22s} " + " | ".join(
                    f"{key} {row[key]['value']:+.2f} [{row[key]['low']:+.2f},{row[key]['high']:+.2f}]" for key in cli.show))
            for p in passes:
                line = []
                for key in cli.show:
                    e = cell["passes"][p][key]
                    d = e.get("minus_bf16")
                    line.append(f"{key} {e['value']:.2f}" + (f" ({d['value']:+.2f} [{d['low']:+.2f},{d['high']:+.2f}])" if d else ""))
                print(f"{family:14s} {'all' if b is None else BANDS[b]:6s} n{cell['pairs']} d{cell['median_distance']} {p:9s} " + " | ".join(line))
    if cli.out:
        (EXP / cli.out).parent.mkdir(parents=True, exist_ok=True)
        (EXP / cli.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
