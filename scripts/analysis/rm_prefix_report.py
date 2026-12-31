#!/usr/bin/env python3
"""Report of section 2A: history continuations on identical prefixes. CPU, seconds.

  rm_prefix_report.py --set m2_aime120 --runs runs/mechanism/prefix_m2_aime120 --out runs/mechanism/report/prefix_m2_aime120.json

d(token) = log-odds under the pass minus log-odds under BF16 at T = 1. Reported for the history continuation and for
the shuffled history token of the same class and frequency, and as `excess`: d minus the mean d of tokens that have the
same BF16 log-odds (20 quantile bins) and the same BF16 entropy (4 bins) at positions whose 4-token suffix is new. The
reference tokens are BF16's 8 most probable tokens there. Also the change of the probability under the sampling
settings (points) and the share of probes where the sampler gives the token zero probability. Kinds e (verified equations): the
margin logp(right) - logp(old digit) where the old digit misleads, P(old digit) against the mean probability of the 8
remaining digits, and P(right) where the old digit is right. Averages: probes within a
question and source, then sources, then questions; 10,000 bootstrap resamples of questions."""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", "Mean of empty slice")
EXP = Path(__file__).resolve().parents[2]
CLASSES = ("digit", "operator", "format", "word")


def logit(lp):
    lp = np.minimum(lp.astype(np.float64), 0)
    return lp - np.log(np.maximum(-np.expm1(lp), 1e-7))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--set", required=True)
    cli.add_argument("--runs", nargs="+", required=True)
    cli.add_argument("--out")
    cli.add_argument("--passes", nargs="*")
    cli = cli.parse_args()
    rows = [json.loads(line) for line in open(EXP / f"data/mechanism/prefix_{cli.set}.jsonl")]
    parts, passes = [], None
    for row in rows:
        files = [EXP / folder / f"{row['id']}.npz" for folder in cli.runs]
        if not all(f.exists() for f in files):
            continue
        data = {}
        for f in files:
            for k, v in np.load(f).items():
                data.setdefault(k, v)
        parts.append((row, data))
        names = [k[5:] for k in data if k.startswith("logp_") and k != "logp_bf16"]
        passes = names if passes is None else [p for p in passes if p in names]
    whole = {}
    for row, _ in parts:
        whole.setdefault(row["question"], set()).add(row["side"])
    parts = [(row, data) for row, data in parts if len(whole[row["question"]]) == 2]
    questions = sorted({row["question"] for row, _ in parts})
    passes = cli.passes or passes
    flat = {k: np.concatenate([np.array([p[k] for p in row["probes"]]) for row, _ in parts]) for k in ("kind", "class", "common", "hit", "lag", "count", "times")}
    q = np.concatenate([np.full(len(row["probes"]), questions.index(row["question"])) for row, _ in parts])
    side = np.concatenate([np.full(len(row["probes"]), int(row["side"] == "c0")) for row, _ in parts])
    both = np.array([next(row["both_correct"] for row, _ in parts if row["question"] == k) for k in questions])
    base = logit(np.concatenate([d["logp_bf16"] for _, d in parts]))
    ent = np.concatenate([d["ent_bf16"] for _, d in parts])
    samp0 = np.concatenate([d["samp_bf16"] for _, d in parts])
    new = flat["kind"] == "n"
    ent_edges = np.quantile(ent[new], [0.25, 0.5, 0.75])
    level = np.searchsorted(ent_edges, ent)
    index = np.random.default_rng(20261231).integers(len(questions), size=(10000, len(questions)))

    def average(value, mask):
        cell = np.full((len(questions), 2), np.nan)
        for s in (0, 1):
            m = mask & (side == s)
            n = np.bincount(q[m], minlength=len(questions))
            t = np.bincount(q[m], weights=value[m], minlength=len(questions))
            cell[n > 0, s] = t[n > 0] / n[n > 0]
        return cell

    def ci(per_question):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v, b = np.nanmean(per_question), np.nanmean(per_question[index], axis=1)
            low, high = np.nanquantile(b, [0.025, 0.975])
        return {"value": round(float(v), 4), "low": round(float(low), 4), "high": round(float(high), 4)}

    report = {"set": cli.set, "questions": len(questions), "sequences": len(parts), "probes": {k: int((flat["kind"] == k).sum()) for k in ("h0", "h1", "h2", "n")},
              "bf16_mean_probability": {}, "passes": {}}
    masks = {}
    for k in ("h0", "h1", "h2"):
        here = flat["kind"] == k
        masks[k] = here
        masks[f"{k}|strict"] = here & (flat["common"] == 4)
        masks[f"{k}|long suffix"] = here & (flat["common"] > 4)
        masks[f"{k}|text went on differently"] = here & (flat["hit"] == 0)
        masks[f"{k}|same token followed"] = here & (flat["hit"] == 1)
        for c, name in enumerate(CLASSES):
            masks[f"{k}|{name}"] = here & (flat["class"] == c)
        masks[f"{k}|entropy top quarter"] = here & (level == 3)
    for k in ("h0", "h1", "h2", "n"):
        report["bf16_mean_probability"][k] = {"history": round(float(np.exp(np.minimum(np.concatenate([d["logp_bf16"] for _, d in parts])[flat["kind"] == k, 0], 0)).mean()), 4),
                                              "entropy": round(float(ent[flat["kind"] == k].mean()), 4)}
    for p in passes:
        other = logit(np.concatenate([d[f"logp_{p}"] for _, d in parts]))
        samp = np.concatenate([d[f"samp_{p}"] for _, d in parts])
        d = other - base
        ref_x, ref_d, ref_l = base[new][:, 12:].ravel(), d[new][:, 12:].ravel(), np.repeat(level[new], base.shape[1] - 12)
        edges = np.quantile(ref_x, np.linspace(0, 1, 21)[1:-1])
        table = np.zeros((4, 20))
        for a in range(4):
            for b in range(20):
                m = (ref_l == a) & (np.searchsorted(edges, ref_x) == b)
                table[a, b] = ref_d[m].mean() if m.sum() >= 20 else np.nan
        fallback = np.array([ref_d[np.searchsorted(edges, ref_x) == b].mean() for b in range(20)])
        table = np.where(np.isnan(table), fallback, table)
        expected = table[level[:, None], np.searchsorted(edges, base[:, :2])]
        inside = base[:, 0] >= ref_x.min()
        out = {}
        for name, m in masks.items():
            if m.sum() < 50:
                continue
            e = {"probes": int(m.sum())}
            for key, value, mask in (("d_history", d[:, 0], m), ("d_control", d[:, 1], m), ("excess", d[:, 0] - expected[:, 0], m & inside),
                                     ("sampled_points", 100 * (samp[:, 0] - samp0[:, 0]), m), ("sampled_points_control", 100 * (samp[:, 1] - samp0[:, 1]), m),
                                     ("entropy", np.concatenate([x[f"ent_{p}"] for _, x in parts]) - ent, m)):
                cell = average(value, mask)
                e[key] = ci(np.nanmean(cell, axis=1) if not np.isnan(cell).all() else cell[:, 0])
                if key in ("d_history", "excess", "sampled_points"):
                    e[key]["on_bf16_text"], e[key]["on_c0_text"] = ci(cell[:, 0]), ci(cell[:, 1])
                if key == "excess":
                    e["excess_both_correct"] = ci(np.where(both, np.nanmean(cell, axis=1), np.nan))
            e["zero_bf16"], e["zero_pass"] = round(float((samp0[m, 0] == 0).mean()), 4), round(float((samp[m, 0] == 0).mean()), 4)
            out[name] = e
        report["passes"][p] = out
        lp0 = np.concatenate([x["logp_bf16"] for _, x in parts]).astype(np.float64)
        lp1 = np.concatenate([x[f"logp_{p}"] for _, x in parts]).astype(np.float64)
        eq = {}
        for span in ("e0", "e1", "e2", "all"):
            for hit, tag in ((0, "lure"), (1, "right")):
                m = np.char.startswith(flat["kind"].astype(str), "e" if span == "all" else span) & (flat["hit"] == hit)
                if m.sum() < 30:
                    continue
                e = {"probes": int(m.sum())}
                other = lambda x: np.exp(x[:, 2:12]).sum(1) - np.exp(x[:, 0]) - (0 if hit else np.exp(x[:, 1]))  # noqa: E731
                n = 9 if hit else 8
                items = {"right_T1": 100 * np.exp(lp1[:, 1]) - 100 * np.exp(lp0[:, 1]), "right_samp": 100 * (samp[:, 1] - samp0[:, 1]),
                         "other_mean_T1": 100 * (other(lp1) - other(lp0)) / n}
                level0 = {"right_T1": 100 * np.exp(lp0[:, 1]), "other_mean_T1": 100 * other(lp0) / n}
                if not hit:
                    items |= {"margin": (lp1[:, 1] - lp1[:, 0]) - (lp0[:, 1] - lp0[:, 0]), "old_T1": 100 * (np.exp(lp1[:, 0]) - np.exp(lp0[:, 0])),
                              "old_samp": 100 * (samp[:, 0] - samp0[:, 0])}
                    items["old_minus_other_T1"] = items["old_T1"] - items["other_mean_T1"]
                    level0 |= {"margin": lp0[:, 1] - lp0[:, 0], "old_T1": 100 * np.exp(lp0[:, 0])}
                for key, value in items.items():
                    e[key] = ci(np.nanmean(average(value, m), axis=1)) if m.any() else None
                e["bf16_level"] = {key: ci(np.nanmean(average(value, m), axis=1))["value"] for key, value in level0.items()}
                eq[f"{span}|{tag}"] = e
        report["passes"][p]["equations"] = eq
        for k in ("all|lure", "e2|lure", "all|right"):
            if k in eq:
                print(f"{cli.set} {p:10s} equations {k:9s} n{eq[k]['probes']} level {eq[k]['bf16_level']} " +
                      " ".join(f"{q} {v['value']:+.3f} [{v['low']:+.3f},{v['high']:+.3f}]" for q, v in eq[k].items() if isinstance(v, dict) and "low" in v))
        for k in ("h0", "h1", "h2", "h2|strict", "h2|text went on differently", "h2|digit"):
            if k in out:
                e = out[k]
                f = lambda x: f"{x['value']:+.3f} [{x['low']:+.3f},{x['high']:+.3f}]"  # noqa: E731
                print(f"{cli.set} {p:10s} {k:28s} n{e['probes']:5d} d_hist {f(e['d_history'])} ctrl {f(e['d_control'])} excess {f(e['excess'])} "
                      f"(bf {e['excess']['on_bf16_text']['value']:+.3f} c0 {e['excess']['on_c0_text']['value']:+.3f}) samp {f(e['sampled_points'])}")
    if cli.out:
        (EXP / cli.out).parent.mkdir(parents=True, exist_ok=True)
        (EXP / cli.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
