#!/usr/bin/env python3
"""Refit study, development tables (configs/gq/plan.json). CPU, seconds: gq_report.py [--set construct|validation]

State programs: every method against C0 on the programs both have, long distance (and all distances), program bootstrap.
KL: mean over held-out sequences, paired bootstrap over sequences, by position."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rm_state  # noqa: E402

EXP = rm_state.EXP
METHODS = {"c0+fit": ("c0", "c0fit", "fit"), "c0+mean": ("c0", "c0mean", None), "zall": ("zall", "c0", "min"), "zall+fit": ("zall", "c0fit", "fit"),
           "gqA": ("gqA", "c0fit", "fit"), "gqB": ("gqB", "c0", "min"), "gqC": ("gqC", "c0", "min"), "gqD": ("gqD", "c0fit", "fit"),
           "gqC+fit": ("gqCf", "c0fit", "fit"), "gqF": ("gqF", "c0fit", "fit")}      # configs/gq/amendment_1.json
SHOW = ("margin_update", "margin_hold", "top1_update", "top1_hold", "stale_T1")


def state(which):
    files = {"construct": ["construct/m2_register", "construct/m2_algebra"], "validation": ["validation/v_m2_register", "validation/v_m2_algebra"]}[which]
    base_dir = {"construct": "construct_m2_w4", "validation": "validation_m2_w4"}[which]
    programs = [json.loads(line) for f in files for line in open(EXP / f"data/mechanism/{f}.jsonl")]
    result = {}
    for name, (tag, column, _m) in METHODS.items():
        folder = EXP / ("runs/gq/state" if which == "construct" else "runs/gq/validation") / f"m2_{tag}"
        if not folder.exists():
            continue
        have = [p for p in programs if (folder / f"{p['name']}.npz").exists() and (EXP / f"runs/mechanism/{base_dir}/{p['name']}.npz").exists()]
        if not have:
            continue
        base, _ = rm_state.collect(have, [EXP / f"runs/mechanism/{base_dir}"])
        new, passes = rm_state.collect(have, [folder])
        if column not in passes:
            continue
        rows = [{**b, "method": n[column]} for b, n in zip(base, new)]
        for band, label in ((2, "long"), (None, "all")):
            part = [r for r in rows if band is None or r["band"] == band]
            rm_state.CONTRASTS = (("method", "c0"), ("method", "bf16"), ("c0", "bf16"), ("c0_c256", "c0"))
            cell = rm_state.summarize(part, ["bf16", "c0", "c0_c256", "method"])
            result.setdefault(name, {})[label] = {"programs": cell["programs"], "pairs": cell["pairs"], "values": {p: {k: cell["passes"][p][k]["value"] for k in SHOW} for p in cell["passes"]},
                                                  "contrasts": {c: {k: v[k] for k in SHOW} for c, v in cell["contrasts"].items()}}
    return result


def kl():
    out, table = {}, {}
    for name, (tag, _c, mode) in {"C0": ("c0", None, "min"), **METHODS}.items():
        if mode is None:
            continue
        files = sorted((EXP / f"runs/gq/kl/m2_{tag}").glob("*.npz"))
        rows = {}
        for f in files:
            d = np.load(f)
            if f"kl_{mode}" in d:
                k, pos = d[f"kl_{mode}"], d["position"]
                rows[f.stem] = [k.mean(), k[pos < 4096].mean(), k[pos >= 8192].mean(), 100 * d[f"agree_{mode}"].mean()]
        if rows:
            table[name] = rows
    rng = np.random.default_rng(20261231)
    for name, rows in table.items():
        ids = sorted(set(rows) & set(table["C0"])) if "C0" in table else sorted(rows)
        x = np.array([rows[i] for i in ids])
        entry = {"sequences": len(ids), "kl": x[:, 0].mean(), "kl_first_4096": x[:, 1].mean(), "kl_after_8192": x[:, 2].mean(), "top1_agreement": x[:, 3].mean()}
        if name != "C0" and "C0" in table:
            c = np.array([table["C0"][i] for i in ids])
            pick = rng.integers(0, len(ids), (10000, len(ids)))
            ratio = x[pick, 0].mean(1) / c[pick, 0].mean(1) - 1
            entry["kl_change_percent"] = [100 * (x[:, 0].mean() / c[:, 0].mean() - 1), *(100 * np.quantile(ratio, [0.025, 0.975]))]
        out[name] = {k: (round(float(v), 4) if not isinstance(v, (int, list)) else v if isinstance(v, int) else [round(float(t), 1) for t in v]) for k, v in entry.items()}
    return out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--set", default="construct", choices=["construct", "validation"])
    cli = cli.parse_args()
    report = {"state": state(cli.set), "kl": kl()}
    for name, e in report["kl"].items():
        print(f"KL {name:9s}", e)
    for name, bands in report["state"].items():
        e = bands["long"]
        f = lambda d: f"{d['value']:+.2f} [{d['low']:+.2f},{d['high']:+.2f}]"  # noqa: E731
        print(f"{name:9s} n{e['programs']} long | update accuracy BF16 {e['values']['bf16']['top1_update']:.1f} C0 {e['values']['c0']['top1_update']:.1f} new {e['values']['method']['top1_update']:.1f} | " +
              " | ".join(f"{k} {f(e['contrasts']['method - c0'][k])}" for k in SHOW))
    path = EXP / f"runs/gq/report/{cli.set}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
