#!/usr/bin/env python3
"""Tables of scripts/gq_second_look.py for the questions of configs/gq/second_look.json. CPU, seconds: gq_second_look.py <folder name>
With further folders (gq_second_look.py m2_gqC runs/gq/clean_memory/m2_gqC_wb ...): their passes are added, the predictions of
configs/gq/clean_memory.json are checked, and the report is runs/gq/report/clean_memory_<folder name>.json."""
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
folder = EXP / "runs/gq/second_look" / sys.argv[1]
more = [EXP / x for x in sys.argv[2:]]
files = sorted(f for f in folder.glob("*.npz") if not f.name.startswith("base_") and all((m / f.name).exists() for m in more))
data = [{k: v for g in (folder / f"base_{f.name}", f, *(m / f.name for m in more)) for k, v in np.load(g).items()} for f in files]
rng = np.random.default_rng(20270102)
pick = rng.integers(0, len(data), (10000, len(data)))


def ci(values):
    return [round(float(x), 3) for x in np.quantile(values, [.025, .975])]


def ratio(top, bottom):
    """Ratio of the means over sequences, percent."""
    top, bottom = np.array(top), np.array(bottom)
    return [round(100 * float(top.mean() / bottom.mean()), 1), *(round(100 * x, 1) for x in ci(top[pick].mean(1) / bottom[pick].mean(1)))]


def recovered(name, where=lambda d: slice(None)):
    """Share of the recoverable KL that the pass `name` recovers on the positions `where`."""
    m = lambda d, n: d[f"kl_{n}"][where(d)].mean()                       # noqa: E731
    return ratio([m(d, "none") - m(d, name) for d in data], [m(d, "none") - m(d, "all") for d in data])


left = lambda d: (d["copy_target"] >= 0) & (d["copy_target"] != d["wrote"])  # noqa: E731  BF16 left the copy
passes = [k[3:] for k in data[0] if k.startswith("kl_") and k != "kl_none"]
report = {"folder": sys.argv[1], "sequences": len(data), "positions": int(sum(len(d["kl_none"]) for d in data)), "passes": {}}
for n in ["none", *passes]:
    extra = {k: np.array([d[f"{k}_{n}"].mean() - d[f"{k}_bf16"].mean() for d in data]) for k in ("entropy", "own")}
    copy = np.array([d[f"copy8_{n}"][left(d)].mean() - d["copy8_bf16"][left(d)].mean() for d in data])
    chosen = [d[f"chosen_{n}"].mean() for d in data] if f"chosen_{n}" in data[0] else None
    report["passes"][n] = {"kl": round(float(np.mean([d[f"kl_{n}"].mean() for d in data])), 4), "top1": round(100 * float(np.mean([d[f"agree_{n}"].mean() for d in data])), 2),
                           "chosen_percent": None if chosen is None else round(100 * float(np.mean(chosen)), 1), "recovered_percent": None if n == "none" else recovered(n),
                           "extra_copying_points": [round(100 * float(copy.mean()), 2), *(round(100 * x, 2) for x in ci(copy[pick].mean(1)))],
                           "extra_entropy": [round(float(extra["entropy"].mean()), 4), *ci(extra["entropy"][pick].mean(1))], "written_token_points": round(100 * float(extra["own"].mean()), 2)}
if {"rand10", "rand90"} <= set(passes):
    now, before = (lambda d: d["chosen_rand10"]), (lambda d: ~d["chosen_rand90"])
    report["H1"] = {"present precise, memory noisy": recovered("rand10", now), "present noisy, memory precise": recovered("rand90", before), "both mostly precise": recovered("rand90", lambda d: d["chosen_rand90"]),
                    "both mostly noisy": recovered("rand10", lambda d: ~d["chosen_rand10"])}
if "self20" in passes:
    report["H2"] = {n: {"recovered": recovered(n), "passes_per_token": round(1 + (2 if n.startswith("self") else 1) * report["passes"][n]["chosen_percent"] / 100, 2)} for n in passes if n[:4] in ("self", "prev", "type", "rand")}
    gap = lambda n: [d[f"copy8_{n}"][left(d)].mean() - d["copy8_bf16"][left(d)].mean() for d in data]  # noqa: E731
    report["H3"] = {n: ratio(gap(n), gap("none")) for n in passes}       # share of the extra copying that is left
if "sign" in passes:
    report["H4"] = {"kl": ratio([d["kl_sign"].mean() for d in data], [d["kl_none"].mean() for d in data]), "copying": ratio(gap("sign"), gap("none")),
                    "entropy": ratio([(d["entropy_sign"] - d["entropy_bf16"]).mean() for d in data], [(d["entropy_none"] - d["entropy_bf16"]).mean() for d in data])}
if more:                                                                 # predictions of configs/gq/clean_memory.json
    share = {n: report["passes"][n]["recovered_percent"] for n in passes}
    gap = lambda n: np.array([d[f"copy8_{n}"][left(d)].mean() - d["copy8_bf16"][left(d)].mean() for d in data])  # noqa: E731
    removed = {n: ratio(gap("none") - gap(n), gap("none") - gap("all")) for n in passes if n.startswith(("wb", "site", "layers"))}
    thirds = [n for n in passes if n.startswith("layers:")]
    report["clean_memory"] = {"recovered_percent": {n: share[n] for n in removed}, "share_of_removable_copying_percent": removed,
                              "entropy_recovered_percent": {n: ratio([(d["entropy_none"] - d[f"entropy_{n}"]).mean() for d in data], [(d["entropy_none"] - d["entropy_all"]).mean() for d in data]) for n in removed},
                              "P1": share["wb32"][0] >= 55 and share["wb128"][0] >= 45 if "wb32" in share else None, "P2": removed["wb32"][0] >= 50 if "wb32" in share else None,
                              "P3": share["site:kv"][0] < 25 if "site:kv" in share else None, "P4": share[thirds[0]][0] > share[thirds[-1]][0] if thirds else None,
                              "P5": share["wb32+self20"][0] >= 80 if "wb32+self20" in share else None}
e = np.concatenate([d["entropy_none"] for d in data])                    # where the damage sits, and the threshold of a rule
k = np.concatenate([d["kl_none"] for d in data])
order = np.argsort(-e)
report["damage_by_entropy"] = {f"{p}%": {"share_of_kl": round(100 * float(k[order[:len(e) * p // 100]].sum() / k.sum()), 1), "entropy_at_least": round(float(e[order[len(e) * p // 100 - 1]]), 3)} for p in (5, 10, 20, 30, 40)}
(EXP / f"runs/gq/report/{'clean_memory' if more else 'second_look'}_{sys.argv[1]}.json").write_text(json.dumps(report, indent=1))
for n, v in report["passes"].items():
    print(n, json.dumps(v))
for h in ("H1", "H2", "H3", "H4", "damage_by_entropy", "clean_memory"):
    print(h, json.dumps(report.get(h)))
