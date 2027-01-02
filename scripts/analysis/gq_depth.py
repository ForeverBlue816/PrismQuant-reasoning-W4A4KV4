#!/usr/bin/env python3
"""Questions of configs/gq/depth.json. CPU, seconds.

gq_depth.py choose   order of the layers from the single-layer passes (first six sequences) -> configs/gq/depth_choice.json;
                     exit 75 while they are not complete
gq_depth.py report   the order, the noise of the layers and the passes on the other ten sequences -> runs/gq/report/depth_m2_gqC.json"""
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
ROOT, SCAN, TEST = EXP / "runs/gq/second_look/m2_gqC", EXP / "runs/gq/depth/m2_gqC_each", EXP / "runs/gq/depth/m2_gqC_sets"
CHOICE = EXP / "configs/gq/depth_choice.json"


def read(folder):
    """One dict per sequence of the folder, with the passes none, bf16, all of the first run."""
    return [{k: v for g in (ROOT / f"base_{f.name}", ROOT / f.name, f) for k, v in np.load(g).items()} for f in sorted(folder.glob("*.npz")) if not f.name.startswith("base_")]


left = lambda d: (d["copy_target"] >= 0) & (d["copy_target"] != d["wrote"])  # noqa: E731
MEASURE = {"kl": lambda d, n: d[f"kl_{n}"].mean(), "copying": lambda d, n: d[f"copy8_{n}"][left(d)].mean(), "entropy": lambda d, n: d[f"entropy_{n}"].mean()}


def recovered(data, name, what="kl", draws=10000):
    """Share of the difference none - all that the pass removes: percent, 95% interval over sequences."""
    m = MEASURE[what]
    top, bottom = (np.array([m(d, "none") - m(d, x) for d in data]) for x in (name, "all"))
    pick = np.random.default_rng(20270102).integers(0, len(data), (draws, len(data)))
    return [round(100 * float(x), 1) for x in (top.mean() / bottom.mean(), *np.quantile(top[pick].mean(1) / bottom[pick].mean(1), [.025, .975]))]


def scan():
    data = read(SCAN)
    layers = sorted((int(k[10:]) for k in data[0] if k.startswith("kl_layers:")))
    return data, {i: recovered(data, f"layers:{i}") for i in layers}


if sys.argv[1] == "choose":
    if CHOICE.exists():
        sys.exit(0)
    if not (SCAN / "DONE").exists():
        sys.exit(75)
    data, single = scan()
    order = sorted(single, key=lambda i: -single[i][0])
    CHOICE.write_text(json.dumps({"from": str(SCAN.relative_to(EXP)), "sequences": len(data), "order": order, "recovered_percent": {i: single[i][0] for i in order}}, indent=1))
    print(order)
    sys.exit(0)
data, single = scan()
noise = [json.loads(f.read_text()) for f in sorted(SCAN.glob("noise.*.json"))]
parts = ("q", "o", "gate", "down")                                           # k and v read the input of q, up that of gate
report = {"single_layers": {i: {"recovered_percent": single[i], "relative_a4_error_percent": {p: round(100 * float(np.mean([n[f"{i}.{p}"] for n in noise])), 3) for p in parts} if noise else None} for i in single},
          "sum_of_single_layers_percent": round(sum(v[0] for v in single.values()), 1)}
if noise:
    from scipy.stats import spearmanr
    report["rank_correlation_of_recovery_and_noise"] = {p: round(float(spearmanr([single[i][0] for i in single], [np.mean([n[f"{i}.{p}"] for n in noise]) for i in single])[0]), 2) for p in parts}
if (TEST / "DONE").exists():
    data = read(TEST)
    report["sequences_of_the_sets"] = len(data)
    report["sets"] = {k[3:]: {w: recovered(data, k[3:], w) for w in MEASURE} for k in data[0] if k.startswith("kl_") and k[3:] not in ("none", "all", "float") and k[3:].startswith(("top", "low", "layers", "g32"))}
    good = [k for k in (3, 6, 9, 12) if report["sets"].get(f"top{k}", {"kl": [0]})["kl"][0] >= 60]
    report["for_generation"] = f"top{good[0]}" if good else "layers:12-23"
(EXP / "runs/gq/report/depth_m2_gqC.json").write_text(json.dumps(report, indent=1))
for k, v in report.items():
    print(k, json.dumps(v)) if not isinstance(v, dict) else [print(k, i, json.dumps(x)) for i, x in v.items()]
