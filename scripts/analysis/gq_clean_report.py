#!/usr/bin/env python3
"""Report of configs/gq/clean_generation.json. CPU, grading environment: gq_clean_report.py"""
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / "scripts"))
from gq_handoff import NAMES, measure  # noqa: E402

arms = {"bf16": measure("runs/gq/handoff/text_bf16_reader_bf16"), **{a: measure(f"runs/gq/clean_generation/{a}") for a in ("a4", "clean", "clean8", "now", "all", "layers")}}
arms = {k: v for k, v in arms.items() if v}
ids = sorted(set.intersection(*map(set, arms.values())))
x = {k: np.array([a[i] for i in ids]) for k, a in arms.items()}             # [question, measure]
pick = np.random.default_rng(20270102).integers(0, len(ids), (10000, len(ids)))
report = {"questions": len(ids), "rows": {k: len(v) for k, v in arms.items()}, "arms": {k: dict(zip(NAMES, np.nanmean(v, 0).round(3).tolist())) for k, v in x.items()}, "differences": {}, "share_of_a4_minus_all_removed_percent": {}}


def interval(values):
    return [round(float(q), 3) for q in np.nanquantile(values, [.025, .975])]


for a, b in (("a4", "bf16"), ("clean", "a4"), ("clean8", "a4"), ("now", "a4"), ("all", "a4"), ("layers", "a4"), ("clean8", "clean"), ("all", "bf16")):
    if a in x and b in x:
        d = x[a] - x[b]
        report["differences"][f"{a} - {b}"] = {n: [round(float(np.nanmean(d[:, j])), 3), *interval(np.nanmean(d[pick, j], 1))] for j, n in enumerate(NAMES)}
for a in ("clean", "clean8", "now", "layers"):
    if {a, "a4", "all"} <= set(x):
        top, bottom = x["a4"] - x[a], x["a4"] - x["all"]
        report["share_of_a4_minus_all_removed_percent"][a] = {n: [round(100 * float(np.nanmean(top[:, j]) / np.nanmean(bottom[:, j])), 1), *interval(100 * np.nanmean(top[pick, j], 1) / np.nanmean(bottom[pick, j], 1))] for j, n in enumerate(NAMES) if np.nanmean(bottom[:, j])}
(EXP / "runs/gq/report/clean_generation.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
