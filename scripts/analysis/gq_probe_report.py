#!/usr/bin/env python3
"""Tables of scripts/gq_probe.py: change of copying, doubt and paragraph ends against BF16 on the same text, by path.
Mean over positions inside a sequence, then bootstrap over the 16 sequences. gq_probe_report.py (CPU, seconds)"""
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
SOURCES = (("m2_c0_w4", {"c0": "C0", "w4only": "W4 only", "c0fit": "C0 + fitted range"}), ("m2_c0_wf", {"allfloat": "rotations only", "a4only": "A4 only", "kv4only": "KV4 only"}),
           ("m2_gqC_w4", {"c0": "gqC", "w4only": "gqC, W4 only", "c0fit": "gqC + fitted range"}))
rng = np.random.default_rng(20261231)
table = {}


def rows(d, name, c):
    """Percent points against BF16 for one sequence."""
    g = lambda k: d[f"{k}_{c}"] - d[f"{k}_bf16"]                       # noqa: E731
    m8, m4 = d["copy8"] >= 0, d["copy4"] >= 0
    took = m8 & (d["copy8"] == d["wrote"])
    far, start = m8 & (d["distance8"] > 1000), d["starts"]
    late = d["position"] >= 8192
    pick = {"copy after 8 equal tokens": ("sampler_copy8", m8), "  BF16 went on copying": ("sampler_copy8", took), "  BF16 left the copy": ("sampler_copy8", m8 & ~took),
            "  from over 1,000 tokens back": ("sampler_copy8", far), "  from over 1,000 back, BF16 left": ("sampler_copy8", far & ~took), "  position over 8,192, BF16 left": ("sampler_copy8", late & m8 & ~took),
            "copy after 4 equal tokens": ("sampler_copy4", m4), "  4 tokens, BF16 left the copy": ("sampler_copy4", m4 & (d["copy4"] != d["wrote"])),
            "doubt at a paragraph start": ("sampler_doubt", start), "paragraph end, all positions": ("sampler_break", np.ones(len(start), bool))}
    out = {k: 100 * float(g(v)[w].mean()) if w.any() else np.nan for k, (v, w) in pick.items()}
    out["entropy (nats x 100)"] = 100 * float(g("entropy").mean())
    out["token BF16 wrote"] = 100 * float(g("sampler_own").mean())
    base = {k: 100 * float(d[f"{v}_bf16"][w].mean()) if w.any() else np.nan for k, (v, w) in pick.items()}
    base["entropy (nats x 100)"], base["token BF16 wrote"] = 100 * float(d["entropy_bf16"].mean()), 100 * float(d["sampler_own_bf16"].mean())
    return out, base


for folder, passes in SOURCES:
    files = sorted((EXP / f"runs/gq/probe/{folder}").glob("*.npz"))
    data = [dict(np.load(f)) for f in files]
    for c, label in passes.items():
        got = [rows(d, folder, c) for d in data]
        for k in got[0][0]:
            x = np.array([g[0][k] for g in got])
            b = np.array([g[1][k] for g in got])
            draws = np.nanmean(x[rng.integers(0, len(x), (10000, len(x)))], 1)
            table.setdefault(k, {"BF16": round(float(np.nanmean(b)), 3)})[label] = [round(float(v), 3) for v in (np.nanmean(x), *np.quantile(draws, [.025, .975]))]
print("sequences", len(files))
for k, v in table.items():
    print(k, "| BF16", v["BF16"])
    print("    " + " | ".join(f"{n} {e[0]:+.2f} [{e[1]:+.2f},{e[2]:+.2f}]" for n, e in v.items() if n != "BF16"))
(EXP / "runs/gq/report/probe.json").write_text(json.dumps({"sequences": len(files), "percent_points_against_bf16": table}, indent=1))
