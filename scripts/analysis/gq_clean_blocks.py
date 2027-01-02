#!/usr/bin/env python3
"""Clean memory by block size (configs/gq/clean_memory_2.json) on the sequences that have every pass. CPU, seconds."""
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
ROOT, FOLDERS = EXP / "runs/gq/second_look/m2_gqC", [EXP / "runs/gq/clean_memory" / x for x in ("m2_gqC_wb", "m2_gqC_fine_0", "m2_gqC_fine_1")]
names = sorted({f.name for folder in FOLDERS[1:] for f in folder.glob("*.npz") if not f.name.startswith("base_")})
data = [{k: v for g in (ROOT / f"base_{n}", ROOT / n, *(folder / n for folder in FOLDERS if (folder / n).exists())) for k, v in np.load(g).items()} for n in names]
left = lambda d: (d["copy_target"] >= 0) & (d["copy_target"] != d["wrote"])  # noqa: E731
MEASURE = {"kl": lambda d, n: d[f"kl_{n}"].mean(), "copying": lambda d, n: d[f"copy8_{n}"][left(d)].mean(), "entropy": lambda d, n: d[f"entropy_{n}"].mean()}
pick = np.random.default_rng(20270102).integers(0, len(data), (10000, len(data)))
report = {"sequences": len(data), "share_of_none_minus_all_removed_percent": {}}
for name in sorted((k[3:] for k in data[0] if k.startswith("kl_wb")), key=lambda n: (int(n[2:].split("+")[0]), n)):
    row = {}
    for what, m in MEASURE.items():
        top, bottom = (np.array([m(d, "none") - m(d, x) for d in data]) for x in (name, "all"))
        row[what] = [round(100 * float(x), 1) for x in (top.mean() / bottom.mean(), *np.quantile(top[pick].mean(1) / bottom[pick].mean(1), [.025, .975]))]
    size = int(name[2:].split("+")[0])
    row["weight_reads_per_token"] = round(1 + 2 / size, 3)
    report["share_of_none_minus_all_removed_percent"][name] = row
    print(name, json.dumps(row))
(EXP / "runs/gq/report/clean_blocks_m2_gqC.json").write_text(json.dumps(report, indent=1))
