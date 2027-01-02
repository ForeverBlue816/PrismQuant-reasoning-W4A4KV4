"""Exit 0 when the smoke run of scripts/gq_second_look.py is sound: no token chosen equals A4 everywhere, all tokens chosen lies
between that and A4 off. 75: not there yet, 2: wrong."""
import sys
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parents[1] / "runs/gq/second_look/smoke_gqC"
if not (folder / "DONE").exists():
    sys.exit(75)
base = dict(np.load(next(folder.glob("base_*.npz"))))
d = dict(np.load(next(f for f in folder.glob("*.npz") if not f.name.startswith("base_"))))
kl = {n: float(d[f"kl_{n}"].mean()) for n in ("noop", "all", "float")}
same = bool(np.array_equal(d["kl_noop"], base["kl_none"]))
close = abs(kl["noop"] / base["kl_none"].mean() - 1) < 0.05
print("none", round(float(base["kl_none"].mean()), 4), {k: round(v, 4) for k, v in kl.items()}, "bitwise equal" if same else "not bitwise equal")
sys.exit(0 if close and kl["all"] < 0.8 * kl["noop"] and abs(kl["all"] - kl["float"]) < 0.3 * kl["noop"] else 2)
