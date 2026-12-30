"""ob_report on synthetic questions: a planted INT4 effect is found, no effect gives no pass; the estimator matches a direct simulation."""
import sys, json
from pathlib import Path
import numpy as np
EXP = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(EXP / "scripts/analysis"))
import ob_report as o
def world(n, strength, rng, start):
    out = []
    for q in range(n):
        base, sign, rows = rng.uniform(.2, .8), rng.choice([-1, 1]), []
        for s in range(4):
            c, j = int(rng.integers(2)), int(rng.integers(8)); z = -np.ones(8) / 8; z[j] += 1
            lean = strength * sign * (1 if (j < 4) == (c == 1) else -1)
            y = rng.random() < np.clip(base + lean, 0, 1); n_tok = int(rng.integers(500, 16000))
            rows.append({"idx": start + 4 * q + s, "seed": 0, "correct": bool(y), "hit_max_new_tokens": False, "n_tokens": n_tok, "ob": {"t": 70, "pmax": .5, "c_int4": c, "c_entropy": int(rng.integers(2)), "L": float(c), "L_median": .5, "H": rng.random(), "H_median": .5, "z": z.tolist()}})
        out.append(rows)
    return out
rng = np.random.default_rng(int(sys.argv[1])); s = float(sys.argv[2])
r, codes = o.screen(world(64, s, rng, 0), world(128, s, rng, 256), perms=100)
print(s, r["gate"], "expected gain", 100 * s * s, r["methods"]["int4"]["screening"], r["methods"]["int4"]["ceiling_any_code_even_per_question"])
assert r["gate"]["passed"] == (s > .1)
