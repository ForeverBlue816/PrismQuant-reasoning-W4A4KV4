#!/usr/bin/env python3
"""Replays the stored M2 rounds against measured pass times (section 2 and step 2 of the instruction). CPU only.

  python scripts/fr_cost.py --c0 time_c0.json --bf16 time_bf16.json --lookup-us 10

Every round is priced at its own context (prompt + generated tokens) by linear interpolation of the measured medians at
batch 1: a single round at single_ms, a verified round at four_ms, plus the measured cost of the dictionary per round.
The first token comes from the prompt pass and is not priced. Result: decoding time step by step and with the draft."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "runs/fast_reasoning"
BUCKETS = (0, 4096, 8192, 16384, 40000)


def curve(path, name, batch=1):
    cells = sorted((c["context"], c[name]["median"]) for c in json.loads((OUT / "checks" / path).read_text())["cells"] if c["batch"] == batch)
    x, y = map(np.array, zip(*cells))

    def f(t):
        slope0, slope1 = (y[1] - y[0]) / (x[1] - x[0]), (y[-1] - y[-2]) / (x[-1] - x[-2])
        return np.where(t < x[0], y[0] + (t - x[0]) * slope0, np.where(t > x[-1], y[-1] + (t - x[-1]) * slope1, np.interp(t, x, y)))
    return f


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--c0", required=True)
    cli.add_argument("--bf16")
    cli.add_argument("--lookup-us", type=float, required=True)
    cli.add_argument("--name", default="cost")
    cli = cli.parse_args()
    res = {"inputs": vars(cli), "sets": {}}
    for task in ("m2_math500", "m2_aime120"):
        for side, path in (("c0", cli.c0), ("bf16", cli.bf16)):
            if not path:
                continue
            one, four = curve(path, "single_ms"), curve(path, "four_ms")
            z = np.load(OUT / "replay" / f"rounds_{task}_{side}.npz")
            r, info = z["rounds"], z["questions"]
            row = {int(q[0]): k for k, q in enumerate(info)}
            q = np.array([row[i] for i in r[:, 0]])
            r, q = r[r[:, 1] > 0], q[r[:, 1] > 0]                              # the first token belongs to the prompt pass
            start, hit, take = r[:, 1], r[:, 2] > 0, r[:, 3]
            ctx = info[q, 1] + start
            drafted = np.where(hit, four(ctx), one(ctx)) + cli.lookup_us / 1000
            stepped = sum(np.where(take >= j, one(ctx + j), 0.0) for j in range(4))
            n = len(info)
            a, b = np.bincount(q, stepped, n) / 1000, np.bincount(q, drafted, n) / 1000
            index = np.random.default_rng(1234).integers(0, n, (10000, n))
            boot = a[index].sum(1) / b[index].sum(1)
            by = {}
            for lo, hi in zip(BUCKETS, BUCKETS[1:]):
                m = (ctx >= lo) & (ctx < hi)
                if m.any():
                    by[f"{lo}-{hi}"] = {"speedup": round(float(stepped[m].sum() / drafted[m].sum()), 3), "rho": round(float(four(np.median(ctx[m])) / one(np.median(ctx[m]))), 3)}
            res["sets"][f"{task}_{side}"] = {
                "speedup": round(float(a.sum() / b.sum()), 3), "interval": [round(float(v), 3) for v in np.quantile(boot, [.025, .975])],
                "median_question_speedup": round(float(np.median(a / np.maximum(b, 1e-9))), 3),
                "step_seconds_per_question": round(float(a.mean()), 1), "draft_seconds_per_question": round(float(b.mean()), 1),
                "saved_verified_ms": round(float(((stepped - drafted)[hit]).mean()), 3), "by_context": by}
            print(task, side, json.dumps(res["sets"][f"{task}_{side}"]))
    (OUT / f"{cli.name}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
