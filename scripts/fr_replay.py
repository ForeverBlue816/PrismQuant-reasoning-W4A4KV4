#!/usr/bin/env python3
"""CPU replay of the self-copy draft on stored outputs (docs/2026-12-31/START_HERE.md, sections 1 and 2).

The rule: the last 4 to 12 generated tokens are looked up in the generated text of the same question (longest suffix
first, then the most recent; a start position j needs j <= i - 7); the 3 tokens that followed are the draft; the model
verifies them. Native token ids of the stored traces only, nothing is retokenized.

  python scripts/fr_replay.py            writes runs/fast_reasoning/replay/{replay.json,rounds_<set>_<side>.npz}

A round is stored as (question, start i, matched suffix length or 0, accepted draft tokens). The rule is causal, so the
rounds of a prefix of length n are exactly the stored rounds with start < n (checked against the reference function).
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "runs/fast_reasoning/replay"
SETS = {
    "m2_math500": {"bf16": ["runs/e1/m2_bf16", "runs/phase1/m2_bf16_math500_rest"],
                   "c0": ["runs/e1/m2_prismquant_c0", "runs/phase1/m2_prismquant_c0_math500_rest"], "n": 500},
    "m2_aime120": {"bf16": ["runs/aime/m2_bf16"], "c0": ["runs/aime/m2_prismquant_c0"], "n": 120},
    "m3_math500": {"bf16": ["runs/phase1/m3_bf16_math500"], "c0": ["runs/phase1/m3_prismquant_c0_math500"], "n": 500},
}
EDGES = (0, 4096, 8192, 16384, 32769)
SEED, RESAMPLES = 1234, 10000


def reference(x, k=3):
    """The function of the instruction, verbatim logic: single rounds, verified rounds, extra tokens."""
    assert k == 3
    pos = defaultdict(list)
    i = s = v = a = 0
    while i < len(x):
        j = None
        if i >= 4:
            for h in range(min(i, 12), 3, -1):
                l = pos[tuple(x[i - h:i])]
                if l:
                    j = l[-1]
                    break
        if j is None:
            s += 1
            take = 0
        else:
            v += 1
            take = 0
            while take < k and i + take + 1 < len(x) and x[i + take] == x[j + take]:
                take += 1
        a += take
        for t in range(i + 1, i + take + 2):
            z = t - 7
            for h in range(4, min(z, 12) + 1):
                pos[tuple(x[z - h:z])].append(z)
        i += take + 1
    assert s + v + a == len(x)
    return s, v, a


def rounds(x, longest=12, k=3):
    """Same rule, one entry per round. longest=4 is the control: most recent match of the last four tokens."""
    n, last, out, i = len(x), {}, [], 0
    while i < n:
        j = h_hit = None
        for h in range(min(i, longest), 3, -1):
            j = last.get(tuple(x[i - h:i]))
            if j is not None:
                h_hit = h
                break
        take = 0
        if j is not None:
            while take < k and i + take + 1 < n and x[i + take] == x[j + take]:
                take += 1
        out.append((i, h_hit or 0, take))
        for z in range(max(i - 6, 0), i + take - 5):
            for h in range(4, min(z, longest) + 1):
                last[tuple(x[z - h:z])] = z
        i += take + 1
    return out


def load(folders):
    rows = {}
    for folder in folders:
        graded = {r["idx"]: r for r in map(json.loads, gzip.open(EXP / folder / "graded_traces.jsonl.gz", "rt"))}
        seen = {}
        for path in sorted((EXP / folder).glob("traces*.jsonl")):
            for r in map(json.loads, open(path)):
                assert r["idx"] not in seen, (folder, r["idx"], "twice")
                seen[r["idx"]] = r
        assert set(seen) == set(graded), folder
        for idx, r in seen.items():
            g = graded[idx]
            assert idx not in rows and g["problem"] == r["problem"] and g["n_tokens"] == r["n_tokens"] == len(r["output_ids"])
            rows[idx] = {"ids": r["output_ids"], "problem": r["problem"], "prompt": r["n_prompt_tokens"],
                         "correct": bool(g["correct"]), "cut": bool(r["hit_max_new_tokens"])}
    return rows


def work(job):
    ids, longest = job
    return np.array(rounds(ids, longest), dtype=np.int32)


def ratio_ci(num, den, rng_index):
    """Ratio of sums with a bootstrap over questions."""
    b = num[rng_index].sum(1) / den[rng_index].sum(1)
    return b


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=10)
    cli = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"rule": "suffix 4..12, longest then most recent, j <= i - 7, 3 draft tokens", "seed": SEED, "resamples": RESAMPLES, "sets": {}}
    with ProcessPoolExecutor(cli.workers) as pool:
        for name, spec in SETS.items():
            sides = {s: load(spec[s]) for s in ("bf16", "c0")}
            ids = sorted(sides["c0"])
            assert ids == sorted(sides["bf16"]) and len(ids) == spec["n"]
            assert all(sides["c0"][i]["problem"] == sides["bf16"][i]["problem"] for i in ids)
            res, R = {}, {}
            for side, rows in sides.items():
                for longest in (12, 4):
                    R[side, longest] = dict(zip(ids, pool.map(work, [(rows[i]["ids"], longest) for i in ids], chunksize=4)))
                flat = np.concatenate([np.c_[np.full(len(R[side, 12][i]), i), R[side, 12][i]] for i in ids]).astype(np.int32)
                np.savez_compressed(OUT / f"rounds_{name}_{side}.npz", rounds=flat,
                                    questions=np.array([[i, rows[i]["prompt"], len(rows[i]["ids"]), rows[i]["correct"], rows[i]["cut"]] for i in ids]))
            check = ids[:: max(len(ids) // 6, 1)][:6]                      # causal rounds against the function of the instruction
            for i in check:
                x = sides["c0"][i]["ids"]
                for n in (len(x), len(x) // 2):
                    r = R["c0", 12][i]
                    r = r[r[:, 0] < n]
                    assert reference(x[:n]) == (int((r[:, 1] == 0).sum()), int((r[:, 1] > 0).sum()), n - len(r)), (name, i, n)
            N = {s: np.array([len(sides[s][i]["ids"]) for i in ids]) for s in sides}
            ok = {s: np.array([sides[s][i]["correct"] for i in ids]) for s in sides}
            cut = {s: np.array([sides[s][i]["cut"] for i in ids]) for s in sides}
            short = np.minimum(N["bf16"], N["c0"])
            index = np.random.default_rng(SEED).integers(0, len(ids), (RESAMPLES, len(ids)))

            def saved(side, longest, low, high):
                """Tokens and saved rounds of each question between generated positions low and high (arrays)."""
                r = [R[side, longest][i] for i in ids]
                started = np.array([((q[:, 0] >= l) & (q[:, 0] < h)).sum() for q, l, h in zip(r, low, high)])
                return np.maximum(high - low, 0), np.maximum(high - low, 0) - started

            def equal(low, high, keep, longest=12):
                keep = np.asarray(keep) & (high > low)
                n, c = saved("c0", longest, low, high)
                _, b = saved("bf16", longest, low, high)
                idx = np.flatnonzero(keep)
                if len(idx) < 5:
                    return {"questions": int(len(idx))}
                boot = idx[np.random.default_rng(SEED).integers(0, len(idx), (RESAMPLES, len(idx)))] if len(idx) < len(ids) else index
                d = 100 * (c[boot].sum(1) - b[boot].sum(1)) / n[boot].sum(1)
                per = 100 * (c - b)[idx] / n[idx]
                return {"questions": int(len(idx)), "tokens": int(n[idx].sum()), "c0": round(100 * c[idx].sum() / n[idx].sum(), 2),
                        "bf16": round(100 * b[idx].sum() / n[idx].sum(), 2),
                        "difference": [round(float(q), 2) for q in (100 * (c - b)[idx].sum() / n[idx].sum(), *np.quantile(d, [.025, .975]))],
                        "median_question_difference": round(float(np.median(per)), 2),
                        "questions_c0_higher": int((per > 0).sum())}
            zero, every = np.zeros(len(ids), int), np.ones(len(ids), bool)
            both = ok["bf16"] & ok["c0"]
            E = {"all": equal(zero, short, every), "both_correct": equal(zero, short, both),
                 "neither_cut": equal(zero, short, ~cut["bf16"] & ~cut["c0"]), "fixed_four_tokens": equal(zero, short, every, 4)}
            for a, b in zip(EDGES, EDGES[1:]):
                E[f"positions {a}-{b - (b == 32769)}"] = equal(np.minimum(a, short), np.minimum(b, short), every)
            n, c = saved("c0", 12, zero, short)
            _, b = saved("bf16", 12, zero, short)
            order = np.argsort(-(c - b))
            keep = every.copy()
            keep[order[: max(len(ids) // 20, 1)]] = False
            E["without_the_5%_of_questions_that_contribute_most"] = equal(zero, short, keep)
            res["equal_length"] = E
            res["full_length"] = {}
            for side in sides:
                r = np.concatenate([R[side, 12][i] for i in ids])
                S, V, A = int((r[:, 1] == 0).sum()), int((r[:, 1] > 0).sum()), int(r[:, 2].sum())
                assert S + V + A == N[side].sum()
                res["full_length"][side] = {
                    "S": S, "V": V, "A": A, "tokens": S + V + A, "accepted_0_1_2_3": np.bincount(r[r[:, 1] > 0, 2], minlength=4).tolist(),
                    "break_even_rho": round(1 + A / V, 3), "rho_for_1.10": round(((S + V + A) / 1.1 - S) / V, 3),
                    "gain_at_rho_1": round((S + V + A) / (S + V), 3), "correct": int(ok[side].sum()), "cut": int(cut[side].sum()),
                    "mean_tokens": round(float(N[side].mean()), 1), "mean_rounds": round((S + V) / len(ids), 1)}
            rc = np.array([len(R["c0", 12][i]) for i in ids])
            rb = np.array([len(R["bf16", 12][i]) for i in ids])
            for label, m in (("all", every), ("both_correct", both)):
                res["full_length"][f"c0_minus_bf16_{label}"] = {"questions": int(m.sum()), "tokens": round(float((N["c0"] - N["bf16"])[m].mean()), 1),
                                                                "rounds": round(float((rc - rb)[m].mean()), 1)}
            report["sets"][name] = res
            print(name, json.dumps(res, indent=1), flush=True)
    (OUT / "replay.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
