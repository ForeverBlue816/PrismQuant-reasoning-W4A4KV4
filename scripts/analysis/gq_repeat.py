#!/usr/bin/env python3
"""Repetition and doubt in the first part of the generations, the same number of tokens for every method: gq_repeat.py
Per question the shortest of the compared generations sets the number of words; budgets that do not depend on the
question are given too. AIME-120 (also refits, finished or cut at 16,384 tokens) and MATH-500. CPU, a minute."""
import gzip
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / "scripts/analysis"))
from gq_detour import DOUBT, SETS, load  # noqa: E402

WORD = re.compile(r"\w+|[^\w\s]")


def early(args):
    texts, budgets = args
    spans = {n: [m.span() for m in WORD.finditer(t)] for n, t in texts.items()}
    shortest = min(map(len, spans.values()))
    result = {}
    for label, count in [("same length", shortest)] + [(f"first {b}", b) for b in budgets]:
        if count > shortest or count < 200:
            continue
        for n, t in texts.items():
            w = [t[a:b] for a, b in spans[n][:count]]
            row = {}
            for size in (8, 16):
                seen, again = {}, 0
                far = 0
                for k in range(len(w) - size + 1):
                    g = tuple(w[k:k + size])
                    if g in seen:
                        again += 1
                        far += k - seen[g] > 1000
                    seen[g] = k
                row[f"repeated_{size}"] = 100 * again / (len(w) - size + 1)
                row[f"repeated_{size}_from_over_1000_words_back"] = 100 * far / (len(w) - size + 1)
            cut = t[:spans[n][count - 1][1]]
            row["doubt_per_1000_words"] = 1000 * len(DOUBT.findall(cut)) / count
            result[f"{label}|{n}"] = row
    return result


def main():
    rng, report = np.random.default_rng(20261231), {}
    runs = {s: {n: {i: r["output"] for i, r in load(f).items()} for n, f in v.items()} for s, v in SETS.items()}
    for tag in ("gqC", "gqD"):
        rows = {}
        for p in (EXP / f"runs/aime/m2_{tag}_16k").glob("traces*.jsonl"):
            for r in map(json.loads, open(p)):
                rows[r["idx"]] = r["output"]
        if len(rows) >= 30:
            runs[f"aime120 with {tag}"] = {**runs["aime120"], tag: rows}
    with Pool(4) as pool:
        for s, v in runs.items():
            ids = sorted(set.intersection(*(set(x) for x in v.values())))
            got = pool.map(early, [({n: x[i] for n, x in v.items()}, (2000, 4000, 8000)) for i in ids], chunksize=8)
            print("==", s, len(ids), "questions")
            for label in ("same length", "first 2000", "first 4000", "first 8000"):
                rows = [g for g in got if f"{label}|BF16" in g]
                if len(rows) < 20:
                    continue
                for key in rows[0]["same length|BF16"]:
                    x = {n: np.array([g[f"{label}|{n}"][key] for g in rows]) for n in v}
                    pick = rng.integers(0, len(rows), (10000, len(rows)))
                    entry = {"n": len(rows), **{n: round(float(a.mean()), 2) for n, a in x.items()}}
                    for a, b in (("C0", "BF16"), *(((t, "BF16") for t in v if t not in ("C0", "BF16"))), *(((t, "C0") for t in v if t not in ("C0", "BF16")))):
                        d = x[a] - x[b]
                        entry[f"{a}-{b}"] = [round(float(q), 2) for q in (d.mean(), *np.quantile(d[pick].mean(1), [.025, .975]))]
                    report.setdefault(s, {}).setdefault(label, {})[key] = entry
                    if "16" not in key:
                        print(f"  {label:12s} {key:40s}", entry)
    (EXP / "runs/gq/report/repetition.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
