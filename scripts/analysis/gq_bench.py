#!/usr/bin/env python3
"""A refit on one of the two further benchmarks, paired with C0 and BF16: gq_bench.py comp2025|gpqa [tag, default gqC]

Same definition as gq_aime.py: right = ended by itself within the budget and the last \\boxed answer is right (GPQA: its
option letter; comp2025: also a list of solutions in another order and expressions equal to 1e-9, both added before any
generation existed). Only whole shards that all three models have finished enter. CPU, seconds; needs the grading environment."""
import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import sympy
from sympy.parsing.latex import parse_latex

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / "scripts"))
from grade import grade_one, last_boxed  # noqa: E402

BUDGETS = (4096, 8192, 12288, 16384)
bench, tag = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "gqC"


def split(text):
    """Parts of a list of solutions, commas outside brackets; one part when the whole is a bracketed tuple."""
    parts, depth = [""], 0
    for c in text.replace("\\{", "").replace("\\}", ""):
        depth += (c in "([{") - (c in ")]}")
        if c == "," and not depth:
            parts.append("")
        else:
            parts[-1] += c
    return [p.strip() for p in parts]


def value(text):
    try:
        v = parse_latex(text.replace("\\dfrac", "\\frac").replace("\\left", "").replace("\\right", ""))
        v = v.subs({sympy.Symbol("e"): sympy.E, sympy.Symbol("pi"): sympy.pi, sympy.Symbol("i"): sympy.I})
        return None if v.free_symbols else complex(v.evalf(30))
    except Exception:  # noqa: BLE001 - not an expression
        return None


def same(pred, gold):
    if grade_one("\\boxed{%s}" % pred, gold)[1]:
        return True
    a, b = split(pred), split(gold)
    if len(b) > 1:                                               # a set of solutions: any order
        return len(a) == len(b) and any(all(same(x, y) for x, y in zip(a, p)) for p in itertools.permutations(b))
    x, y = value(pred), value(gold)
    return x is not None and y is not None and abs(x - y) <= 1e-9 * max(1, abs(y))


def right(row):
    if bench != "gpqa":
        box = last_boxed(row["output"])
        return box is not None and same(box, row["answer"])
    box = last_boxed(row["output"]) or ""
    letter = re.match(r"\s*(?:\\(?:text|textbf|mathrm|mathbf)\s*\{)?\s*\(?\s*([ABCD])(?![A-Za-z])", box)
    return bool(letter) and letter[1] == row["answer"]


def load(name):
    folder, rows = EXP / f"runs/gq/bench/{bench}_{name}{'' if name == 'bf16' else '_b16'}", {}      # _b16: scripts/bf16_run.py
    for path in folder.glob("traces*.jsonl"):
        for line in open(path):
            r = json.loads(line)
            rows[r["idx"]] = (r["n_tokens"], not r["hit_max_new_tokens"], right(r))
    return rows, {p.name.removeprefix("DONE.shard") for p in folder.glob("DONE.shard*")}


order = [json.loads(line)["idx"] for line in open(EXP / f"data/bench/{bench}.jsonl")]
data = {name: load(name) for name in (tag, "c0", "bf16")}
shards = sorted(set.intersection(*(d[1] for d in data.values())))
whole = [idx for k, idx in enumerate(order) if any(k % int(s.split("-")[1]) == int(s.split("-")[0]) for s in shards)]
report = {"bench": bench, "tag": tag, "shards": shards, "questions": len(whole), "of": len(order), "budgets": {}}
print(bench, {n: f"{len(d[0])} written, shards {sorted(d[1])}" for n, d in data.items()})
if not whole:
    sys.exit("no shard finished by all three models yet")
assert all(i in d[0] for d in data.values() for i in whole)
rng = np.random.default_rng(20270101)
pick = rng.integers(0, len(whole), (10000, len(whole)))
for b in BUDGETS:
    ok = {n: np.array([d[0][i][2] and d[0][i][1] and d[0][i][0] <= b for i in whole], bool) for n, d in data.items()}
    entry = {"right": {n: int(v.sum()) for n, v in ok.items()}, "ended": {n: sum(d[0][i][1] and d[0][i][0] <= b for i in whole) for n, d in data.items()}}
    for x, y in ((tag, "c0"), (tag, "bf16"), ("c0", "bf16")):
        only, lost = int((ok[x] & ~ok[y]).sum()), int((ok[y] & ~ok[x]).sum())
        n, d = only + lost, ok[x].astype(float) - ok[y]
        entry[f"{x} - {y}"] = {"questions": only - lost, "only_first": only, "only_second": lost,
                               "mcnemar_p": round(min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only, lost) + 1)) / 2**n), 4) if n else 1.0,
                               "points": round(100 * float(d.mean()), 1), "ci95": [round(100 * float(q), 1) for q in np.quantile(d[pick].mean(1), [0.025, 0.975])]}
    report["budgets"][b] = entry
    print(b, json.dumps(entry))
used = {n: np.array([min(d[0][i][0], BUDGETS[-1]) for i in whole], float) for n, d in data.items()}
report["tokens"] = {n: round(float(v.mean())) for n, v in used.items()}
for x in (tag, "c0"):
    d = used[x] - used["bf16"]
    report["tokens"][f"{x} - bf16"] = [round(float(d.mean())), *(round(float(q)) for q in np.quantile(d[pick].mean(1), [0.025, 0.975]))]
print("tokens up to 16,384:", report["tokens"])
(EXP / f"runs/gq/report/bench_{bench}_{tag}.json").write_text(json.dumps(report, indent=1))
