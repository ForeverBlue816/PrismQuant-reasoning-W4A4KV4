#!/usr/bin/env python3
"""A refit on one of the two further benchmarks, paired with C0 and BF16: gq_bench.py comp2025|gpqa [tag, default gqC]

Same definition as gq_aime.py: right = ended by itself within the budget and the last \\boxed answer is right (GPQA: its
option letter). Only whole shards that all three models have finished enter. CPU, seconds; needs the grading environment."""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / "scripts"))
from grade import grade_one, last_boxed  # noqa: E402

BUDGETS = (4096, 8192, 12288, 16384)
bench, tag = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "gqC"


def right(row):
    if bench != "gpqa":
        return bool(grade_one(row["output"], row["answer"])[1])
    box = last_boxed(row["output"]) or ""
    letter = re.match(r"\s*(?:\\(?:text|textbf|mathrm|mathbf)\s*\{)?\s*\(?\s*([ABCD])(?![A-Za-z])", box)
    return bool(letter) and letter[1] == row["answer"]


def load(name):
    folder, rows = EXP / f"runs/gq/bench/{bench}_{name}", {}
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
