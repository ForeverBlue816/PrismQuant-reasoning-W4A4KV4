#!/usr/bin/env python3
"""AIME-120 of a refit within 16,384 tokens, paired with C0 and BF16: gq_aime.py runs/aime/m2_gqD_16k

A question counts when the generation ended by itself within the budget and its last \\boxed answer is right, the
definition of the counts 38 (C0) and 54 (BF16); an answer already written in a generation cut at the limit does not
count. Only whole shards enter (the questions of a running batch arrive shortest first). Exact McNemar test and a
bootstrap over questions. CPU, seconds; needs the grading environment (GRADER_PYTHON of slurm/driver.py).
With a second folder (configs/gq/aime_32k.json) its rows replace the generations cut in the first, budgets go on to 32,768."""
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / "scripts"))
from grade import grade_one  # noqa: E402

BUDGETS = (8192, 12288, 16384)
run = EXP / sys.argv[1]
shards = [p.name.removeprefix("DONE.shard") for p in sorted(run.glob("DONE.shard*"))]
order = [json.loads(line)["idx"] for line in open(EXP / "data/aime120.jsonl")]
rows = {}
for path in run.glob("traces*.jsonl"):
    for line in open(path):
        r = json.loads(line)
        rows[r["idx"]] = (r["n_tokens"], not r["hit_max_new_tokens"], grade_one(r["output"], r["answer"])[1])
if len(sys.argv) > 2:
    BUDGETS += (20480, 24576, 28672, 32768)
    longer = {r["idx"]: (r["n_tokens"], not r["hit_max_new_tokens"], grade_one(r["output"], r["answer"])[1]) for p in (EXP / sys.argv[2]).glob("traces*.jsonl") for r in map(json.loads, open(p))}
    missing = {i for i, v in rows.items() if not v[1]} - set(longer)
    if missing:
        sys.exit(f"{len(missing)} generations are not finished")
    rows.update(longer)
whole = [idx for k, idx in enumerate(order) if any(k % int(s.split("-")[1]) == int(s.split("-")[0]) for s in shards)]
assert all(i in rows for i in whole) and len(set(order)) == 120
other = {name: {r["idx"]: (r["n_tokens"], not r["hit_max_new_tokens"], bool(r["correct"]))
                for r in map(json.loads, gzip.open(EXP / f"runs/aime/{folder}/graded_traces.jsonl.gz", "rt"))}
         for name, folder in (("C0", "m2_prismquant_c0"), ("BF16", "m2_bf16"))}
rng = np.random.default_rng(20261231)
report = {"run": sys.argv[1], "shards": shards, "questions": len(whole), "budgets": {}}
for b in BUDGETS:
    ok = {name: np.array([t[i][2] and t[i][1] and t[i][0] <= b for i in whole], bool) for name, t in {"new": rows, **other}.items()}
    entry = {"correct": {n: int(v.sum()) for n, v in ok.items()},
             "ended": {n: sum(t[i][1] and t[i][0] <= b for i in whole) for n, t in {"new": rows, **other}.items()}}
    for name in ("C0", "BF16"):
        only, lost = int((ok["new"] & ~ok[name]).sum()), int((ok[name] & ~ok["new"]).sum())
        n = only + lost
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only, lost) + 1)) / 2**n) if n else 1.0
        d = ok["new"].astype(float) - ok[name]
        draws = d[rng.integers(0, len(d), (10000, len(d)))].mean(1) if len(d) else np.zeros(1)
        entry[f"new - {name}"] = {"questions": only - lost, "only_new": only, "only_other": lost, "mcnemar_p": round(p, 4),
                                  "points": round(100 * float(d.mean()), 1) if len(d) else None, "ci95": [round(100 * float(x), 1) for x in np.quantile(draws, [0.025, 0.975])]}
    report["budgets"][b] = entry
    print(b, json.dumps(entry))
if len(sys.argv) > 2:
    report["at_32768"] = {}
    for name, t in {"new": rows, **other}.items():
        both = [i for i in whole if t[i][1] and t[i][2] and other["BF16"][i][1] and other["BF16"][i][2]]
        ratio = np.log([t[i][0] / other["BF16"][i][0] for i in both])
        draws = ratio[rng.integers(0, len(both), (10000, len(both)))].mean(1)
        report["at_32768"][name] = {"right": sum(t[i][1] and t[i][2] for i in whole), "wrong": sum(t[i][1] and not t[i][2] for i in whole), "cut": sum(not t[i][1] for i in whole),
                                    "tokens_over_bf16_where_both_right": [round(float(np.exp(x)), 3) for x in (ratio.mean(), *np.quantile(draws, [0.025, 0.975]))], "both_right": len(both)}
        print(name, json.dumps(report["at_32768"][name]))
out = EXP / f"runs/gq/report/aime_{Path(sys.argv[2]).name if len(sys.argv) > 2 else run.name}.json"
out.write_text(json.dumps(report, indent=1))
print(len(whole), "questions of whole shards;", len(rows), "written")
