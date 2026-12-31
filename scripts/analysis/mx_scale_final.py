"""Where the gain of the locked MXFP4 RL model comes from (read-only; runs after the formal evaluation).

For dev-32, AIME-120 and MATH-500 against MX0 and BF16, paired by question: accuracy when a response must finish
within 8,192 / 16,384 / 32,768 tokens, and a split of every question by whether each model finished.
Nothing here selects a model: the model was locked on the 64 development questions before these sets were run.

  python scripts/analysis/mx_scale_final.py          writes runs/dar/mx_scale/dp_m1_g4_q16_01/final/report.json
"""
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
FINAL = EXP / "runs/dar/mx_scale/dp_m1_g4_q16_01/final"
SETS = {"dev32": ("runs/dar/mx/gen/m1_mx0_dev32", "runs/dar/freegen/m1_bf16"),
        "aime120": ("runs/dar/mx/gen/m1_mx0_aime120", "runs/aime/m1_bf16"),
        "math500": ("runs/dar/mx/gen/m1_mx0_math500", "runs/e1/m1_bf16")}
BUDGETS = (8192, 16384, 32768)


def load(folder):
    rows = {}
    with gzip.open(Path(folder) / "graded_traces.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            assert r["idx"] not in rows
            rows[r["idx"]] = r
    return rows


def paired(a, b, rng):
    d = np.asarray(a, float) - np.asarray(b, float)
    boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return [round(100 * float(x), 2) for x in (d.mean(), *np.quantile(boot, [0.025, 0.975]))]


out = {}
for name, (mx0, bf16) in SETS.items():
    runs = {"RL": load(FINAL / name), "MX0": load(EXP / mx0), "BF16": load(EXP / bf16)}
    ids = sorted(runs["RL"])
    for k, r in runs.items():
        assert sorted(r) == ids and all(r[i]["problem"] == runs["RL"][i]["problem"] for i in ids), k
    ok = {k: np.array([r[i]["correct"] for i in ids]) for k, r in runs.items()}
    cap = {k: np.array([r[i]["hit_max_new_tokens"] for i in ids]) for k, r in runs.items()}
    n = {k: np.array([r[i]["n_tokens"] for i in ids]) for k, r in runs.items()}
    rng = np.random.default_rng(42)
    res = {"questions": len(ids), "correct": {k: int(v.sum()) for k, v in ok.items()}, "budget": {}, "finished": {}, "split": {}}
    for B in BUDGETS:
        hit = {k: ok[k] & ~cap[k] & (n[k] <= B) for k in runs}
        res["budget"][B] = {**{k: int(v.sum()) for k, v in hit.items()},
                            "RL-MX0": paired(hit["RL"], hit["MX0"], rng), "RL-BF16": paired(hit["RL"], hit["BF16"], rng)}
    for k in runs:
        res["finished"][k] = {"finished": int((~cap[k]).sum()), "correct": int((ok[k] & ~cap[k]).sum()),
                              "accuracy_of_finished": round(100 * float(ok[k][~cap[k]].mean()), 1)}
    for a in (False, True):
        for b in (False, True):
            m = (cap["MX0"] == a) & (cap["RL"] == b)
            res["split"][f"MX0 {'cut' if a else 'finished'}, RL {'cut' if b else 'finished'}"] = {
                "questions": int(m.sum()), **{k: int(ok[k][m].sum()) for k in runs},
                "RL_wins": int((ok["RL"] & ~ok["MX0"] & m).sum()), "RL_losses": int((~ok["RL"] & ok["MX0"] & m).sum())}
    if name == "math500":
        lv = [str(runs["RL"][i].get("level")) for i in ids]
        res["by_level"] = {l: {"questions": c, **{k: int(sum(ok[k][j] for j in range(len(ids)) if lv[j] == l)) for k in runs}}
                           for l, c in sorted(Counter(lv).items())}
    out[name] = res
(FINAL / "report.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
