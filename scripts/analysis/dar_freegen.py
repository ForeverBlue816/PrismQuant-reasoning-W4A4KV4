#!/usr/bin/env python3
"""Closed-loop comparison of complete runs on one question set (task of 2026-12-21, section 7.1). CPU only.

  dar_freegen.py <name> <reference dir> <dir> [<dir> ...]     -> runs/dar/report/freegen_<name>.{md,json}

Every directory holds graded_traces.jsonl.gz of the same questions. Metrics as in scripts/analysis/dar_budget.py
(budget area = trapezoid of the accuracy within B tokens over log2 B, 7 budgets); differences are run minus reference,
paired by question, 20,000 bootstrap resamples.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dar_budget as db  # noqa: E402
from dar_budget import BUDGETS, EXP  # noqa: E402


def load(directory: str) -> dict[int, dict]:
    with gzip.open(EXP / directory / "graded_traces.jsonl.gz", "rt") as handle:
        return {row["idx"]: row for row in map(json.loads, handle)}


def main() -> None:
    name, dirs = sys.argv[1], sys.argv[2:]
    runs = {d: load(d) for d in dirs}
    ids = sorted(runs[dirs[0]])
    assert all(sorted(r) == ids for r in runs.values())
    a = {d: db.arrays(runs[d], ids) for d in dirs}
    f = {d: db.features(runs[d], ids) for d in dirs}
    ref = dirs[0]
    result, body, diff_rows = {}, [], []
    for d in dirs:
        s = db.method_stats(a[d], f[d])
        no_answer = int(sum(1 for i in ids if runs[d][i].get("extracted") in (None, "") and not runs[d][i]["correct"]))
        s["wrong_with_natural_end"] = int((~a[d]["good"] & ~a[d]["limit"]).sum())
        result[d] = s
        body.append(f"| {Path(d).name} | {s['final_correct']} / {s['n']} | {s['budget_area']:.2f} | " + " | ".join(str(s["within"][str(b)]) for b in BUDGETS)
                    + f" | {s['mean_tokens']:.0f} | {s['tokens_per_correct']:.0f} | {s['at_limit']} | {s['wrong_with_natural_end']} | {s['repeated_tail']} |")
        if d != ref:
            p = db.paired_differences(a[d], a[ref])
            tokens = db.boot_means((a[d]["tokens"] - a[ref]["tokens"]).astype(float))[0]
            both = a[d]["good"] & a[ref]["good"]
            cond = db.boot_means((a[d]["tokens"] - a[ref]["tokens"])[both].astype(float))[0] if both.sum() else {"n": 0}
            only = int((a[d]["good"] & ~a[ref]["good"]).sum()), int((~a[d]["good"] & a[ref]["good"]).sum())
            result[d]["minus_reference"] = {**p, "tokens": tokens, "tokens_both_correct": cond, "only_this_correct": only[0], "only_reference_correct": only[1]}
            fmt = lambda e, k=2: f"{e['value']:+.{k}f} [{e['low']:+.{k}f}, {e['high']:+.{k}f}]"      # noqa: E731
            diff_rows.append(f"| {Path(d).name} - {Path(ref).name} | {fmt(p['budget_area'])} | {fmt(p['accuracy_16k'])} | {fmt(p['accuracy_32k'])} | "
                             f"{fmt(tokens, 0)} | {fmt(cond, 0) if cond.get('n') else 'n/a'} (n={int(both.sum())}) | {only[0]} / {only[1]} |")
    text = [f"# Closed loop on {len(ids)} questions ({name})\n",
            "Fixed model from the question, seed 0, up to 32,768 new tokens. Within B = finally correct and at most B generated tokens.\n",
            "| run | finally correct | budget area | " + " | ".join(f"within {b}" for b in BUDGETS) + " | mean tokens | tokens per correct | at the limit | wrong, ended by itself | repeated tail |",
            "|---|---|---|" + "---|" * len(BUDGETS) + "---|---|---|---|---|", *body, "",
            "| difference (paired by question) | budget area (pp) | within 16,384 (pp) | within 32,768 (pp) | tokens, all questions | tokens, both correct | only the first / only the reference correct |",
            "|---|---|---|---|---|---|---|", *diff_rows, ""]
    out = EXP / "runs/dar/report"
    (out / f"freegen_{name}.md").write_text("\n".join(text))
    (out / f"freegen_{name}.json").write_text(json.dumps(result, indent=1, default=float))
    print("\n".join(text))


if __name__ == "__main__":
    main()
