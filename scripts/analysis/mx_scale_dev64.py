#!/usr/bin/env python3
"""The 64 new development questions of the M1 MX-WA RL line at scale, and the rules they carry (configs/dar/amendment_7.json).

Reads runs/dar/mx_scale/gen/m1_<key>_dev64/graded_traces.jsonl.gz (key: mx0, old, b016, b064, b128, b192, b256, ...),
8,192 new tokens, Phase 1 sampler, seed 0. Correct = the project grader AND the strict integer check of its normalized
boxed answer (the grader alone is shown next to it). Primary: correct within 8,192. Budget area over 2, 4, 8 Ki:
trapezoid on log2 of the budget, as scripts/analysis/dar_budget.py, in percentage points.

Rules applied when their inputs exist (markers in runs/dar/mx_scale/m1_sky_v1/):
  b128  CONTINUE_b256 unless b064 AND b128 are both at least 6 correct below mx0 with a lower budget area each
        (an open implementation fault is a file FAULT in the run directory: no marker is written while it exists)
  b256  EXTEND_b512.json records whether the extension rule is met (the extension itself is submitted by hand)
  lock  LOCKED.json after the main stage ended: most correct, then highest area, then the earlier batch

Writes runs/dar/report/mx_scale_dev64_m1.md and .json.
"""
from __future__ import annotations

import gzip
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dar_budget as db  # noqa: E402
from dar_budget import EXP  # noqa: E402

RUN = EXP / "runs/dar/mx_scale/m1_sky_v1"
GEN = EXP / "runs/dar/mx_scale/gen"
BUDGETS = [2048, 4096, 8192]
SEED, RESAMPLES = 20261221, 20000


def strict_integer(pred, gold: str) -> bool:
    return (isinstance(pred, str) and re.fullmatch(r"[0-9]+", pred.strip()) is not None
            and re.fullmatch(r"[0-9]+", str(gold).strip()) is not None and int(pred) == int(gold))


def load(key: str):
    path = GEN / f"m1_{key}_dev64" / "graded_traces.jsonl.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt") as handle:
        rows = {row["idx"]: row for row in map(json.loads, handle)}
    ids = sorted(rows)
    grader = np.array([bool(rows[i]["correct"]) for i in ids])
    strict = np.array([strict_integer(rows[i]["pred"], rows[i]["answer"]) for i in ids])
    tokens = np.array([rows[i]["n_tokens"] for i in ids])
    limit = np.array([bool(rows[i]["hit_max_new_tokens"]) for i in ids])
    good = grader & strict & ~limit
    within = db.within_matrix(good, tokens, BUDGETS)
    features = db.features(rows, ids)
    return {"ids": ids, "good": good, "tokens": tokens, "within": within,
            "summary": {"n": len(ids), "correct": int(good.sum()), "grader_correct": int((grader & ~limit).sum()),
                        "grader_correct_strict_wrong": int((grader & ~strict).sum()),
                        "within": {str(b): int(within[:, k].sum()) for k, b in enumerate(BUDGETS)},
                        "budget_area": float(100 * within.mean(0) @ db.area_weights(BUDGETS)), "mean_tokens": float(tokens.mean()),
                        "at_limit": int(limit.sum()), "no_boxed_answer": int(sum(rows[i]["pred"] is None for i in ids)),
                        "repeated_tail": int(features["repeated"].sum())}}


def paired(a: dict, b: dict) -> dict:
    """a - b on the same questions."""
    assert a["ids"] == b["ids"]
    index = np.random.default_rng(SEED).integers(0, len(a["ids"]), size=(RESAMPLES, len(a["ids"])))
    weights = db.area_weights(BUDGETS)
    correct = a["good"].astype(float) - b["good"].astype(float)
    area = 100 * (a["within"].astype(float) - b["within"].astype(float)) @ weights
    cell = lambda values: [float(values.mean() if values is area else values.sum()),      # noqa: E731
                           *np.percentile(values[index].mean(axis=1) if values is area else values[index].sum(axis=1), [2.5, 97.5]).tolist()]
    return {"correct": cell(correct), "budget_area": cell(area), "only_first": int((a["good"] & ~b["good"]).sum()),
            "only_second": int((b["good"] & ~a["good"]).sum())}


def main() -> None:
    keys = ["mx0", "old"] + sorted(path.name[3:-6] for path in GEN.glob("m1_b*_dev64") if (path / "graded_traces.jsonl.gz").exists())
    runs = {key: data for key in keys if (data := load(key)) is not None}
    result = {"written": time.strftime("%F %T"), "runs": {key: data["summary"] for key, data in runs.items()}, "against_mx0": {}, "rules": {}}
    lines = ["# M1 MX-WA RL at scale: the 64 new development questions", "",
             "8,192 new tokens, Phase 1 sampler, seed 0. Correct = project grader and strict integer check. These questions watch the "
             "training and choose the checkpoint; they are no formal result.", "",
             "| checkpoint | correct / 64 | grader alone | <= 2,048 | <= 4,096 | <= 8,192 | budget area | mean tokens | at limit | no boxed answer | repeated tail |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, data in runs.items():
        s = data["summary"]
        lines.append(f"| {key} | {s['correct']} | {s['grader_correct']} | {s['within']['2048']} | {s['within']['4096']} | {s['within']['8192']} | "
                     f"{s['budget_area']:.2f} | {s['mean_tokens']:.0f} | {s['at_limit']} | {s['no_boxed_answer']} | {s['repeated_tail']} |")
    if "mx0" in runs:
        lines += ["", "| checkpoint - mx0 | correct | budget area | only the checkpoint | only mx0 |", "|---|---|---|---|---|"]
        for key, data in runs.items():
            if key == "mx0":
                continue
            cell = paired(data, runs["mx0"])
            result["against_mx0"][key] = cell
            lines.append(f"| {key} | {cell['correct'][0]:+.0f} [{cell['correct'][1]:+.0f}, {cell['correct'][2]:+.0f}] | "
                         f"{cell['budget_area'][0]:+.2f} [{cell['budget_area'][1]:+.2f}, {cell['budget_area'][2]:+.2f}] | "
                         f"{cell['only_first']} | {cell['only_second']} |")
    summary = lambda key: runs[key]["summary"]      # noqa: E731
    lines += ["", "## Rules", ""]
    if all(key in runs for key in ("mx0", "b064", "b128")):
        stop = all(summary(key)["correct"] <= summary("mx0")["correct"] - 6 and summary(key)["budget_area"] < summary("mx0")["budget_area"]
                   for key in ("b064", "b128"))
        fault = (RUN / "FAULT").exists()
        result["rules"]["b128"] = {"both_6_below_mx0_with_lower_area": stop, "open_fault": fault, "continue_to_b256": not stop and not fault}
        lines.append(f"- 128 batches: b064 and b128 both at least 6 correct below mx0 with a lower area: **{'yes' if stop else 'no'}**; "
                     f"open implementation fault: {'yes' if fault else 'no'} -> continue to 256 batches: **{'yes' if not stop and not fault else 'no'}**")
        if not stop and not fault and (RUN / "stage_b128.DONE").exists() and not (RUN / "CONTINUE_b256").exists():
            (RUN / "CONTINUE_b256").write_text(json.dumps(result["rules"]["b128"]))
    if all(key in runs for key in ("mx0", "b128", "b192", "b256")):
        extend = bool(summary("b192")["correct"] > summary("mx0")["correct"] and summary("b256")["correct"] > summary("mx0")["correct"]
                      and summary("b256")["correct"] >= summary("b128")["correct"] + 2
                      and summary("b256")["budget_area"] >= summary("b128")["budget_area"]
                      and summary("b256")["at_limit"] <= summary("mx0")["at_limit"])
        result["rules"]["b256"] = {"extension_rule_met": extend}
        lines.append(f"- 256 batches: extension rule (b192 and b256 above mx0, b256 at least 2 above b128, area not below b128's, at-limit not "
                     f"above mx0's) met: **{'yes' if extend else 'no'}**")
        (RUN / "EXTEND_b512.json").write_text(json.dumps(result["rules"]["b256"]))
        snapshots = [key for key in runs if re.fullmatch(r"b[0-9]{3}", key) and (RUN / f"export_{key}" / "export.valid").exists()]
        if not extend and snapshots and all(key in runs for key in ("b016", "b064")):
            best = sorted(snapshots, key=lambda key: (-summary(key)["correct"], -summary(key)["budget_area"], int(key[1:])))[0]
            result["rules"]["lock"] = {"locked": best, "candidates": snapshots}
            lines.append(f"- lock (most correct, then area, then the earlier batch) among {', '.join(snapshots)}: **{best}**")
            if not (RUN / "LOCKED.json").exists():
                (RUN / "LOCKED.json").write_text(json.dumps({"locked": best, "candidates": {key: summary(key) for key in snapshots},
                                                             "written": time.strftime("%F %T")}, indent=1))
    report = EXP / "runs/dar/report"
    (report / "mx_scale_dev64_m1.json").write_text(json.dumps(result, indent=1))
    (report / "mx_scale_dev64_m1.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
