#!/usr/bin/env python3
"""M2 on its 32 development questions: closed loop of the re-estimated R1 against C0 (configs/dar/amendment_6.json,
exploratory). CPU only.

  dar_freegen_m2.py        -> runs/dar/report/freegen_m2_dev32.{md,json}; runs/dar/report/release_aime_m2_<tag>

Runs: runs/dar/freegen/m2_{bf16,c0,zall,zdar} (graded_traces.jsonl.gz; a run that is not complete is left out).
Comparisons: R_all - C0, R_DAR - C0, R_DAR - R_all, paired by question, 20,000 bootstrap resamples (seed 20261221).
Primary: budget area. Also: correct within 8,192 / 16,384 / 32,768, mean tokens, geometric length ratio on the
questions both answer correctly, repeated-tail rate, at-limit rate. All of it for the 32 questions and for the preset
split by the length of the existing BF16 pool trace (<= 8192 and > 8192 tokens, the lists of the amendment).
Release rule of the amendment (point estimates): budget area above C0's and correct within 32,768 at most 1 below C0's.
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dar_budget as db  # noqa: E402
from dar_budget import BUDGETS, EXP  # noqa: E402

RUNS = {"BF16": "bf16", "C0": "c0", "R_all + GPTQ": "zall", "R_DAR + GPTQ": "zdar"}
COMPARISONS = (("R_all + GPTQ", "C0"), ("R_DAR + GPTQ", "C0"), ("R_DAR + GPTQ", "R_all + GPTQ"), ("C0", "BF16"))
SHOWN = (8192, 16384, 32768)


def load(tag: str):
    path = EXP / f"runs/dar/freegen/m2_{tag}/graded_traces.jsonl.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt") as handle:
        return {row["idx"]: row for row in map(json.loads, handle)}


def stats(a: dict, f: dict, keep: np.ndarray) -> dict:
    good, tokens = a["good"][keep], a["tokens"][keep]
    within = db.within_matrix(good, tokens, BUDGETS)
    return {"n": int(keep.sum()), "within": {str(b): int(within[:, BUDGETS.index(b)].sum()) for b in SHOWN},
            "budget_area": float(100 * within.mean(0) @ db.area_weights()), "mean_tokens": float(tokens.mean()),
            "repeated_tail": int(f["repeated"][keep].sum()), "at_limit": int(a["limit"][keep].sum())}


def compare(a: dict, fa: dict, b: dict, fb: dict, keep: np.ndarray) -> dict:
    wa, wb = (db.within_matrix(x["good"][keep], x["tokens"][keep], BUDGETS).astype(float) for x in (a, b))
    diff = 100 * (wa - wb)
    columns = [diff @ db.area_weights()] + [diff[:, BUDGETS.index(budget)] for budget in SHOWN]
    columns += [(a["tokens"][keep] - b["tokens"][keep]).astype(float), 100 * (fa["repeated"][keep].astype(float) - fb["repeated"][keep]),
                100 * (a["limit"][keep].astype(float) - b["limit"][keep])]
    names = ["budget_area"] + [f"within_{budget}" for budget in SHOWN] + ["tokens", "repeated_tail", "at_limit"]
    out = dict(zip(names, db.boot_means(np.stack(columns, axis=1))))
    both = a["good"][keep] & b["good"][keep]
    out["both_correct"] = int(both.sum())
    if both.sum() >= 2:
        ratio = db.boot_means(np.log(a["tokens"][keep][both] / b["tokens"][keep][both]))[0]
        out["length_ratio_both_correct"] = {"n": ratio["n"], **{key: float(np.exp(ratio[key])) for key in ("value", "low", "high")}}
    out["only_first_correct"] = int((a["good"][keep] & ~b["good"][keep]).sum())
    out["only_second_correct"] = int((~a["good"][keep] & b["good"][keep]).sum())
    return out


def main() -> None:
    amendment = json.loads((EXP / "configs/dar/amendment_6.json").read_text())
    split = amendment["m2_dev32"]["split"]
    rows = {name: load(tag) for name, tag in RUNS.items()}
    missing = [name for name, value in rows.items() if value is None]
    rows = {name: value for name, value in rows.items() if value is not None}
    if "C0" not in rows or not ({"R_all + GPTQ", "R_DAR + GPTQ"} & set(rows)):
        print("[dar_freegen_m2] not enough complete runs:", sorted(rows))
        return
    ids = sorted(rows["C0"])
    assert all(sorted(value) == ids for value in rows.values()) and sorted(split["short_idx"] + split["long_idx"]) == ids
    arrays = {name: db.arrays(value, ids) for name, value in rows.items()}
    features = {name: db.features(value, ids) for name, value in rows.items()}
    groups = {"all 32": np.ones(len(ids), dtype=bool), "BF16 pool trace <= 8192 (16)": np.isin(ids, split["short_idx"]),
              "BF16 pool trace > 8192 (16)": np.isin(ids, split["long_idx"])}
    signed = lambda e, k=2: f"{e['value']:+.{k}f} [{e['low']:+.{k}f}, {e['high']:+.{k}f}]"      # noqa: E731
    result: dict = {"missing": missing, "groups": {}}
    lines = ["# M2, 32 development questions: re-estimated R1 against C0 in the closed loop", "",
             "Exploratory (configs/dar/amendment_6.json). Phase 1 decoding, seed 0, up to 32,768 new tokens. The questions are the model's",
             "construction and selection questions: a development result. Split fixed before the runs, by the existing BF16 pool traces.", ""]
    if missing:
        lines += ["Not complete yet: " + ", ".join(missing) + ".", ""]
    for group, keep in groups.items():
        cell = {"runs": {name: stats(arrays[name], features[name], keep) for name in rows}, "differences": {}}
        lines += [f"## {group}", "", "| run | within 8,192 | within 16,384 | within 32,768 | budget area | mean tokens | repeated tail | at the limit |", "|---|---|---|---|---|---|---|---|"]
        for name, s in cell["runs"].items():
            lines.append(f"| {name} | " + " | ".join(str(s["within"][str(b)]) for b in SHOWN) + f" | {s['budget_area']:.2f} | {s['mean_tokens']:.0f} | {s['repeated_tail']} | {s['at_limit']} |")
        lines += ["", "| difference (paired) | budget area (pp) | within 8,192 (pp) | within 16,384 (pp) | within 32,768 (pp) | tokens | length ratio, both correct | repeated tail (pp) | at the limit (pp) | only first / only second correct |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for first, second in COMPARISONS:
            if first not in rows or second not in rows:
                continue
            d = compare(arrays[first], features[first], arrays[second], features[second], keep)
            cell["differences"][f"{first} - {second}"] = d
            ratio = d.get("length_ratio_both_correct")
            lines.append(f"| {first} - {second} | {signed(d['budget_area'])} | " + " | ".join(signed(d[f'within_{b}'], 1) for b in SHOWN)
                         + f" | {signed(d['tokens'], 0)} | " + (f"{ratio['value']:.3f} [{ratio['low']:.3f}, {ratio['high']:.3f}] (n={ratio['n']})" if ratio else "n/a")
                         + f" | {signed(d['repeated_tail'], 1)} | {signed(d['at_limit'], 1)} | {d['only_first_correct']} / {d['only_second_correct']} |")
        lines.append("")
        result["groups"][group] = cell
    # release rule
    lines += ["## Release to AIME-120 (rule of the amendment, point estimates)", ""]
    whole = result["groups"]["all 32"]["runs"]
    result["release"] = {}
    for name, tag in (("R_all + GPTQ", "zall"), ("R_DAR + GPTQ", "zdar")):
        if name not in whole:
            continue
        area = whole[name]["budget_area"] > whole["C0"]["budget_area"]
        correct = whole[name]["within"]["32768"] >= whole["C0"]["within"]["32768"] - 1
        result["release"][tag] = {"area_above_c0": bool(area), "correct_32k_at_most_1_below": bool(correct), "released": bool(area and correct)}
        lines.append(f"- {name}: budget area {whole[name]['budget_area']:.2f} against {whole['C0']['budget_area']:.2f} ({'above' if area else 'not above'}); "
                     f"correct within 32,768 {whole[name]['within']['32768']} against {whole['C0']['within']['32768']} "
                     f"({'ok' if correct else 'more than 1 below'}) -> {'released' if area and correct else 'not released; the split is reported first'}.")
        marker = EXP / f"runs/dar/report/release_aime_m2_{tag}"
        if area and correct and not marker.exists():
            marker.write_text(time.strftime("%F %T") + f" budget area {whole[name]['budget_area']:.2f} > {whole['C0']['budget_area']:.2f}; "
                              f"correct {whole[name]['within']['32768']} >= {whole['C0']['within']['32768']} - 1\n")
    lines.append("")
    out = EXP / "runs/dar/report"
    (out / "freegen_m2_dev32.md").write_text("\n".join(lines))
    (out / "freegen_m2_dev32.json").write_text(json.dumps(result, indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
