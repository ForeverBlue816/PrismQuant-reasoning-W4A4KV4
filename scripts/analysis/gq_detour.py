#!/usr/bin/env python3
"""Where do the extra tokens of the quantized model come from? CPU, traces that exist: gq_detour.py [--set math500|aime120]

Paired by question against BF16: tokens before and after the final answer first appears in the text (integer answers of
two digits or more, matched as a whole number), false integer equations, words of doubt, new starts, 8-grams already
written. Text statistics are over the whole generation. Exploratory: written on 2026-12-31 after 60 AIME-120 questions."""
import argparse
import glob
import gzip
import json
import re
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
SETS = {"math500": {"BF16": ["runs/e1/m2_bf16", "runs/phase1/m2_bf16_math500_rest"], "C0": ["runs/e1/m2_prismquant_c0", "runs/phase1/m2_prismquant_c0_math500_rest"]},
        "aime120": {"BF16": ["runs/aime/m2_bf16"], "C0": ["runs/aime/m2_prismquant_c0"]}}
EQ = re.compile(r"(?<![\w.^_/*+\-(){}\\,])((?:\d{1,9})(?:[ \t]*(?:\*|×|\+|-|−|\\times|\\cdot)[ \t]*\d{1,9}){1,5})[ \t]*=[ \t]*(-?\d{1,12})"
                r"(?![\w^!%°]|\s*(?:\*|×|\+|-|−|/|\^|\\times|\\cdot|mod|\\pmod|\()|[.,/:]\d)")
DOUBT = re.compile(r"\b(?:Wait|wait|Hmm|hmm|But wait|Hold on|mistake|wrong|incorrect|not right)\b")
START = re.compile(r"(?:^|\n)\s*(?:Alternatively|Another (?:way|approach|idea)|Let me (?:try|think again|start over|re)|Maybe (?:another|I should|we should|try)|Let's try)")


def equations(text):
    good = bad = 0
    for m in EQ.finditer(text):
        left = m.group(1).replace("×", "*").replace("−", "-").replace("\\times", "*").replace("\\cdot", "*")
        if re.search(r"(?<!\d)0\d", left):
            continue
        if eval(left, {"__builtins__": {}}) == int(m.group(2)):      # digits and + - * only, by the pattern
            good += 1
        else:
            bad += 1
    return good, bad


def measure(row):
    text, n = row["output"], row["n_tokens"]
    ids = re.findall(r"\w+|[^\w\s]", text)
    grams, seen, again = zip(*(ids[k:] for k in range(8))), set(), 0
    total = 0
    for g in grams:
        total += 1
        again += g in seen
        seen.add(g)
    first = np.nan
    gold = str(row["answer"]).strip().lstrip("0") or "0"
    if re.fullmatch(r"\d{2,}", gold):
        m = re.search(r"(?<![\d.,])" + gold + r"(?!\d|[.,]\d)", text)
        if m:
            first = m.start() / len(text) * n
    good, bad = equations(text)
    k = n / 1000
    return {"tokens": n, "first_answer": first, "after_answer": n - first, "equations_per_1k": (good + bad) / k, "false_equations_per_1k": bad / k,
            "false_equations": bad, "doubt_per_1k": len(DOUBT.findall(text)) / k, "doubt": len(DOUBT.findall(text)), "new_starts_per_1k": len(START.findall(text)) / k,
            "new_starts": len(START.findall(text)), "repeated_8grams_percent": 100 * again / max(total, 1), "paragraphs_per_1k": text.count("\n\n") / k,
            "_eq": good + bad}


def load(folders):
    rows = {}
    for f in folders:
        for r in map(json.loads, gzip.open(EXP / f / "graded_traces.jsonl.gz", "rt")):
            rows[r["idx"]] = r
    return rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--set", default="math500", choices=list(SETS))
    cli = cli.parse_args()
    runs = {n: load(f) for n, f in SETS[cli.set].items()}
    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    ended = {n: np.array([not r[i]["hit_max_new_tokens"] for i in ids]) for n, r in runs.items()}
    right = {n: np.array([bool(r[i]["correct"]) for i in ids]) & ended[n] for n, r in runs.items()}
    length = {n: np.array([r[i]["n_tokens"] for i in ids]) for n, r in runs.items()}
    out = {"set": cli.set, "questions": len(ids), "correct_within": {b: {n: int((right[n] & (length[n] <= b)).sum()) for n in runs} for b in (2048, 4096, 6144, 8192, 12288, 16384, 32768)}}
    for b, v in out["correct_within"].items():
        x = right["C0"] & (length["C0"] <= b)
        y = right["BF16"] & (length["BF16"] <= b)
        v["only_C0"], v["only_BF16"] = int((x & ~y).sum()), int((y & ~x).sum())
        print("within", b, v)
    stats = {n: [measure(r[i]) for i in ids] for n, r in runs.items()}
    rng = np.random.default_rng(20261231)
    for label, keep in (("both right", right["C0"] & right["BF16"]), ("all, both ended", ended["C0"] & ended["BF16"])):
        table = {}
        for key in [k for k in stats["C0"][0] if k[0] != "_"]:
            a, b = (np.array([s[key] for s in stats[n]], float)[keep] for n in ("C0", "BF16"))
            ok = np.isfinite(a) & np.isfinite(b)
            a, b = a[ok], b[ok]
            d = (a - b)[rng.integers(0, len(a), (10000, len(a)))].mean(1)
            table[key] = {"n": len(a), "BF16": round(b.mean(), 3), "C0": round(a.mean(), 3), "difference": round((a - b).mean(), 3), "ci95": [round(float(q), 3) for q in np.quantile(d, [.025, .975])]}
        for n in runs:
            eq = np.array([s["_eq"] for s in stats[n]])[keep].sum()
            table[f"false_share_of_equations_percent_{n}"] = round(100 * np.array([s["false_equations"] for s in stats[n]])[keep].sum() / max(eq, 1), 3)
        out[label] = table
        print("==", label)
        for k, v in table.items():
            print(f"  {k:28s}", v if not isinstance(v, dict) else f"n {v['n']} BF16 {v['BF16']} C0 {v['C0']} diff {v['difference']} {v['ci95']}")
    # difference against the mean of the two log lengths: no choice by the length of one of the two runs
    keep = ended["C0"] & ended["BF16"]
    la, lb = np.log(length["C0"][keep]), np.log(length["BF16"][keep])
    mid, gap = (la + lb) / 2, la - lb
    out["length_ratio_by_mean_length"] = []
    edges = [0, 2000, 4000, 8000, 12000, 40000]
    for lo, hi in zip(edges, edges[1:]):
        g = gap[(np.exp(mid) >= lo) & (np.exp(mid) < hi)]
        if len(g) > 5:
            draws = g[rng.integers(0, len(g), (10000, len(g)))].mean(1)
            row = {"tokens": [lo, hi], "n": len(g), "C0_over_BF16": round(float(np.exp(g.mean())), 3), "ci95": [round(float(np.exp(q)), 3) for q in np.quantile(draws, [.025, .975])]}
            out["length_ratio_by_mean_length"].append(row)
            print("  length ratio", row)
    (EXP / f"runs/gq/report/detour_{cli.set}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
