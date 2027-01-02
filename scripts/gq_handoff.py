#!/usr/bin/env python3
"""Handoff experiment (configs/gq/detour.json): who causes the detour, the text already written or its reader?

  gq_handoff.py prefix   data/gq/handoff_q.jsonl: MATH-train questions whose samples 0 and 1 of BF16 have a mean length
                         above 6,000 tokens (sample 2 supplies the BF16 text, so it does not choose the question)
  gq_handoff.py arms     data/gq/handoff_{bf16,c0}_text.jsonl: the same questions with the first 4,096 tokens of BF16
                         (sample 2) or of C0 (runs/gq/handoff/prefix_c0), only questions unfinished in both; exit 75 earlier
  gq_handoff.py report   lengths, endings, right answers and repetition of the four continuations"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
CUT, LIMIT = 4096, 16384


def bf16_samples():
    q = collections.defaultdict(dict)
    for part in ("main", "reserve"):
        source = {r["idx"]: r for r in map(json.loads, open(EXP / f"data/closed_form/m2_{part}_x4.jsonl"))}
        for p in sorted((EXP / f"runs/closed_form/traces/m2_{part}_x4").glob("traces*.jsonl")):
            for r in map(json.loads, open(p)):
                s = source[r["idx"]]
                q[part, s["question"]][s["sample"]] = {**s, "output_ids": r["output_ids"], "n_tokens": r["n_tokens"], "part": part}
    return q


def read(folder):
    return {r["idx"]: r for p in (EXP / folder).glob("traces*.jsonl") for r in map(json.loads, open(p))}


def write(path, rows):
    (EXP / path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(path, len(rows))


NAMES = ("tokens_up_to_16384", "ended", "right_and_ended", "repeated_8grams_next_2000_words")


def measure(folder):
    """{question: NAMES} of a folder of continuations; needs the grading environment."""
    sys.path.insert(0, str(EXP / "scripts"))
    from grade import grade_one
    word, rows = re.compile(r"\w+|[^\w\s]"), {}
    for i, r in read(folder).items():
        w = word.findall(r["output"])
        seen, again, count = set(), 0, 0
        start = int(len(w) * CUT / r["n_tokens"])
        for k in range(len(w) - 7):
            g = tuple(w[k:k + 8])
            if start <= k < start + 2000:
                again, count = again + (g in seen), count + 1
            seen.add(g)
        end = not r["hit_max_new_tokens"]
        rows[i] = (r["n_tokens"], float(end), float(end and grade_one(r["output"], r["answer"])[1]), 100 * again / count if count >= 300 else np.nan)
    return rows


def main(step):
    if step == "prefix":
        rows = []
        for (part, _), v in sorted(bf16_samples().items()):
            if len(v) == 4 and np.mean([v[0]["n_tokens"], v[1]["n_tokens"]]) > 6000:
                rows.append({k: v[2][k] for k in ("unique_id", "problem", "answer", "subject", "level", "part")})
        write("data/gq/handoff_q.jsonl", [{"idx": k, **r} for k, r in enumerate(rows)])
        return
    questions = [json.loads(x) for x in open(EXP / "data/gq/handoff_q.jsonl")]
    if step == "arms":
        c0 = read("runs/gq/handoff/prefix_c0")
        if len(c0) < len(questions):
            print(len(c0), "of", len(questions))
            sys.exit(75)
        text = {v[2]["unique_id"]: v[2] for v in bf16_samples().values() if len(v) == 4}
        keep = [r for r in questions if text[r["unique_id"]]["n_tokens"] > CUT and c0[r["idx"]]["hit_max_new_tokens"]]
        write("data/gq/handoff_bf16_text.jsonl", [{**r, "prefix_ids": text[r["unique_id"]]["output_ids"][:CUT]} for r in keep])
        write("data/gq/handoff_c0_text.jsonl", [{**r, "prefix_ids": c0[r["idx"]]["output_ids"][:CUT]} for r in keep])
        return
    arms = {(text, reader): measure(f"runs/gq/handoff/text_{text}_reader_{reader}" + ("_b16" if reader == "c0" else "")) for text in ("bf16", "c0") for reader in ("bf16", "c0")}
    ids = sorted(set.intersection(*(set(a) for a in arms.values())))
    x = {k: np.array([a[i] for i in ids]) for k, a in arms.items()}
    rng = np.random.default_rng(20261231)
    pick, report = rng.integers(0, len(ids), (10000, len(ids))), {"questions": len(ids), "arms": {}, "effects": {}}
    names = NAMES
    for k, v in x.items():
        report["arms"][f"text {k[0]}, reader {k[1]}"] = dict(zip(names, np.nanmean(v, 0).round(3).tolist()))
    b = x["bf16", "bf16"]
    effects = {"text (C0 - BF16, mean of both readers)": (x["c0", "bf16"] + x["c0", "c0"] - b - x["bf16", "c0"]) / 2,
               "reader (C0 - BF16, mean of both texts)": (x["bf16", "c0"] + x["c0", "c0"] - b - x["c0", "bf16"]) / 2,
               "interaction": x["c0", "c0"] - x["c0", "bf16"] - x["bf16", "c0"] + b, "both": x["c0", "c0"] - b}
    for k, d in effects.items():
        report["effects"][k] = {n: [round(float(q), 3) for q in (np.nanmean(d[:, j]), *np.nanquantile(np.nanmean(d[pick, j], 1), [.025, .975]))] for j, n in enumerate(names)}
    (EXP / "runs/gq/report/handoff.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
