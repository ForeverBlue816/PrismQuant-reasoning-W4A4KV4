#!/usr/bin/env python3
"""Grade trace files: last \\boxed{} of the output against the MATH-500 answer.

Extraction: the last ``\\boxed{...}`` in the full generated text (brace-matched).
No box means no answer and the item is wrong; there is no "last number" fallback.
Equivalence: ``math_equal`` from ZubinGou/math-evaluation-harness (commit
db77bc6), the checker used by the Qwen2.5-Math evaluation, after its
``strip_string`` normalization on both sides. One checker for every run.

Writes <trace>.graded.jsonl (idx, pred, correct) and prints a summary row.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.modules.setdefault("utils", types.ModuleType("utils"))  # parser.py does `from utils import *`
sys.path.insert(0, str(HERE.parent / "third_party" / "math_eval"))
from grader import math_equal  # noqa: E402
from parser import strip_string  # noqa: E402


def last_boxed(text: str) -> str | None:
    start = text.rfind("\\boxed")
    while start != -1:
        rest = text[start + len("\\boxed"):].lstrip()
        if rest.startswith("{"):
            depth, body = 0, []
            for char in rest:
                if char == "{":
                    depth += 1
                    if depth == 1:
                        continue
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        return "".join(body)
                body.append(char)
        start = text.rfind("\\boxed", 0, start)
    return None


def grade_one(output: str, answer: str) -> tuple[str | None, bool]:
    raw = last_boxed(output)
    if raw is None:
        return None, False
    pred = strip_string(raw)
    gold = strip_string(answer)
    try:
        return pred, bool(math_equal(pred, gold, timeout=True))
    except Exception:  # noqa: BLE001 - an unparseable prediction is a wrong answer
        return pred, False


def grade_file(path: Path, expected: int | None = None) -> dict:
    rows = {}
    for line in open(path):
        if line.strip():
            row = json.loads(line)
            rows[row["idx"]] = row
    graded = []
    for idx in sorted(rows):
        row = rows[idx]
        pred, correct = grade_one(row["output"], row["answer"])
        graded.append({"idx": idx, "pred": pred, "gold": row["answer"], "correct": correct,
                       "n_tokens": row["n_tokens"], "hit_max_new_tokens": row["hit_max_new_tokens"]})
    out = path.with_suffix(".graded.jsonl")
    with open(out, "w") as handle:
        for row in graded:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tokens = [row["n_tokens"] for row in graded]
    count = len(graded)
    summary = {
        "file": str(path), "n": count, "complete": expected is None or count == expected,
        "accuracy": 100 * sum(row["correct"] for row in graded) / max(count, 1),
        "correct": sum(row["correct"] for row in graded),
        "mean_tokens": statistics.mean(tokens) if tokens else 0,
        "median_tokens": statistics.median(tokens) if tokens else 0,
        "pct_hit_max": 100 * sum(row["hit_max_new_tokens"] for row in graded) / max(count, 1),
        "pct_no_box": 100 * sum(row["pred"] is None for row in graded) / max(count, 1),
    }
    path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", nargs="+")
    parser.add_argument("--expected", type=int)
    args = parser.parse_args()
    for trace in args.traces:
        print(json.dumps(grade_file(Path(trace), args.expected)))
