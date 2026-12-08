#!/usr/bin/env python3
"""Merge a run's shard files, grade every trace, and write the published artifacts.

  graded_traces.jsonl.gz   one line per problem: prompt, full output, token count,
                           hit_max_new_tokens, extracted answer, correct
  summary.json             accuracy, mean/median generated tokens, % at the token limit
The raw shard files (which also carry the generated token ids for E2) stay local.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade import grade_one  # noqa: E402


def finalize(run_dir: Path, expected: int | None) -> dict:
    rows = {}
    for path in sorted(glob.glob(str(run_dir / "traces*.jsonl"))):
        for line in open(path):
            if line.strip():
                row = json.loads(line)
                rows[row["idx"]] = row
    graded = []
    for idx in sorted(rows):
        row = dict(rows[idx])
        row.pop("output_ids", None)
        row["pred"], row["correct"] = grade_one(row["output"], row["answer"])
        graded.append(row)
    with gzip.open(run_dir / "graded_traces.jsonl.gz", "wt") as handle:
        for row in graded:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tokens = [row["n_tokens"] for row in graded]
    count = len(graded)
    summary = {
        "run": run_dir.name, "n": count, "expected": expected,
        "complete": expected is None or count == expected,
        "correct": sum(row["correct"] for row in graded),
        "accuracy": round(100 * sum(row["correct"] for row in graded) / max(count, 1), 2),
        "mean_tokens": round(statistics.mean(tokens), 1) if tokens else None,
        "median_tokens": statistics.median(tokens) if tokens else None,
        "pct_hit_max_new_tokens": round(100 * sum(row["hit_max_new_tokens"] for row in graded) / max(count, 1), 2),
        "pct_no_boxed_answer": round(100 * sum(row["pred"] is None for row in graded) / max(count, 1), 2),
        "total_generated_tokens": sum(tokens),
    }
    metas = sorted(glob.glob(str(run_dir / "meta*.json")))
    if metas:
        meta = json.loads(open(metas[0]).read())
        summary["max_new_tokens"] = meta["args"]["max_new_tokens"]
        summary["sampling"] = meta["sampling"]
        summary["seed"] = meta["args"]["seed"]
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--expected", type=int)
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        print(json.dumps(finalize(Path(run_dir), args.expected)))
