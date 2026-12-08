#!/usr/bin/env python3
"""E3 calibration data: a pool of MATH *train* problems and token tensors built from traces.

  pool    sample P MATH train problems (seed 0), never a MATH-500 problem
  select  C1: from the BF16 traces of the pool, take the first N problems (pool
          order) whose prompt+trace reaches L tokens; each sequence is that
          problem's chat prompt followed by the trace, cut at L
  follow  C2: the same N problems, with another model's traces. A sequence
          shorter than L is filled with the next problems' sequences (cyclic,
          same set), so every setting has exactly N x L tokens
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq_common as rq  # noqa: E402
from grade import last_boxed  # noqa: E402

SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
            "number_theory", "prealgebra", "precalculus")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def pool_command(args) -> None:
    import pyarrow.parquet as pq
    root = sorted(glob.glob(f"{rq.HF_CACHE}/datasets--EleutherAI--hendrycks_math/snapshots/*"))[-1]
    rows = []
    for subject in SUBJECTS:
        for path in sorted(glob.glob(f"{root}/{subject}/train-*.parquet")):
            for position, row in enumerate(pq.read_table(path).to_pylist()):
                rows.append({"train_ref": f"{subject}/{position}", **row})
    test = {normalize(row["problem"]) for row in rq.load_math500()}
    kept = [row for row in rows if normalize(row["problem"]) not in test]
    picks = random.Random(args.seed).sample(range(len(kept)), args.size)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as handle:
        for index, pick in enumerate(picks):
            row = kept[pick]
            handle.write(json.dumps({"idx": index, "unique_id": f"train/{row['train_ref']}", "problem": row["problem"],
                                     "answer": last_boxed(row["solution"]) or "", "subject": row["type"],
                                     "level": row["level"]}, ensure_ascii=False) + "\n")
    print(json.dumps({"train_problems": len(rows), "overlap_with_math500_removed": len(rows) - len(kept),
                      "pool": args.size, "seed": args.seed, "out": str(out)}))


def read_traces(paths: list[str]) -> dict[int, dict]:
    rows = {}
    for path in paths:
        for line in open(path):
            if line.strip():
                row = json.loads(line)
                rows[row["idx"]] = row
    return rows


def sequence(tokenizer, row: dict) -> list[int]:
    return tokenizer(row["prompt"], add_special_tokens=False)["input_ids"] + list(row["output_ids"])


def write(args, tokens: list[list[int]], manifest: dict) -> None:
    tensor = torch.tensor(tokens, dtype=torch.long)
    assert tensor.shape == (args.n, args.seq_len), tensor.shape
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, out)
    manifest.update({"sequences": args.n, "sequence_length": args.seq_len, "tokens": args.n * args.seq_len,
                     "tensor": str(out)})
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({key: value for key, value in manifest.items() if key != "problems"}, indent=2))


def select_command(args) -> None:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[args.model]["id"]))
    traces = read_traces(args.traces)
    lengths = {idx: len(sequence(tokenizer, row)) for idx, row in traces.items()}
    chosen = [idx for idx in sorted(traces) if lengths[idx] >= args.seq_len][:args.n]
    if len(chosen) < args.n:
        raise SystemExit(f"only {len(chosen)} of {len(traces)} traces reach {args.seq_len} tokens; need {args.n}")
    tokens = [sequence(tokenizer, traces[idx])[:args.seq_len] for idx in chosen]
    ordered = sorted(lengths.values())
    write(args, tokens, {"rule": "first N pool problems whose prompt+trace reaches L tokens, cut at L",
                         "source_traces": args.traces, "pool_traces": len(traces),
                         "pool_length_quantiles": {q: ordered[int(q / 100 * (len(ordered) - 1))] for q in (10, 25, 50, 75, 90)},
                         "pool_traces_reaching_L": sum(length >= args.seq_len for length in ordered),
                         "problems": chosen, "filled_sequences": 0})


def follow_command(args) -> None:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[args.model]["id"]))
    chosen = json.loads(Path(args.manifest).read_text())["problems"]
    traces = read_traces(args.traces)
    missing = [idx for idx in chosen if idx not in traces]
    if missing:
        raise SystemExit(f"traces missing for problems {missing[:10]}")
    full = [sequence(tokenizer, traces[idx]) for idx in chosen]
    tokens, filled = [], 0
    for position, own in enumerate(full):
        row, step = list(own[:args.seq_len]), 1
        if len(row) < args.seq_len:
            filled += 1
        while len(row) < args.seq_len:
            row.extend(full[(position + step) % len(full)][:args.seq_len - len(row)])
            step += 1
        tokens.append(row)
    own_lengths = sorted(len(seq) for seq in full)
    write(args, tokens, {"rule": "same problems as the manifest; own trace cut at L, short ones filled with the next problems' sequences",
                         "source_traces": args.traces, "problems": chosen, "filled_sequences": filled,
                         "own_tokens_share": sum(min(len(seq), args.seq_len) for seq in full) / (args.n * args.seq_len),
                         "own_length_quantiles": {q: own_lengths[int(q / 100 * (len(own_lengths) - 1))] for q in (10, 25, 50, 75, 90)}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    pool = sub.add_parser("pool")
    pool.add_argument("--size", type=int, default=512)
    pool.add_argument("--seed", type=int, default=0)
    pool.add_argument("--out", required=True)
    for name in ("select", "follow"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, choices=list(rq.MODELS))
        p.add_argument("--traces", nargs="+", required=True)
        p.add_argument("--seq-len", type=int, required=True)
        p.add_argument("--n", type=int, required=True)
        p.add_argument("--out", required=True)
        if name == "follow":
            p.add_argument("--manifest", required=True)
    cli = parser.parse_args()
    {"pool": pool_command, "select": select_command, "follow": follow_command}[cli.command](cli)
