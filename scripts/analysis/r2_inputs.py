#!/usr/bin/env python3
"""Round 2, P1: token sequences for the teacher-forcing measurements (CPU only).

P1(a)  32 BF16 traces of 12,000+ tokens from MATH-train pool problems, cut at 16,384 generated tokens.
P1(b)  16 BF16 traces of 1,500-2,500 tokens as targets; before each, other solved pool problems
       (question + BF16 trace) as earlier turns, so that the target's prompt starts near offset
       0, 2K, 4K, 6K, 8K and 12K.

Earlier turns are concatenated token sequences: each problem's own prompt and trace as generated
(the chat templates would drop the reasoning of earlier turns). The beginning-of-sequence token is
kept only once; M2 gets the template's newline after each closed turn.

    python scripts/analysis/r2_inputs.py --model m1
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import random
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / "scripts"))
import rq_common as rq  # noqa: E402

SOURCES = {  # model -> (run with complete traces for targets and fillers, run with 16,384-token traces)
    "m1": ("runs/e3/m1_pool_bf16", "runs/round2/pool/m1_bf16_long"),
    "m2": ("runs/round2/pool/m2_bf16", "runs/round2/pool/m2_bf16"),
}
OFFSETS = [0, 2000, 4000, 6000, 8000, 12000]
N_LONG, N_TARGETS, LONG_MIN, LONG_CUT = 32, 16, 12000, 16384


def load(directory: str) -> dict[int, dict]:
    root = EXP / directory
    rows = {row["idx"]: row for row in map(json.loads, gzip.open(root / "graded_traces.jsonl.gz", "rt"))}
    for path in glob.glob(str(root / "traces*.jsonl")):
        for line in open(path):
            if line.strip():
                raw = json.loads(line)
                if raw["idx"] in rows and len(raw["output_ids"]) == rows[raw["idx"]]["n_tokens"]:
                    rows[raw["idx"]]["output_ids"] = raw["output_ids"]
    return {idx: row for idx, row in rows.items() if "output_ids" in row}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(SOURCES))
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[args.model]["id"]))
    pool_dir, long_dir = SOURCES[args.model]
    pool, long_rows = load(pool_dir), load(long_dir)
    out = EXP / "data" / "round2"
    out.mkdir(parents=True, exist_ok=True)

    def prompt_ids(row):
        return tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]

    # P1(a)
    picks = [idx for idx in sorted(long_rows) if long_rows[idx]["n_tokens"] >= LONG_MIN][:N_LONG]
    if len(picks) < N_LONG:
        raise SystemExit(f"only {len(picks)} traces of {LONG_MIN}+ tokens in {long_dir}")
    with open(out / f"{args.model}_p1a.jsonl", "w") as handle:
        for idx in picks:
            row = long_rows[idx]
            head = prompt_ids(row)
            body = row["output_ids"][:LONG_CUT]
            handle.write(json.dumps({"id": f"long{idx}", "pool_idx": idx, "ids": head + body, "measure_start": len(head),
                                     "n_measure": len(body), "bf16_tokens": row["n_tokens"]}) + "\n")

    # P1(b)
    bos = tokenizer.bos_token_id
    separator = [] if args.model == "m1" else tokenizer("\n", add_special_tokens=False)["input_ids"]
    solved = {idx: row for idx, row in pool.items() if row["correct"] and not row["hit_max_new_tokens"]}
    targets = [idx for idx in sorted(solved) if 1500 <= solved[idx]["n_tokens"] <= 2500][:N_TARGETS]
    if len(targets) < N_TARGETS:
        raise SystemExit(f"only {len(targets)} target traces")
    units = {}
    for idx, row in solved.items():
        head = prompt_ids(row)
        units[idx] = (head, row["output_ids"])
    rows = []
    for target in targets:
        head, body = units[target]
        for offset in OFFSETS:
            rng = random.Random(f"{args.model}-{target}-{offset}")
            candidates = [idx for idx in sorted(units) if idx not in targets]
            best, best_gap = [], offset
            for _ in range(4000 if offset else 0):
                rng.shuffle(candidates)
                chosen, total = [], 0
                for idx in candidates[:64]:
                    size = len(units[idx][0]) + len(units[idx][1]) + len(separator) - (1 if chosen and units[idx][0][:1] == [bos] else 0)
                    if total + size <= offset + 16:
                        chosen.append(idx)
                        total += size
                if abs(offset - total) < best_gap:
                    best, best_gap = list(chosen), abs(offset - total)
                if best_gap <= 16:
                    break
            ids = []
            for idx in best:
                filler_head, filler_body = units[idx]
                if ids and filler_head[:1] == [bos]:
                    filler_head = filler_head[1:]
                ids += filler_head + filler_body + separator
            start = len(ids)
            target_head = head[1:] if ids and head[:1] == [bos] else head
            ids += target_head + body
            rows.append({"id": f"t{target}_o{offset}", "pool_idx": target, "offset_nominal": offset, "offset": start,
                         "fillers": best, "ids": ids, "measure_start": start + len(target_head), "n_measure": len(body)})
    with open(out / f"{args.model}_p1b.jsonl", "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    manifest = {"model": args.model, "pool": pool_dir, "long": long_dir, "p1a_pool_idx": picks,
                "p1a_lengths": [min(long_rows[idx]["n_tokens"], LONG_CUT) for idx in picks], "p1b_targets": targets,
                "p1b_target_lengths": [solved[idx]["n_tokens"] for idx in targets],
                "p1b_offsets": {row["id"]: row["offset"] for row in rows}, "solved_pool_traces": len(solved)}
    (out / f"{args.model}_inputs.json").write_text(json.dumps(manifest, indent=1))
    worst = max(abs(row["offset"] - row["offset_nominal"]) for row in rows)
    print(f"{args.model}: {len(picks)} long traces, {len(targets)} targets x {len(OFFSETS)} offsets, largest offset error {worst} tokens")


if __name__ == "__main__":
    main()
