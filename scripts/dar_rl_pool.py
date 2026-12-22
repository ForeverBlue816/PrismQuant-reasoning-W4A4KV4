#!/usr/bin/env python3
"""The 64 training problems of the MX-WA RL trial (task of 2026-12-22, section 5.3; configs/dar/amendment_4.json).

Source: the MATH train split (EleutherAI/hendrycks_math, all 7 subjects). Removed by unique id and by normalised text
(lower case, letters and digits only): every question of data/calib_pool_seed0_512.jsonl (calibration, selection, blind,
development and reserved questions of all earlier rounds are subsets of it), MATH-500 and AIME-120; problems without a
boxed answer in the reference solution; problems whose text occurs more than once. Order: ascending sha256 of
'dar-rl-20261222-{unique_id}'; the first 64. Update step s uses rows 4s .. 4s + 3.
"""
from __future__ import annotations

import glob
import hashlib
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import rq_common as rq  # noqa: E402

SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus")
COUNT = 64


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def last_boxed(text: str):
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


def main() -> None:
    import pyarrow.parquet as pq
    root = sorted(glob.glob(f"{rq.HF_CACHE}/datasets--EleutherAI--hendrycks_math/snapshots/*"))[-1]
    rows = []
    for subject in SUBJECTS:
        for path in sorted(glob.glob(f"{root}/{subject}/train-*.parquet")):
            for position, row in enumerate(pq.read_table(path).to_pylist()):
                rows.append({"unique_id": f"train/{subject}/{position}", **row})
    pool = [json.loads(line) for line in open(EXP / "data/calib_pool_seed0_512.jsonl") if line.strip()]
    aime = [json.loads(line) for line in open(EXP / "data/aime120.jsonl") if line.strip()]
    used_ids = {row["unique_id"] for row in pool}
    used_text = {"pool512": {normalize(row["problem"]) for row in pool}, "math500": {normalize(row["problem"]) for row in rq.load_math500()},
                 "aime120": {normalize(row["problem"]) for row in aime}}
    counts = {}
    for row in rows:
        counts[normalize(row["problem"])] = counts.get(normalize(row["problem"]), 0) + 1
    removed = {"id_in_pool512": 0, "text_in_pool512": 0, "text_in_math500": 0, "text_in_aime120": 0, "no_boxed_answer": 0, "duplicate_text": 0}
    kept = []
    for row in rows:
        text = normalize(row["problem"])
        answer = last_boxed(row["solution"])
        if row["unique_id"] in used_ids:
            removed["id_in_pool512"] += 1
        elif text in used_text["pool512"]:
            removed["text_in_pool512"] += 1
        elif text in used_text["math500"]:
            removed["text_in_math500"] += 1
        elif text in used_text["aime120"]:
            removed["text_in_aime120"] += 1
        elif not answer:
            removed["no_boxed_answer"] += 1
        elif counts[text] > 1:
            removed["duplicate_text"] += 1
        else:
            kept.append({**row, "answer": answer, "hash": hashlib.sha256(f"dar-rl-20261222-{row['unique_id']}".encode()).hexdigest()})
    kept.sort(key=lambda row: row["hash"])
    chosen = kept[:COUNT]
    out = EXP / "data/dar/rl_pool64.jsonl"
    with open(out, "w") as handle:
        for index, row in enumerate(chosen):
            handle.write(json.dumps({"idx": index, "unique_id": row["unique_id"], "problem": row["problem"], "answer": row["answer"],
                                     "subject": row["type"], "level": row["level"], "hash": row["hash"],
                                     "text_sha256": hashlib.sha256(row["problem"].encode()).hexdigest()}, ensure_ascii=False) + "\n")
    texts = [normalize(row["problem"]) for row in chosen]
    record = {"written": time.strftime("%F %T"), "command": "scripts/dar_rl_pool.py", "source": "EleutherAI/hendrycks_math, train split",
              "train_problems": len(rows), "removed": removed, "eligible": len(kept), "count": len(chosen),
              "hash_rule": "sha256 of 'dar-rl-20261222-{unique_id}', ascending", "file": "data/dar/rl_pool64.jsonl",
              "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "unique_ids": [row["unique_id"] for row in chosen],
              "subjects": {s: sum(row["type"].lower().replace(" ", "_").replace("&", "and") == s for row in chosen) for s in SUBJECTS},
              "levels": {level: sum(row["level"] == level for row in chosen) for level in sorted({row["level"] for row in chosen})},
              "schedule": "update step s (0..15): rows 4s .. 4s + 3; the smoke test is steps 0 and 1",
              "grader": "scripts/grade.py grade_one (last \\boxed, math_equal)",
              "self_check": {"distinct_texts": len(set(texts)) == COUNT, "none_in_pool512_ids": not any(row["unique_id"] in used_ids for row in chosen),
                             **{f"none_in_{name}": not any(text in group for text in texts) for name, group in used_text.items()}}}
    record["self_check"]["passed"] = all(record["self_check"].values())
    (EXP / "configs/dar/rl_pool.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({k: v for k, v in record.items() if k != "unique_ids"}, indent=1))


if __name__ == "__main__":
    main()
