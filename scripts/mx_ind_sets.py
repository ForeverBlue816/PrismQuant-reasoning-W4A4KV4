#!/usr/bin/env python3
"""Question sets of the independent MXFP4 study (configs/mx_independent/). MATH train split; a question is removed if its
id or normalized text is in any set used before: the 512-question pool (all earlier calibration, construction, selection,
blind, development and sealed sets), rl_pool64, the frozen RL pool / development / test questions, MATH-500, AIME-120.
Strata by MATH level, order by sha256('mx-independent-20261226-' + id). No model output is looked at."""
import glob, hashlib, json, sys, time
from pathlib import Path
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rq_common as rq
from dar_rl_pool import SUBJECTS, last_boxed, normalize
EXP = HERE.parent
QUOTA = {"construction": {1: 3, 2: 3, 3: 6, 4: 8, 5: 12}, "confirmation": {1: 3, 2: 3, 3: 6, 4: 8, 5: 12}, "dev128": {1: 8, 2: 16, 3: 24, 4: 32, 5: 48}}

def main():
    record_path = EXP / "configs/mx_independent/sets_m1.json"
    if record_path.exists():
        raise SystemExit("the sets are frozen")
    root = sorted(glob.glob(f"{rq.HF_CACHE}/datasets--EleutherAI--hendrycks_math/snapshots/*"))[-1]
    rows = [{"unique_id": f"train/{s}/{i}", **row} for s in SUBJECTS for path in sorted(glob.glob(f"{root}/{s}/train-*.parquet"))
            for i, row in enumerate(pq.read_table(path).to_pylist())]
    files = ["data/calib_pool_seed0_512.jsonl", "data/dar/rl_pool64.jsonl", "data/aime120.jsonl", *sorted(str(p.relative_to(EXP)) for p in (EXP / "data/dar/mx_scale").glob("m1_*[0-9n].jsonl"))]
    used = [json.loads(line) for name in files for line in open(EXP / name) if line.strip()] + rq.load_math500()
    ids, texts = {r.get("unique_id") for r in used}, {normalize(r["problem"]) for r in used}
    counts = {}
    for row in rows:
        counts[normalize(row["problem"])] = counts.get(normalize(row["problem"]), 0) + 1
    kept = []
    for row in rows:
        text, answer = normalize(row["problem"]), last_boxed(row["solution"])
        if row["unique_id"] not in ids and text not in texts and counts[text] == 1 and answer and row["level"][-1] in "12345":
            kept.append({"unique_id": row["unique_id"], "problem": row["problem"], "answer": answer, "subject": row["type"], "level": row["level"],
                         "hash": hashlib.sha256(f"mx-independent-20261226-{row['unique_id']}".encode()).hexdigest()})
    kept.sort(key=lambda r: r["hash"])
    by_level = {level: [r for r in kept if r["level"].endswith(str(level))] for level in range(1, 6)}
    record = {"written": time.strftime("%F %T"), "source": "EleutherAI/hendrycks_math train", "excluded_files": files + ["MATH-500 test"], "eligible": len(kept), "quota_by_level": QUOTA, "sets": {}}
    index, seen = 0, set()
    for name, quota in QUOTA.items():
        chosen = [by_level[level].pop(0) for level, count in quota.items() for _ in range(count)]
        chosen.sort(key=lambda r: r["hash"])
        out = EXP / f"data/mx_ind/m1_{name}.jsonl"
        with open(out, "w") as handle:
            for row in chosen:
                assert row["unique_id"] not in seen
                seen.add(row["unique_id"])
                handle.write(json.dumps({"idx": index, **row}, ensure_ascii=False) + "\n")
                index += 1
        record["sets"][name] = {"file": str(out.relative_to(EXP)), "n": len(chosen), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "unique_ids": [r["unique_id"] for r in chosen]}
    both = [line for name in ("construction", "confirmation") for line in open(EXP / f"data/mx_ind/m1_{name}.jsonl")]
    (EXP / "data/mx_ind/m1_local64.jsonl").write_text("".join(both))
    record_path.write_text(json.dumps(record, indent=1))
    print(len(rows), len(used), record["eligible"], {k: (v["n"], v["sha256"][:12]) for k, v in record["sets"].items()})
main()
