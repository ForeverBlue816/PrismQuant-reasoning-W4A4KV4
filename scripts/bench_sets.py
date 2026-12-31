#!/usr/bin/env python3
"""Two more benchmarks as gen_eval JSONL files in data/bench (texts stay local; hashes are tracked in configs/gq/bench.json)

  comp2025   HMMT February, BRUMO, SMT and CMIMC 2025 with final answers, from MathArena (CC BY-NC-SA 4.0): problems
             never used in this project
  gpqa       GPQA diamond, 198 questions, options in an order fixed by the seed, answer = letter
bench_sets.py <folder with the MathArena parquet files> <gpqa_diamond.csv>"""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parents[1]
out = EXP / "data/bench"
out.mkdir(parents=True, exist_ok=True)
rows = []
for name in ("hmmt_feb_2025", "brumo_2025", "smt_2025", "cmimc_2025"):
    table = pd.read_parquet(Path(sys.argv[1]) / f"{name}.parquet")
    for r in table.to_dict("records"):
        kind = r.get("problem_type")
        rows.append({"unique_id": f"{name}/{r['problem_idx']}", "problem": str(r["problem"]).strip(), "answer": str(r["answer"]).strip(), "subject": name,
                     "level": None if kind is None else ", ".join(map(str, kind)) if hasattr(kind, "__iter__") and not isinstance(kind, str) else str(kind)})
rows = [{"idx": k, **r} for k, r in enumerate(rows)]
gpqa, rng = [], random.Random(0)
for k, r in enumerate(csv.DictReader(open(sys.argv[2]))):
    options = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
    order = rng.sample(range(4), 4)
    text = r["Question"].strip() + "\n\n" + "\n".join(f"({'ABCD'[j]}) {options[o].strip()}" for j, o in enumerate(order)) + "\n\nThe final answer is the letter of the correct option."
    gpqa.append({"idx": k, "unique_id": f"gpqa_diamond/{r['Record ID']}", "problem": text, "answer": "ABCD"[order.index(0)], "subject": r["High-level domain"], "level": r["Subdomain"]})
record = {"sources": {"comp2025": "MathArena/{hmmt_feb,brumo,smt,cmimc}_2025, CC BY-NC-SA 4.0", "gpqa": "Idavidrein/gpqa, gpqa_diamond.csv; options shuffled with random.Random(0)"}}
for name, data in (("comp2025", rows), ("gpqa", gpqa)):
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data)
    (out / f"{name}.jsonl").write_text(text)
    record[name] = {"questions": len(data), "sha256": hashlib.sha256(text.encode()).hexdigest(), "by_subject": pd.Series([r["subject"] for r in data]).value_counts().to_dict()}
(EXP / "configs/gq/bench.json").write_text(json.dumps(record, indent=1))
print(json.dumps(record))
