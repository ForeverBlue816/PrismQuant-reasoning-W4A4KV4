#!/usr/bin/env python3
"""Question sets of the closed-form INT4 study on M2 (docs/2026-12-28, configs/closed_form/). MATH train, levels 3-5.
Removed: every question of an earlier set of this repository (id or normalized text), MATH-500, AIME-120, and near
duplicates (word 5-gram Jaccard similarity >= 0.4 with an earlier question or with a question chosen before). Order:
sha256('closed-form-20261228-' + id). Each set has a reserve that is used only by the preset rule of prereg.json.
Four trajectories a question: rows of the trace file are question x sample, idx = 4 * question + sample."""
import glob, hashlib, json, re, sys, time
from pathlib import Path
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rq_common as rq
from dar_rl_pool import SUBJECTS, last_boxed, normalize
EXP = HERE.parent
QUOTA, K = {3: 6, 4: 10, 5: 16}, 4
NAMES = ("construction", "validation", "construction_reserve", "validation_reserve")


def grams(text):
    words = re.findall(r"[a-z]+|\d+|[^\sa-z\d]", text.lower())
    return {tuple(words[i:i + 5]) for i in range(max(len(words) - 4, 1))}


def main():
    record_path = EXP / "configs/closed_form/sets_m2.json"
    if record_path.exists():
        raise SystemExit("the sets are frozen")
    root = sorted(glob.glob(f"{rq.HF_CACHE}/datasets--EleutherAI--hendrycks_math/snapshots/*"))[-1]
    rows = [{"unique_id": f"train/{s}/{i}", **row} for s in SUBJECTS for path in sorted(glob.glob(f"{root}/{s}/train-*.parquet"))
            for i, row in enumerate(pq.read_table(path).to_pylist())]
    files = ["data/calib_pool_seed0_512.jsonl", "data/dar/rl_pool64.jsonl", "data/aime120.jsonl", "data/mx_ind/m1_local64.jsonl", "data/mx_ind/m1_dev128.jsonl",
             *sorted(str(p.relative_to(EXP)) for p in (EXP / "data/dar/mx_scale").glob("m1_*[0-9n].jsonl"))]
    used = [json.loads(line) for name in files for line in open(EXP / name) if line.strip()] + rq.load_math500()
    ids, texts = {r.get("unique_id") for r in used}, {normalize(r["problem"]) for r in used}
    index = {}
    def add(problem):
        g = grams(problem); number = len(sizes); sizes.append(len(g))
        for x in g: index.setdefault(x, []).append(number)
    def near(problem):
        g, hits = grams(problem), {}
        for x in g:
            for n in index.get(x, ()): hits[n] = hits.get(n, 0) + 1
        return any(h / (len(g) + sizes[n] - h) >= .4 for n, h in hits.items())
    sizes = []
    for r in used: add(r["problem"])
    order = sorted((r for r in rows if r["level"][-1] in "345" and r["unique_id"] not in ids and normalize(r["problem"]) not in texts and last_boxed(r["solution"])),
                   key=lambda r: hashlib.sha256(f"closed-form-20261228-{r['unique_id']}".encode()).hexdigest())
    left = {name: dict(QUOTA) for name in NAMES}
    chosen, dropped = {name: [] for name in NAMES}, 0
    for r in order:
        level = int(r["level"][-1])
        name = next((n for n in NAMES if left[n][level]), None)
        if name is None:
            if not any(v for n in NAMES for v in left[n].values()): break
            continue
        if near(r["problem"]):
            dropped += 1; continue
        add(r["problem"]); left[name][level] -= 1
        chosen[name].append({"unique_id": r["unique_id"], "problem": r["problem"], "answer": last_boxed(r["solution"]), "subject": r["type"], "level": r["level"]})
    record = {"written": time.strftime("%F %T"), "source": "EleutherAI/hendrycks_math train", "excluded_files": files + ["MATH-500 test"], "near_duplicates_skipped": dropped,
              "quota_by_level": QUOTA, "samples_per_question": K, "sets": {}}
    question = 0
    for name in NAMES:
        out = EXP / f"data/closed_form/m2_{name}_x{K}.jsonl"
        with open(out, "w") as handle:
            for r in chosen[name]:
                for sample in range(K):
                    handle.write(json.dumps({"idx": question * K + sample, "question": question, "sample": sample, "set": name, **r}, ensure_ascii=False) + "\n")
                question += 1
        record["sets"][name] = {"file": str(out.relative_to(EXP)), "questions": len(chosen[name]), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "unique_ids": [r["unique_id"] for r in chosen[name]]}
    main_file = EXP / "data/closed_form/m2_main_x4.jsonl"
    main_file.write_text("".join(open(EXP / record["sets"][n]["file"]).read() for n in NAMES[:2]))
    record["main_file"] = {"file": str(main_file.relative_to(EXP)), "sha256": hashlib.sha256(main_file.read_bytes()).hexdigest()}
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    print(len(used), "used;", dropped, "near duplicates;", {n: v["questions"] for n, v in record["sets"].items()})
main()
