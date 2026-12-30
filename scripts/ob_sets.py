#!/usr/bin/env python3
"""Question sets of the one-bit study on M1 (docs/2026-12-30). MATH train and MATH test, levels 3-5, equal parts of both.
Removed: every question of an earlier set of this repository, MATH-500, AIME-120, near duplicates (word 5-gram Jaccard
similarity >= 0.4 with an earlier question or one chosen before). Order: sha256('one-bit-20261230-' + id).
idx = 4 * question + sample, unique over all sets, so every trajectory has its own random stream (seed, idx)."""
import glob, hashlib, json, re, sys, time
from pathlib import Path
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import rq_common as rq
from dar_rl_pool import SUBJECTS, last_boxed, normalize
EXP, K = HERE.parent, 4
SETS = {"tune": 1, "construction": 2, "screening": 4, "fresh": 8}      # times the quota of 32 questions
QUOTA = {(s, l): n for s in ("train", "test") for l, n in ((3, 2), (4, 4), (5, 10))}


def grams(text):
    words = re.findall(r"[a-z]+|\d+|[^\sa-z\d]", text.lower())
    return {tuple(words[i:i + 5]) for i in range(max(len(words) - 4, 1))}


def main():
    record_path = EXP / "configs/one_bit/sets.json"
    if record_path.exists(): raise SystemExit("the sets are frozen")
    root = sorted(glob.glob(f"{rq.HF_CACHE}/datasets--EleutherAI--hendrycks_math/snapshots/*"))[-1]
    rows = [{"unique_id": f"{split}/{s}/{i}", "split": split, **row} for split in ("train", "test") for s in SUBJECTS for path in sorted(glob.glob(f"{root}/{s}/{split}-*.parquet"))
            for i, row in enumerate(pq.read_table(path).to_pylist())]
    files, used = [], rq.load_math500()
    for path in sorted((EXP / "data").rglob("*.jsonl")):
        got = [r for r in map(json.loads, filter(str.strip, open(path))) if isinstance(r, dict) and isinstance(r.get("problem"), str)]
        if got: files.append(str(path.relative_to(EXP))); used += got
    ids, texts, sizes, index = {r.get("unique_id") for r in used}, {normalize(r["problem"]) for r in used}, [], {}
    def add(problem):
        g = grams(problem); number = len(sizes); sizes.append(len(g))
        for x in g: index.setdefault(x, []).append(number)
    def near(problem):
        g, hits = grams(problem), {}
        for x in g:
            for n in index.get(x, ()): hits[n] = hits.get(n, 0) + 1
        return any(h / (len(g) + sizes[n] - h) >= .4 for n, h in hits.items())
    for text in {r["problem"] for r in used}: add(text)
    order = sorted((r for r in rows if r["level"][-1] in "345" and r["unique_id"] not in ids and normalize(r["problem"]) not in texts and last_boxed(r["solution"])),
                   key=lambda r: hashlib.sha256(f"one-bit-20261230-{r['unique_id']}".encode()).hexdigest())
    left = {name: {k: n * m for k, n in QUOTA.items()} for name, m in SETS.items()}
    chosen, dropped = {name: [] for name in SETS}, 0
    for r in order:
        key = (r["split"], int(r["level"][-1])); name = next((n for n in SETS if left[n][key]), None)
        if name is None:
            if not any(v for n in SETS for v in left[n].values()): break
            continue
        if near(r["problem"]): dropped += 1; continue
        add(r["problem"]); left[name][key] -= 1
        chosen[name].append({"unique_id": r["unique_id"], "problem": r["problem"], "answer": last_boxed(r["solution"]), "subject": r["type"], "level": r["level"]})
    assert not any(v for n in SETS for v in left[n].values())
    record = {"written": time.strftime("%F %T"), "source": "EleutherAI/hendrycks_math train and test", "excluded_files": files + ["MATH-500"], "near_duplicates_skipped": dropped,
              "quota_per_32_questions": {f"{s} level {l}": n for (s, l), n in QUOTA.items()}, "samples_per_question": K, "sets": {}}
    question, text = 0, {}
    for name in SETS:
        lines = []
        for r in chosen[name]:
            lines += [json.dumps({"idx": question * K + sample, "question": question, "sample": sample, "set": name, **r}, ensure_ascii=False) + "\n" for sample in range(K)]
            question += 1
        text[name] = "".join(lines)
        record["sets"][name] = {"questions": len(chosen[name]), "unique_ids": [r["unique_id"] for r in chosen[name]]}
    for file, names in (("m1_tune_x4", ["tune"]), ("m1_main_x4", ["construction", "screening"]), ("m1_fresh_x4", ["fresh"])):
        out = EXP / f"data/one_bit/{file}.jsonl"; out.write_text("".join(text[n] for n in names))
        record.setdefault("files", {})[str(out.relative_to(EXP))] = hashlib.sha256(out.read_bytes()).hexdigest()
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    print(len(used), "used rows,", len(files), "files;", dropped, "near duplicates;", {n: v["questions"] for n, v in record["sets"].items()})
main()
