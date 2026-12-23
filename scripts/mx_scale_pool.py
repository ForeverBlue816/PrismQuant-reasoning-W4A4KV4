#!/usr/bin/env python3
"""Freeze the training pool of the MX-WA scale line from the reviewed candidates (configs/dar/amendment_7.json). CPU.

  mx_scale_pool.py --model m1 --candidates runs/dar/mx_scale/m1_candidates_v1 --review runs/dar/mx_scale/review_m1

Candidates: docs/2026-12-23b/kit/select_mx_scale.py (train_candidate.jsonl in training order, dev64_candidate.jsonl,
reserves.jsonl). Review: verdict_*.jsonl files with {hash, verdict}; a 'reject' removes the question.
A rejected question is replaced in its position by the next unused, not rejected reserve of its band, in the reserves'
order. Order of the positions: main training questions (first 1,024), development questions, extension. When the
reserves of a band are used up, the replacement is the last not rejected question of that band in the extension pool,
which shortens the extension; the extension is then cut to complete blocks of 64 without holes.
Writes (the question text stays local: the source dataset states no licence, so the public repository holds only the
index with hashes and this procedure):
  data/dar/mx_scale/<model>_train.jsonl, <model>_dev64.jsonl, <model>_test8.jsonl      (local)
  data/dar/mx_scale/<model>_train.index.jsonl, <model>_dev64.index.jsonl                (hashes and source ids)
  configs/dar/mx_scale_pool_<model>.json, configs/dar/mx_scale_pool_<model>_test8.json
Refuses to run when the record exists: a frozen list is not rewritten.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
MAIN, BLOCK = 1024, 64
CATEGORIES = ("multi_answer", "not_single_integer", "missing_context", "choice_or_proof", "garbled", "ambiguous", "gold_wrong",
              "aime_source", "duplicate_in_pool")
KEEP = ("idx", "unique_id", "problem", "answer", "bucket", "proxy", "source", "source_id", "hash", "text_sha256")


def lines(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--review", required=True)
    cli = parser.parse_args()
    record_path = EXP / f"configs/dar/mx_scale_pool_{cli.model}.json"
    if record_path.exists():
        raise SystemExit("the pool is frozen; this script does not rewrite it")
    candidates, review = EXP / cli.candidates, EXP / cli.review
    load = lambda path: [json.loads(line) for line in open(path) if line.strip()]      # noqa: E731
    train, dev, reserves = (load(candidates / name) for name in ("train_candidate.jsonl", "dev64_candidate.jsonl", "reserves.jsonl"))
    manifest = json.loads((candidates / "manifest.json").read_text())
    verdicts, files = {}, {}
    for path in sorted(review.glob("verdict_*.jsonl")):
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for row in load(path):
            previous = verdicts.get(row["hash"])
            if previous is None or row["verdict"] == "reject":
                verdicts[row["hash"]] = {"verdict": row["verdict"], "why": row.get("category") or row.get("reason"), "file": path.name}
    # two more reasons to remove a question that a reviewer kept: it was recognised as an AIME problem or a variant of one
    # (sources named AIME are excluded by the selection script; this is the same rule for the mixed sources), or it is the
    # same problem as an earlier question of the lists (the later one goes)
    order = {row["hash"]: position for position, row in enumerate(train + dev + reserves)}
    notes = {}
    for path in sorted(review.glob("verdict_*.jsonl")):
        for row in load(path):
            notes[row["hash"]] = " ".join(str(row.get(key) or "") for key in ("known_source", "note", "reason"))
    for key, text in notes.items():
        if verdicts[key]["verdict"] == "reject":
            continue
        if re.search(r"\bAIME\b", text):
            verdicts[key] = {"verdict": "reject", "why": "aime_source", "file": verdicts[key]["file"]}
            continue
        for partner in re.findall(r"[0-9a-f]{8,64}", text):
            matches = [other for other in order if other.startswith(partner) and other != key]
            if len(matches) == 1 and re.search(r"same problem|duplicate", text, re.I) and order[matches[0]] < order[key] \
                    and verdicts.get(matches[0], {"verdict": "ok"})["verdict"] != "reject":
                verdicts[key] = {"verdict": "reject", "why": "duplicate_in_pool", "file": verdicts[key]["file"]}
    rejected = {key for key, value in verdicts.items() if value["verdict"] == "reject"}
    reviewed = set(verdicts)
    # review statistics of the hash sample (it is the estimate of what the keyword flags miss)
    flags = {json.loads(line)["hash"]: json.loads(line)["flags"] for line in open(review / "all_with_flags.jsonl")}
    sample = [json.loads(line)["hash"] for line in open(review / "sample64.jsonl")]
    sample_stats = collections.Counter(("flagged" if flags[key] else "not flagged", verdicts[key]["verdict"]) for key in sample)
    unreviewed_flagged = [key for row in train + dev + reserves for key in [row["hash"]] if flags[key] and key not in reviewed]
    if unreviewed_flagged:
        raise SystemExit(f"{len(unreviewed_flagged)} flagged questions have no verdict yet")

    spare = {band: [row for row in reserves if row["bucket"] == band and row["hash"] not in rejected] for band in ("easy", "middle", "stretch")}
    taken_from_extension: set[int] = set()
    replacements, holes = [], []

    def replacement(band: str, position: int | None):
        if spare[band]:
            return spare[band].pop(0), "reserve"
        for index in range(len(train) - 1, MAIN - 1, -1):          # the last usable question of the band in the extension
            if position is not None and index <= position:
                break
            row = train[index]
            if index not in taken_from_extension and row["bucket"] == band and row["hash"] not in rejected:
                taken_from_extension.add(index)
                return row, f"extension position {index}"
        return None, None

    def fill(rows: list[dict], indices, role: str) -> None:
        for index in indices:
            if index in taken_from_extension and role == "train":
                continue
            row = rows[index]
            if row["hash"] not in rejected:
                continue
            new, origin = replacement(row["bucket"], index if role == "train" and index >= MAIN else None)
            if new is None:
                holes.append(index)
                continue
            replacements.append({"role": role, "position": index, "band": row["bucket"], "removed": row["hash"], "why": verdicts[row["hash"]]["why"],
                                 "replaced_by": new["hash"], "from": origin})
            rows[index] = {**new, "idx": index}

    fill(train, range(MAIN), "train")
    fill(dev, range(len(dev)), "dev")
    fill(train, range(MAIN, len(train)), "train")
    bad = set(holes) | taken_from_extension
    length = len(train)
    if bad:
        length = min(bad) // BLOCK * BLOCK
    final_train = [{key: row.get(key) for key in KEEP} for row in train[:length]]
    final_dev = [{key: row.get(key) for key in KEEP} for row in dev]
    for position, row in enumerate(final_train):
        row["idx"] = position
    for position, row in enumerate(final_dev):
        row["idx"] = position
    used = {row["hash"] for row in final_train + final_dev}
    assert len(used) == len(final_train) + len(final_dev) and not (used & rejected) and length >= MAIN
    for start in range(0, length, BLOCK):
        counts = collections.Counter(row["bucket"] for row in final_train[start:start + BLOCK])
        assert counts == manifest["per64"], (start, counts)
    for start in range(0, length, 4):
        assert sum(row["bucket"] == "middle" for row in final_train[start:start + 4]) >= 2, start
    leftovers = [row for band in ("easy", "middle", "stretch") for row in spare[band]] + \
                [row for index, row in enumerate(train) if index >= length and index not in taken_from_extension and row["hash"] not in rejected]
    test = [{**{key: row.get(key) for key in KEEP}, "idx": position}
            for position, row in enumerate([row for row in leftovers if row["bucket"] == "easy" and row["hash"] not in used][:8])]
    assert len(test) == 8

    target = EXP / "data/dar/mx_scale"
    target.mkdir(parents=True, exist_ok=True)
    texts = {"train": lines(final_train), "dev": lines(final_dev), "test": lines(test)}
    (target / f"{cli.model}_train.jsonl").write_text(texts["train"])
    (target / f"{cli.model}_dev64.jsonl").write_text(texts["dev"])
    (target / f"{cli.model}_test8.jsonl").write_text(texts["test"])
    slim = lambda rows: lines([{key: row[key] for key in KEEP if key not in ("problem", "answer")} for row in rows])      # noqa: E731
    (target / f"{cli.model}_train.index.jsonl").write_text(slim(final_train))
    (target / f"{cli.model}_dev64.index.jsonl").write_text(slim(final_dev))
    prefixes = {str(count): digest(lines(final_train[:count])) for count in (64, 128, 256, 384, 512, 768, 1024, 1536, 2048) if count <= length}
    record = {"written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "command": "scripts/mx_scale_pool.py", "model": cli.model,
              "candidates": cli.candidates, "candidate_manifest": manifest, "review": cli.review, "verdict_files": files,
              "review_counts": {"with_verdict": len(reviewed), "rejected": len(rejected),
                                "reject_categories": dict(collections.Counter(str(verdicts[key]["why"]) if str(verdicts[key]["why"]) in CATEGORIES
                                                                              else "hash sample: ill posed or gold wrong" for key in rejected)),
                                "hash_sample_of_64": {f"{a}, {b}": n for (a, b), n in sorted(sample_stats.items())}},
              "replacements": replacements, "replaced": dict(collections.Counter(item["role"] for item in replacements)),
              "extension_questions_moved_forward": sorted(taken_from_extension), "unfilled": holes,
              "train_questions": length, "main_questions": MAIN, "extension_questions": length - MAIN, "dev_questions": len(final_dev),
              "bands_main": dict(collections.Counter(row["bucket"] for row in final_train[:MAIN])),
              "train_file": f"data/dar/mx_scale/{cli.model}_train.jsonl", "train_sha256": digest(texts["train"]), "prefix_sha256": prefixes,
              "dev_file": f"data/dar/mx_scale/{cli.model}_dev64.jsonl", "dev_sha256": digest(texts["dev"]),
              "index_sha256": {"train": digest(slim(final_train)), "dev": digest(slim(final_dev))},
              "text_in_repository": "no: the source dataset states no licence; the index files hold hashes and source ids",
              "residual": "questions without a keyword flag were not read one by one; the hash sample estimates their defect rate"}
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    (EXP / f"configs/dar/mx_scale_pool_{cli.model}_test8.json").write_text(json.dumps({
        "written": record["written"], "purpose": "GPU test of the trainer's resume and export paths; easy-band questions left over after freezing, in no training or development list",
        "train_sha256": digest(texts["test"]), "prefix_sha256": {"8": digest(texts["test"])}, "hashes": [row["hash"] for row in test]}, indent=1) + "\n")
    print(json.dumps({key: record[key] for key in ("review_counts", "replaced", "train_questions", "extension_questions", "unfilled", "bands_main")}, indent=1))
    print("reserves left", {band: len(rows) for band, rows in spare.items()}, "moved from the extension", len(taken_from_extension))


if __name__ == "__main__":
    main()
