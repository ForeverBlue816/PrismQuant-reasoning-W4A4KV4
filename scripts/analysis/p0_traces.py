#!/usr/bin/env python3
"""Round 2, P0: analysis of existing traces (CPU only).

a) collapse onset of every trace without a boxed answer (zlib ratio of 256-token windows, stride 64);
b) accuracy by the BF16 trace length of the same problem;
c) hesitation words per 1,000 generated tokens on traces under 12,000 tokens.

    python scripts/analysis/p0_traces.py --out runs/round2/p0
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import re
import statistics
import sys
import zlib
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / "scripts"))
import rq_common as rq  # noqa: E402

# run name -> (directory under runs/, model, benchmark, BF16 run of the same benchmark)
RUNS = {
    "M1 MATH-500 BF16": ("e1/m1_bf16", "m1", "e1/m1_bf16"),
    "M1 MATH-500 FlatQuant": ("e1/m1_flatquant", "m1", "e1/m1_bf16"),
    "M1 MATH-500 PrismQuant C0": ("e1/m1_prismquant_c0", "m1", "e1/m1_bf16"),
    "M1 MATH-500 PrismQuant C1": ("e3/m1_prismquant_c1", "m1", "e1/m1_bf16"),
    "M1 MATH-500 PrismQuant C2": ("e3/m1_prismquant_c2", "m1", "e1/m1_bf16"),
    "M1 AIME-120 BF16": ("aime/m1_bf16", "m1", "aime/m1_bf16"),
    "M1 AIME-120 FlatQuant": ("aime/m1_flatquant", "m1", "aime/m1_bf16"),
    "M1 AIME-120 PrismQuant C0": ("aime/m1_prismquant_c0", "m1", "aime/m1_bf16"),
    "M1 ablation: RTN weights": ("ablation/m1_rtn_weights", "m1", "e1/m1_bf16"),
    "M1 ablation: per-token activations": ("ablation/m1_act_per_token", "m1", "e1/m1_bf16"),
    "M1 ablation: RTN + per-token activations": ("ablation/m1_rtn_act_per_token", "m1", "e1/m1_bf16"),
    "M1 ablation: per-token KV": ("ablation/m1_kv_per_token", "m1", "e1/m1_bf16"),
    "M2 MATH-500 (200) BF16": ("e1/m2_bf16", "m2", "e1/m2_bf16"),
    "M2 MATH-500 (200) FlatQuant": ("e1/m2_flatquant", "m2", "e1/m2_bf16"),
    "M2 MATH-500 (200) PrismQuant C0": ("e1/m2_prismquant_c0", "m2", "e1/m2_bf16"),
}
WINDOW, STRIDE, RATIO, SHARE = 256, 64, 0.30, 0.85
LENGTH_BINS = [(0, 1000, "0-1K"), (1000, 2000, "1-2K"), (2000, 3000, "2-3K"), (3000, 4000, "3-4K"),
               (4000, 6000, "4-6K"), (6000, 8000, "6-8K"), (8000, 12000, "8-12K"), (12000, 10 ** 9, "12K+")]
HESITATION = re.compile(r"\b(?:wait|but|maybe|hmm|alternatively|actually|perhaps|however|verify|double-check|hold on|"
                        r"mistake|wrong|let me (?:check|verify|think|reconsider|double-check))\b", re.IGNORECASE)


def load_run(directory: str) -> dict[int, dict]:
    """Graded rows by problem index, with the exact generated token ids from the raw trace files."""
    root = EXP / "runs" / directory
    rows = {row["idx"]: row for row in map(json.loads, gzip.open(root / "graded_traces.jsonl.gz", "rt"))}
    for path in glob.glob(str(root / "traces*.jsonl")):
        for line in open(path):
            if line.strip():
                raw = json.loads(line)
                if raw["idx"] in rows and len(raw["output_ids"]) == rows[raw["idx"]]["n_tokens"]:
                    rows[raw["idx"]]["output_ids"] = raw["output_ids"]
    missing = [idx for idx, row in rows.items() if "output_ids" not in row]
    if missing:
        raise SystemExit(f"{directory}: no token ids for {len(missing)} traces")
    return rows


def onset_of(ids: list[int], tokenizer) -> tuple[int | None, int]:
    """Token position where the trace turns degenerate for good, and the number of windows."""
    starts = list(range(0, max(len(ids) - WINDOW, 0) + 1, STRIDE))
    flags = []
    for start in starts:
        raw = tokenizer.decode(ids[start:start + WINDOW], skip_special_tokens=False).encode("utf-8")
        flags.append(bool(raw) and len(zlib.compress(raw)) / len(raw) < RATIO)
    flags = np.array(flags, dtype=bool)
    remaining = flags[::-1].cumsum()[::-1] / np.arange(len(flags), 0, -1)   # share degenerate from window i on
    hits = np.nonzero(flags & (remaining >= SHARE))[0]
    return (starts[int(hits[0])] if hits.size else None), len(starts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    tokenizers = {key: AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[key]["id"])) for key in ("m1", "m2")}
    loaded = {}
    report = {"window": WINDOW, "stride": STRIDE, "ratio_threshold": RATIO, "share_threshold": SHARE,
              "hesitation_regex": HESITATION.pattern, "runs": {}}
    for name, (directory, model, reference) in RUNS.items():
        for key in (directory, reference):
            if key not in loaded:
                loaded[key] = load_run(key)
        rows, ref = loaded[directory], loaded[reference]
        # a) onset
        onsets = {}
        no_answer = [idx for idx, row in rows.items() if row["pred"] is None]
        for idx in no_answer:
            onset, _ = onset_of(rows[idx]["output_ids"], tokenizers[model])
            if onset is not None:
                onsets[idx] = onset
        values = sorted(onsets.values())
        entry = {"directory": directory, "n": len(rows), "correct": sum(bool(row["correct"]) for row in rows.values()),
                 "no_boxed_answer": len(no_answer), "collapsed": len(values), "onsets": {str(k): v for k, v in onsets.items()}}
        if values:
            q1, median, q3 = (float(np.percentile(values, q)) for q in (25, 50, 75))
            histogram = np.bincount([value // 1000 for value in values], minlength=33).tolist()
            entry.update({"onset_median": median, "onset_q1": q1, "onset_q3": q3, "onset_histogram_1k": histogram,
                          "share_3k_6k": sum(3000 <= value < 6000 for value in values) / len(values)})
            if len(values) >= 3:
                lengths = [ref[idx]["n_tokens"] for idx in onsets]
                picked = [onsets[idx] for idx in onsets]
                entry["corr_onset_bf16_length_pearson"] = float(np.corrcoef(picked, lengths)[0, 1])
                ranks = [np.argsort(np.argsort(series)) for series in (picked, lengths)]
                entry["corr_onset_bf16_length_spearman"] = float(np.corrcoef(ranks[0], ranks[1])[0, 1])
        # b) accuracy by BF16 length
        entry["accuracy_by_bf16_length"] = []
        for low, high, label in LENGTH_BINS:
            members = [idx for idx in rows if low <= ref[idx]["n_tokens"] < high]
            entry["accuracy_by_bf16_length"].append({
                "bin": label, "n": len(members), "correct": sum(bool(rows[idx]["correct"]) for idx in members)})
        # c) hesitation words
        short = [row for row in rows.values() if row["n_tokens"] < 12000]
        tokens = sum(row["n_tokens"] for row in short)
        words = sum(len(HESITATION.findall(row["output"])) for row in short)
        entry.update({"hesitation_traces": len(short), "hesitation_tokens": tokens, "hesitation_words": words,
                      "hesitation_per_1k_tokens": 1000 * words / max(tokens, 1),
                      "median_tokens": statistics.median(row["n_tokens"] for row in rows.values())})
        report["runs"][name] = entry
        print(name, {key: value for key, value in entry.items() if key not in ("onsets", "accuracy_by_bf16_length", "onset_histogram_1k")}, flush=True)
    (out / "p0.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
