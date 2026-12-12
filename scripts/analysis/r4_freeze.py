#!/usr/bin/env python3
"""Round 4: the frozen comparison, written (and committed) before any held-out score exists.

    python scripts/analysis/r4_freeze.py        -> configs/round4/freeze.json
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
LAYERS, ALTERNATIVES, RESERVED = [0, 9, 18, 27], 7, 48


def main() -> None:
    p1a = [json.loads(line) for line in open(EXP / "data/round2/m1_p1a.jsonl")]
    inputs = json.loads((EXP / "data/round2/m1_inputs.json").read_text())
    c1 = json.loads((EXP / "data/m1_c1_tokens_n32_l8192.manifest.json").read_text())
    c1_idx = [entry["idx"] if isinstance(entry, dict) else entry for entry in c1["problems"]]
    held = [row for row in p1a if row["pool_idx"] not in set(c1_idx)]
    overlap = [row for row in p1a if row["pool_idx"] in set(c1_idx)]
    assert len(held) == 22 and len(overlap) == 10 and not set(r["pool_idx"] for r in held) & set(c1_idx)
    used = set(c1_idx) | {row["pool_idx"] for row in p1a} | set(inputs["p1b_targets"])
    lengths = {}
    with gzip.open(EXP / "runs/e3/m1_pool_bf16/graded_traces.jsonl.gz", "rt") as handle:
        for line in handle:
            row = json.loads(line)
            lengths[row["idx"]] = row.get("n_tokens", row.get("generated_tokens"))
    reserved = [idx for idx in sorted(lengths) if idx not in used][:RESERVED]
    freeze = {
        "written": time.strftime("%F %T"),
        "model": "M1 (deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)", "checkpoint": "C0 (pq_work/m1_c0, round 1)",
        "reference": "BF16, default attention (the round-1 reference); teacher forcing on the stored token sequences",
        "seed": 0,
        "fixed": {"chunk": 512, "runtime": "pipeline reference hooks, float32", "activation_group": 128,
                  "weight_group": 128, "kv": "KIVI-style INT4, 32-token residual window",
                  "gptq_calibration": "C0's: 128 WikiText-2 train windows of 2048 tokens, seed 0"},
        "heldout": {"file": "data/round2/m1_p1a.jsonl", "ids": [row["id"] for row in held],
                    "pool_idx": [row["pool_idx"] for row in held],
                    "positions": "the measured positions of each sequence (BF16 trace tokens), as in round 2",
                    "measured_positions": sum(row["n_measure"] for row in held),
                    "note": "the 22 P1(a) prompts outside the C1 calibration problems; used before for diagnostics",
                    "p1a_in_c1_calibration": [row["id"] for row in overlap]},
        "selection": {
            "primary": {"name": "calib_c1", "tokens": "data/m1_c1_tokens_n32_l8192.pt", "pool_idx": c1_idx,
                        "sequences": 32, "length": 8192,
                        "note": "the 32 C1 calibration sequences (train-pool prompts with their BF16 traces)"},
            "secondary": {"name": "calib_wiki", "sequences": 32, "length": 2048,
                          "note": "the first 32 of C0's own GPTQ calibration windows (WikiText-2 train): what a "
                                  "selector limited to C0's calibration data would see; reported, not used for the bundles"},
            "disjoint_from_heldout": True,
            "rule": "per layer, over C0 and the seven alternatives: winner = minimum of the mean over calibration "
                    "prompts of sum_t |W (Q(Rx) - Rx)|^2 / sum_t |W Rx|^2 (A4 only, full-precision weight in the "
                    "mask's basis); worst = the maximum; range_only = minimum mean group range. Ties: lower index.",
            "random_control_mask": 1,
            "stability": "halves of the 32 prompts (first/second, odd/even) and 2,000 resamples of the prompts with replacement"},
        "g2": {"layers": LAYERS, "alternatives": ALTERNATIVES,
               "masks": "row 0 = C0's sign vector; row j = the pipeline's sign vector for base seed j at that layer, "
                        "with the signs of the DC slots (first slot of each group of 128) copied from C0",
               "bundles": {"g2sel": "winner at each layer", "g2range": "range-only choice", "g2worst": "worst mask",
                           "g2rand": "alternative 1 at each layer", "g2c0refit": "C0's masks with the repeated GPTQ fit"},
               "refit": "down_proj of the changed layer only, in the candidate basis, from the same full-precision "
                        "weight and C0's calibration stream; all other matrices are C0's"},
        "g1": {"all_haar": {"r1": "haar", "r2": "haar", "r4": "haar"},
               "all_identity": {"r1": "identity", "r2": "identity", "r4": "identity"},
               "r4_haar": {"r1": "c0", "r2": "c0", "r4": "haar"},
               "r4_identity": {"r1": "c0", "r2": "c0", "r4": "identity"},
               "family": "Haar-distributed dense orthogonal matrices (QR of a Gaussian matrix, float64, sign-fixed), "
                         "seed 0: one R1 for the residual stream, one R2 per layer shared by its heads, one R4 per layer. "
                         "Full GPTQ refit in each basis after the pipeline's rotation-only control.",
               "note": "the pipeline's randomized Hadamard has no construction for the MLP width 8960"},
        "metrics": {"kl": "KL(BF16 || variant), whole vocabulary, T = 1, per measured position",
                    "bins": {"historical": "p_BF16(observed next token) < 0.5", "prospective": "max p_BF16 < 0.5726"},
                    "pairing": "variants paired by prompt; prompt-level differences, token-weighted summaries, "
                               "paired bootstrap over prompts (20,000 draws); tokens are never resampled"},
        "reserved_confirmation": {"pool_idx": reserved, "bf16_trace_tokens": [lengths[idx] for idx in reserved],
                                  "note": "train-pool prompts not in C1/C2 calibration, P1(a) or P1(b); untouched in this round"},
    }
    (EXP / "configs/round4/freeze.json").write_text(json.dumps(freeze, indent=1))
    print(json.dumps({"heldout": freeze["heldout"]["ids"], "measured": freeze["heldout"]["measured_positions"],
                      "reserved": reserved, "reserved_lengths": freeze["reserved_confirmation"]["bf16_trace_tokens"]}))


if __name__ == "__main__":
    main()
