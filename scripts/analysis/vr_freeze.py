#!/usr/bin/env python3
"""V rounding: freeze the design before any held-out result is read. Writes configs/v_rounding/freeze.json."""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP / "scripts"))
import pq_vround  # noqa: E402

ANSWER_SET = 32


def main() -> None:
    r4 = json.loads((EXP / "configs/round4/freeze.json").read_text())
    inputs = json.loads((EXP / "data/round2/m1_inputs.json").read_text())
    pool = {}
    with gzip.open(EXP / "runs/e3/m1_pool_bf16/graded_traces.jsonl.gz", "rt") as handle:
        for line in handle:
            row = json.loads(line)
            pool[row["idx"]] = row
    dev, held, reserved = r4["selection"]["primary"]["pool_idx"], r4["heldout"]["pool_idx"], r4["reserved_confirmation"]["pool_idx"]
    used = set(dev) | set(inputs["p1a_pool_idx"]) | set(inputs["p1b_targets"]) | set(reserved)
    answer = [idx for idx in sorted(pool) if idx not in used and pool[idx]["correct"] and not pool[idx]["hit_max_new_tokens"]][:ANSWER_SET]
    group = 128
    freeze = {
        "written": time.strftime("%F %T"), "commit": subprocess.run(["git", "-C", str(EXP), "rev-parse", "--short", "HEAD"],
                                                                    capture_output=True, text=True).stdout.strip(),
        "question": "After PrismQuant's R2, is the constant direction of a V group special for the later computation, and does "
                    "rounding the V codes jointly (integer sum closest to the real sum) help at the same W4A4KV4 budget?",
        "model": "M1 (deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)", "checkpoint": "C0 (pq_work/m1_c0, round 1), not refit",
        "runtime": "w4a4kv4: GPTQ weights, activations, rotations, K in 32-token chunks, V per token and KV head with the most "
                   "recent 32 tokens at full precision, float32 arithmetic. Only the rounding of V outside that window changes.",
        "variants": {
            "A": {"quant_config": "w4a4kv4_vnearest", "what": "nearest rounding per element (the pipeline's; checked bitwise against it)"},
            "A_repeat": {"quant_config": "w4a4kv4_vnearest", "what": "A once more in the same job on the same GPU: run-to-run scale"},
            "B": {"quant_config": "w4a4kv4_vjoint", "what": "joint rounding: integer sum of the group closest to the real sum"},
            "C": {"quant_config": "w4a4kv4_vsign", "what": "joint rounding in the direction of a fixed random sign vector (mask seed 0)"},
            "C1": {"quant_config": "w4a4kv4_vsign1", "what": "mask seed 1, local replay only (sensitivity)"},
            "C2": {"quant_config": "w4a4kv4_vsign2", "what": "mask seed 2, local replay only (sensitivity)"},
            "V*": {"what": "local replay only: this layer's V not quantized, every other input the same"}},
        "sign_masks": {"rule": "scripts/pq_vround.py sign_mask(seed, layer, kv_head, group): half of the channels -1, one mask per layer "
                               "and KV head, reused for every token and prompt", "base": pq_vround.SIGN_BASE, "main_seed": 0,
                       "sensitivity_seeds": [1, 2], "choice": "seed 0 is the main mask, fixed here; no mask is chosen after results"},
        "layers": [0, 9, 18, 27],
        "sets": {
            "development": {"tokens": "data/m1_c1_tokens_n32_l8192.pt", "pool_idx": dev, "small_sample_rows": [0, 1, 2, 3],
                            "use": "tests, settings, any head selection; never reported as evidence"},
            "heldout_diagnostic": {"file": "data/round2/m1_p1a.jsonl", "ids": r4["heldout"]["ids"], "pool_idx": held,
                                   "use": "the 22 P1(a) prompts outside the development problems (the other 10 P1(a) prompts overlap "
                                          "them and are left out); used before for diagnostics; query positions = the measured positions",
                                   "answer_spans": "2 of the 22 traces end in a correct boxed answer (the others hit their limit or are "
                                                   "wrong), so the answer readout is taken on the answer set below"},
            "answer_set": {"pool_idx": answer, "traces": "runs/e3/m1_pool_bf16",
                           "rule": f"the first {ANSWER_SET} train-pool prompts by index that are outside the development, P1(a), P1(b) and "
                                   "reserved sets and whose BF16 trace ends in a correct boxed answer below the generation limit",
                           "use": "L3 only: NLL of the tokens inside the final \\boxed{} of the BF16 trace given the BF16 prefix; "
                                  "fixed here before any result"},
            "reserved_confirmation": {"pool_idx": reserved, "use": "untouched; confirmation and free generation only if the criteria below are met"}},
        "local_replay": {
            "L1": "rotated V before quantization, taken in the forward pass of A; A, B, C, C1, C2 computed on it. Per layer and KV head: "
                  "squared error along the constant direction u = 1/sqrt(g), in its complement and in total, against the real input and "
                  "against the clipped input; clip rate; share of codes changed. Tokens: every token read at least once outside the window",
            "L2": "same forward pass: the queries, effective keys, mask and attention weights of A are fixed and only V is replaced. "
                  "Error of the attention output against V*, through the effective o_proj weight (frozen linear map), and through the "
                  "real A4 of the o_proj input followed by o_proj. Main quantity: per prompt, the sum over measured query positions of "
                  "the squared projected error, relative to A, all positions and heads summed before the norm",
            "rho": {"definition": "for a source token's V group and its map B to later outputs of the layer (attention weights of the "
                                  "query heads sharing the KV head times the o_proj column blocks): rho = |B u|^2 / |B|_F^2",
                    "per_token": "B stacked over every measured query that reads the token outside the window",
                    "per_pair": "one query at a time, for 2 fixed query offsets in every 512-token chunk",
                    "group": group, "prediction": "MSE ratio B/A = 1 + 2/g - (1 + 1/g) rho; balance point 2/(g+1)",
                    "bins": [0, 0.5 / group, 1 / group, 2 / (group + 1), 0.05, 0.25, 1.0],
                    "weights": "s^2 |B|_F^2 for the predicted ratio of a bin; zero maps excluded and counted",
                    "not_a_pass_mark": "the balance point is a prediction to be tested, not the criterion of success"}},
        "end_to_end": {"L3": "teacher forcing on the same prefixes, 512-token chunks, one job and GPU for A, A_repeat, B, C against BF16: "
                             "full-vocabulary KL(BF16 || variant) at T=1, top-1 disagreement, on all measured positions and on the two "
                             "low-confidence bins of round 4 (p_BF16(next) < 0.5; max p_BF16 < 0.5726); answer NLL on the answer set",
                       "bins": {"p_next_below": 0.5, "p_max_below": 0.5726}},
        "statistics": {"unit": "prompt", "bootstrap": 20000, "rng": "numpy default_rng(20261214)", "interval": "95% percentile, paired by prompt"},
        "decision": {
            "continue_if": "B is better than A and than C, each with a 95% interval excluding zero, on the L2 projected error (with the "
                           "real A4) or on the answer NLL, and the difference is larger than |A_repeat - A|",
            "head_subset": "if only heads with high rho benefit, one fixed head set may be chosen on the development sequences and "
                           "tested once (B on those heads against C on the same heads); no re-selection on confirmation prompts",
            "stop_if": "only the group-mean error falls and neither the projected error nor the answer readout improves, or C is as good",
            "inconclusive": "intervals too wide to tell: reported as insufficient evidence",
            "then": "confirmation on the reserved prompts (prefix metrics, then paired free generation A/B/C) only after 'continue'"},
        "not_in_this_round": ["early-exit training", "new rotation search", "any change to K", "extra residual storage",
                              "removing the full-precision window", "GPTQ refit", "7B model", "full benchmarks"],
    }
    out = EXP / "configs/v_rounding/freeze.json"
    out.write_text(json.dumps(freeze, indent=1))
    print(json.dumps({"answer_set": answer, "lengths": [pool[i]["n_tokens"] for i in answer]}))


if __name__ == "__main__":
    main()
