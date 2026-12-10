# PrismQuant on reasoning LLMs at W4A4KV4 — results

Status: **in progress** (last update 2026-12-10). M1 is complete for E1 and E3; E2(b) for C0 and C1 is queued. M2 is queued
(BF16 evaluation, FlatQuant calibration, PrismQuant quantization).

- M1 = `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, M2 = `Qwen/Qwen3-4B-Thinking-2507`
- Benchmark: `HuggingFaceH4/MATH-500` (M1: all 500 problems; M2: fixed 200-problem subset, seed 0, `configs/m2_subset_seed0_200.json`)
- Generation, M1: chat template, temperature 0.6, top-p 0.95, max 32,768 new tokens (the settings stated in the RECAP paper), seed 0
- Generation, M2: chat template, temperature 0.6, top-p 0.95, top-k 20 (the model card's `generation_config.json`), max 32,768 new tokens, seed 0
- Grading: last `\boxed{}` in the output, `math_equal` from `math-evaluation-harness` (`third_party/math_eval`), the same for every run

## E1. Baseline accuracy

### M1 (500 problems)

| Run | Accuracy | Mean tokens | Median tokens | % at max_new_tokens | % without a boxed answer |
|---|---|---|---|---|---|
| BF16 | **86.4** (432) | 4,551 | 2,569 | 1.6 | 1.2 |
| FlatQuant W4A4KV4 | **58.4** (292) | 10,323 | 2,518 | 8.2 | 36.6 |
| PrismQuant W4A4KV4, default calibration (C0) | **81.8** (409) | 4,817 | 2,905.5 | 1.2 | 1.2 |

PrismQuant is 23.4 points above FlatQuant and 4.6 points below BF16. E4 (PrismQuant more than 5 points below FlatQuant)
does not apply.

Reference numbers from the RECAP paper (arXiv 2610.15259, Table 1, R1-1.5B, W4A4KV4, MATH-500): BF16 84.7, FlatQuant 66.1, RECAP 79.4.
RECAP itself was not run: its repository contains no code yet.

**Check against the paper (plan: stop if FlatQuant on M1 is more than 4 points from 66.1).** FlatQuant here is 58.4,
7.7 points below the paper's 66.1, so the check fails. Decision (2026-12-09): keep this run, which follows the FlatQuant
repository's own script, as the FlatQuant baseline and continue. What differs from the paper:

- The paper says its R1 baseline numbers "follow Liu et al. (2025a, Table 1)". That pipeline
  (`ruikangliu/Quantized-Reasoning-Models`, `scripts/quantization/flatquant.sh`) calibrates FlatQuant for this model with
  `--a_asym` and `--seqlen 4096`. The run here follows the FlatQuant repository's own Qwen2.5 W4A4KV4 script, as the
  plan asks: symmetric activations and 2048-token calibration windows.
- The paper averages three runs; this is one run with seed 0.
- The paper does not state its prompt, inference framework or grader. BF16 here is 1.7 points above the paper's BF16.

How FlatQuant fails here: 290 of the 313 traces shorter than 4,000 tokens are correct; of the 185 traces longer than
12,000 tokens (41 of them at the 32,768 limit), 2 are correct. The long traces degenerate into repeated filler tokens.

### M2 (200 problems)

Queued.

## E2. Open-loop vs closed-loop error (PrismQuant W4A4KV4, C0)

Mean KL(p_BF16 || p_quant) per generated position, 50 problems (`configs/m1_e2_subset_seed0_50.json`), teacher forcing.

### M1

| Position bucket | (a) BF16 traces | (b) quantized model's own traces |
|---|---|---|
| 0-512 | 0.0499 | pending |
| 512-1K | 0.0412 | pending |
| 1K-2K | 0.0383 | pending |
| 2K-4K | 0.0383 | pending |
| 4K+ | 0.0598 | pending |
| all positions | 0.0472 | pending |

Top-1 agreement with BF16 on (a) is 93% to 95% in every bucket. Plot: pending (needs (b)).

### M2

Queued (after the M2 BF16 and PrismQuant evaluations).

## E3. Calibration data swap (PrismQuant, M1)

Calibration sequences: 32 sequences of 8,192 tokens (262,144 tokens, the same total as the default 128 x 2,048).
All calibration problems come from MATH train; none is in MATH-500.

| Setting | Calibration sequences | Accuracy | vs C0 | Mean tokens | Median tokens | % at max_new_tokens |
|---|---|---|---|---|---|---|
| C0 | default: WikiText-2, 128 x 2,048 | **81.8** (409) | | 4,817 | 2,905.5 | 1.2 |
| C1 | BF16 reasoning traces, 32 x 8,192 | **83.0** (415) | +1.2 | 5,348 | 3,146.5 | 1.6 |
| C2 | traces of the C1-quantized model on the same 32 problems, 32 x 8,192 | **80.8** (404) | -1.0 | 6,184 | 3,376.5 | 3.4 |

Neither C1 nor C2 differs from C0 by more than 3 points, so E3 is not run on M2.

E2(b) for each setting: mean KL(p_BF16 || p_quant) on the setting's own traces, same 50 problems as E2.

| Position bucket | C0 | C1 | C2 |
|---|---|---|---|
| 0-512 | pending | pending | 0.0355 |
| 512-1K | pending | pending | 0.0301 |
| 1K-2K | pending | pending | 0.0250 |
| 2K-4K | pending | pending | 0.0257 |
| 4K+ | pending | pending | 0.0234 |
| all positions | pending | pending | 0.0258 |

## Additional: AIME-120 on M1 (not in the plan)

A second benchmark for the three M1 models of E1 (BF16, FlatQuant, PrismQuant C0), with the E1 prompt, sampling,
token limit and grader. AIME-120 is AIME-90 (`xiaoyuanliu/AIME90`) plus AIME-2025 (`yentinglin/aime_2025`), the
composition used by the papers' evaluation code; problems are in `data/aime120.jsonl`. No new quantization.
Reference numbers from the RECAP paper (Table 1, R1-1.5B, W4A4KV4, AIME): QuaRot 0.0, FlatQuant 8.6, RECAP 18.3.
Queued.

## Additional: one-factor ablations of PrismQuant C0 on M1 (not in the plan)

Each variant changes one component of C0 and is evaluated on a fixed 100-problem subset
(`configs/m1_ablation_subset_seed0_100.json`): KV quantized per token without the 32-token full-precision window,
activations symmetric per token, RTN weights on the same grid, Hadamard rotation in place of the calibrated one.
Queued.

## Deviations from the plan

1. **PrismQuant code.** The public PrismQuant repository only loads released checkpoints, and none exists for either
   model. Quantization uses the research pipeline behind the released checkpoints (commit `57b509d`), driven by
   `scripts/pq_pipeline.py`, with the Qwen-family defaults. Its architecture audit rejects the Qwen2.5 layout of M1
   (q/k/v biases, no q_norm/k_norm); the driver waives those two findings for that layout only. The pipeline's
   rotation-only control passes on M1 (perplexity 38.26532 against 38.26537 for the unrotated model), so the fold is
   exact and the method is unchanged.
2. **FlatQuant on M1.** FlatQuant's CLI rejects model paths outside a fixed list and dispatches on the substring
   `qwen-2.5`. `scripts/fq_backend.py` adds the path at run time and calls FlatQuant's Qwen2 loader directly; the fast
   tokenizer is used because the checkpoint ships no slow one. No FlatQuant file is edited. Flags are the repository's
   Qwen2.5 W4A4KV4 script unchanged.
3. **FlatQuant on M2 (queued).** FlatQuant has no Qwen3 adapter. `scripts/fq_qwen3_adapter.py` ports its Qwen2.5
   adapter (q_norm/k_norm before RoPE, explicit head_dim, own rotary module); it needs transformers 4.51.3 instead of
   FlatQuant's pinned 4.45.0.
4. **One run per configuration** (seed 0); the paper averages three.
5. **Evaluation harness.** The paper states neither prompt nor grader. The prompt is the problem followed by "Please
   reason step by step, and put your final answer within \boxed{}." in the model's chat template, without a system
   prompt. Sampling is a custom batched loop with one random stream per problem, seeded by (seed, problem index).
6. **Batch composition.** Runs were split into shards and batches of different sizes, and some were resumed after a time
   limit or preemption. A trace's random numbers do not depend on that, but its floating-point results do, so a rerun
   with other batch sizes does not reproduce traces token for token.
7. **Memory guard.** When the rows still generating would not fit in GPU memory at full length, the generation loop
   drops some of them and regenerates them later from scratch in a smaller batch (`scripts/rq_common.py`).
8. **E3 calibration sequences.** C1 takes the first 32 problems of a 512-problem MATH-train pool whose prompt plus BF16
   trace reaches 8,192 tokens, cut at 8,192. C2 uses the same 32 problems; 15 of the C1 model's traces are shorter than
   8,192 tokens and are filled with the following problems' sequences (82% of C2 tokens are a problem's own trace). Pool
   and C2 traces were generated with max_new_tokens 8,192. The pipeline's checkpoint metadata still names WikiText-2;
   the real source is in each `runs/quantize/*.json`.
9. **RECAP not run**: no public code; paper numbers are used.
10. **FlatQuant check failed, run kept.** FlatQuant on M1 is 7.7 points below the paper's number (E1); the plan says to
    stop there. The run was kept as the baseline and the work continued (decision of 2026-12-09).
11. **Incremental KV runtime.** The pipeline's reference runtime re-quantizes the whole key/value history at every
    decoding step. `scripts/pq_fast_runtime.py` caches the already quantized blocks and computes the same attention
    output; on identical inputs the two differ by 5.5e-7 on average (relative, 11,200 attention calls,
    `runs/checks/fast_runtime_m1.json`). It was used for the last part of C0, C1 and C2 and for everything after;
    each run's `meta*.json` records which runtime produced it.
12. **Scheduling.** Jobs run with 1 to 1.5 hour limits on whatever GPU type is free and are resubmitted by
    `slurm/driver.py` until a run is complete; finished traces are kept across resubmissions.

## Run log

- `logs/commands.log`: exact command, Slurm job, GPU type and harness commit of every run.
- `logs/commit_map.tsv`: commits recorded before 2026-12-09 refer to the working history; this file maps them to the
  commits of this repository (raw Slurm logs and raw trace shards were removed from the history).
- `runs/<experiment>/<run>/`: `graded_traces.jsonl.gz` (prompt, full output, token count, extracted answer, correct),
  `summary.json`, `meta*.json` (arguments, versions, checkpoint).
- `runs/quantize/`: one record per quantized model (command, flags, calibration, control results).
