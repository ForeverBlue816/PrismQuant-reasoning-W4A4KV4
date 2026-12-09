# PrismQuant on reasoning LLMs at W4A4KV4 — results

Status: **in progress** (last update 2026-12-09). M1 E1 is nearly complete; E2(b), E3 evaluation and M2 have not run yet.
Rows marked "partial" will change.

- M1 = `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, M2 = `Qwen/Qwen3-4B-Thinking-2507`
- Benchmark: `HuggingFaceH4/MATH-500` (M1: all 500 problems; M2: fixed 200-problem subset, seed 0, `configs/m2_subset_seed0_200.json`)
- Generation, M1: chat template, temperature 0.6, top-p 0.95, max 32,768 new tokens (the settings stated in the RECAP paper), seed 0
- Grading: last `\boxed{}` in the output, `math_equal` from `math-evaluation-harness` (`third_party/math_eval`), the same for every run

## E1. Baseline accuracy

### M1 (500 problems)

| Run | Problems done | Accuracy | Mean tokens | Median tokens | % at max_new_tokens |
|---|---|---|---|---|---|
| BF16 | 500 / 500 | **86.4** (432) | 4,551 | 2,569 | 1.6 |
| FlatQuant W4A4KV4 | 412 / 500 (partial) | between 58.0 and 75.6; 290 correct so far | pending | pending | pending |
| PrismQuant W4A4KV4, default calibration (C0) | 493 / 500 (partial) | between 81.6 and 83.0; 408 correct so far | pending | pending | pending |

Reference numbers from the RECAP paper (arXiv 2610.15259, Table 1, R1-1.5B, W4A4KV4, MATH-500): BF16 84.7, FlatQuant 66.1, RECAP 79.4.
RECAP itself was not run: its repository contains no code yet.

The partial rows are bounds: the lower bound counts every unfinished problem as wrong, the upper bound as right.
Every unfinished FlatQuant problem is a trace that was already past 12,000 generated tokens when its job hit the
time limit; of the 102 FlatQuant traces of that length that have finished, 2 are correct. The final FlatQuant number is
therefore expected at 58 to 59.

**Check against the paper (plan: stop if FlatQuant on M1 is more than 4 points from 66.1).** FlatQuant here lands about
7.7 points below the paper's 66.1, so the check fails and the remaining experiments are on hold. What differs:

- The paper says its R1 baseline numbers "follow Liu et al. (2025a, Table 1)". That pipeline
  (`ruikangliu/Quantized-Reasoning-Models`, `scripts/quantization/flatquant.sh`) calibrates FlatQuant for this model with
  `--a_asym` and `--seqlen 4096`. The run here follows the FlatQuant repository's own Qwen2.5 W4A4KV4 script, as the
  plan asks: symmetric activations and 2048-token calibration windows.
- The paper averages three runs; this is one run with seed 0.
- The paper does not state its prompt, inference framework or grader. BF16 here is 1.7 points above the paper's BF16.

How FlatQuant fails here: 288 of the 308 traces shorter than 4,000 tokens are correct; almost every other trace never
terminates and degenerates into repeated filler tokens.

### M2

Not started.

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

Plot: pending (needs (b)).

### M2

Not started.

## E3. Calibration data swap (PrismQuant, M1)

Calibration sequences: 32 sequences of 8,192 tokens (262,144 tokens, the same total as the default 128 x 2,048).
All calibration problems come from MATH train; none is in MATH-500.

| Setting | Calibration sequences | Quantized | Accuracy | E2(b) |
|---|---|---|---|---|
| C0 | default: WikiText-2, 128 x 2,048 | yes | see E1 | pending |
| C1 | BF16 reasoning traces, 32 x 8,192 | yes | pending | pending |
| C2 | traces of the C1-quantized model on the same 32 problems, 32 x 8,192 | yes | pending | pending |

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
3. **FlatQuant on M2 (not run yet).** FlatQuant has no Qwen3 adapter. `scripts/fq_qwen3_adapter.py` ports its Qwen2.5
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

## Run log

- `logs/commands.log`: exact command, Slurm job, GPU type and harness commit of every run.
- `logs/commit_map.tsv`: commits recorded before 2026-12-09 refer to the working history; this file maps them to the
  commits of this repository (raw Slurm logs and raw trace shards were removed from the history).
- `runs/<experiment>/<run>/`: `graded_traces.jsonl.gz` (prompt, full output, token count, extracted answer, correct),
  `summary.json`, `meta*.json` (arguments, versions, checkpoint).
- `runs/quantize/`: one record per quantized model (command, flags, calibration, control results).
