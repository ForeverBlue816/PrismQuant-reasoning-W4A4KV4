# Phase 1: PrismQuant C0 on a 7B model and on all of MATH-500 and AIME-120 for M2 — final

Status (2026-12-21): **complete.** Every BF16 and PrismQuant C0 run on MATH-500 and AIME-120 for M1, M2 and M3 is
generated and graded; the last one (M2 PrismQuant C0 on AIME-120) finished on 2026-12-18. FlatQuant rows are the runs
that existed before this phase.

Accuracy, seed 0, at most 32,768 new tokens; difference with a 95% interval paired by question.

| model | benchmark | BF16 | PrismQuant C0 | PrismQuant C0 − BF16 [95%] | FlatQuant |
|---|---|---|---|---|---|
| M1, R1-Distill-Qwen-1.5B | MATH-500 | 86.4 (432) | 81.8 (409) | −4.6 [−7.4, −1.8] | 58.4 (292) |
| M1, R1-Distill-Qwen-1.5B | AIME-120 | 26.7 (32) | 17.5 (21) | −9.2 [−16.7, −1.7] | 2.5 (3) |
| M2, Qwen3-4B-Thinking | MATH-500 | 95.6 (478) | 94.0 (470) | −1.6 [−3.0, −0.4] | 92.0 on the round-1 200 (184), not run on the other 300 |
| M2, Qwen3-4B-Thinking | AIME-120 | 70.0 (84) | 67.5 (81) | −2.5 [−9.2, +3.3] | not run |
| M3, R1-Distill-Qwen-7B | MATH-500 | 92.2 (461) | 91.6 (458) | −0.6 [−2.6, +1.4] | not run |
| M3, R1-Distill-Qwen-7B | AIME-120 | 45.8 (55) | 42.5 (51) | −3.3 [−11.7, +5.0] | not run |

- On M2's round-1 200 questions: BF16 95.0, PrismQuant C0 93.5, FlatQuant 92.0; PrismQuant C0 − FlatQuant +1.5 [−0.5, +4.0].
- M2 on AIME-120 within token budgets: PrismQuant C0 is 13.3 points behind BF16 at 16,384 tokens (38 against 54
  correct) and 2.5 behind at 32,768; it uses +1,826 [+1,051, +2,600] tokens more on the 75 questions both answer correctly.
- Calibration: PrismQuant C0 0.26 GPU-hours on M1 and 0.42 on M3; FlatQuant 0.80 and 3.71.

- M1 = `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, M2 = `Qwen/Qwen3-4B-Thinking-2507`,
  M3 = `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (new in this phase)
- Benchmarks: MATH-500 (all 500 questions) and AIME-120 (`data/aime120.jsonl`)
- Methods: BF16 (reference) and PrismQuant C0 at W4A4KV4 (default calibration, 128 x 2,048 WikiText-2 tokens).
  FlatQuant is kept at its existing complete runs (M1 MATH-500, M1 AIME-120, M2 on its round-1 200 questions); nothing
  was generated, re-evaluated or calibrated for it in this phase
- Generation: seed 0, each model's sampling settings from round 1 (M3 uses M1's: temperature 0.6, top-p 0.95), at most
  32,768 new tokens, the same grader as before. Existing traces are reused: M2's round-1 200 questions were not
  generated again, only the other 300 (`configs/m2_rest_300.json`)
- Budgets: 2,048, 4,096, 8,192, 12,288, 16,384, 24,576, 32,768 generated tokens. A question counts within a budget B
  if its one recorded generation is correct and has at most B tokens; nothing is cut off or made to answer early
- Intervals: questions resampled in pairs by index, 20,000 resamples, `numpy.random.default_rng(20261213)`, conditional
  on the one decoding per question. The subsets "both exceed B" and "both correct" are conditional and descriptive

## Status of the runs

<!-- include: runs/phase1/status.md -->

Status at 2026-12-21 10:14 UTC. GPU time is the elapsed time of all jobs of the run, one GPU per job, including jobs that were preempted or failed.

| model | benchmark | questions | method | completed (distinct questions) | graded | correct | jobs: finished / other | running or queued job ids | GPU-hours |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-7B | MATH-500 | all 500 | BF16 | 500 of 500 | yes | 461 | 4 / 9 | - | 7.1 |
| DeepSeek-R1-Distill-Qwen-7B | MATH-500 | all 500 | PrismQuant C0 | 500 of 500 | yes | 458 | 8 / 0 | - | 8.0 |
| DeepSeek-R1-Distill-Qwen-7B | MATH-500 | all 500 | FlatQuant | not run (FlatQuant is kept at its existing results) | | | | | |
| DeepSeek-R1-Distill-Qwen-7B | AIME-120 | all 120 | BF16 | 120 of 120 | yes | 55 | 2 / 2 | - | 11.3 |
| DeepSeek-R1-Distill-Qwen-7B | AIME-120 | all 120 | PrismQuant C0 | 120 of 120 | yes | 51 | 4 / 1 | - | 6.2 |
| DeepSeek-R1-Distill-Qwen-7B | AIME-120 | all 120 | FlatQuant | not run (FlatQuant is kept at its existing results) | | | | | |
| Qwen3-4B-Thinking-2507 | MATH-500 | additional 300 | BF16 | 300 of 300 | yes | 288 | 3 / 1 | - | 6.6 |
| Qwen3-4B-Thinking-2507 | MATH-500 | additional 300 | PrismQuant C0 | 300 of 300 | yes | 283 | 6 / 27 | - | 26.7 |
| Qwen3-4B-Thinking-2507 | MATH-500 | additional 300 | FlatQuant | 132 of 300 | no |  | 0 / 9 | - | 13.2 |
| Qwen3-4B-Thinking-2507 | MATH-500 | original 200 | BF16 | 200 of 200 | yes | 190 | 2 / 18 | - | 19.3 |
| Qwen3-4B-Thinking-2507 | MATH-500 | original 200 | PrismQuant C0 | 200 of 200 | yes | 187 | 4 / 8 | - | 12.8 |
| Qwen3-4B-Thinking-2507 | MATH-500 | original 200 | FlatQuant | 200 of 200 | yes | 184 | 4 / 2 | - | 24.6 |
| Qwen3-4B-Thinking-2507 | AIME-120 | all 120 | BF16 | 120 of 120 | yes | 84 | 2 / 14 | - | 25.0 |
| Qwen3-4B-Thinking-2507 | AIME-120 | all 120 | PrismQuant C0 | 120 of 120 | yes | 81 | 4 / 22 | - | 63.2 |
| Qwen3-4B-Thinking-2507 | AIME-120 | all 120 | FlatQuant | not run (FlatQuant is kept at its existing results) | | | | | |
| DeepSeek-R1-Distill-Qwen-1.5B | MATH-500 | all 500 | BF16 | 500 of 500 | yes | 432 | 2 / 10 | - | 6.1 |
| DeepSeek-R1-Distill-Qwen-1.5B | MATH-500 | all 500 | PrismQuant C0 | 500 of 500 | yes | 409 | 3 / 5 | - | 23.6 |
| DeepSeek-R1-Distill-Qwen-1.5B | MATH-500 | all 500 | FlatQuant | 500 of 500 | yes | 292 | 4 / 6 | - | 29.3 |
| DeepSeek-R1-Distill-Qwen-1.5B | AIME-120 | all 120 | BF16 | 120 of 120 | yes | 32 | 2 / 6 | - | 5.3 |
| DeepSeek-R1-Distill-Qwen-1.5B | AIME-120 | all 120 | PrismQuant C0 | 120 of 120 | yes | 21 | 4 / 22 | - | 10.6 |
| DeepSeek-R1-Distill-Qwen-1.5B | AIME-120 | all 120 | FlatQuant | 120 of 120 | yes | 3 | 4 / 1 | - | 15.8 |

| task | state | job ids (state, elapsed) |
|---|---|---|
| rq-quant-m3c0 | done | 1783982 (out_of_memory, 0 min), 1784082 (out_of_memory, 19 min), 1784214 (cancelled, 0 min), 1784433 (out_of_memory, 5 min), 1784603 (out_of_memory, 5 min), 1784824 (out_of_memory, 5 min), 1784937 (out_of_memory, 5 min), 1784978 (cancelled, 0 min), 1785403 (completed, 25 min) |
| rq-verify-m3c0 | done | 1785475 (completed, 18 min) |
| rq-r4pair | done | 1785686 (completed, 13 min) |

<!-- /include -->

## M3 PrismQuant C0 checkpoint

**Memory.** Six quantization jobs ended OUT_OF_MEMORY at the same stage: after the rotation calibration and the
rotation-only control had passed, the pipeline's GPTQ stage moves the whole float32 model (30 GB) to host memory, and
a one-GPU job here gets 33 GB of host memory with the 96 GB cards and 22 GB with the 48 GB cards. The scheduler's
accounting holds no peak host memory for those jobs. The seventh job (1785403) keeps every module on the GPU during
GPTQ (`scripts/pq_pipeline.py --keep-model-on-gpu`); the arithmetic is the pipeline's, only the place where idle layers
wait differs. It finished in 25 min with a peak of 35.0 GiB allocated (36.8 GiB reserved) on the GPU. The driver had
resubmitted the failing configuration because it compared a truncated job state; that is fixed, a failed job now
stops its task with the stage, the memory and the end of its output written to a hold file, and the quantization and
verification scripts write their stage and peak host and GPU memory to disk every 20 s.

**Verification before generation** (`scripts/pq_verify.py`, job 1785475, `runs/phase1/verify/m3_prismquant_c0.json`).
The M3 PrismQuant generation runs are submitted only when all five checks pass; all five passed.

| check | result |
|---|---|
| 4-bit grid of the stored weights | 28 layer files, 196 matrices, 50,978,816 groups of 128 input columns, at most 16 distinct values in a group |
| rotation-only equivalence (float32, no quantizer) | largest logit difference 2.2e-3, perplexity difference 6.0e-5, round-trip relative error 8.5e-7 |
| configuration after reload | GPTQ `g128_asym`, activations `asymmetric_g128`, KV: KIVI-style INT4 with a 32-token window, 252 hooks installed |
| finite logits | 4.5e10 logit values over 146 windows of 2,048 tokens, none non-finite (largest magnitude 43.4); none non-finite on the incremental path with a KV cache |
| reload consistency | the harness loader used for generation and the pipeline's own evaluation give the same NLL on every window (difference 0) |

WikiText-2 test perplexity (146 windows of 2,048 tokens): float32 23.401, weights only (W4) 23.438, W4A4KV4 24.301.
On the first window the incremental path (512-token chunks with a KV cache, as in generation) has NLL 2.837 and the
full-sequence pass 2.818.

## Results (complete and graded runs only)

<!-- include: runs/phase1/tables.md -->

### DeepSeek-R1-Distill-Qwen-7B, MATH-500, all 500

| method | completed | correct | accuracy | only this / only BF16 correct | only this / only FlatQuant correct | tokens per correct | tokens on questions that end wrong (share) | mean tokens | median | p90 | at the limit | no final answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 500 | 461 | **92.2** | - | - | 4,065 | 399,291 (21.3%) | 3,747 | 2,431 | 7,813 | 0 (0.0%) | 0 (0.0%) |
| PrismQuant C0 | 500 | 458 | **91.6** | 11 / 14 | - | 4,278 | 493,504 (25.2%) | 3,919 | 2,471 | 8,285 | 1 (0.2%) | 1 (0.2%) |
| FlatQuant | not run | | | | | | | | | | | |

Correct completions within each token budget: count (accuracy; difference from BF16 in points).

| method | 2,048 | 4,096 | 8,192 | 12,288 | 16,384 | 24,576 | 32,768 |
|---|---|---|---|---|---|---|---|
| BF16 | 205 (41.0) | 357 (71.4) | 437 (87.4) | 453 (90.6) | 459 (91.8) | 461 (92.2) | 461 (92.2) |
| PrismQuant C0 | 201 (40.2; -0.8) | 355 (71.0; -0.4) | 429 (85.8; -1.6) | 453 (90.6; +0.0) | 457 (91.4; -0.4) | 458 (91.6; -0.6) | 458 (91.6; -0.6) |

Long generations: number (of which correct in the end), and generated tokens beyond each length (share of all generated tokens).

| method | longer than 8,192 | longer than 12,288 | longer than 16,384 | tokens beyond 8,192 | tokens beyond 12,288 | tokens beyond 16,384 | all tokens |
|---|---|---|---|---|---|---|---|
| BF16 | 44 (24 correct) | 20 (8 correct) | 9 (2 correct) | 232,115 (12.4%) | 117,035 (6.2%) | 56,515 (3.0%) | 1,873,747 |
| PrismQuant C0 | 53 (29 correct) | 23 (5 correct) | 14 (1 correct) | 296,698 (15.1%) | 159,572 (8.1%) | 81,725 (4.2%) | 1,959,484 |

Paired bootstrap over the same 500 question indices: difference and 95% interval (accuracy in points, tokens per correct in %).

| quantity | PrismQuant C0 - BF16 |
|---|---|
| final accuracy | -0.6 [-2.6, +1.4] |
| correct within 2,048 | -0.8 [-4.4, +2.8] |
| correct within 4,096 | -0.4 [-3.6, +2.8] |
| correct within 8,192 | -1.6 [-4.0, +0.8] |
| correct within 12,288 | +0.0 [-2.0, +2.0] |
| correct within 16,384 | -0.4 [-2.4, +1.6] |
| correct within 24,576 | -0.6 [-2.6, +1.4] |
| tokens per correct question | +5.3% [-2.8, +14.2] |

Generated tokens, PrismQuant C0 - BF16, mean paired difference per question with 95% interval: all 500 questions +171 [-99, +454] (sum +85,737); the 447 questions both answer correctly +80 [-92, +258]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: PrismQuant C0 / BF16 / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | -2 [-28, +24] | +174 [-95, +452] | 295 / 292 / 250 | +310 [-217, +853] | -1 [-30, +27] | +81 [-86, +255] |
| 4,096 | +16 [-49, +84] | +155 [-100, +423] | 136 / 135 / 101 | +697 [-422, +1,843] | +18 [-53, +89] | +62 [-83, +214] |
| 8,192 | +42 [-81, +167] | +129 [-87, +356] | 53 / 44 / 32 | -408 [-3,116, +2,377] | +34 [-92, +158] | +46 [-39, +140] |
| 12,288 | +86 [-75, +252] | +85 [-94, +269] | 23 / 20 / 10 | +442 [-2,530, +3,078] | +64 [-88, +217] | +16 [-24, +65] |
| 16,384 | +121 [-76, +328] | +50 [-80, +185] | 14 / 9 / 4 | -1,332 [-6,612, +2,826] | +72 [-96, +242] | +8 [+0, +24] |
| 24,576 | +167 [-75, +421] | +5 [-47, +58] | 3 / 3 / 0 | - | +80 [-92, +258] | +0 [+0, +0] |

### DeepSeek-R1-Distill-Qwen-7B, AIME-120, all 120

| method | completed | correct | accuracy | only this / only BF16 correct | only this / only FlatQuant correct | tokens per correct | tokens on questions that end wrong (share) | mean tokens | median | p90 | at the limit | no final answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 120 | 55 | **45.8** | - | - | 30,419 | 1,284,374 (76.8%) | 13,942 | 10,738 | 29,017 | 8 (6.7%) | 8 (6.7%) |
| PrismQuant C0 | 120 | 51 | **42.5** | 11 / 15 | - | 32,359 | 1,268,564 (76.9%) | 13,753 | 11,662 | 27,668 | 3 (2.5%) | 3 (2.5%) |
| FlatQuant | not run | | | | | | | | | | | |

Correct completions within each token budget: count (accuracy; difference from BF16 in points).

| method | 2,048 | 4,096 | 8,192 | 12,288 | 16,384 | 24,576 | 32,768 |
|---|---|---|---|---|---|---|---|
| BF16 | 1 (0.8) | 14 (11.7) | 36 (30.0) | 48 (40.0) | 54 (45.0) | 55 (45.8) | 55 (45.8) |
| PrismQuant C0 | 1 (0.8; +0.0) | 11 (9.2; -2.5) | 33 (27.5; -2.5) | 44 (36.7; -3.3) | 49 (40.8; -4.2) | 51 (42.5; -3.3) | 51 (42.5; -3.3) |

Long generations: number (of which correct in the end), and generated tokens beyond each length (share of all generated tokens).

| method | longer than 8,192 | longer than 12,288 | longer than 16,384 | tokens beyond 8,192 | tokens beyond 12,288 | tokens beyond 16,384 | all tokens |
|---|---|---|---|---|---|---|---|
| BF16 | 75 (19 correct) | 58 (7 correct) | 42 (1 correct) | 837,704 (50.1%) | 574,604 (34.3%) | 379,375 (22.7%) | 1,673,046 |
| PrismQuant C0 | 80 (18 correct) | 58 (7 correct) | 42 (2 correct) | 784,756 (47.6%) | 512,488 (31.1%) | 304,895 (18.5%) | 1,650,320 |

Paired bootstrap over the same 120 question indices: difference and 95% interval (accuracy in points, tokens per correct in %).

| quantity | PrismQuant C0 - BF16 |
|---|---|
| final accuracy | -3.3 [-11.7, +5.0] |
| correct within 2,048 | +0.0 [+0.0, +0.0] |
| correct within 4,096 | -2.5 [-7.5, +2.5] |
| correct within 8,192 | -2.5 [-8.3, +2.5] |
| correct within 12,288 | -3.3 [-10.8, +4.2] |
| correct within 16,384 | -4.2 [-12.5, +4.2] |
| correct within 24,576 | -3.3 [-11.7, +5.0] |
| tokens per correct question | +6.4% [-16.7, +36.7] |

Generated tokens, PrismQuant C0 - BF16, mean paired difference per question with 95% interval: all 120 questions -189 [-1,557, +1,187] (sum -22,726); the 40 questions both answer correctly +472 [-366, +1,236]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: PrismQuant C0 / BF16 / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | +4 [+0, +12] | -193 [-1,561, +1,183] | 119 / 119 / 119 | -195 [-1,588, +1,181] | +12 [+0, +36] | +460 [-374, +1,225] |
| 4,096 | +36 [+1, +75] | -225 [-1,590, +1,153] | 109 / 105 / 102 | -332 [-1,956, +1,294] | +96 [-5, +204] | +376 [-444, +1,115] |
| 8,192 | +252 [+68, +442] | -441 [-1,766, +893] | 80 / 75 / 69 | -1,382 [-3,352, +593] | +478 [+28, +925] | -6 [-507, +489] |
| 12,288 | +328 [-95, +756] | -518 [-1,642, +594] | 58 / 58 / 43 | -2,169 [-3,841, -537] | +460 [-233, +1,089] | +11 [-205, +231] |
| 16,384 | +431 [-266, +1,125] | -621 [-1,508, +256] | 42 / 42 / 30 | -2,167 [-4,154, -187] | +516 [-313, +1,270] | -44 [-133, +0] |
| 24,576 | +104 [-1,021, +1,241] | -294 [-714, +114] | 16 / 23 / 8 | -798 [-3,462, +1,972] | +472 [-366, +1,236] | +0 [+0, +0] |

### Qwen3-4B-Thinking-2507, MATH-500, additional 300

| method | completed | correct | accuracy | only this / only BF16 correct | only this / only FlatQuant correct | tokens per correct | tokens on questions that end wrong (share) | mean tokens | median | p90 | at the limit | no final answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 300 | 288 | **96.0** | - | - | 6,926 | 146,212 (7.3%) | 6,649 | 5,247 | 14,961 | 2 (0.7%) | 2 (0.7%) |
| PrismQuant C0 | 300 | 283 | **94.3** | 0 / 5 | - | 7,055 | 246,818 (12.4%) | 6,655 | 4,656 | 16,101 | 2 (0.7%) | 2 (0.7%) |
| FlatQuant | not complete: 132 of 300 traces | | | | | | | | | | | |

Correct completions within each token budget: count (accuracy; difference from BF16 in points).

| method | 2,048 | 4,096 | 8,192 | 12,288 | 16,384 | 24,576 | 32,768 |
|---|---|---|---|---|---|---|---|
| BF16 | 84 (28.0) | 123 (41.0) | 202 (67.3) | 246 (82.0) | 267 (89.0) | 286 (95.3) | 288 (96.0) |
| PrismQuant C0 | 89 (29.7; +1.7) | 138 (46.0; +5.0) | 201 (67.0; -0.3) | 238 (79.3; -2.7) | 263 (87.7; -1.3) | 283 (94.3; -1.0) | 283 (94.3; -1.7) |

Long generations: number (of which correct in the end), and generated tokens beyond each length (share of all generated tokens).

| method | longer than 8,192 | longer than 12,288 | longer than 16,384 | tokens beyond 8,192 | tokens beyond 12,288 | tokens beyond 16,384 | all tokens |
|---|---|---|---|---|---|---|---|
| BF16 | 93 (86 correct) | 47 (42 correct) | 24 (21 correct) | 516,685 (25.9%) | 246,604 (12.4%) | 113,823 (5.7%) | 1,994,780 |
| PrismQuant C0 | 93 (82 correct) | 53 (45 correct) | 27 (20 correct) | 572,931 (28.7%) | 274,898 (13.8%) | 108,706 (5.4%) | 1,996,507 |

Paired bootstrap over the same 300 question indices: difference and 95% interval (accuracy in points, tokens per correct in %).

| quantity | PrismQuant C0 - BF16 |
|---|---|
| final accuracy | -1.7 [-3.3, -0.3] |
| correct within 2,048 | +1.7 [-1.7, +5.0] |
| correct within 4,096 | +5.0 [+1.0, +9.3] |
| correct within 8,192 | -0.3 [-4.0, +3.3] |
| correct within 12,288 | -2.7 [-5.7, +0.3] |
| correct within 16,384 | -1.3 [-3.7, +1.0] |
| correct within 24,576 | -1.0 [-2.7, +0.7] |
| tokens per correct question | +1.9% [-3.0, +7.2] |

Generated tokens, PrismQuant C0 - BF16, mean paired difference per question with 95% interval: all 300 questions +6 [-286, +306] (sum +1,727); the 283 questions both answer correctly -80 [-362, +208]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: PrismQuant C0 / BF16 / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | +7 [-14, +29] | -1 [-289, +295] | 207 / 213 / 196 | +78 [-358, +515] | +4 [-18, +27] | -84 [-365, +203] |
| 4,096 | -78 [-153, -3] | +84 [-185, +361] | 157 / 174 / 144 | +423 [-94, +958] | -77 [-156, +1] | -3 [-265, +264] |
| 8,192 | -182 [-352, -15] | +187 [-35, +419] | 93 / 93 / 77 | +694 [-72, +1,475] | -171 [-350, +8] | +91 [-117, +297] |
| 12,288 | -89 [-295, +114] | +94 [-90, +290] | 53 / 47 / 40 | +104 [-1,138, +1,419] | -87 [-303, +131] | +7 [-159, +167] |
| 16,384 | +23 [-215, +261] | -17 [-164, +142] | 27 / 24 / 19 | -657 [-2,659, +1,631] | +33 [-214, +286] | -113 [-234, -13] |
| 24,576 | -6 [-279, +276] | +11 [-34, +77] | 4 / 4 / 2 | -240 [-481, +0] | -63 [-340, +222] | -17 [-43, +0] |

### Qwen3-4B-Thinking-2507, MATH-500, original 200

| method | completed | correct | accuracy | only this / only BF16 correct | only this / only FlatQuant correct | tokens per correct | tokens on questions that end wrong (share) | mean tokens | median | p90 | at the limit | no final answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 200 | 190 | **95.0** | - | 7 / 1 | 6,434 | 161,505 (13.2%) | 6,112 | 3,642 | 13,932 | 1 (0.5%) | 1 (0.5%) |
| PrismQuant C0 | 200 | 187 | **93.5** | 1 / 4 | 4 / 1 | 7,080 | 265,135 (20.0%) | 6,620 | 3,556 | 16,157 | 4 (2.0%) | 4 (2.0%) |
| FlatQuant | 200 | 184 | **92.0** | 1 / 7 | - | 8,128 | 324,349 (21.7%) | 7,478 | 4,660 | 16,795 | 4 (2.0%) | 4 (2.0%) |

Correct completions within each token budget: count (accuracy; difference from BF16 in points).

| method | 2,048 | 4,096 | 8,192 | 12,288 | 16,384 | 24,576 | 32,768 |
|---|---|---|---|---|---|---|---|
| BF16 | 62 (31.0) | 107 (53.5) | 142 (71.0) | 170 (85.0) | 181 (90.5) | 187 (93.5) | 190 (95.0) |
| PrismQuant C0 | 61 (30.5; -0.5) | 107 (53.5; +0.0) | 141 (70.5; -0.5) | 163 (81.5; -3.5) | 175 (87.5; -3.0) | 186 (93.0; -0.5) | 187 (93.5; -1.5) |
| FlatQuant | 53 (26.5; -4.5) | 95 (47.5; -6.0) | 125 (62.5; -8.5) | 151 (75.5; -9.5) | 171 (85.5; -5.0) | 183 (91.5; -2.0) | 184 (92.0; -3.0) |

Long generations: number (of which correct in the end), and generated tokens beyond each length (share of all generated tokens).

| method | longer than 8,192 | longer than 12,288 | longer than 16,384 | tokens beyond 8,192 | tokens beyond 12,288 | tokens beyond 16,384 | all tokens |
|---|---|---|---|---|---|---|---|
| BF16 | 56 (48 correct) | 25 (20 correct) | 13 (9 correct) | 325,153 (26.6%) | 164,336 (13.4%) | 90,211 (7.4%) | 1,222,390 |
| PrismQuant C0 | 55 (46 correct) | 33 (24 correct) | 19 (12 correct) | 437,593 (33.1%) | 259,513 (19.6%) | 149,694 (11.3%) | 1,323,948 |
| FlatQuant | 73 (59 correct) | 45 (33 correct) | 23 (13 correct) | 526,267 (35.2%) | 284,137 (19.0%) | 153,485 (10.3%) | 1,495,550 |

Paired bootstrap over the same 200 question indices: difference and 95% interval (accuracy in points, tokens per correct in %).

| quantity | PrismQuant C0 - BF16 | FlatQuant - BF16 | PrismQuant C0 - FlatQuant |
|---|---|---|---|
| final accuracy | -1.5 [-4.0, +0.5] | -3.0 [-6.0, -0.5] | +1.5 [-0.5, +4.0] |
| correct within 2,048 | -0.5 [-5.0, +4.0] | -4.5 [-9.5, +0.5] | +4.0 [-1.0, +9.0] |
| correct within 4,096 | +0.0 [-4.5, +4.5] | -6.0 [-10.5, -2.0] | +6.0 [+0.5, +11.5] |
| correct within 8,192 | -0.5 [-5.0, +4.0] | -8.5 [-13.0, -4.0] | +8.0 [+4.0, +12.5] |
| correct within 12,288 | -3.5 [-7.5, +0.0] | -9.5 [-14.0, -5.5] | +6.0 [+2.0, +10.0] |
| correct within 16,384 | -3.0 [-6.5, +0.5] | -5.0 [-9.0, -1.5] | +2.0 [-1.5, +5.5] |
| correct within 24,576 | -0.5 [-3.0, +2.0] | -2.0 [-5.0, +0.5] | +1.5 [-1.0, +4.0] |
| tokens per correct question | +10.0% [+2.1, +18.7] | +26.3% [+19.0, +34.2] | -12.9% [-19.1, -6.2] |

Generated tokens, PrismQuant C0 - BF16, mean paired difference per question with 95% interval: all 200 questions +508 [+75, +971] (sum +101,558); the 186 questions both answer correctly +295 [-123, +732]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: PrismQuant C0 / BF16 / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | +4 [-25, +32] | +504 [+73, +966] | 139 / 138 / 127 | +771 [+92, +1,473] | +4 [-28, +35] | +292 [-124, +726] |
| 4,096 | +3 [-84, +92] | +505 [+88, +956] | 93 / 92 / 81 | +1,348 [+381, +2,383] | -9 [-101, +83] | +304 [-93, +724] |
| 8,192 | -54 [-234, +123] | +562 [+184, +977] | 55 / 56 / 45 | +2,232 [+755, +3,714] | -67 [-254, +117] | +362 [+11, +739] |
| 12,288 | +32 [-207, +268] | +476 [+148, +843] | 33 / 25 / 22 | +3,064 [+473, +5,668] | +24 [-229, +270] | +272 [-18, +582] |
| 16,384 | +210 [-81, +511] | +297 [+35, +586] | 19 / 13 / 9 | +1,716 [-1,881, +4,692] | +194 [-117, +512] | +102 [-113, +324] |
| 24,576 | +431 [+26, +861] | +76 [-10, +182] | 7 / 6 / 4 | +3,108 [+908, +5,048] | +316 [-91, +742] | -21 [-62, +8] |

Generated tokens, FlatQuant - BF16, mean paired difference per question with 95% interval: all 200 questions +1,366 [+963, +1,790] (sum +273,160); the 183 questions both answer correctly +1,203 [+842, +1,570]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: FlatQuant / BF16 / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | +29 [+0, +58] | +1,337 [+932, +1,759] | 147 / 138 / 129 | +2,057 [+1,466, +2,671] | +31 [-1, +63] | +1,171 [+815, +1,540] |
| 4,096 | +95 [+6, +183] | +1,271 [+879, +1,678] | 103 / 92 / 88 | +2,606 [+1,803, +3,418] | +97 [+0, +192] | +1,106 [+763, +1,460] |
| 8,192 | +360 [+204, +524] | +1,006 [+644, +1,393] | 73 / 56 / 54 | +2,793 [+1,630, +4,025] | +371 [+200, +549] | +832 [+527, +1,150] |
| 12,288 | +767 [+537, +1,011] | +599 [+281, +953] | 45 / 25 / 25 | +2,811 [+555, +5,179] | +775 [+525, +1,037] | +428 [+187, +690] |
| 16,384 | +1,049 [+770, +1,341] | +316 [+58, +611] | 23 / 13 / 12 | +2,304 [-739, +5,504] | +1,050 [+753, +1,354] | +153 [-5, +345] |
| 24,576 | +1,247 [+892, +1,611] | +119 [+7, +256] | 7 / 6 / 4 | +2,857 [+908, +4,798] | +1,192 [+846, +1,544] | +11 [-37, +69] |

Generated tokens, PrismQuant C0 - FlatQuant, mean paired difference per question with 95% interval: all 200 questions -858 [-1,305, -402] (sum -171,602); the 183 questions both answer correctly -789 [-1,248, -338]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: PrismQuant C0 / FlatQuant / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | -26 [-56, +5] | -832 [-1,277, -380] | 139 / 147 / 129 | -1,225 [-1,897, -537] | -28 [-62, +5] | -760 [-1,218, -311] |
| 4,096 | -93 [-191, +6] | -765 [-1,189, -334] | 93 / 103 / 83 | -1,322 [-2,249, -368] | -110 [-214, -4] | -679 [-1,112, -254] |
| 8,192 | -415 [-636, -204] | -443 [-799, -77] | 55 / 73 / 53 | -577 [-1,801, +700] | -447 [-685, -217] | -342 [-695, +16] |
| 12,288 | -735 [-1,035, -453] | -123 [-421, +193] | 33 / 45 / 30 | +533 [-1,216, +2,327] | -759 [-1,077, -454] | -30 [-313, +267] |
| 16,384 | -839 [-1,202, -491] | -19 [-240, +210] | 19 / 23 / 14 | -508 [-2,690, +1,720] | -832 [-1,212, -466] | +44 [-152, +244] |
| 24,576 | -815 [-1,252, -373] | -43 [-121, +17] | 7 / 7 / 5 | -359 [-1,678, +602] | -770 [-1,217, -326] | -19 [-69, +13] |

### Qwen3-4B-Thinking-2507, MATH-500, all 500

| method | completed | correct | accuracy | only this / only BF16 correct | only this / only FlatQuant correct | tokens per correct | tokens on questions that end wrong (share) | mean tokens | median | p90 | at the limit | no final answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 500 | 478 | **95.6** | - | - | 6,730 | 307,717 (9.6%) | 6,434 | 4,728 | 14,064 | 3 (0.6%) | 3 (0.6%) |
| PrismQuant C0 | 500 | 470 | **94.0** | 1 / 9 | - | 7,065 | 511,953 (15.4%) | 6,641 | 4,086 | 16,130 | 6 (1.2%) | 6 (1.2%) |
| FlatQuant | not complete: 332 of 500 traces | | | | | | | | | | | |

Correct completions within each token budget: count (accuracy; difference from BF16 in points).

| method | 2,048 | 4,096 | 8,192 | 12,288 | 16,384 | 24,576 | 32,768 |
|---|---|---|---|---|---|---|---|
| BF16 | 146 (29.2) | 230 (46.0) | 344 (68.8) | 416 (83.2) | 448 (89.6) | 473 (94.6) | 478 (95.6) |
| PrismQuant C0 | 150 (30.0; +0.8) | 245 (49.0; +3.0) | 342 (68.4; -0.4) | 401 (80.2; -3.0) | 438 (87.6; -2.0) | 469 (93.8; -0.8) | 470 (94.0; -1.6) |

Long generations: number (of which correct in the end), and generated tokens beyond each length (share of all generated tokens).

| method | longer than 8,192 | longer than 12,288 | longer than 16,384 | tokens beyond 8,192 | tokens beyond 12,288 | tokens beyond 16,384 | all tokens |
|---|---|---|---|---|---|---|---|
| BF16 | 149 (134 correct) | 72 (62 correct) | 37 (30 correct) | 841,838 (26.2%) | 410,940 (12.8%) | 204,034 (6.3%) | 3,217,170 |
| PrismQuant C0 | 148 (128 correct) | 86 (69 correct) | 46 (32 correct) | 1,010,524 (30.4%) | 534,411 (16.1%) | 258,400 (7.8%) | 3,320,455 |

Paired bootstrap over the same 500 question indices: difference and 95% interval (accuracy in points, tokens per correct in %).

| quantity | PrismQuant C0 - BF16 |
|---|---|
| final accuracy | -1.6 [-3.0, -0.4] |
| correct within 2,048 | +0.8 [-2.0, +3.6] |
| correct within 4,096 | +3.0 [+0.0, +6.2] |
| correct within 8,192 | -0.4 [-3.2, +2.4] |
| correct within 12,288 | -3.0 [-5.4, -0.6] |
| correct within 16,384 | -2.0 [-4.0, +0.0] |
| correct within 24,576 | -0.8 [-2.2, +0.6] |
| tokens per correct question | +5.0% [+0.6, +9.7] |

Generated tokens, PrismQuant C0 - BF16, mean paired difference per question with 95% interval: all 500 questions +207 [-47, +464] (sum +103,285); the 469 questions both answer correctly +69 [-173, +312]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: PrismQuant C0 / BF16 / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | +6 [-12, +23] | +201 [-50, +457] | 346 / 351 / 323 | +350 [-25, +745] | +4 [-15, +23] | +65 [-175, +305] |
| 4,096 | -46 [-104, +11] | +253 [+15, +493] | 250 / 266 / 225 | +756 [+261, +1,264] | -50 [-110, +10] | +119 [-107, +345] |
| 8,192 | -131 [-255, -6] | +337 [+132, +551] | 148 / 149 / 122 | +1,261 [+544, +2,013] | -130 [-262, +0] | +199 [+12, +388] |
| 12,288 | -40 [-197, +118] | +247 [+69, +432] | 86 / 72 / 62 | +1,154 [-113, +2,455] | -43 [-209, +121] | +112 [-38, +265] |
| 16,384 | +98 [-92, +286] | +109 [-33, +257] | 46 / 37 / 28 | +106 [-1,738, +1,994] | +97 [-101, +294] | -28 [-139, +78] |
| 24,576 | +169 [-69, +410] | +37 [-10, +95] | 11 / 10 / 6 | +1,992 [+356, +3,891] | +87 [-149, +326] | -18 [-40, -1] |

### Qwen3-4B-Thinking-2507, AIME-120, all 120

| method | completed | correct | accuracy | only this / only BF16 correct | only this / only FlatQuant correct | tokens per correct | tokens on questions that end wrong (share) | mean tokens | median | p90 | at the limit | no final answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 120 | 84 | **70.0** | - | - | 28,765 | 1,122,624 (46.5%) | 20,135 | 18,070 | 32,768 | 28 (23.3%) | 28 (23.3%) |
| PrismQuant C0 | 120 | 81 | **67.5** | 6 / 9 | - | 31,043 | 1,131,169 (45.0%) | 20,954 | 20,246 | 32,768 | 17 (14.2%) | 17 (14.2%) |
| FlatQuant | not run | | | | | | | | | | | |

Correct completions within each token budget: count (accuracy; difference from BF16 in points).

| method | 2,048 | 4,096 | 8,192 | 12,288 | 16,384 | 24,576 | 32,768 |
|---|---|---|---|---|---|---|---|
| BF16 | 0 (0.0) | 0 (0.0) | 10 (8.3) | 29 (24.2) | 54 (45.0) | 77 (64.2) | 84 (70.0) |
| PrismQuant C0 | 0 (0.0; +0.0) | 1 (0.8; +0.8) | 6 (5.0; -3.3) | 22 (18.3; -5.8) | 38 (31.7; -13.3) | 70 (58.3; -5.8) | 81 (67.5; -2.5) |

Long generations: number (of which correct in the end), and generated tokens beyond each length (share of all generated tokens).

| method | longer than 8,192 | longer than 12,288 | longer than 16,384 | tokens beyond 8,192 | tokens beyond 12,288 | tokens beyond 16,384 | all tokens |
|---|---|---|---|---|---|---|---|
| BF16 | 110 (74 correct) | 91 (55 correct) | 65 (30 correct) | 1,447,509 (59.9%) | 1,030,436 (42.6%) | 702,543 (29.1%) | 2,416,232 |
| PrismQuant C0 | 114 (75 correct) | 98 (59 correct) | 82 (43 correct) | 1,544,178 (61.4%) | 1,113,562 (44.3%) | 741,070 (29.5%) | 2,514,508 |

Paired bootstrap over the same 120 question indices: difference and 95% interval (accuracy in points, tokens per correct in %).

| quantity | PrismQuant C0 - BF16 |
|---|---|
| final accuracy | -2.5 [-9.2, +3.3] |
| correct within 2,048 | +0.0 [+0.0, +0.0] |
| correct within 4,096 | +0.8 [+0.0, +2.5] |
| correct within 8,192 | -3.3 [-8.3, +0.8] |
| correct within 12,288 | -5.8 [-10.8, -1.7] |
| correct within 16,384 | -13.3 [-20.8, -6.7] |
| correct within 24,576 | -5.8 [-12.5, +0.8] |
| tokens per correct question | +7.9% [-4.1, +21.6] |

Generated tokens, PrismQuant C0 - BF16, mean paired difference per question with 95% interval: all 120 questions +819 [-109, +1,732] (sum +98,276); the 75 questions both answer correctly +1,826 [+1,051, +2,600]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: PrismQuant C0 / BF16 / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | +0 [+0, +0] | +819 [-109, +1,732] | 120 / 120 / 120 | +819 [-109, +1,732] | +0 [+0, +0] | +1,826 [+1,051, +2,600] |
| 4,096 | -2 [-6, +0] | +821 [-107, +1,734] | 119 / 120 / 119 | +846 [-95, +1,770] | -3 [-10, +0] | +1,829 [+1,057, +2,604] |
| 8,192 | +13 [-71, +96] | +806 [-114, +1,708] | 114 / 110 / 108 | +858 [-171, +1,860] | +21 [-117, +151] | +1,804 [+1,062, +2,562] |
| 12,288 | +126 [-43, +293] | +693 [-216, +1,591] | 98 / 91 / 90 | +677 [-502, +1,852] | +202 [-69, +468] | +1,624 [+912, +2,354] |
| 16,384 | +498 [+230, +772] | +321 [-532, +1,164] | 82 / 65 / 63 | -375 [-1,720, +1,025] | +782 [+373, +1,204] | +1,043 [+447, +1,672] |
| 24,576 | +1,114 [+533, +1,701] | -295 [-804, +209] | 44 / 41 / 32 | -1,166 [-2,179, -143] | +1,588 [+910, +2,276] | +238 [-51, +569] |

### DeepSeek-R1-Distill-Qwen-1.5B, MATH-500, all 500

| method | completed | correct | accuracy | only this / only BF16 correct | only this / only FlatQuant correct | tokens per correct | tokens on questions that end wrong (share) | mean tokens | median | p90 | at the limit | no final answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 500 | 432 | **86.4** | - | 144 / 4 | 5,268 | 835,609 (36.7%) | 4,551 | 2,569 | 9,576 | 8 (1.6%) | 6 (1.2%) |
| PrismQuant C0 | 500 | 409 | **81.8** | 15 / 38 | 125 / 8 | 5,889 | 1,103,598 (45.8%) | 4,817 | 2,906 | 10,410 | 6 (1.2%) | 6 (1.2%) |
| FlatQuant | 500 | 292 | **58.4** | 4 / 144 | - | 17,677 | 4,572,797 (88.6%) | 10,323 | 2,518 | 30,264 | 41 (8.2%) | 183 (36.6%) |

Correct completions within each token budget: count (accuracy; difference from BF16 in points).

| method | 2,048 | 4,096 | 8,192 | 12,288 | 16,384 | 24,576 | 32,768 |
|---|---|---|---|---|---|---|---|
| BF16 | 177 (35.4) | 334 (66.8) | 407 (81.4) | 423 (84.6) | 428 (85.6) | 432 (86.4) | 432 (86.4) |
| PrismQuant C0 | 159 (31.8; -3.6) | 317 (63.4; -3.4) | 394 (78.8; -2.6) | 402 (80.4; -4.2) | 407 (81.4; -4.2) | 408 (81.6; -4.8) | 409 (81.8; -4.6) |
| FlatQuant | 186 (37.2; +1.8) | 290 (58.0; -8.8) | 290 (58.0; -23.4) | 290 (58.0; -26.6) | 290 (58.0; -27.6) | 291 (58.2; -28.2) | 292 (58.4; -28.0) |

Long generations: number (of which correct in the end), and generated tokens beyond each length (share of all generated tokens).

| method | longer than 8,192 | longer than 12,288 | longer than 16,384 | tokens beyond 8,192 | tokens beyond 12,288 | tokens beyond 16,384 | all tokens |
|---|---|---|---|---|---|---|---|
| BF16 | 63 (25 correct) | 35 (9 correct) | 23 (4 correct) | 503,091 (22.1%) | 315,398 (13.9%) | 196,721 (8.6%) | 2,275,586 |
| PrismQuant C0 | 64 (15 correct) | 42 (7 correct) | 29 (2 correct) | 590,731 (24.5%) | 381,836 (15.9%) | 235,872 (9.8%) | 2,408,400 |
| FlatQuant | 187 (2 correct) | 185 (2 correct) | 172 (2 correct) | 3,044,391 (59.0%) | 2,283,870 (44.2%) | 1,539,988 (29.8%) | 5,161,679 |

Paired bootstrap over the same 500 question indices: difference and 95% interval (accuracy in points, tokens per correct in %).

| quantity | PrismQuant C0 - BF16 | FlatQuant - BF16 | PrismQuant C0 - FlatQuant |
|---|---|---|---|
| final accuracy | -4.6 [-7.4, -1.8] | -28.0 [-32.0, -24.0] | +23.4 [+19.4, +27.4] |
| correct within 2,048 | -3.6 [-7.4, +0.2] | +1.8 [-2.0, +5.6] | -5.4 [-9.6, -1.4] |
| correct within 4,096 | -3.4 [-7.2, +0.4] | -8.8 [-12.6, -5.0] | +5.4 [+1.6, +9.2] |
| correct within 8,192 | -2.6 [-5.8, +0.6] | -23.4 [-27.2, -19.6] | +20.8 [+16.8, +24.8] |
| correct within 12,288 | -4.2 [-7.0, -1.4] | -26.6 [-30.6, -22.6] | +22.4 [+18.4, +26.4] |
| correct within 16,384 | -4.2 [-7.0, -1.4] | -27.6 [-31.6, -23.6] | +23.4 [+19.4, +27.4] |
| correct within 24,576 | -4.8 [-7.6, -2.0] | -28.2 [-32.4, -24.2] | +23.4 [+19.4, +27.4] |
| tokens per correct question | +11.8% [+1.1, +23.4] | +235.6% [+189.8, +289.2] | -66.7% [-71.3, -61.4] |

Generated tokens, PrismQuant C0 - BF16, mean paired difference per question with 95% interval: all 500 questions +266 [-132, +659] (sum +132,814); the 394 questions both answer correctly +110 [-106, +328]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: PrismQuant C0 / BF16 / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | +2 [-25, +27] | +264 [-129, +656] | 337 / 317 / 278 | +361 [-328, +1,069] | -2 [-35, +29] | +112 [-96, +325] |
| 4,096 | +97 [+21, +173] | +168 [-205, +547] | 162 / 150 / 106 | +755 [-650, +2,204] | +94 [+6, +183] | +15 [-163, +201] |
| 8,192 | +90 [-68, +243] | +175 [-146, +504] | 64 / 63 / 37 | -508 [-3,313, +2,332] | +57 [-99, +211] | +53 [-58, +184] |
| 12,288 | +133 [-84, +343] | +133 [-129, +400] | 42 / 35 / 21 | -1,552 [-4,608, +1,385] | +67 [-121, +251] | +43 [-18, +126] |
| 16,384 | +187 [-77, +445] | +78 [-127, +289] | 29 / 23 / 15 | -1,202 [-4,143, +2,092] | +84 [-119, +285] | +25 [-2, +74] |
| 24,576 | +277 [-59, +614] | -11 [-115, +89] | 12 / 9 / 4 | -1,737 [-5,211, +0] | +109 [-106, +327] | +1 [+0, +2] |

Generated tokens, FlatQuant - BF16, mean paired difference per question with 95% interval: all 500 questions +5,772 [+4,895, +6,670] (sum +2,886,093); the 288 questions both answer correctly -214 [-457, +90]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: FlatQuant / BF16 / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | -41 [-66, -16] | +5,813 [+4,940, +6,703] | 305 / 317 / 263 | +10,918 [+9,551, +12,300] | -84 [-125, -42] | -130 [-363, +168] |
| 4,096 | -44 [-119, +31] | +5,817 [+4,972, +6,676] | 187 / 150 / 122 | +13,279 [+11,458, +15,042] | -289 [-384, -195] | +75 [-120, +349] |
| 8,192 | +690 [+495, +884] | +5,083 [+4,341, +5,837] | 187 / 63 / 60 | +7,757 [+4,930, +10,427] | -355 [-496, -221] | +141 [+0, +367] |
| 12,288 | +1,835 [+1,505, +2,169] | +3,937 [+3,324, +4,558] | 185 / 35 / 34 | +3,267 [+193, +6,243] | -327 [-482, -170] | +113 [+0, +296] |
| 16,384 | +3,086 [+2,609, +3,571] | +2,687 [+2,205, +3,177] | 172 / 23 / 22 | -257 [-3,629, +2,958] | -298 [-472, -111] | +84 [+0, +225] |
| 24,576 | +4,975 [+4,259, +5,706] | +797 [+567, +1,031] | 77 / 9 / 3 | -4,017 [-4,941, -3,222] | -242 [-459, +16] | +28 [+0, +85] |

Generated tokens, PrismQuant C0 - FlatQuant, mean paired difference per question with 95% interval: all 500 questions -5,507 [-6,413, -4,616] (sum -2,753,279); the 284 questions both answer correctly +352 [+23, +622]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: PrismQuant C0 / FlatQuant / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | +42 [+16, +69] | -5,549 [-6,452, -4,664] | 337 / 305 / 262 | -10,173 [-11,583, -8,776] | +76 [+33, +120] | +276 [-50, +535] |
| 4,096 | +142 [+59, +224] | -5,648 [-6,515, -4,798] | 162 / 187 / 120 | -13,206 [-15,059, -11,343] | +380 [+279, +485] | -28 [-317, +185] |
| 8,192 | -599 [-805, -394] | -4,907 [-5,662, -4,173] | 64 / 187 / 61 | -6,736 [-9,006, -4,401] | +473 [+326, +624] | -121 [-353, +40] |
| 12,288 | -1,702 [-2,053, -1,354] | -3,804 [-4,424, -3,200] | 42 / 185 / 39 | -3,163 [-5,618, -547] | +461 [+281, +637] | -109 [-295, +11] |
| 16,384 | -2,898 [-3,397, -2,403] | -2,608 [-3,094, -2,130] | 29 / 172 / 27 | -1,021 [-4,109, +2,210] | +437 [+223, +637] | -85 [-228, +0] |
| 24,576 | -4,698 [-5,449, -3,960] | -809 [-1,043, -581] | 12 / 77 / 1 | -1,068 | +381 [+96, +626] | -29 [-87, +0] |

### DeepSeek-R1-Distill-Qwen-1.5B, AIME-120, all 120

| method | completed | correct | accuracy | only this / only BF16 correct | only this / only FlatQuant correct | tokens per correct | tokens on questions that end wrong (share) | mean tokens | median | p90 | at the limit | no final answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 120 | 32 | **26.7** | - | 29 / 0 | 57,653 | 1,638,519 (88.8%) | 15,374 | 14,371 | 32,768 | 13 (10.8%) | 13 (10.8%) |
| PrismQuant C0 | 120 | 21 | **17.5** | 6 / 17 | 18 / 0 | 91,034 | 1,792,704 (93.8%) | 15,931 | 13,778 | 32,768 | 18 (15.0%) | 18 (15.0%) |
| FlatQuant | 120 | 3 | **2.5** | 0 / 29 | - | 1,016,085 | 3,042,256 (99.8%) | 25,402 | 25,760 | 32,768 | 43 (35.8%) | 115 (95.8%) |

Correct completions within each token budget: count (accuracy; difference from BF16 in points).

| method | 2,048 | 4,096 | 8,192 | 12,288 | 16,384 | 24,576 | 32,768 |
|---|---|---|---|---|---|---|---|
| BF16 | 1 (0.8) | 12 (10.0) | 21 (17.5) | 30 (25.0) | 32 (26.7) | 32 (26.7) | 32 (26.7) |
| PrismQuant C0 | 0 (0.0; -0.8) | 8 (6.7; -3.3) | 17 (14.2; -3.3) | 21 (17.5; -7.5) | 21 (17.5; -9.2) | 21 (17.5; -9.2) | 21 (17.5; -9.2) |
| FlatQuant | 1 (0.8; +0.0) | 3 (2.5; -7.5) | 3 (2.5; -15.0) | 3 (2.5; -22.5) | 3 (2.5; -24.2) | 3 (2.5; -24.2) | 3 (2.5; -24.2) |

Long generations: number (of which correct in the end), and generated tokens beyond each length (share of all generated tokens).

| method | longer than 8,192 | longer than 12,288 | longer than 16,384 | tokens beyond 8,192 | tokens beyond 12,288 | tokens beyond 16,384 | all tokens |
|---|---|---|---|---|---|---|---|
| BF16 | 90 (11 correct) | 69 (2 correct) | 48 (0 correct) | 978,874 (53.1%) | 654,758 (35.5%) | 410,914 (22.3%) | 1,844,908 |
| PrismQuant C0 | 92 (4 correct) | 69 (0 correct) | 49 (0 correct) | 1,012,732 (53.0%) | 674,374 (35.3%) | 437,414 (22.9%) | 1,911,716 |
| FlatQuant | 115 (0 correct) | 113 (0 correct) | 110 (0 correct) | 2,094,107 (68.7%) | 1,628,453 (53.4%) | 1,167,628 (38.3%) | 3,048,256 |

Paired bootstrap over the same 120 question indices: difference and 95% interval (accuracy in points, tokens per correct in %).

| quantity | PrismQuant C0 - BF16 | FlatQuant - BF16 | PrismQuant C0 - FlatQuant |
|---|---|---|---|
| final accuracy | -9.2 [-16.7, -1.7] | -24.2 [-31.7, -16.7] | +15.0 [+9.2, +21.7] |
| correct within 2,048 | -0.8 [-2.5, +0.0] | +0.0 [+0.0, +0.0] | -0.8 [-2.5, +0.0] |
| correct within 4,096 | -3.3 [-9.2, +2.5] | -7.5 [-12.5, -3.3] | +4.2 [-0.8, +9.2] |
| correct within 8,192 | -3.3 [-10.0, +3.3] | -15.0 [-21.7, -9.2] | +11.7 [+6.7, +17.5] |
| correct within 12,288 | -7.5 [-15.0, +0.0] | -22.5 [-30.0, -15.0] | +15.0 [+9.2, +21.7] |
| correct within 16,384 | -9.2 [-16.7, -1.7] | -24.2 [-31.7, -16.7] | +15.0 [+9.2, +21.7] |
| correct within 24,576 | -9.2 [-16.7, -1.7] | -24.2 [-31.7, -16.7] | +15.0 [+9.2, +21.7] |
| tokens per correct question | +57.9% [+5.4, +149.5] | +1662.4% [+670.3, +5965.2] | -91.0% [-100.0, -79.8] |

Generated tokens, PrismQuant C0 - BF16, mean paired difference per question with 95% interval: all 120 questions +557 [-1,358, +2,493] (sum +66,808); the 15 questions both answer correctly +213 [-1,701, +2,121]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: PrismQuant C0 / BF16 / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | +7 [+0, +20] | +550 [-1,365, +2,483] | 120 / 119 / 119 | +554 [-1,367, +2,458] | +54 [+0, +162] | +159 [-1,744, +2,061] |
| 4,096 | +43 [-17, +104] | +514 [-1,392, +2,448] | 111 / 105 / 100 | +227 [-2,017, +2,468] | +210 [-174, +590] | +3 [-1,661, +1,678] |
| 8,192 | +275 [+13, +548] | +282 [-1,539, +2,134] | 92 / 90 / 80 | +62 [-2,359, +2,494] | +388 [-961, +1,729] | -175 [-939, +517] |
| 12,288 | +393 [-130, +927] | +163 [-1,502, +1,834] | 69 / 69 / 49 | +234 [-2,485, +3,009] | +213 [-1,701, +2,121] | +0 [+0, +0] |
| 16,384 | +336 [-515, +1,205] | +221 [-1,156, +1,609] | 49 / 48 / 24 | -640 [-4,132, +2,916] | +213 [-1,701, +2,121] | +0 [+0, +0] |
| 24,576 | +314 [-1,093, +1,739] | +243 [-433, +920] | 24 / 22 / 5 | +79 [+0, +238] | +213 [-1,701, +2,121] | +0 [+0, +0] |

Generated tokens, FlatQuant - BF16, mean paired difference per question with 95% interval: all 120 questions +10,028 [+7,930, +12,131] (sum +1,203,348); the 3 questions both answer correctly -478 [-1,514, +52]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: FlatQuant / BF16 / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | +0 [+0, +1] | +10,028 [+7,930, +12,131] | 119 / 119 / 119 | +10,112 [+7,954, +12,248] | +10 [+0, +29] | -487 [-1,514, +52] |
| 4,096 | +40 [-16, +98] | +9,987 [+7,908, +12,068] | 115 / 105 / 103 | +8,859 [+6,745, +10,985] | -478 [-1,514, +52] | +0 [+0, +0] |
| 8,192 | +734 [+430, +1,056] | +9,294 [+7,354, +11,211] | 115 / 90 / 89 | +6,499 [+4,494, +8,497] | -478 [-1,514, +52] | +0 [+0, +0] |
| 12,288 | +1,914 [+1,314, +2,539] | +8,114 [+6,409, +9,765] | 113 / 69 / 66 | +3,940 [+2,107, +5,757] | -478 [-1,514, +52] | +0 [+0, +0] |
| 16,384 | +3,722 [+2,803, +4,655] | +6,306 [+4,875, +7,715] | 110 / 48 / 43 | +1,184 [-855, +3,132] | -478 [-1,514, +52] | +0 [+0, +0] |
| 24,576 | +7,677 [+6,159, +9,189] | +2,351 [+1,544, +3,162] | 66 / 22 / 16 | +2 [-2,204, +2,199] | -478 [-1,514, +52] | +0 [+0, +0] |

Generated tokens, PrismQuant C0 - FlatQuant, mean paired difference per question with 95% interval: all 120 questions -9,471 [-11,485, -7,408] (sum -1,136,540); the 3 questions both answer correctly +2,241 [+836, +3,081]. Split at each budget B into min(L, B) and max(L - B, 0); the two conditional subsets are descriptive.

| B | all questions: up to B | all questions: beyond B | longer than B: PrismQuant C0 / FlatQuant / both | both longer than B: beyond B | both correct: up to B | both correct: beyond B |
|---|---|---|---|---|---|---|
| 2,048 | +7 [+0, +20] | -9,478 [-11,491, -7,413] | 120 / 119 / 119 | -9,558 [-11,583, -7,483] | +261 [+0, +782] | +1,980 [+54, +3,081] |
| 4,096 | +2 [-57, +66] | -9,473 [-11,468, -7,431] | 111 / 115 / 108 | -9,203 [-11,104, -7,276] | +1,431 [+836, +1,886] | +810 [+0, +1,234] |
| 8,192 | -460 [-743, -188] | -9,011 [-10,890, -7,098] | 92 / 115 / 91 | -7,306 [-9,322, -5,265] | +2,241 [+836, +3,081] | +0 [+0, +0] |
| 12,288 | -1,521 [-2,087, -973] | -7,951 [-9,644, -6,226] | 69 / 113 / 66 | -4,885 [-6,948, -2,773] | +2,241 [+836, +3,081] | +0 [+0, +0] |
| 16,384 | -3,386 [-4,250, -2,519] | -6,085 [-7,544, -4,594] | 49 / 110 / 46 | -2,812 [-5,085, -475] | +2,241 [+836, +3,081] | +0 [+0, +0] |
| 24,576 | -7,363 [-8,780, -5,917] | -2,108 [-2,952, -1,267] | 24 / 66 / 16 | +1,174 [-610, +2,998] | +2,241 [+836, +3,081] | +0 [+0, +0] |

### Cross-model, MATH-500, the same 500 question ids: BF16, PrismQuant C0

| model | BF16: correct (accuracy) | PrismQuant C0: correct (accuracy) | PrismQuant C0 - BF16 (points) | BF16: mean tokens | PrismQuant C0: mean tokens | PrismQuant C0 within 8,192: correct; difference from BF16 (points) |
|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | 432 (86.4) | 409 (81.8) | -4.6 | 4,551 | 4,817 | 394; -2.6 |
| DeepSeek-R1-Distill-Qwen-7B | 461 (92.2) | 458 (91.6) | -0.6 | 3,747 | 3,919 | 429; -1.6 |
| Qwen3-4B-Thinking-2507 | 478 (95.6) | 470 (94.0) | -1.6 | 6,434 | 6,641 | 342; -0.4 |

### Cross-model, MATH-500, the same 200 question ids: BF16, PrismQuant C0, FlatQuant

| model | BF16: correct (accuracy) | PrismQuant C0: correct (accuracy) | FlatQuant: correct (accuracy) | PrismQuant C0 - BF16 (points) | FlatQuant - BF16 (points) | BF16: mean tokens | PrismQuant C0: mean tokens | FlatQuant: mean tokens | PrismQuant C0 within 8,192: correct; difference from BF16 (points) | FlatQuant within 8,192: correct; difference from BF16 (points) |
|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | 171 (85.5) | 162 (81.0) | 123 (61.5) | -4.5 | -24.0 | 4,406 | 4,778 | 10,011 | 158; -3.5 | 122; -21.5 |
| Qwen3-4B-Thinking-2507 | 190 (95.0) | 187 (93.5) | 184 (92.0) | -1.5 | -3.0 | 6,112 | 6,620 | 7,478 | 141; -0.5 | 125; -8.5 |

### Cross-model, AIME-120, the same 120 question ids: BF16, PrismQuant C0

| model | BF16: correct (accuracy) | PrismQuant C0: correct (accuracy) | PrismQuant C0 - BF16 (points) | BF16: mean tokens | PrismQuant C0: mean tokens | PrismQuant C0 within 8,192: correct; difference from BF16 (points) |
|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | 32 (26.7) | 21 (17.5) | -9.2 | 15,374 | 15,931 | 17; -3.3 |
| DeepSeek-R1-Distill-Qwen-7B | 55 (45.8) | 51 (42.5) | -3.3 | 13,942 | 13,753 | 33; -2.5 |
| Qwen3-4B-Thinking-2507 | 84 (70.0) | 81 (67.5) | -2.5 | 20,135 | 20,954 | 6; -3.3 |

### Calibration time and peak GPU memory

| model | method | what was timed | hours on one GPU | peak GPU memory, allocated / reserved (GiB) | GPU |
|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | PrismQuant C0 | the evaluated checkpoint: rotations, rotation-only control and GPTQ on 128 x 2048 WikiText-2 tokens | 0.19 | not recorded |  |
| DeepSeek-R1-Distill-Qwen-1.5B | PrismQuant C0 | repeat of the same calibration, for the cost only: rotations, rotation-only control and GPTQ on 128 x 2048 WikiText-2 tokens | 0.26 | 9.2 / 11.7 | NVIDIA RTX 6000 Ada Generation |
| DeepSeek-R1-Distill-Qwen-1.5B | FlatQuant | the existing checkpoint: 15 epochs on 128 x 2048 WikiText-2 tokens (includes its perplexity check) | 0.80 | not recorded | NVIDIA RTX 6000 Ada Generation |
| DeepSeek-R1-Distill-Qwen-7B | PrismQuant C0 | the evaluated checkpoint: rotations, rotation-only control and GPTQ on 128 x 2048 WikiText-2 tokens | 0.42 | 35.0 / 36.8 | NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition |
| DeepSeek-R1-Distill-Qwen-7B | FlatQuant | the existing checkpoint: 15 epochs on 128 x 2048 WikiText-2 tokens | 3.71 | 28.5 / 34.1 | NVIDIA RTX A6000 |
| Qwen3-4B-Thinking-2507 | PrismQuant C0 | the evaluated checkpoint: rotations, rotation-only control and GPTQ on 128 x 2048 WikiText-2 tokens | 0.35 | not recorded |  |
| Qwen3-4B-Thinking-2507 | PrismQuant C0 | repeat of the same calibration, for the cost only: rotations, rotation-only control and GPTQ on 128 x 2048 WikiText-2 tokens | 0.59 | 19.8 / 23.5 | NVIDIA RTX 6000 Ada Generation |
| Qwen3-4B-Thinking-2507 | FlatQuant | the existing checkpoint: 15 epochs on 128 x 2048 WikiText-2 tokens (includes its perplexity check) | 2.94 | not recorded | NVIDIA A40 |

### PrismQuant C0 checkpoints: reload, configuration, rotation-only equivalence, perplexity

WikiText-2 test, 146 windows of 2,048 tokens, float32 NLL.

| model | layer files | weight groups checked | most distinct values in a group of 128 | rotation-only: max abs logit difference | rotation-only: perplexity difference | PPL float32 | PPL weights only (W4) | PPL W4A4KV4, pipeline evaluation | PPL W4A4KV4, harness reload |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-7B | 28 | 50,978,816 | 16 | 2.24e-03 | 6.01e-05 | 23.401 | 23.438 | 24.301 | 24.301 |

<!-- /include -->

## Deviations

1. **M3 GPTQ keeps the model on the GPU** (see above). Without it the checkpoint cannot be made on this cluster.
2. **M3 float32 jobs run on the 96 GB cards only** (quantization, verification, PrismQuant generation): loading the
   float32 model needs more host memory than a job with a 48 GB card is given.
3. **Longer time limits for the last M2 rows** (2026-12-14): a row that runs to 32,768 tokens does not finish inside
   the 2 h limit first set for the M2 jobs, so the last 12 questions of M2 PrismQuant C0 on MATH-500 were stopped
   repeatedly (two jobs at the time limit, others by preemption). Limits are now 4 to 8 h and the queue that is not
   preempted is tried first. Finished rows were kept; only the missing questions are generated.
4. **FlatQuant on M3 and on M2's additional 300 questions is not reported.** The M3 FlatQuant calibration exists
   (its cost is in the calibration table); its generation was not started. M2 FlatQuant has 132 of the additional 300
   questions and was stopped there; those traces are kept and not used.
