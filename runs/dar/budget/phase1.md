# Budget-accuracy curves of the Phase 1 traces (section 7.2)

Recomputed on CPU from the stored graded traces by `scripts/analysis/dar_budget.py`; nothing was generated, cut or regraded. M1 = DeepSeek-R1-Distill-Qwen-1.5B, M2 = Qwen3-4B-Thinking-2507, M3 = DeepSeek-R1-Distill-Qwen-7B. FlatQuant is listed where a complete run exists: M1 on both benchmarks and M2 on the 200 round-1 MATH-500 questions (given as its own question set with all three methods on the same 200 questions).

- Acc(B) = mean over the questions of [final graded answer correct and generated length <= B]. A correct number that appears before the budget does not count; no trace is cut or forced to answer.
- Budget area = trapezoid integral of Acc(B) in percent over log2(B) across 2,048, 4,096, 8,192, 12,288, 16,384, 24,576, 32,768, divided by 4; in percentage points.
- Intervals: 95% percentile intervals, 20,000 paired bootstrap resamples of the questions, `numpy.random.default_rng(20261221)`, conditional on the one decoding per question.
- Figures: `plots/dar_budget_curves_phase1.png`, `plots/dar_budget_diff_8k_24k.png`. Per-question M2 AIME table: `runs/dar/budget/m2_aime_16k.csv`. All numbers: `runs/dar/budget/phase1.json`.

## Check against the Phase 1 report

All 119 within-budget counts (7 question sets, every complete method, seven budgets) are identical to the counts printed in `runs/phase1/tables.md` and stored in `runs/phase1/phase1.json`. The count at 32,768 equals the number of finally correct answers in every run.

Metric test (`scripts/test_dar_budget.py`): M2 AIME-120 counts give a budget area of 21.95 for BF16 and 18.24 for PrismQuant C0, difference 3.71; the same values come out of the traces.

## 1. Budget area and paired differences

| group | questions | BF16 | PrismQuant C0 | C0 - BF16 | FlatQuant | FlatQuant - BF16 | C0 - FlatQuant |
|---|---|---|---|---|---|---|---|
| M1 MATH-500 | 500 | 73.81 | 70.11 | -3.70 [-5.97, -1.44] | 55.45 | -18.36 [-21.67, -15.12] | +14.66 [+11.38, +18.04] |
| M2 MATH-500 | 500 | 67.17 | 67.13 | -0.04 [-1.38, +1.29] | - | - | - |
| M3 MATH-500 | 500 | 79.40 | 78.73 | -0.67 [-2.25, +0.93] | - | - | - |
| M1 AIME-120 | 120 | 17.25 | 11.94 | -5.30 [-10.31, -0.34] | 2.29 | -14.95 [-20.16, -10.08] | +9.65 [+5.24, +14.44] |
| M2 AIME-120 | 120 | 21.95 | 18.24 | -3.71 [-5.55, -1.86] | - | - | - |
| M3 AIME-120 | 120 | 27.70 | 25.05 | -2.65 [-6.59, +1.28] | - | - | - |
| M2 MATH-500 (original 200) | 200 | 69.87 | 68.76 | -1.11 [-3.31, +1.02] | 63.91 | -5.96 [-8.19, -3.82] | +4.85 [+2.69, +7.10] |

Accuracy within 16,384 and within 32,768 tokens (percent), with the paired differences in points.

| group | BF16 16K | C0 16K | C0 - BF16, 16K | BF16 32K | C0 32K | C0 - BF16, 32K |
|---|---|---|---|---|---|---|
| M1 MATH-500 | 85.6 | 81.4 | -4.2 [-7.0, -1.4] | 86.4 | 81.8 | -4.6 [-7.4, -1.8] |
| M2 MATH-500 | 89.6 | 87.6 | -2.0 [-4.2, +0.0] | 95.6 | 94.0 | -1.6 [-3.0, -0.4] |
| M3 MATH-500 | 91.8 | 91.4 | -0.4 [-2.4, +1.6] | 92.2 | 91.6 | -0.6 [-2.6, +1.4] |
| M1 AIME-120 | 26.7 | 17.5 | -9.2 [-16.7, -1.7] | 26.7 | 17.5 | -9.2 [-16.7, -1.7] |
| M2 AIME-120 | 45.0 | 31.7 | -13.3 [-20.0, -6.7] | 70.0 | 67.5 | -2.5 [-9.2, +3.3] |
| M3 AIME-120 | 45.0 | 40.8 | -4.2 [-12.5, +4.2] | 45.8 | 42.5 | -3.3 [-11.7, +5.0] |
| M2 MATH-500 (original 200) | 90.5 | 87.5 | -3.0 [-7.0, +0.5] | 95.0 | 93.5 | -1.5 [-4.0, +0.5] |

FlatQuant pairs, paired differences in points.

| group | pair | budget area | 16K accuracy | 32K accuracy |
|---|---|---|---|---|
| M1 MATH-500 | FlatQuant - BF16 | -18.36 [-21.67, -15.12] | -27.6 [-31.8, -23.6] | -28.0 [-32.2, -24.0] |
| M1 MATH-500 | PrismQuant C0 - FlatQuant | +14.66 [+11.38, +18.04] | +23.4 [+19.4, +27.4] | +23.4 [+19.4, +27.4] |
| M1 AIME-120 | FlatQuant - BF16 | -14.95 [-20.16, -10.08] | -24.2 [-31.7, -16.7] | -24.2 [-31.7, -16.7] |
| M1 AIME-120 | PrismQuant C0 - FlatQuant | +9.65 [+5.24, +14.44] | +15.0 [+9.2, +21.7] | +15.0 [+9.2, +21.7] |
| M2 MATH-500 (original 200) | FlatQuant - BF16 | -5.96 [-8.19, -3.82] | -5.0 [-8.5, -1.5] | -3.0 [-6.0, -0.5] |
| M2 MATH-500 (original 200) | PrismQuant C0 - FlatQuant | +4.85 [+2.69, +7.10] | +2.0 [-1.5, +5.5] | +1.5 [-0.5, +4.0] |

## 2. Curves, endings and cost per group

Correct within each budget: count (percent). Natural end = the generation stopped by itself; at the limit = it reached 32,768 generated tokens. Tokens per correct = all generated tokens of the run divided by the finally correct answers.

| group | method | 2,048 | 4,096 | 8,192 | 12,288 | 16,384 | 24,576 | 32,768 | budget area | natural end | at the limit | mean tokens | tokens per correct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 MATH-500 | BF16 | 177 (35.4) | 334 (66.8) | 407 (81.4) | 423 (84.6) | 428 (85.6) | 432 (86.4) | 432 (86.4) | 73.81 | 492 (98.4%) | 8 (1.6%) | 4,551 | 5,268 |
| M1 MATH-500 | PrismQuant C0 | 159 (31.8) | 317 (63.4) | 394 (78.8) | 402 (80.4) | 407 (81.4) | 408 (81.6) | 409 (81.8) | 70.11 | 494 (98.8%) | 6 (1.2%) | 4,817 | 5,889 |
| M1 MATH-500 | FlatQuant | 186 (37.2) | 290 (58.0) | 290 (58.0) | 290 (58.0) | 290 (58.0) | 291 (58.2) | 292 (58.4) | 55.45 | 459 (91.8%) | 41 (8.2%) | 10,323 | 17,677 |
| M2 MATH-500 | BF16 | 146 (29.2) | 230 (46.0) | 344 (68.8) | 416 (83.2) | 448 (89.6) | 473 (94.6) | 478 (95.6) | 67.17 | 497 (99.4%) | 3 (0.6%) | 6,434 | 6,730 |
| M2 MATH-500 | PrismQuant C0 | 150 (30.0) | 245 (49.0) | 342 (68.4) | 401 (80.2) | 438 (87.6) | 469 (93.8) | 470 (94.0) | 67.13 | 494 (98.8%) | 6 (1.2%) | 6,641 | 7,065 |
| M3 MATH-500 | BF16 | 205 (41.0) | 357 (71.4) | 437 (87.4) | 453 (90.6) | 459 (91.8) | 461 (92.2) | 461 (92.2) | 79.40 | 500 (100.0%) | 0 (0.0%) | 3,747 | 4,065 |
| M3 MATH-500 | PrismQuant C0 | 201 (40.2) | 355 (71.0) | 429 (85.8) | 453 (90.6) | 457 (91.4) | 458 (91.6) | 458 (91.6) | 78.73 | 499 (99.8%) | 1 (0.2%) | 3,919 | 4,278 |
| M1 AIME-120 | BF16 | 1 (0.8) | 12 (10.0) | 21 (17.5) | 30 (25.0) | 32 (26.7) | 32 (26.7) | 32 (26.7) | 17.25 | 107 (89.2%) | 13 (10.8%) | 15,374 | 57,653 |
| M1 AIME-120 | PrismQuant C0 | 0 (0.0) | 8 (6.7) | 17 (14.2) | 21 (17.5) | 21 (17.5) | 21 (17.5) | 21 (17.5) | 11.94 | 102 (85.0%) | 18 (15.0%) | 15,931 | 91,034 |
| M1 AIME-120 | FlatQuant | 1 (0.8) | 3 (2.5) | 3 (2.5) | 3 (2.5) | 3 (2.5) | 3 (2.5) | 3 (2.5) | 2.29 | 77 (64.2%) | 43 (35.8%) | 25,402 | 1,016,085 |
| M2 AIME-120 | BF16 | 0 (0.0) | 0 (0.0) | 10 (8.3) | 29 (24.2) | 54 (45.0) | 77 (64.2) | 84 (70.0) | 21.95 | 92 (76.7%) | 28 (23.3%) | 20,135 | 28,765 |
| M2 AIME-120 | PrismQuant C0 | 0 (0.0) | 1 (0.8) | 6 (5.0) | 22 (18.3) | 38 (31.7) | 70 (58.3) | 81 (67.5) | 18.24 | 103 (85.8%) | 17 (14.2%) | 20,954 | 31,043 |
| M3 AIME-120 | BF16 | 1 (0.8) | 14 (11.7) | 36 (30.0) | 48 (40.0) | 54 (45.0) | 55 (45.8) | 55 (45.8) | 27.70 | 112 (93.3%) | 8 (6.7%) | 13,942 | 30,419 |
| M3 AIME-120 | PrismQuant C0 | 1 (0.8) | 11 (9.2) | 33 (27.5) | 44 (36.7) | 49 (40.8) | 51 (42.5) | 51 (42.5) | 25.05 | 117 (97.5%) | 3 (2.5%) | 13,753 | 32,359 |
| M2 MATH-500 (original 200) | BF16 | 62 (31.0) | 107 (53.5) | 142 (71.0) | 170 (85.0) | 181 (90.5) | 187 (93.5) | 190 (95.0) | 69.87 | 199 (99.5%) | 1 (0.5%) | 6,112 | 6,434 |
| M2 MATH-500 (original 200) | PrismQuant C0 | 61 (30.5) | 107 (53.5) | 141 (70.5) | 163 (81.5) | 175 (87.5) | 186 (93.0) | 187 (93.5) | 68.76 | 196 (98.0%) | 4 (2.0%) | 6,620 | 7,080 |
| M2 MATH-500 (original 200) | FlatQuant | 53 (26.5) | 95 (47.5) | 125 (62.5) | 151 (75.5) | 171 (85.5) | 183 (91.5) | 184 (92.0) | 63.91 | 196 (98.0%) | 4 (2.0%) | 7,478 | 8,128 |

## 3. M2 AIME-120 at 16,384 tokens, question by question

A question is "within" for a method when its final answer is correct and its generation has at most 16,384 tokens.

| questions | n | both within | only BF16 within | only C0 within | neither | BF16 within | C0 within | net BF16 - C0 |
|---|---|---|---|---|---|---|---|---|
| all 120 | 120 | 36 | 18 | 2 | 64 | 54 | 38 | +16 |
| both finally correct at 32K | 75 | 36 | 16 | 1 | 22 | 52 | 37 | +15 |
| only BF16 finally correct | 9 | 0 | 2 | 0 | 7 | 2 | 0 | +2 |
| only C0 finally correct | 6 | 0 | 0 | 1 | 5 | 0 | 1 | -1 |
| neither finally correct | 30 | 0 | 0 | 0 | 30 | 0 | 0 | +0 |

Net difference at 16K: 54 - 38 = +16 questions. Of these, +15 come from the 75 questions both methods finally answer correctly but with different lengths (16 where only BF16 is within 16K against 1 where only C0 is), and +1 from the questions only one method finally answers correctly (2 of BF16's 9 within 16K against 1 of C0's 6).

## 4. C0 - BF16 between 8,192 and 24,576 tokens, in steps of 512

Difference in Acc(B), points. Final = the difference at 32,768, the gap in final accuracy; most negative - final is the part of the deepest gap that is not a gap in final accuracy. Half-depth range: the budgets around the most negative point where the difference is at least half as negative; the last column counts all grid points (of 33) that deep. Figure: `plots/dar_budget_diff_8k_24k.png`.

| group | at 8,192 | most negative (at B) | most positive (at B) | at 24,576 | final (32,768) | most negative - final | mean over the grid | half-depth range | grid points at half depth |
|---|---|---|---|---|---|---|---|---|---|
| M1 MATH-500 | -2.6 | -4.8 (24,576) | -2.6 (8,192) | -4.8 | -4.6 | -0.2 | -4.25 | 8,192 to 24,576 | 33 |
| M2 MATH-500 | -0.4 | -4.6 (14,336) | -0.4 (8,192) | -0.8 | -1.6 | -3.0 | -1.93 | 11,264 to 15,872 | 12 |
| M3 MATH-500 | -1.6 | -1.6 (8,192) | +0.2 (14,336) | -0.6 | -0.6 | -1.0 | -0.58 | 8,192 to 9,728 | 8 |
| M1 AIME-120 | -3.3 | -9.2 (14,336) | -3.3 (8,192) | -9.2 | -9.2 | +0.0 | -7.98 | 10,752 to 24,576 | 29 |
| M2 AIME-120 | -3.3 | -15.0 (17,408) | -0.8 (9,728) | -5.8 | -2.5 | -12.5 | -7.22 | 13,824 to 20,992 | 15 |
| M3 AIME-120 | -2.5 | -5.0 (14,336) | +0.8 (9,216) | -3.3 | -3.3 | -1.7 | -3.56 | 10,240 to 24,576 | 30 |

M2 AIME-120 on the grid, every 2,048 tokens: difference in questions (points) [pointwise 95% interval].

| B | 8,192 | 10,240 | 12,288 | 14,336 | 16,384 | 18,432 | 20,480 | 22,528 | 24,576 |
|---|---|---|---|---|---|---|---|---|---|
| C0 - BF16 | -4 (-3.3) [-8.3, +0.8] | -2 (-1.7) [-5.8, +2.5] | -7 (-5.8) [-10.8, -1.7] | -11 (-9.2) [-15.0, -3.3] | -16 (-13.3) [-20.0, -6.7] | -11 (-9.2) [-15.8, -2.5] | -11 (-9.2) [-15.8, -2.5] | -7 (-5.8) [-12.5, +0.0] | -7 (-5.8) [-12.5, +0.8] |

## 5. Questions both methods answer correctly at 32K: length (conditional, descriptive)

Conditional on the final outcome of both runs, so this describes the traces and is not an effect estimate; intervals resample within the subset. The traces store text only, without token ids, so the split at the first `</think>` is in **characters** (thinking = characters before the marker, answer = characters after it, end-of-turn marker removed); the total is in exact generated tokens. The token split in the last two columns is approximate: each trace's tokens allotted to the two segments in proportion to their characters.

| group | both correct | mean tokens BF16 / C0 | C0 - BF16, tokens | C0 longer / BF16 longer | thinking, characters | answer, characters | thinking, tokens (approx.) | answer, tokens (approx.) |
|---|---|---|---|---|---|---|---|---|
| M1 MATH-500 | 394 | 2,970 / 3,079 | +110 [-104, +335] | 209 / 185 | +128 [-407, +693] | -23 [-47, +1] | +107 [-103, +330] | +2 [-7, +12] |
| M2 MATH-500 | 469 | 5,908 / 5,977 | +69 [-174, +318] | 252 / 217 | +12 [-667, +709] | -82 [-116, -49] | +88 [-154, +337] | -19 [-32, -7] |
| M3 MATH-500 | 447 | 3,021 / 3,101 | +80 [-90, +259] | 229 / 218 | +260 [-195, +726] | -0 [-20, +20] | +83 [-84, +260] | -3 [-11, +5] |
| M1 AIME-120 | 15 | 5,015 / 5,228 | +213 [-1,717, +2,107] | 9 / 6 | +116 [-4,403, +4,379] | +12 [-219, +202] | +209 [-1,725, +2,124] | +4 [-87, +84] |
| M2 AIME-120 | 75 | 14,683 / 16,509 | +1,826 [+1,059, +2,609] | 55 / 20 | +5,504 [+3,475, +7,580] | -373 [-501, -251] | +1,987 [+1,224, +2,771] | -162 [-211, -113] |
| M3 AIME-120 | 40 | 5,898 / 6,370 | +472 [-365, +1,229] | 27 / 13 | +871 [-1,517, +2,944] | +100 [-6, +238] | +426 [-418, +1,189] | +46 [-4, +113] |

Per method, all questions of the set: traces that contain `</think>`, and traces with a repeated tail. Repeated tail = the last 2,000 characters of the output (end-of-turn marker removed) contain some 200-character substring at 3 or more different start positions (overlaps allowed).

| group | method | with `</think>` | repeated tail | repeated tail among traces at the limit | repeated tail among natural ends |
|---|---|---|---|---|---|
| M1 MATH-500 | BF16 | 493 (98.6%) | 2 (0.4%) | 2 of 8 | 0 of 492 |
| M1 MATH-500 | PrismQuant C0 | 494 (98.8%) | 4 (0.8%) | 4 of 6 | 0 of 494 |
| M1 MATH-500 | FlatQuant | 325 (65.0%) | 68 (13.6%) | 11 of 41 | 57 of 459 |
| M2 MATH-500 | BF16 | 497 (99.4%) | 0 (0.0%) | 0 of 3 | 0 of 497 |
| M2 MATH-500 | PrismQuant C0 | 494 (98.8%) | 0 (0.0%) | 0 of 6 | 0 of 494 |
| M3 MATH-500 | BF16 | 500 (100.0%) | 0 (0.0%) | 0 of 0 | 0 of 500 |
| M3 MATH-500 | PrismQuant C0 | 499 (99.8%) | 1 (0.2%) | 1 of 1 | 0 of 499 |
| M1 AIME-120 | BF16 | 107 (89.2%) | 4 (3.3%) | 3 of 13 | 1 of 107 |
| M1 AIME-120 | PrismQuant C0 | 102 (85.0%) | 11 (9.2%) | 11 of 18 | 0 of 102 |
| M1 AIME-120 | FlatQuant | 9 (7.5%) | 37 (30.8%) | 8 of 43 | 29 of 77 |
| M2 AIME-120 | BF16 | 93 (77.5%) | 0 (0.0%) | 0 of 28 | 0 of 92 |
| M2 AIME-120 | PrismQuant C0 | 105 (87.5%) | 0 (0.0%) | 0 of 17 | 0 of 103 |
| M3 AIME-120 | BF16 | 112 (93.3%) | 3 (2.5%) | 3 of 8 | 0 of 112 |
| M3 AIME-120 | PrismQuant C0 | 117 (97.5%) | 2 (1.7%) | 2 of 3 | 0 of 117 |
| M2 MATH-500 (original 200) | BF16 | 199 (99.5%) | 0 (0.0%) | 0 of 1 | 0 of 199 |
| M2 MATH-500 (original 200) | PrismQuant C0 | 196 (98.0%) | 0 (0.0%) | 0 of 4 | 0 of 196 |
| M2 MATH-500 (original 200) | FlatQuant | 196 (98.0%) | 0 (0.0%) | 0 of 4 | 0 of 196 |
