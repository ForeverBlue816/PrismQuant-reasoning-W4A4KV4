# Rotation and reasoning at W4A4KV4: MATH-500 controls, DAR-Zero, DAR-Lite, mechanism

Models: DeepSeek-R1-Distill-Qwen-1.5B (M1), Qwen3-4B-Thinking-2507 (M2). Instructions of 2026-12-22 (`docs/2026-12-22/START_HERE.md`), frozen in `configs/dar/amendment_4.json` before any result below was read; start commit `d3b10f7`. The MXFP4 W+A reinforcement-learning trial is in `results_mx_wa_rl.md`. Status: 2026-12-23; open items are listed at the end.

## Answers

**1. Do the rotations matter on MATH-500 (M1, 500 questions, 32,768 new tokens)?** Yes, and almost all of it is R1. Replacing only R1 by a Haar matrix costs 10.85 points of budget area [8.12, 13.54] and makes the traces 1.27 times longer on questions both models answer correctly; replacing all three rotations costs 11.14 [8.56, 13.79] and 1.28 times. By the preset rule: on the M1 MATH questions that both answer correctly, C0 is shorter than all-Haar (1.276 [1.199, 1.359]). R2-Haar alone costs 4.50 [2.08, 6.91] and 1.14 times, although its fixed-prefix KL is not above C0's (0.0405 against 0.0410). R4-Haar alone costs 6.67 [3.96, 9.39] and 1.15 times. Every single rotation matters; R1 matters most.

**2. What do joint calibration, per-token weights and learning in a fixed subspace contribute?** Measured by the KL of a floating-point model with only the real INT4 activation error injected at the two R1 entries (selection set, 16 questions):

| step | M1 | M2 |
|---|---|---|
| C0's R1 -> R1 re-estimated in closed form on reasoning traces, x before the norm weight (R_all) | -29.4% [-30.6, -28.2] | -34.9% [-36.8, -33.0] |
| R_all -> both entries with equal weight (R_joint) | -0.7% | +5.7% |
| R_joint -> weight per layer and entry (R_layer) | -3.4% | -4.6% |
| R_layer -> weight per token incl. future targets (R_DAR) | -3.6% (predicted -4.8% [-5.2, -4.3]) | -23.8% (predicted -28.4% [-30.9, -26.0]) |
| per-token weight of the current target only (R_now), predicted against R_layer | -0.1% | +13.6% |
| three permutations of the per-token weights, predicted against R_layer | 0.0%, 0.0%, 0.0% | +1.5%, +2.6%, +3.9% |
| 8 learned rotation angles on top of C0's R1 (DAR-Lite), against C0 | +0.5% [-0.9, +2.2]; random directions -0.4% | not run |

The largest step is the re-estimation itself, and most of it is the coordinate convention: the same data in the original pipeline's convention (after the norm weight) is predicted only 7.6% (M1) and 7.4% (M2) below C0. Per-token weights that include future targets help on M2 and only there; current-target weights and permuted weights do not. All of the per-token gain sits at the q/k/v entry (M2: 0.00359 against 0.00759 for R_layer; gate/up 0.00981 against 0.00981). Learning 8 angles without labels found nothing.

`J_cross` (the interaction of errors at different positions) has no stable sign: over the calibrated rotations it lies between -0.0028 and +0.0044, and the interval of `J_joint` spans 20% to 60% of the KL on either side. `J_diag` is the closest prediction, between 13% below and 4% above the measured KL in all 36 cases; `J_iso` (both entries) is within 2% for the re-estimated rotations on M1, 0% to 11% too high on M2, and 17% (M1) and 46% (M2) too high for C0's R1.

**4. Which line deserves M2?** After matched GPTQ on M2 the full W4A4KV4 fixed-prefix KL is 0.1106 for C0, 0.0899 for R_all (-18.7% [-20.3, -17.0]) and 0.0840 for R_DAR (-24.0% [-25.9, -21.8]). R_DAR is 6.5% [4.0, 8.7] below R_all, short of the 10% gate, so no free generation was run for this line. What is supported is a better conventional calibration of R1; the future-aware weighting adds a smaller, significant KL gain on M2 and none that passes a gate on M1. There is no closed-loop evidence for either: a lower fixed-prefix KL has already failed to shorten reasoning once (C1 against C0, below).

**Why does R_DAR help at the q/k/v entry on M2 and nowhere else? (exploratory, `configs/dar/amendment_6.json`)** Because of one position. Position 0 of the sequence (`<|im_start|>`, the same input vector in every sequence) holds 65% of the future q/k/v weight on M2; 97% of the difference between R_layer and R_DAR, in the prediction and in the measured-error estimate alike, comes from that position. In windows where position 0 lies in a clean floating-point prefix, R_DAR and R_layer give the same q/k/v KL (ratio 1.000 [0.952, 1.046] on M2, 1.000 [0.963, 1.045] on M1); the whole gain is in first windows (0.366 on M2, 0.757 on M1). The gate/up entry has no weight at position 0. So what the future-aware weights protect is the input of the first token, which every later position attends to, and not the history of the reasoning. Section 5.

(Question 3, AIME-120 for MXFP4 W+A before and after training, is answered in `results_mx_wa_rl.md`.)

## 1. MATH-500 rotation controls (M1)

`scripts/analysis/dar_rot_math.py` -> `runs/dar/report/rot_math500_m1.md`, figure `plots/dar_fig3_rotation_math500.png`. Budget area = area under accuracy-within-B over log2 B, B = 2, 4, 8, 12, 16, 24, 32 Ki tokens. Paired bootstrap, 20,000 resamples, seed 20261221.

| run | within 16K | within 32K | budget area | mean tokens | at the limit | repeated tail | hesitation / 1K (< 12K) | P->H (< 12K) | fixed-prefix KL |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 428 | 432 | 73.81 | 4551 | 8 | 2 | 15.94 | 0.1446 | 0 |
| C0 | 407 | 409 | 70.11 | 4817 | 6 | 4 | 19.95 | 0.1810 | 0.0410 |
| C1 | 410 | 415 | 68.52 | 5348 | 8 | 3 | 19.53 | 0.1805 | – |
| all-Haar | 363 | 373 | 58.97 | 8421 | 41 | 26 | 22.89 | 0.2029 | 0.0512 |
| R1-Haar | 361 | 365 | 59.26 | 8730 | 56 | 34 | 21.47 | 0.1852 | 0.0481 |
| R2-Haar | 392 | 395 | 65.61 | 6070 | 15 | 13 | 21.01 | 0.1863 | 0.0405 |
| R4-Haar | 382 | 388 | 63.44 | 6761 | 25 | 21 | 20.97 | 0.1875 | 0.0436 |

| run - C0 | budget area (pp) | within 32K (pp) | length ratio, both correct | only run / only C0 correct |
|---|---|---|---|---|
| BF16 | +3.70 [+1.44, +5.97] | +4.60 [+1.80, +7.40] | 0.976 [0.930, 1.024] | 38 / 15 |
| C1 | -1.58 [-3.97, +0.77] | +1.20 [-1.80, +4.00] | 1.138 [1.081, 1.197] | 31 / 25 |
| all-Haar | -11.14 [-13.79, -8.56] | -7.20 [-10.60, -3.80] | 1.276 [1.199, 1.359] | 20 / 56 |
| R1-Haar | -10.85 [-13.54, -8.12] | -8.80 [-12.40, -5.20] | 1.273 [1.204, 1.349] | 22 / 66 |
| R2-Haar | -4.50 [-6.91, -2.08] | -2.80 [-5.80, +0.20] | 1.142 [1.081, 1.206] | 23 / 37 |
| R4-Haar | -6.67 [-9.39, -3.96] | -4.20 [-7.60, -0.80] | 1.149 [1.087, 1.215] | 27 / 48 |

- A fixed-prefix KL increase of 0.0071 (R1-Haar) and of 0.0102 (all-Haar) give the same closed-loop loss; the KL does not order the two.
- Counterexample to "lower KL, shorter reasoning": C1 has the lower round-2 KL than C0 and writes 1.138 times longer traces on questions both answer correctly.
- C0 against BF16 on questions both answer correctly: 1.024 [0.976, 1.075]; C0 loses accuracy (38 against 15 questions), not length.
- Second counterexample: R2-Haar has a fixed-prefix KL 0.0006 below C0's [0.0000, 0.0011] and loses 4.50 points of budget area [2.08, 6.91], with traces 1.142 times longer [1.081, 1.206] on questions both answer correctly.

## 2. DAR-Zero

`scripts/dar_zero.py`, reports `runs/dar/report/zero_m1.md`, `zero_m2.md` (`scripts/analysis/dar_zero_report.py`). One backward pass per 4096-token window and probe gives w_i = mean_p ||g_pi||^2 for every layer, entry and source token; candidates are the top d/128 eigenvectors of the weighted second moment on the construction set; all are scored on the selection set with the same joint w.

Self-test on the real models: explicit forward against transformers max |d log p| 2.6e-4 (M1); the current-target gradient against per-target derivatives 1e-5 to 3e-5; the implementation constant equals the preset c within 0.1% for both models.

Probe: the weight is concentrated. Top 1% / 5% / 15% of the sources hold 33% / 59% / 82% (M1) and 49% / 69% / 87% (M2) of it; effective sample 2.16% (M1) and 0.05% (M2) of the site tokens. The current target accounts for 54% (M1) and 27% (M2) of the joint weight. The two probe halves agree: subspace overlap 0.998 (M1), 0.918 (M2).

Selection J_iso relative to R_layer, and the measured A4-only KL (both entries):

| candidate | M1 J_iso vs R_layer | M1 KL | M2 J_iso vs R_layer | M2 KL |
|---|---|---|---|---|
| E_own (one subspace per layer and entry) | -11.7% | – | -38.0% | – |
| R_DAR | -4.8% [-5.2, -4.3] | 0.00925 | -28.4% [-30.9, -26.0] | 0.01374 |
| R_now | -0.1% | – | +13.6% | – |
| R_layer | – | 0.00960 | – | 0.01803 |
| R_shuffle 1 / 2 / 3 | 0.0% / 0.0% / 0.0% | – | +2.6% / +3.9% / +1.5% | – |
| R_joint | +1.6% | 0.00994 | +2.8% | 0.01889 |
| R_all | +3.1% | 0.01001 | +3.4% | 0.01787 |
| R_all, original convention | +59.2% | – | +92.9% | – |
| C0's R1 | +72.3% | 0.01417 | +108.3% | 0.02744 |
| R1-Haar | +87.9% | 0.02008 | +204.9% | 0.06382 |

Rules (fixed before the selection pass):

| rule | M1 | M2 |
|---|---|---|
| future pairing: R_DAR at least 5% below R_layer, below R_now and every permutation | not claimed (-4.8%) | claimed (-28.4%) |
| matched GPTQ: locked candidate at least 10% below R_all in J_iso and lower in measured KL | no (-7.6% predicted, -7.5% [-8.7, -6.4] measured) | yes (-30.7% predicted, -23.1% [-25.5, -20.7] measured) |
| online rotation: E_own at least 20% below the best shared candidate | no (-7.3%) | no (-13.5%) |
| free generation: full KL of the locked candidate at least 10% below R_all's | – | no (-6.5% [-8.7, -4.0]) |

Matched GPTQ on M2 (`scripts/analysis/dar_zero_gptq.py` -> `runs/dar/report/zero_gptq_m2.md`; only R1 differs, C0's R2, R4 and recipe):

| checkpoint | full W4A4KV4 KL | vs C0 | activation quantizers off | vs C0 |
|---|---|---|---|---|
| C0 | 0.11059 | – | 0.05360 | – |
| R_all + GPTQ | 0.08987 | -18.7% [-20.3, -17.0] | 0.05239 | -2.2% [-4.9, +0.8] |
| R_DAR + GPTQ | 0.08403 | -24.0% [-25.9, -21.8] | 0.04980 | -7.1% [-9.6, -4.6] |

R_DAR is below R_all on 14 of the 16 sequences. The A4-only gain of 23% shrinks to 6.5% once the weights are quantized as well.

## 3. DAR-Lite (M1)

`scripts/dar_lite.py`, `runs/dar/lite/m1/`. R' = U(theta) R1 with 8 Walsh planes, 16 two-sided SPSA steps on the construction set. Final theta (norm 0.170) on the selection set: A4-only KL 1.005 of C0 [0.991, 1.022]; three random directions of the same norm 0.990, 0.996, 0.996. Gate not met, no GPTQ. C0's A4-only KL here (0.01417) equals the DAR-Zero value for C0.

## 4. Old protocol: single-perturbation selection, M1 blind test

Frozen selections (`runs/dar/select/m1_policy.json`), blind test opened once on 24 sequences (`runs/dar/report/blind_m1.md`). Neither track is selectable; no R4 GPTQ.

| track | Future D+ / C0 | Local | Now | permuted controls | Future / strongest immediate control |
|---|---|---|---|---|---|
| R4 | 0.927 [0.834, 1.038] | 0.845 [0.726, 0.972] | 0.944 [0.839, 1.060] | 0.987, 0.946, 0.913 | 1.049 [0.911, 1.194] |
| R1 | 0.912 [0.781, 1.084] | 0.912 (same rotation) | 0.957 [0.866, 1.056] | 0.902, 0.957, 0.912 | 1.000 |

## 5. Where the sensitivity sits (mechanism analysis, exploratory)

`scripts/analysis/dar_mech_report.py` -> `runs/dar/report/mech_{m1,m2}.md`. Written after the KL results were seen (`configs/dar/amendment_6.json`, `amendment_6a.json`); descriptive, no rotation was built from it. Weight of a source = squared gradient of the log-probability of sampled targets (the last 256 positions of a 4096-token window) with respect to the entry's input, as in DAR-Zero; "future" = joint weight minus the weight of the source's own target.

| | M1 | M2 |
|---|---|---|
| q/k/v entry: share of the joint weight | 0.253 | 0.495 [0.476, 0.516] |
| q/k/v entry: part of it from the source's own target | 0.244 | 0.095 [0.087, 0.103] |
| gate/up entry: part from the source's own target | 0.651 | 0.487 |
| future q/k/v weight held by position 0 | 9.4% | 65.3% |
| future q/k/v weight held by the prompt (M2: 2.1% of the sources) | 20.8% | 66.6% |
| future gate/up weight held by position 0 | 0.0% | 0.0% |
| J_iso(R_layer) - J_iso(R_DAR): position 0 / rest of the prompt / generated tokens | 49% / 50% / 1% | 98% / 0% / 2% |
| measured-error estimate J_diag, same difference | 47% / 48% / 5% | 97% / 0% / 3% |
| squared norm of position 0's input left outside the protected subspace: C0 / R_all / R_layer / R_DAR | 0.96 / 0.50 / 0.59 / 0.07 | 0.83 / 0.34 / 0.33 / 0.08 |

A4-only KL of the selection stage split by window (in later windows the earlier tokens are a clean floating-point prefix):

| model, windows | entry | C0 | R_all | R_layer | R_DAR | R_DAR / R_layer | R_all / C0 |
|---|---|---|---|---|---|---|---|
| M2, first (16 questions) | q/k/v | 0.01465 | 0.01047 | 0.01078 | 0.00395 | 0.366 [0.352, 0.382] | 0.714 [0.677, 0.755] |
| M2, later (14) | q/k/v | 0.00529 | 0.00329 | 0.00323 | 0.00323 | 1.000 [0.952, 1.046] | 0.622 [0.587, 0.656] |
| M2, first | gate/up | 0.01796 | 0.01087 | 0.01078 | 0.01073 | 0.995 [0.958, 1.029] | 0.605 [0.582, 0.627] |
| M2, later | gate/up | 0.01523 | 0.00901 | 0.00863 | 0.00886 | 1.026 [0.995, 1.056] | 0.591 [0.568, 0.614] |
| M1, first (16) | q/k/v | 0.00441 | 0.00306 | 0.00326 | 0.00247 | 0.757 [0.730, 0.788] | 0.693 [0.665, 0.721] |
| M1, later (16) | q/k/v | 0.00267 | 0.00198 | 0.00197 | 0.00197 | 1.000 [0.963, 1.045] | 0.740 [0.707, 0.779] |

- The gain of R_DAR over R_layer exists only where position 0 (M1: position 0 and the prompt) receives the error. On generated-token sources the future-aware weights change nothing that the KL can see. This is the strongest evidence against reading the M2 result as "protecting the reasoning history".
- The gain of the plain re-estimation (R_all against C0) is of the same size in first and later windows and at both entries: it does not depend on position 0.
- C0's q/k/v KL is 2.8 times higher in first windows than in later ones on M2 (0.0147 against 0.0053): the error at the first positions is a large part of C0's q/k/v damage. The masked diagnostic (`scripts/dar_first.py`: error at every source, at every source but position 0, at position 0 only) measures that part directly; it is in the queue.
- Not done here: leaving position 0 unquantized, or keeping its K/V in floating point, as a method. That changes what W4A4KV4 covers and has not been decided.

## Later results

- First position (masked error, two-by-two): `results_first_token.md`.
- M2, 32 development questions: C0, R_all + GPTQ and R_DAR + GPTQ all solve 29. Budget area against C0: R_all -0.2 [-5.4, 4.8], R_DAR -6.8 [-11.7, -2.3]. Neither was released to AIME-120.
- M1, 32 development questions: R_all + GPTQ solves 26, the same as C0.
- C0 on M1 repeated with a small batch on the fixed 100-question subset: 83 correct, the original run also 83. No response is identical and 8 questions change their outcome, so batch composition alone moves single questions but not the score.
- Not run: R_DAR + GPTQ on M1.
