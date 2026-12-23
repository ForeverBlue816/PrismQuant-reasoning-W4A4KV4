# Rotation and reasoning at W4A4KV4: MATH-500 controls, DAR-Zero, DAR-Lite

Models: DeepSeek-R1-Distill-Qwen-1.5B (M1), Qwen3-4B-Thinking-2507 (M2). Instructions of 2026-12-22 (`docs/2026-12-22/START_HERE.md`), frozen in `configs/dar/amendment_4.json` before any result below was read; start commit `d3b10f7`. The MXFP4 W+A reinforcement-learning trial is in `results_mx_wa_rl.md`. Status: 2026-12-23; open items are listed at the end.

## Answers

**1. Do the rotations matter on MATH-500 (M1, 500 questions, 32,768 new tokens)?** Yes, and almost all of it is R1. Replacing only R1 by a Haar matrix costs 10.85 points of budget area [8.12, 13.54] and makes the traces 1.27 times longer on questions both models answer correctly; replacing all three rotations costs 11.14 [8.56, 13.79] and 1.28 times. By the preset rule: on the M1 MATH questions that both answer correctly, C0 is shorter than all-Haar (1.276 [1.199, 1.359]). R2-Haar and R4-Haar alone are still running.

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

| run - C0 | budget area (pp) | within 32K (pp) | length ratio, both correct | only run / only C0 correct |
|---|---|---|---|---|
| BF16 | +3.70 [+1.44, +5.97] | +4.60 [+1.80, +7.40] | 0.976 [0.930, 1.024] | 38 / 15 |
| C1 | -1.58 [-3.97, +0.77] | +1.20 [-1.80, +4.00] | 1.138 [1.081, 1.197] | 31 / 25 |
| all-Haar | -11.14 [-13.79, -8.56] | -7.20 [-10.60, -3.80] | 1.276 [1.199, 1.359] | 20 / 56 |
| R1-Haar | -10.85 [-13.54, -8.12] | -8.80 [-12.40, -5.20] | 1.273 [1.204, 1.349] | 22 / 66 |

- A fixed-prefix KL increase of 0.0071 (R1-Haar) and of 0.0102 (all-Haar) give the same closed-loop loss; the KL does not order the two.
- Counterexample to "lower KL, shorter reasoning": C1 has the lower round-2 KL than C0 and writes 1.138 times longer traces on questions both answer correctly.
- C0 against BF16 on questions both answer correctly: 1.024 [0.976, 1.075]; C0 loses accuracy (38 against 15 questions), not length.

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

## Open

- MATH-500: R2-Haar, R4-Haar, and the repeat of C0 on a small batch.
- Old protocol on M2 (selection and blind test) waits for queue slots.
- Not run because no gate asked for it: matched GPTQ of R_all or R_DAR on M1; free generation of the M2 checkpoints R_all and R_DAR.
