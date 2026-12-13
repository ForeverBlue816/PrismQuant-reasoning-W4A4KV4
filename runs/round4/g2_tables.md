**Checks.**

- Full-precision equivalence with the mask mirrored in the down_proj weight basis (all four layers switched to mask j, 128 tokens): relative logit error 7.48e-06 to 7.77e-06 over the eight masks (C0's own mask: 7.55e-06); maximum absolute logit difference 2.40e-04.
- Unfused reference: W_orig x against the fused full-precision weight on R4 x with R1 undone, relative error 7.1e-07 at most over the four layers.
- Invariance at fixed input, before quantization, over every position of the three sets: group means differ from C0's by at most 6.2e-07 of the largest group mean (the DC slot, which carries the protected directions, and its sign are frozen, so the protected energy is the same number); total energy differs from the input's by at most 3.4e-06 (relative).
- MSE after the inverse rotation equals the MSE in the rotated basis: ratio within 3.0e-07 of 1 (first chunk of every sequence).
- Masks equivalent to a permutation of the outputs inside each group (product with C0's mask is a Walsh function in every group): 0 of 28 removed. The alternatives differ from C0 in 48.5% to 50.4% of the signs.
- GPTQ refit with C0's own mask against the C0 checkpoint (same weights, same calibration stream): relative difference 6.8e-03, 5.8e-03, 6.5e-03, 9.9e-03 at layers 0, 9, 18, 27; identical entries 44.49%, 49.01%, 45.29%, 37.32%.
- Degenerate groups, summed over the eight masks: calib_c1: 0 zero-range, 0 scale-underflow; calib_wiki: 0 zero-range, 0 scale-underflow; heldout: 0 zero-range, 0 scale-underflow.

**Per mask, calibration prompts (32 C1 sequences, mean over prompts).** Range: mean group range (max - min) after the rotation. MSE: activation quantization error per element. Output error: sum_t |error at the down_proj output|^2 / sum_t |reference output|^2. Range-matched: the A4-only output error divided by the activation MSE, relative to C0 (the part of a mask's effect that its step size does not explain).

| layer | mask | range | MSE | MSE / step^2 | output error, A4 only | range-matched vs C0 | output error, W4A4 (refit) | output error, W4 only (refit) | held-out: A4 only | held-out: W4A4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | C0 | 0.2975 | 3.627e-01 | 0.0821 | 0.00273 | 1.0000 | 0.00693 | 0.00420 | 0.00274 | 0.00718 |
| 0 | alt 1 (random) | 0.2975 | 3.626e-01 | 0.0821 | 0.00273 | 0.9998 | 0.00693 | 0.00420 | 0.00273 | 0.00718 |
| 0 | alt 2 | 0.2976 | 3.627e-01 | 0.0821 | 0.00273 | 0.9998 | 0.00690 | 0.00417 | 0.00273 | 0.00714 |
| 0 | alt 3 | 0.2975 | 3.627e-01 | 0.0821 | 0.00273 | 0.9997 | 0.00690 | 0.00416 | 0.00273 | 0.00715 |
| 0 | alt 4 (worst) | 0.2976 | 3.629e-01 | 0.0821 | 0.00273 | 1.0000 | 0.00693 | 0.00419 | 0.00274 | 0.00719 |
| 0 | alt 5 (winner) | 0.2975 | 3.625e-01 | 0.0821 | 0.00273 | 0.9997 | 0.00690 | 0.00417 | 0.00273 | 0.00715 |
| 0 | alt 6 (range-only) | 0.2975 | 3.626e-01 | 0.0821 | 0.00273 | 0.9998 | 0.00692 | 0.00419 | 0.00273 | 0.00717 |
| 0 | alt 7 | 0.2975 | 3.626e-01 | 0.0821 | 0.00273 | 1.0001 | 0.00691 | 0.00418 | 0.00273 | 0.00716 |
| 9 | C0 (range-only) | 0.6998 | 1.737e+00 | 0.0821 | 0.00583 | 1.0000 | 0.01338 | 0.00755 | 0.00570 | 0.01313 |
| 9 | alt 1 (worst, random) | 0.7000 | 1.738e+00 | 0.0821 | 0.00583 | 1.0000 | 0.01338 | 0.00755 | 0.00570 | 0.01311 |
| 9 | alt 2 | 0.7000 | 1.738e+00 | 0.0821 | 0.00583 | 0.9998 | 0.01337 | 0.00754 | 0.00570 | 0.01310 |
| 9 | alt 3 | 0.6999 | 1.738e+00 | 0.0821 | 0.00583 | 1.0000 | 0.01337 | 0.00754 | 0.00570 | 0.01310 |
| 9 | alt 4 | 0.6999 | 1.738e+00 | 0.0821 | 0.00583 | 1.0001 | 0.01339 | 0.00756 | 0.00570 | 0.01311 |
| 9 | alt 5 (winner) | 0.6999 | 1.737e+00 | 0.0821 | 0.00583 | 0.9999 | 0.01337 | 0.00753 | 0.00570 | 0.01311 |
| 9 | alt 6 | 0.6999 | 1.738e+00 | 0.0821 | 0.00583 | 0.9998 | 0.01339 | 0.00756 | 0.00570 | 0.01313 |
| 9 | alt 7 | 0.6999 | 1.738e+00 | 0.0821 | 0.00583 | 0.9998 | 0.01338 | 0.00755 | 0.00570 | 0.01311 |
| 18 | C0 | 1.2207 | 5.231e+00 | 0.0821 | 0.00656 | 1.0000 | 0.01528 | 0.00872 | 0.00656 | 0.01538 |
| 18 | alt 1 (winner, range-only, random) | 1.2204 | 5.229e+00 | 0.0821 | 0.00655 | 0.9999 | 0.01529 | 0.00873 | 0.00655 | 0.01539 |
| 18 | alt 2 | 1.2207 | 5.231e+00 | 0.0821 | 0.00656 | 0.9999 | 0.01527 | 0.00871 | 0.00656 | 0.01538 |
| 18 | alt 3 | 1.2206 | 5.230e+00 | 0.0821 | 0.00656 | 0.9999 | 0.01526 | 0.00871 | 0.00656 | 0.01536 |
| 18 | alt 4 (worst) | 1.2206 | 5.231e+00 | 0.0821 | 0.00656 | 1.0001 | 0.01526 | 0.00870 | 0.00656 | 0.01536 |
| 18 | alt 5 | 1.2205 | 5.229e+00 | 0.0821 | 0.00655 | 0.9998 | 0.01526 | 0.00871 | 0.00656 | 0.01538 |
| 18 | alt 6 | 1.2206 | 5.231e+00 | 0.0821 | 0.00656 | 0.9998 | 0.01526 | 0.00871 | 0.00656 | 0.01536 |
| 18 | alt 7 | 1.2208 | 5.231e+00 | 0.0821 | 0.00656 | 0.9998 | 0.01527 | 0.00871 | 0.00656 | 0.01537 |
| 27 | C0 | 4.1781 | 6.913e+01 | 0.0821 | 0.00076 | 1.0000 | 0.00182 | 0.00106 | 0.00088 | 0.00169 |
| 27 | alt 1 (winner, range-only, random) | 4.1761 | 6.908e+01 | 0.0821 | 0.00076 | 1.0001 | 0.00178 | 0.00102 | 0.00088 | 0.00168 |
| 27 | alt 2 (worst) | 4.1849 | 6.935e+01 | 0.0821 | 0.00077 | 1.0001 | 0.00180 | 0.00103 | 0.00088 | 0.00169 |
| 27 | alt 3 | 4.1779 | 6.909e+01 | 0.0821 | 0.00076 | 1.0000 | 0.00181 | 0.00104 | 0.00088 | 0.00169 |
| 27 | alt 4 | 4.1811 | 6.916e+01 | 0.0821 | 0.00076 | 1.0001 | 0.00180 | 0.00104 | 0.00088 | 0.00169 |
| 27 | alt 5 | 4.1783 | 6.911e+01 | 0.0821 | 0.00076 | 1.0001 | 0.00178 | 0.00102 | 0.00088 | 0.00168 |
| 27 | alt 6 | 4.1808 | 6.923e+01 | 0.0821 | 0.00076 | 1.0001 | 0.00178 | 0.00101 | 0.00088 | 0.00169 |
| 27 | alt 7 | 4.1787 | 6.911e+01 | 0.0821 | 0.00076 | 1.0002 | 0.00180 | 0.00104 | 0.00088 | 0.00168 |

**Frozen choice per layer and its stability.** Winner, range-only and worst come from the 32 calibration prompts (A4 only, full-precision weights). Resampled: share of 2,000 resamples of the calibration prompts in which the same winner is chosen. Rank correlation (Spearman, eight masks) of the calibration ordering with the ordering on the other half, on C0's WikiText-2 calibration windows, and on the held-out prompts.

| layer | winner | range-only | worst | winner on halves (first / second / even / odd) | resampled: winner kept | winner on WikiText-2 windows | rank corr. between halves | calibration vs WikiText-2 | calibration vs held-out (A4 only) | calibration vs held-out (W4A4) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | alt 5 | alt 6 | alt 4 | alt 1 / alt 2 / alt 1 / alt 5 | 58% | alt 5 | +0.05 | +0.40 | +0.74 | +0.36 |
| 9 | alt 5 | C0 | alt 1 | alt 5 / alt 6 / C0 / alt 7 | 34% | alt 3 | +0.19 | -0.12 | -0.48 | -0.62 |
| 18 | alt 1 | alt 1 | alt 4 | alt 1 / alt 5 / alt 1 / alt 5 | 50% | alt 5 | +0.74 | +0.33 | +0.36 | -0.10 |
| 27 | alt 1 | alt 1 | alt 2 | alt 1 / alt 3 / alt 1 / alt 1 | 55% | alt 6 | +0.81 | -0.40 | +0.98 | +0.43 |

**Held-out prompts (22), local down_proj output error against C0, same inputs.** Relative change of the mean over prompts; interval: paired bootstrap over prompts of the mean prompt-level difference, divided by C0's mean. Token-weighted: errors and reference energies summed over all tokens of all prompts.

| layer | choice | mask | A4 only: change vs C0 [95%] | prompts lower / 22 | A4 only, token-weighted | W4A4 (refit): change vs C0 [95%] | prompts lower / 22 | W4A4, token-weighted |
|---|---|---|---|---|---|---|---|---|
| 0 | winner | alt 5 | -0.05% [-0.12%, +0.02%] | 14 | -0.05% | -0.39% [-0.56%, -0.23%] | 20 | -0.39% |
| 0 | range-only | alt 6 | -0.07% [-0.15%, +0.00%] | 13 | -0.07% | -0.04% [-0.20%, +0.12%] | 14 | -0.05% |
| 0 | worst | alt 4 | +0.02% [-0.02%, +0.07%] | 10 | +0.03% | +0.14% [+0.02%, +0.27%] | 9 | +0.14% |
| 0 | random (alt 1) | alt 1 | -0.08% [-0.18%, +0.01%] | 15 | -0.07% | +0.07% [-0.07%, +0.20%] | 8 | +0.07% |
| 9 | winner | alt 5 | +0.02% [-0.02%, +0.06%] | 10 | +0.02% | -0.11% [-0.22%, -0.01%] | 14 | -0.11% |
| 9 | range-only | C0 | 0 (C0) | - | 0 | 0 (C0) | - | 0 |
| 9 | worst | alt 1 | +0.01% [-0.03%, +0.04%] | 11 | +0.01% | -0.18% [-0.27%, -0.09%] | 18 | -0.18% |
| 9 | random (alt 1) | alt 1 | +0.01% [-0.03%, +0.04%] | 11 | +0.01% | -0.18% [-0.27%, -0.09%] | 18 | -0.18% |
| 18 | winner | alt 1 | -0.05% [-0.09%, -0.01%] | 15 | -0.05% | +0.03% [-0.03%, +0.09%] | 11 | +0.03% |
| 18 | range-only | alt 1 | -0.05% [-0.09%, -0.01%] | 15 | -0.05% | +0.03% [-0.03%, +0.09%] | 11 | +0.03% |
| 18 | worst | alt 4 | -0.03% [-0.06%, -0.01%] | 15 | -0.04% | -0.14% [-0.18%, -0.10%] | 20 | -0.14% |
| 18 | random (alt 1) | alt 1 | -0.05% [-0.09%, -0.01%] | 15 | -0.05% | +0.03% [-0.03%, +0.09%] | 11 | +0.03% |
| 27 | winner | alt 1 | -0.05% [-0.13%, +0.03%] | 15 | -0.05% | -0.53% [-0.66%, -0.40%] | 21 | -0.52% |
| 27 | range-only | alt 1 | -0.05% [-0.13%, +0.03%] | 15 | -0.05% | -0.53% [-0.66%, -0.40%] | 21 | -0.52% |
| 27 | worst | alt 2 | +0.38% [+0.30%, +0.49%] | 0 | +0.38% | -0.27% [-0.40%, -0.13%] | 18 | -0.26% |
| 27 | random (alt 1) | alt 1 | -0.05% [-0.13%, +0.03%] | 15 | -0.05% | -0.53% [-0.66%, -0.40%] | 21 | -0.52% |

**Context only.** Best-to-worst spread of the eight masks on the held-out prompts (mean over prompts), and the per-token oracle (for every token the mask with the lowest error; no fixed mask can do this).

| layer | A4 only: best / C0 / worst | spread (worst / best - 1) | per-token oracle vs C0 | W4A4: best / C0 / worst | spread | per-token oracle vs C0 |
|---|---|---|---|---|---|---|
| 0 | 0.00273 / 0.00274 / 0.00274 | 0.1% | -6.6% | 0.00714 / 0.00718 / 0.00719 | 0.6% | -5.5% |
| 9 | 0.00570 / 0.00570 / 0.00570 | 0.1% | -6.6% | 0.01310 / 0.01313 / 0.01313 | 0.3% | -5.5% |
| 18 | 0.00655 / 0.00656 / 0.00656 | 0.1% | -6.7% | 0.01536 / 0.01538 / 0.01539 | 0.2% | -5.5% |
| 27 | 0.00088 / 0.00088 / 0.00088 | 0.4% | -6.2% | 0.00168 / 0.00169 / 0.00169 | 1.0% | -5.9% |

