# M2, 32 development questions: re-estimated R1 against C0 in the closed loop

Exploratory (configs/dar/amendment_6.json). Phase 1 decoding, seed 0, up to 32,768 new tokens. The questions are the model's
construction and selection questions: a development result. Split fixed before the runs, by the existing BF16 pool traces.

## all 32

| run | within 8,192 | within 16,384 | within 32,768 | budget area | mean tokens | repeated tail | at the limit |
|---|---|---|---|---|---|---|---|
| BF16 | 14 | 28 | 30 | 52.98 | 8148 | 0 | 0 |
| C0 | 16 | 27 | 29 | 56.80 | 7744 | 0 | 0 |
| R_all + GPTQ | 17 | 26 | 29 | 56.63 | 7285 | 0 | 0 |
| R_DAR + GPTQ | 12 | 26 | 29 | 50.02 | 8782 | 0 | 0 |

| difference (paired) | budget area (pp) | within 8,192 (pp) | within 16,384 (pp) | within 32,768 (pp) | tokens | length ratio, both correct | repeated tail (pp) | at the limit (pp) | only first / only second correct |
|---|---|---|---|---|---|---|---|---|---|
| R_all + GPTQ - C0 | -0.16 [-5.37, +4.82] | +3.1 [-9.4, +15.6] | -3.1 [-9.4, +0.0] | +0.0 [+0.0, +0.0] | -459 [-1506, +859] | 0.957 [0.824, 1.114] (n=29) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 |
| R_DAR + GPTQ - C0 | -6.77 [-11.69, -2.34] | -12.5 [-25.0, -3.1] | -3.1 [-9.4, +0.0] | +0.0 [+0.0, +0.0] | +1038 [+282, +1850] | 1.200 [1.059, 1.371] (n=29) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 |
| R_DAR + GPTQ - R_all + GPTQ | -6.61 [-11.92, -1.56] | -15.6 [-31.2, +0.0] | +0.0 [-9.4, +9.4] | +0.0 [+0.0, +0.0] | +1497 [+180, +2638] | 1.254 [1.067, 1.477] (n=29) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 |
| C0 - BF16 | +3.81 [-1.36, +9.35] | +6.2 [-6.2, +18.8] | -3.1 [-15.6, +9.4] | -3.1 [-9.4, +0.0] | -404 [-1572, +706] | 0.896 [0.765, 1.040] (n=29) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 1 |

## BF16 pool trace <= 8192 (16)

| run | within 8,192 | within 16,384 | within 32,768 | budget area | mean tokens | repeated tail | at the limit |
|---|---|---|---|---|---|---|---|
| BF16 | 13 | 15 | 15 | 72.52 | 4117 | 0 | 0 |
| C0 | 13 | 15 | 15 | 75.65 | 4370 | 0 | 0 |
| R_all + GPTQ | 13 | 14 | 15 | 76.43 | 4294 | 0 | 0 |
| R_DAR + GPTQ | 11 | 15 | 15 | 69.27 | 4832 | 0 | 0 |

| difference (paired) | budget area (pp) | within 8,192 (pp) | within 16,384 (pp) | within 32,768 (pp) | tokens | length ratio, both correct | repeated tail (pp) | at the limit (pp) | only first / only second correct |
|---|---|---|---|---|---|---|---|---|---|
| R_all + GPTQ - C0 | +0.78 [-7.95, +8.73] | +0.0 [-18.8, +18.8] | -6.2 [-18.8, +0.0] | +0.0 [+0.0, +0.0] | -76 [-1719, +2250] | 0.924 [0.722, 1.190] (n=15) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 |
| R_DAR + GPTQ - C0 | -6.38 [-11.20, -1.56] | -12.5 [-31.2, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +462 [-262, +1099] | 1.197 [1.003, 1.443] (n=15) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 |
| R_DAR + GPTQ - R_all + GPTQ | -7.16 [-14.98, +0.19] | -12.5 [-31.2, +0.0] | +6.2 [+0.0, +18.8] | +0.0 [+0.0, +0.0] | +538 [-1645, +2132] | 1.296 [0.973, 1.725] (n=15) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 |
| C0 - BF16 | +3.12 [-2.74, +9.70] | +0.0 [-18.8, +18.8] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +253 [-655, +1286] | 0.918 [0.724, 1.148] (n=15) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 |

## BF16 pool trace > 8192 (16)

| run | within 8,192 | within 16,384 | within 32,768 | budget area | mean tokens | repeated tail | at the limit |
|---|---|---|---|---|---|---|---|
| BF16 | 1 | 13 | 15 | 33.45 | 12179 | 0 | 0 |
| C0 | 3 | 12 | 14 | 37.94 | 11117 | 0 | 0 |
| R_all + GPTQ | 4 | 12 | 14 | 36.84 | 10275 | 0 | 0 |
| R_DAR + GPTQ | 1 | 11 | 14 | 30.78 | 12731 | 0 | 0 |

| difference (paired) | budget area (pp) | within 8,192 (pp) | within 16,384 (pp) | within 32,768 (pp) | tokens | length ratio, both correct | repeated tail (pp) | at the limit (pp) | only first / only second correct |
|---|---|---|---|---|---|---|---|---|---|
| R_all + GPTQ - C0 | -1.11 [-7.49, +4.95] | +6.2 [-12.5, +25.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -842 [-1972, +362] | 0.993 [0.857, 1.169] (n=14) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 |
| R_DAR + GPTQ - C0 | -7.16 [-15.89, +0.32] | -12.5 [-31.2, +0.0] | -6.2 [-18.8, +0.0] | +0.0 [+0.0, +0.0] | +1614 [+295, +3020] | 1.202 [1.018, 1.472] (n=14) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 |
| R_DAR + GPTQ - R_all + GPTQ | -6.06 [-13.36, +0.78] | -18.8 [-43.8, +6.2] | -6.2 [-18.8, +0.0] | +0.0 [+0.0, +0.0] | +2456 [+1059, +3792] | 1.211 [1.055, 1.384] (n=14) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 |
| C0 - BF16 | +4.50 [-3.91, +13.55] | +12.5 [+0.0, +31.2] | -6.2 [-31.2, +18.8] | -6.2 [-18.8, +0.0] | -1061 [-3162, +927] | 0.873 [0.707, 1.056] (n=14) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 1 |

## Release to AIME-120 (rule of the amendment, point estimates)

- R_all + GPTQ: budget area 56.63 against 56.80 (not above); correct within 32,768 29 against 29 (ok) -> not released; the split is reported first.
- R_DAR + GPTQ: budget area 50.02 against 56.80 (not above); correct within 32,768 29 against 29 (ok) -> not released; the split is reported first.
