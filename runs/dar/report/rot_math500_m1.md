# Rotation controls, M1, MATH-500 (500 questions, 32,768 new tokens, seed 0)

| run | within 16K | within 32K | budget area | mean tokens | at the limit | repeated tail | hesitation / 1K (< 12K) | P->H (< 12K) | P->H (all) | fixed-prefix KL |
|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 428 | 432 | 73.81 | 4551 | 8 (1.6%) | 2 (0.4%) | 15.94 (465) | 0.1446 | 0.1609 | 0 |
| C0 | 407 | 409 | 70.11 | 4817 | 6 (1.2%) | 4 (0.8%) | 19.95 (455) | 0.1810 | 0.1923 | 0.0410 |
| C1 | 410 | 415 | 68.52 | 5348 | 8 (1.6%) | 3 (0.6%) | 19.53 (454) | 0.1805 | 0.1802 | not on these sequences |
| all-Haar | 363 | 373 | 58.97 | 8421 | 41 (8.2%) | 26 (5.2%) | 22.89 (384) | 0.2029 | 0.2758 | 0.0512 |
| R1-Haar | 361 | 365 | 59.26 | 8730 | 56 (11.2%) | 34 (6.8%) | 21.47 (386) | 0.1852 | 0.2259 | 0.0481 |

| run - C0 (paired) | budget area (pp) | within 16K (pp) | within 32K (pp) | tokens | length ratio, both correct | only run / only C0 correct |
|---|---|---|---|---|---|---|
| BF16 | +3.70 [+1.44, +5.97] | +4.20 [+1.40, +7.00] | +4.60 [+1.80, +7.40] | -266 [-668, +126] | 0.976 [0.930, 1.024] (n=394; 185 longer, 209 shorter) | 38 / 15 |
| C1 | -1.58 [-3.97, +0.77] | +0.60 [-2.20, +3.40] | +1.20 [-1.80, +4.00] | +531 [+87, +989] | 1.138 [1.081, 1.197] (n=384; 228 longer, 155 shorter) | 31 / 25 |
| all-Haar | -11.14 [-13.79, -8.56] | -8.80 [-12.40, -5.40] | -7.20 [-10.60, -3.80] | +3604 [+2920, +4328] | 1.276 [1.199, 1.359] (n=353; 235 longer, 118 shorter) | 20 / 56 |
| R1-Haar | -10.85 [-13.54, -8.12] | -9.20 [-12.80, -5.60] | -8.80 [-12.40, -5.20] | +3914 [+3206, +4653] | 1.273 [1.204, 1.349] (n=343; 245 longer, 98 shorter) | 22 / 66 |

| run - BF16 (paired) | budget area (pp) | within 16K (pp) | within 32K (pp) | tokens | length ratio, both correct | only run / only BF16 correct |
|---|---|---|---|---|---|---|
| C0 | -3.70 [-5.97, -1.44] | -4.20 [-7.00, -1.40] | -4.60 [-7.40, -1.80] | +266 [-126, +668] | 1.024 [0.976, 1.075] (n=394; 209 longer, 185 shorter) | 15 / 38 |
| C1 | -5.29 [-7.55, -3.05] | -3.60 [-6.60, -0.60] | -3.40 [-6.20, -0.60] | +796 [+379, +1218] | 1.173 [1.113, 1.238] (n=396; 262 longer, 134 shorter) | 19 / 36 |
| all-Haar | -14.84 [-17.47, -12.26] | -13.00 [-16.60, -9.40] | -11.80 [-15.40, -8.20] | +3870 [+3178, +4588] | 1.330 [1.250, 1.416] (n=358; 239 longer, 119 shorter) | 15 / 74 |
| R1-Haar | -14.55 [-17.17, -11.93] | -13.40 [-16.80, -10.00] | -13.40 [-16.80, -10.00] | +4179 [+3453, +4919] | 1.305 [1.237, 1.378] (n=357; 257 longer, 100 shorter) | 8 / 75 |

## Fixed-prefix KL (32 development sequences) against the closed-loop result

| run | KL - C0 | budget area - C0 (pp) | length ratio to C0, both correct |
|---|---|---|---|
| R1-Haar | +0.0071 [+0.0063, +0.0080] | -10.85 [-13.54, -8.12] | 1.273 [1.204, 1.349] (n=343; 245 longer, 98 shorter) |
| all-Haar | +0.0102 [+0.0090, +0.0114] | -11.14 [-13.79, -8.56] | 1.276 [1.199, 1.359] (n=353; 235 longer, 118 shorter) |

C1 (no fixed-prefix KL on these 32 sequences outside its calibration set; kept apart): budget area - C0 -1.58 [-3.97, +0.77] pp, length ratio to C0 1.138 [1.081, 1.197] (n=384; 228 longer, 155 shorter).

Claim rule: **on the M1 MATH-500 questions both answer correctly, C0 is shorter than all-Haar** (1.276 [1.199, 1.359] (n=353; 235 longer, 118 shorter)).

Not complete yet: R2-Haar, R4-Haar
