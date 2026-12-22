# Single-perturbation measurement: self-test (4 sequences, layers [0, 12, 23, 35])

Source: `scripts/dar_perturb.py --model m2 --sequences data/dar/m2_construction.jsonl --rows 0 1 2 3 --layers 0 12 23 35 --candidates c0 haar --positions 4 --controls --replace-check 2 --out runs/dar/perturb/selftest_m2`. Rows of a batch: clean, blank, c0, haar, c0x+0.5, c0x+0.1, c0x-0.1, c0x-1, haar@c0norm, K4chunk.

| control | value |
|---|---|
| blank row inside the batch, largest |d_k| | 0.0000 |
| clean row of the batch against the clean row alone, d_k: 95th percentile / largest | 1.12e-09 / 1.12e-09 |
| the same batch twice, largest |difference of log-probabilities| | 0.0000 |
| last layer (35), D+ of the candidates: 95th percentile / largest | 0.0000 / 0.0000 |
| noise (larger of the two 95th percentiles) | 1.12e-09 |


## C0 error, per layer

| layer | median D0 | median D+ | median D+ / D0 | mean d, k 1-8 | k 9-32 | k 33-64 | median over questions of the question-level D+ | that / noise | usable (> 10 x noise) | Haar / C0: ||e||^2 | Haar / C0: D+ | real K4 chunk: median D0 | real K4 chunk: median D+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0000 | 2.25e-11 | 2.65e-08 | 2316.2917 | 1.03e-07 | 6.70e-08 | 2.95e-08 | 5.20e-08 | 46.3721 | True | 1.8568 | 1.4715 | 2.97e-13 | 1.04e-08 |
| 12.0000 | 6.06e-10 | 1.32e-07 | 575.2962 | 1.87e-06 | 4.86e-07 | 1.66e-07 | 2.96e-07 | 263.5906 | True | 1.1494 | 1.4026 | 9.05e-12 | 5.81e-07 |
| 23.0000 | 9.42e-09 | 1.14e-08 | 10.1130 | 4.02e-07 | 8.64e-08 | 2.24e-08 | 8.55e-08 | 76.2292 | True | 1.4001 | 1.6117 | 7.70e-11 | 2.37e-06 |
| 35.0000 | 4.71e-09 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | last layer: control | 5.7720 | n/a | 9.02e-13 | 5.08e-08 |


## Scaling of the C0 error (median ratio of D+ to D+ at the full error)

| layer | 0.5 x | +0.1 x | -0.1 x | -1 x |
|---|---|---|---|---|
| 0.0000 | 0.2485 (D0 0.2513; expected 0.25) | 0.0118 (D0 0.0101; expected 0.01) | 0.0115 (D0 0.0107; expected 0.01) | 0.9992 (D0 0.9870; expected 1.0) |
| 12.0000 | 0.2509 (D0 0.2451; expected 0.25) | 0.0105 (D0 0.0097; expected 0.01) | 0.0104 (D0 0.0097; expected 0.01) | 1.0334 (D0 0.9236; expected 1.0) |
| 23.0000 | 0.2583 (D0 0.2542; expected 0.25) | 0.0135 (D0 0.0102; expected 0.01) | 0.0122 (D0 0.0100; expected 0.01) | 0.9668 (D0 1.0327; expected 1.0) |


## Batch against single replay, and the real A4 replacement in the rotated model

| layer | points | single / batch: D0 | single / batch: D+ | replacement points | largest relative L2 difference of e | runtime / injected D0: range | runtime / injected D+: range (points above 10 x noise) | largest d_k between the two clean models | quantizer output bitwise equal (same input) | same path: largest relative L2 difference of e | two float models: median relative difference of the rotated input | median share of values quantized to another level |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0000 | 16.0000 | 1.0023 | 0.9945 | 8.0000 | 0.0330 | 0.9454 .. 1.0187 | 0.9587 .. 1.0176 (n=6) | 8.20e-10 | True | 1.62e-05 | 9.47e-07 | 0.0000 |
| 12.0000 | 16.0000 | 1.0000 | 0.9997 | 8.0000 | 0.0556 | 0.9980 .. 1.1197 | 0.9974 .. 1.0315 (n=7) | 8.20e-10 | True | 8.38e-06 | 4.80e-06 | 0.0000 |
| 23.0000 | 16.0000 | 1.0005 | 0.9932 | 8.0000 | 0.0667 | 0.7437 .. 1.0215 | 0.9338 .. 1.0310 (n=4) | 8.20e-10 | True | 9.69e-06 | 6.04e-06 | 5.14e-05 |
| 35.0000 | 16.0000 | 1.0003 | n/a | 8.0000 | 0.0309 | 0.9691 .. 1.0743 | n/a | 8.20e-10 | True | 5.19e-05 | 3.51e-06 | 0.0000 |


## Verdict

```json
{
 "blank": true,
 "last_layer": true,
 "replacement_e_two_float_models_within_1pct (first rule, replaced by amendment 1)": false,
 "replacement_same_path (amendment 1)": true,
 "replacement_dplus": true,
 "usable_layers": [
  0,
  12,
  23
 ]
}
```
