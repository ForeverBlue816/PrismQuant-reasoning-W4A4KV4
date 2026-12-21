# Single-perturbation measurement: self-test (4 sequences, layers [0, 9, 18, 27])

Source: `scripts/dar_perturb.py --rows 0 1 2 3 --layers 0 9 18 27 --candidates c0 haar --positions 4 --controls --replace-check 2 --out runs/dar/perturb/selftest2`. Rows of a batch: clean, blank, c0, haar, c0x+0.5, c0x+0.1, c0x-0.1, c0x-1, haar@c0norm, K4chunk.

| control | value |
|---|---|
| blank row inside the batch, largest |d_k| | 0.0000 |
| clean row of the batch against the clean row alone, d_k: 95th percentile / largest | 2.73e-10 / 3.35e-10 |
| the same batch twice, largest |difference of log-probabilities| | 0.0000 |
| last layer (27), D+ of the candidates: 95th percentile / largest | 0.0000 / 0.0000 |
| noise (larger of the two 95th percentiles) | 2.73e-10 |


## C0 error, per layer

| layer | median D0 | median D+ | median D+ / D0 | mean d, k 1-8 | k 9-32 | k 33-64 | median over questions of the question-level D+ | that / noise | usable (> 10 x noise) | Haar / C0: ||e||^2 | Haar / C0: D+ | real K4 chunk: median D0 | real K4 chunk: median D+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0000 | 4.81e-07 | 4.36e-08 | 0.0529 | 4.30e-07 | 8.53e-08 | 1.72e-08 | 7.27e-08 | 266.7154 | True | 1.7356 | 2.0874 | 1.20e-08 | 5.43e-08 |
| 9.0000 | 2.13e-06 | 1.24e-07 | 0.0490 | 1.03e-06 | 3.01e-07 | 9.89e-08 | 2.91e-07 | 1068.4472 | True | 1.1530 | 1.4690 | 3.64e-08 | 3.36e-07 |
| 18.0000 | 8.05e-06 | 9.42e-08 | 0.0321 | 2.32e-06 | 1.21e-07 | 1.74e-08 | 3.35e-07 | 1230.6060 | True | 1.2359 | 1.2056 | 1.64e-07 | 1.83e-06 |
| 27.0000 | 2.44e-05 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | last layer: control | 4.7445 | n/a | 1.13e-08 | 1.18e-07 |


## Scaling of the C0 error (median ratio of D+ to D+ at the full error)

| layer | 0.5 x | +0.1 x | -0.1 x | -1 x |
|---|---|---|---|---|
| 0.0000 | 0.2495 (D0 0.2492; expected 0.25) | 0.0106 (D0 0.0099; expected 0.01) | 0.0105 (D0 0.0100; expected 0.01) | 0.9741 (D0 0.9816; expected 1.0) |
| 9.0000 | 0.2481 (D0 0.2504; expected 0.25) | 0.0100 (D0 0.0100; expected 0.01) | 0.0100 (D0 0.0101; expected 0.01) | 0.9711 (D0 0.9982; expected 1.0) |
| 18.0000 | 0.2530 (D0 0.2483; expected 0.25) | 0.0102 (D0 0.0098; expected 0.01) | 0.0103 (D0 0.0099; expected 0.01) | 1.0077 (D0 0.9792; expected 1.0) |


## Batch against single replay, and the real A4 replacement in the rotated model

| layer | points | single / batch: D0 | single / batch: D+ | replacement points | largest relative L2 difference of e | runtime / injected D0: range | runtime / injected D+: range (points above 10 x noise) | largest d_k between the two clean models | quantizer output bitwise equal (same input) | same path: largest relative L2 difference of e | two float models: median relative difference of the rotated input | median share of values quantized to another level |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0000 | 16.0000 | 1.0002 | 0.9999 | 8.0000 | 0.0539 | 0.9827 .. 1.0743 | 0.9948 .. 1.0549 (n=8) | 5.69e-10 | True | 1.00e-05 | 4.24e-06 | 0.0000 |
| 9.0000 | 16.0000 | 1.0000 | 1.0005 | 8.0000 | 0.0380 | 0.9856 .. 1.0475 | 0.9753 .. 1.0561 (n=8) | 5.69e-10 | True | 8.51e-06 | 3.84e-06 | 0.0000 |
| 18.0000 | 16.0000 | 0.9997 | 1.0000 | 8.0000 | 0.0455 | 0.9818 .. 1.0587 | 0.9698 .. 1.0011 (n=7) | 5.69e-10 | True | 7.39e-06 | 3.28e-06 | 0.0000 |
| 27.0000 | 16.0000 | 1.0000 | n/a | 8.0000 | 0.0712 | 0.9988 .. 1.3657 | n/a | 5.69e-10 | True | 4.10e-05 | 2.22e-06 | 0.0000 |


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
  9,
  18
 ]
}
```
