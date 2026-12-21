# Single-perturbation measurement: self-test (4 sequences, layers [0, 9, 18, 27])

Source: `scripts/dar_perturb.py --rows 0 1 2 3 --layers 0 9 18 27 --candidates c0 haar --positions 4 --controls --replace-check 2 --out runs/dar/perturb/selftest`. Rows of a batch: clean, blank, c0, haar, c0x+0.5, c0x+0.1, c0x-0.1, c0x-1, haar@c0norm, K4chunk.

| control | value |
|---|---|
| blank row inside the batch, largest |d_k| | 0.0000 |
| clean row of the batch against the clean row alone, d_k: 95th percentile / largest | 8.18e-10 / 8.43e-10 |
| the same batch twice, largest |difference of log-probabilities| | 0.0000 |
| last layer (27), D+ of the candidates: 95th percentile / largest | 0.0000 / 0.0000 |
| noise (larger of the two 95th percentiles) | 8.18e-10 |


## C0 error, per layer

| layer | median D0 | median D+ | median D+ / D0 | mean d, k 1-8 | k 9-32 | k 33-64 | median over questions of the question-level D+ | that / noise | usable (> 10 x noise) | Haar / C0: ||e||^2 | Haar / C0: D+ | real K4 chunk: median D0 | real K4 chunk: median D+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0000 | 4.88e-07 | 4.35e-08 | 0.0523 | 4.33e-07 | 8.50e-08 | 1.73e-08 | 7.25e-08 | 88.6372 | True | 1.7353 | 2.1174 | 1.19e-08 | 5.42e-08 |
| 9.0000 | 2.13e-06 | 1.24e-07 | 0.0487 | 1.03e-06 | 3.01e-07 | 9.87e-08 | 2.91e-07 | 355.8329 | True | 1.1530 | 1.4715 | 3.62e-08 | 3.36e-07 |
| 18.0000 | 8.05e-06 | 9.42e-08 | 0.0321 | 2.32e-06 | 1.21e-07 | 1.75e-08 | 3.35e-07 | 409.9088 | True | 1.2350 | 1.2310 | 1.63e-07 | 1.83e-06 |
| 27.0000 | 2.44e-05 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | last layer: control | 4.7445 | n/a | 1.15e-08 | 1.18e-07 |


## Scaling of the C0 error (median ratio of D+ to D+ at the full error)

| layer | 0.5 x | +0.1 x | -0.1 x | -1 x |
|---|---|---|---|---|
| 0.0000 | 0.2491 (D0 0.2475; expected 0.25) | 0.0108 (D0 0.0098; expected 0.01) | 0.0104 (D0 0.0099; expected 0.01) | 0.9732 (D0 0.9678; expected 1.0) |
| 9.0000 | 0.2481 (D0 0.2500; expected 0.25) | 0.0101 (D0 0.0100; expected 0.01) | 0.0099 (D0 0.0100; expected 0.01) | 0.9695 (D0 0.9981; expected 1.0) |
| 18.0000 | 0.2508 (D0 0.2488; expected 0.25) | 0.0101 (D0 0.0098; expected 0.01) | 0.0102 (D0 0.0099; expected 0.01) | 1.0071 (D0 0.9812; expected 1.0) |


## Batch against single replay, and the real A4 replacement in the rotated model

| layer | points | single / batch: D0 | single / batch: D+ | replacement points | largest relative L2 difference of e | runtime / injected D0: range | runtime / injected D+: range (points above 10 x noise) | largest d_k between the two clean models | quantizer output bitwise equal (same input) | same path: largest relative L2 difference of e | two float models: median relative difference of the rotated input | median share of values quantized to another level |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0000 | 16.0000 | 1.0016 | 1.0010 | 8.0000 | 0.0460 | 0.9627 .. 1.0008 | 0.9555 .. 1.0044 (n=6) | 1.52e-10 | n/a | n/a | n/a | n/a |
| 9.0000 | 16.0000 | 0.9998 | 0.9983 | 8.0000 | 0.0336 | 0.9859 .. 1.0013 | 0.9915 .. 1.0613 (n=7) | 1.52e-10 | n/a | n/a | n/a | n/a |
| 18.0000 | 16.0000 | 1.0000 | 0.9995 | 8.0000 | 0.0745 | 0.9728 .. 1.0010 | 0.9962 .. 1.0061 (n=6) | 1.52e-10 | n/a | n/a | n/a | n/a |
| 27.0000 | 16.0000 | 1.0001 | n/a | 8.0000 | 0.0712 | 0.3002 .. 1.0037 | n/a | 1.52e-10 | n/a | n/a | n/a | n/a |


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
