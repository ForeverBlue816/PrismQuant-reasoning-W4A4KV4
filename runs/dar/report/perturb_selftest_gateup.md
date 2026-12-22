# Single-perturbation measurement: self-test (4 sequences, layers [0, 9, 18, 27])

Source: `scripts/dar_perturb.py --site gateup --rows 0 1 2 3 --layers 0 9 18 27 --candidates c0 haar --positions 4 --controls --replace-check 2 --out runs/dar/perturb/selftest_gateup`. Rows of a batch: clean, blank, c0, haar, c0x+0.5, c0x+0.1, c0x-0.1, c0x-1, haar@c0norm, K4chunk.

| control | value |
|---|---|
| blank row inside the batch, largest |d_k| | 0.0000 |
| clean row of the batch against the clean row alone, d_k: 95th percentile / largest | 2.65e-10 / 4.82e-10 |
| the same batch twice, largest |difference of log-probabilities| | 0.0000 |
| last layer (27), D+ of the candidates: 95th percentile / largest | 0.0000 / 0.0000 |
| noise (larger of the two 95th percentiles) | 2.65e-10 |


## C0 error, per layer

| layer | median D0 | median D+ | median D+ / D0 | mean d, k 1-8 | k 9-32 | k 33-64 | median over questions of the question-level D+ | that / noise | usable (> 10 x noise) | Haar / C0: ||e||^2 | Haar / C0: D+ | real K4 chunk: median D0 | real K4 chunk: median D+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0000 | 1.55e-06 | 1.51e-07 | 0.1077 | 9.22e-07 | 1.46e-07 | 4.47e-08 | 1.80e-07 | 680.4040 | True | 1.5309 | 1.6748 | 3.64e-09 | 4.06e-08 |
| 9.0000 | 2.12e-05 | 1.94e-06 | 0.0555 | 9.60e-06 | 1.71e-06 | 6.29e-07 | 2.43e-06 | 9163.0639 | True | 1.3707 | 1.2303 | 3.07e-08 | 3.54e-07 |
| 18.0000 | 7.13e-05 | 3.06e-07 | 0.0148 | 6.94e-06 | 2.28e-07 | 1.01e-07 | 1.03e-06 | 3897.4484 | True | 1.3912 | 2.2874 | 1.86e-07 | 1.84e-06 |
| 27.0000 | 1.75e-04 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | last layer: control | 2.3040 | n/a | 6.16e-08 | 1.18e-07 |


## Scaling of the C0 error (median ratio of D+ to D+ at the full error)

| layer | 0.5 x | +0.1 x | -0.1 x | -1 x |
|---|---|---|---|---|
| 0.0000 | 0.2503 (D0 0.2504; expected 0.25) | 0.0102 (D0 0.0100; expected 0.01) | 0.0106 (D0 0.0094; expected 0.01) | 1.0286 (D0 0.9995; expected 1.0) |
| 9.0000 | 0.2522 (D0 0.2396; expected 0.25) | 0.0106 (D0 0.0094; expected 0.01) | 0.0107 (D0 0.0089; expected 0.01) | 1.1377 (D0 0.8333; expected 1.0) |
| 18.0000 | 0.2500 (D0 0.2423; expected 0.25) | 0.0104 (D0 0.0095; expected 0.01) | 0.0102 (D0 0.0094; expected 0.01) | 0.9834 (D0 0.9269; expected 1.0) |


## Batch against single replay, and the real A4 replacement in the rotated model

| layer | points | single / batch: D0 | single / batch: D+ | replacement points | largest relative L2 difference of e | runtime / injected D0: range | runtime / injected D+: range (points above 10 x noise) | largest d_k between the two clean models | quantizer output bitwise equal (same input) | same path: largest relative L2 difference of e | two float models: median relative difference of the rotated input | median share of values quantized to another level |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0000 | 16.0000 | 0.9995 | 1.0003 | 8.0000 | 1.25e-04 | 0.9910 .. 1.0042 | 0.9806 .. 1.0043 (n=8) | 5.69e-10 | True | n/a | 2.72e-06 | 0.0000 |
| 9.0000 | 16.0000 | 0.9998 | 0.9998 | 8.0000 | 0.0021 | 0.9980 .. 1.0025 | 0.9951 .. 1.0101 (n=8) | 5.69e-10 | True | n/a | 1.94e-06 | 0.0000 |
| 18.0000 | 16.0000 | 1.0000 | 1.0009 | 8.0000 | 1.26e-04 | 0.9991 .. 1.0002 | 0.9930 .. 1.0027 (n=8) | 5.69e-10 | True | n/a | 1.90e-06 | 0.0000 |
| 27.0000 | 16.0000 | 1.0000 | n/a | 8.0000 | 6.45e-05 | 0.9997 .. 1.0008 | n/a | 5.69e-10 | True | n/a | 1.75e-06 | 0.0000 |


## Verdict

```json
{
 "blank": true,
 "last_layer": true,
 "replacement_e_two_float_models_within_1pct (first rule, replaced by amendment 1)": true,
 "replacement_same_path (amendment 1)": true,
 "replacement_dplus": true,
 "usable_layers": [
  0,
  9,
  18
 ]
}
```
