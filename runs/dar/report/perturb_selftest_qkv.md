# Single-perturbation measurement: self-test (4 sequences, layers [0, 9, 18, 27])

Source: `scripts/dar_perturb.py --site qkv --rows 0 1 2 3 --layers 0 9 18 27 --candidates c0 haar --positions 4 --controls --replace-check 2 --out runs/dar/perturb/selftest_qkv`. Rows of a batch: clean, blank, c0, haar, c0x+0.5, c0x+0.1, c0x-0.1, c0x-1, haar@c0norm, K4chunk.

| control | value |
|---|---|
| blank row inside the batch, largest |d_k| | 0.0000 |
| clean row of the batch against the clean row alone, d_k: 95th percentile / largest | 2.90e-10 / 4.21e-10 |
| the same batch twice, largest |difference of log-probabilities| | 0.0000 |
| last layer (27), D+ of the candidates: 95th percentile / largest | 0.0000 / 0.0000 |
| noise (larger of the two 95th percentiles) | 2.90e-10 |


## C0 error, per layer

| layer | median D0 | median D+ | median D+ / D0 | mean d, k 1-8 | k 9-32 | k 33-64 | median over questions of the question-level D+ | that / noise | usable (> 10 x noise) | Haar / C0: ||e||^2 | Haar / C0: D+ | real K4 chunk: median D0 | real K4 chunk: median D+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0000 | 5.17e-06 | 2.58e-07 | 0.0697 | 3.15e-06 | 3.20e-07 | 1.31e-07 | 5.87e-07 | 2027.4828 | True | 0.9801 | 1.0274 | 1.20e-08 | 5.43e-08 |
| 9.0000 | 3.21e-07 | 3.11e-07 | 2.0803 | 2.80e-06 | 7.52e-07 | 2.52e-07 | 6.60e-07 | 2279.6187 | True | 1.4440 | 1.0862 | 3.64e-08 | 3.36e-07 |
| 18.0000 | 2.27e-05 | 7.67e-07 | 0.0830 | 7.78e-06 | 1.10e-06 | 1.37e-07 | 1.46e-06 | 5026.8485 | True | 1.2499 | 1.3584 | 1.64e-07 | 1.83e-06 |
| 27.0000 | 6.65e-06 | 3.17e-08 | 0.0061 | 6.93e-07 | 1.74e-08 | 1.19e-08 | 5.67e-08 | 195.6796 | True | 1.4720 | 1.4293 | 1.13e-08 | 1.18e-07 |


## Scaling of the C0 error (median ratio of D+ to D+ at the full error)

| layer | 0.5 x | +0.1 x | -0.1 x | -1 x |
|---|---|---|---|---|
| 0.0000 | 0.2510 (D0 0.2480; expected 0.25) | 0.0102 (D0 0.0100; expected 0.01) | 0.0102 (D0 0.0099; expected 0.01) | 1.0447 (D0 1.0112; expected 1.0) |
| 9.0000 | 0.2481 (D0 0.2341; expected 0.25) | 0.0102 (D0 0.0089; expected 0.01) | 0.0101 (D0 0.0088; expected 0.01) | 0.9383 (D0 0.8773; expected 1.0) |
| 18.0000 | 0.2491 (D0 0.2491; expected 0.25) | 0.0100 (D0 0.0100; expected 0.01) | 0.0100 (D0 0.0099; expected 0.01) | 0.9818 (D0 0.9902; expected 1.0) |
| 27.0000 | 0.2551 (D0 0.2520; expected 0.25) | 0.0117 (D0 0.0101; expected 0.01) | 0.0123 (D0 0.0102; expected 0.01) | 0.9949 (D0 1.0498; expected 1.0) |


## Batch against single replay, and the real A4 replacement in the rotated model

| layer | points | single / batch: D0 | single / batch: D+ | replacement points | largest relative L2 difference of e | runtime / injected D0: range | runtime / injected D+: range (points above 10 x noise) | largest d_k between the two clean models | quantizer output bitwise equal (same input) | same path: largest relative L2 difference of e | two float models: median relative difference of the rotated input | median share of values quantized to another level |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0000 | 16.0000 | 1.0000 | 1.0002 | 8.0000 | 3.02e-04 | 0.9984 .. 1.0061 | 0.9870 .. 1.0116 (n=8) | 5.69e-10 | True | n/a | 1.74e-07 | 0.0000 |
| 9.0000 | 16.0000 | 1.0011 | 0.9998 | 8.0000 | 0.0034 | 0.9537 .. 1.0028 | 0.9979 .. 1.0088 (n=8) | 5.69e-10 | True | n/a | 1.89e-06 | 0.0000 |
| 18.0000 | 16.0000 | 0.9999 | 1.0005 | 8.0000 | 1.20e-04 | 0.9968 .. 1.0017 | 0.9847 .. 1.0037 (n=8) | 5.69e-10 | True | n/a | 1.99e-06 | 0.0000 |
| 27.0000 | 16.0000 | 1.0002 | 1.0021 | 8.0000 | 5.89e-05 | 0.9970 .. 1.0010 | 0.9981 .. 1.0058 (n=4) | 5.69e-10 | True | n/a | 1.97e-06 | 0.0000 |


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
  18,
  27
 ]
}
```
