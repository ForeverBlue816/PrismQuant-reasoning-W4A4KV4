# Where the sensitivity of the R1 entries comes from (M1, 16 selection questions)

Exploratory and descriptive (configs/dar/amendment_6.json). Floating-point model; weight of a source = squared
gradient of the log-probability of sampled targets with respect to the entry's input, as in DAR-Zero.

## (a) Current against future targets (existing DAR-Zero statistics)

| entry | share of the joint weight | of it from the current target | from future targets |
|---|---|---|---|
| q/k/v | 0.253 [0.247, 0.259] | 0.244 [0.235, 0.253] | 0.756 |
| gate/up | 0.747 [0.741, 0.753] | 0.651 [0.635, 0.666] | 0.349 |

| layers | q/k/v: share of the joint weight | current-target part | gate/up: share | current-target part |
|---|---|---|---|---|
| first third (0-8) | 0.035 | 0.073 | 0.067 | 0.198 |
| middle third (9-17) | 0.145 | 0.195 | 0.304 | 0.386 |
| last third (18-27) | 0.073 | 0.424 | 0.376 | 0.946 |

Per layer (share of the joint weight / current-target part):

| layer | q/k/v | gate/up |
|---|---|---|
| 0 | 0.0051 / 0.13 | 0.0026 / 0.15 |
| 1 | 0.0014 / 0.03 | 0.0020 / 0.10 |
| 2 | 0.0040 / 0.05 | 0.0026 / 0.17 |
| 3 | 0.0017 / 0.05 | 0.0032 / 0.20 |
| 4 | 0.0030 / 0.05 | 0.0054 / 0.20 |
| 5 | 0.0031 / 0.07 | 0.0035 / 0.20 |
| 6 | 0.0035 / 0.05 | 0.0108 / 0.21 |
| 7 | 0.0054 / 0.11 | 0.0163 / 0.20 |
| 8 | 0.0078 / 0.06 | 0.0207 / 0.21 |
| 9 | 0.0069 / 0.08 | 0.0224 / 0.22 |
| 10 | 0.0126 / 0.12 | 0.0258 / 0.25 |
| 11 | 0.0129 / 0.16 | 0.0332 / 0.27 |
| 12 | 0.0120 / 0.09 | 0.0366 / 0.28 |
| 13 | 0.0134 / 0.11 | 0.0362 / 0.31 |
| 14 | 0.0228 / 0.10 | 0.0373 / 0.37 |
| 15 | 0.0284 / 0.36 | 0.0430 / 0.49 |
| 16 | 0.0206 / 0.31 | 0.0369 / 0.55 |
| 17 | 0.0151 / 0.18 | 0.0328 / 0.63 |
| 18 | 0.0139 / 0.37 | 0.0305 / 0.70 |
| 19 | 0.0180 / 0.36 | 0.0291 / 0.86 |
| 20 | 0.0105 / 0.52 | 0.0205 / 0.89 |
| 21 | 0.0049 / 0.43 | 0.0206 / 0.90 |
| 22 | 0.0049 / 0.36 | 0.0156 / 0.90 |
| 23 | 0.0052 / 0.38 | 0.0101 / 0.94 |
| 24 | 0.0037 / 0.37 | 0.0107 / 0.96 |
| 25 | 0.0040 / 0.38 | 0.0115 / 0.97 |
| 26 | 0.0027 / 0.39 | 0.0147 / 0.99 |
| 27 | 0.0050 / 0.80 | 0.2129 / 1.00 |

Top 1% of the sources of a window by future q/k/v weight (summed over layers): median share of that weight 0.346. Tokens that hold most of the top-1% weight:

| token | share of the top-1% weight | share of the top-1% sources | share of all sources |
|---|---|---|---|
| `'<｜User｜>'` | 0.332 | 0.013 | 0.0001 |
| `'<｜begin▁of▁sentence｜>'` | 0.330 | 0.013 | 0.0001 |
| `'1'` | 0.018 | 0.047 | 0.0487 |
| `'2'` | 0.016 | 0.039 | 0.0375 |
| `'0'` | 0.013 | 0.039 | 0.0332 |
| `'3'` | 0.012 | 0.038 | 0.0221 |
| `'8'` | 0.010 | 0.026 | 0.0116 |
| `'4'` | 0.010 | 0.031 | 0.0209 |
| `'9'` | 0.010 | 0.026 | 0.0161 |
| `' '` | 0.009 | 0.023 | 0.0645 |
| `' +'` | 0.009 | 0.023 | 0.0206 |
| `'.'` | 0.008 | 0.022 | 0.0157 |
| `'\n'` | 0.007 | 0.013 | 0.0003 |
| `'.\n\n'` | 0.007 | 0.024 | 0.0180 |
| `'6'` | 0.006 | 0.017 | 0.0121 |

Future q/k/v weight in the prompt part of the sources: 0.208 (the prompt is 0.011 of the sources).

Position 0 of the sequence (one source per question) holds 0.094 of the future weight of the q/k/v entry and 0.000 of the future weight of the gate/up entry. Its input is the same vector in every sequence.

Where the difference between R_layer and R_DAR comes from at the q/k/v entry (existing selection arrays):

| quantity | position 0 | rest of the prompt | generated tokens |
|---|---|---|---|
| J_iso(R_layer) - J_iso(R_DAR), share | 0.491 [0.479, 0.504] | 0.499 [0.488, 0.513] | 0.010 [-0.017, 0.034] |
| J_diag(R_layer) - J_diag(R_DAR), share (real INT4 error) | 0.470 [0.432, 0.516] | 0.482 [0.437, 0.537] | 0.048 [-0.049, 0.126] |
| J_iso of c0: share by source | 0.075 [0.070, 0.081] | 0.091 [0.085, 0.098] | 0.834 [0.822, 0.845] |
| J_iso of all: share by source | 0.060 [0.056, 0.064] | 0.078 [0.073, 0.084] | 0.862 [0.852, 0.870] |
| J_iso of layer: share by source | 0.068 [0.064, 0.073] | 0.087 [0.081, 0.093] | 0.845 [0.834, 0.854] |
| J_iso of dar: share by source | 0.001 [0.001, 0.001] | 0.021 [0.017, 0.025] | 0.978 [0.975, 0.982] |
| J_diag (real INT4 error) of c0: share by source | 0.038 [0.034, 0.042] | 0.052 [0.046, 0.059] | 0.910 [0.900, 0.919] |
| J_diag (real INT4 error) of f:zero_all: share by source | 0.034 [0.030, 0.039] | 0.055 [0.050, 0.061] | 0.911 [0.902, 0.919] |
| J_diag (real INT4 error) of f:zero_layer: share by source | 0.042 [0.037, 0.046] | 0.061 [0.055, 0.067] | 0.897 [0.887, 0.907] |
| J_diag (real INT4 error) of f:zero_dar: share by source | 0.001 [0.001, 0.001] | 0.021 [0.017, 0.024] | 0.978 [0.975, 0.982] |

Part of the squared norm of position 0's q/k/v input left outside the protected subspace (all layers): c0 0.959, all 0.498, layer 0.589, dar 0.072.

(b), (c): runs/dar/mech not complete yet.

## (d) Does the gain of R_DAR come from position 0?

Existing A4-only KL of the selection stage (error at every source of the window), first windows against later windows.
In a later window the earlier tokens, position 0 and the prompt among them, are a clean floating-point prefix.

| windows | questions | entry | C0 | R_all | R_layer | R_DAR | R_DAR / R_layer | R_DAR / R_all | R_all / C0 |
|---|---|---|---|---|---|---|---|---|---|
| first | 16 | qkv | 0.00441 | 0.00306 | 0.00326 | 0.00247 | 0.757 [0.730, 0.788] | 0.807 [0.772, 0.844] | 0.693 [0.665, 0.721] |
| first | 16 | gateup | 0.01146 | 0.00830 | 0.00775 | 0.00772 | 0.996 [0.961, 1.034] | 0.931 [0.902, 0.961] | 0.724 [0.708, 0.740] |
| first | 16 | both | 0.01616 | 0.01154 | 0.01115 | 0.01051 | 0.942 [0.928, 0.956] | 0.910 [0.890, 0.932] | 0.714 [0.695, 0.733] |
| later | 16 | qkv | 0.00267 | 0.00198 | 0.00197 | 0.00197 | 1.000 [0.963, 1.045] | 0.999 [0.955, 1.046] | 0.740 [0.707, 0.779] |
| later | 16 | gateup | 0.00923 | 0.00635 | 0.00596 | 0.00601 | 1.010 [0.982, 1.037] | 0.948 [0.926, 0.968] | 0.688 [0.670, 0.705] |
| later | 16 | both | 0.01221 | 0.00850 | 0.00807 | 0.00802 | 0.994 [0.967, 1.022] | 0.943 [0.916, 0.965] | 0.696 [0.678, 0.720] |

Masked error (scripts/dar_first.py): not complete yet.
