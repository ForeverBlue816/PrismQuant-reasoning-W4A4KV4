# Where the sensitivity of the R1 entries comes from (M2, 16 selection questions)

Exploratory and descriptive (configs/dar/amendment_6.json). Floating-point model; weight of a source = squared
gradient of the log-probability of sampled targets with respect to the entry's input, as in DAR-Zero.

## (a) Current against future targets (existing DAR-Zero statistics)

| entry | share of the joint weight | of it from the current target | from future targets |
|---|---|---|---|
| q/k/v | 0.495 [0.476, 0.516] | 0.095 [0.087, 0.103] | 0.905 |
| gate/up | 0.505 [0.484, 0.524] | 0.487 [0.472, 0.502] | 0.513 |

| layers | q/k/v: share of the joint weight | current-target part | gate/up: share | current-target part |
|---|---|---|---|---|
| first third (0-11) | 0.098 | 0.015 | 0.083 | 0.113 |
| middle third (12-23) | 0.285 | 0.095 | 0.284 | 0.376 |
| last third (24-35) | 0.111 | 0.167 | 0.138 | 0.940 |

Per layer (share of the joint weight / current-target part):

| layer | q/k/v | gate/up |
|---|---|---|
| 0 | 0.0009 / 0.07 | 0.0015 / 0.08 |
| 1 | 0.0011 / 0.01 | 0.0005 / 0.06 |
| 2 | 0.0020 / 0.01 | 0.0014 / 0.04 |
| 3 | 0.0023 / 0.01 | 0.0012 / 0.07 |
| 4 | 0.0020 / 0.02 | 0.0027 / 0.08 |
| 5 | 0.0029 / 0.02 | 0.0062 / 0.10 |
| 6 | 0.0036 / 0.03 | 0.0089 / 0.09 |
| 7 | 0.0175 / 0.01 | 0.0082 / 0.10 |
| 8 | 0.0138 / 0.01 | 0.0098 / 0.11 |
| 9 | 0.0180 / 0.01 | 0.0116 / 0.11 |
| 10 | 0.0221 / 0.01 | 0.0145 / 0.13 |
| 11 | 0.0118 / 0.03 | 0.0165 / 0.15 |
| 12 | 0.0138 / 0.04 | 0.0202 / 0.17 |
| 13 | 0.0155 / 0.03 | 0.0218 / 0.18 |
| 14 | 0.0170 / 0.06 | 0.0257 / 0.20 |
| 15 | 0.0209 / 0.06 | 0.0258 / 0.22 |
| 16 | 0.0453 / 0.04 | 0.0278 / 0.26 |
| 17 | 0.0276 / 0.07 | 0.0289 / 0.30 |
| 18 | 0.0225 / 0.12 | 0.0278 / 0.36 |
| 19 | 0.0322 / 0.07 | 0.0249 / 0.43 |
| 20 | 0.0243 / 0.13 | 0.0230 / 0.50 |
| 21 | 0.0210 / 0.15 | 0.0203 / 0.58 |
| 22 | 0.0310 / 0.16 | 0.0208 / 0.72 |
| 23 | 0.0143 / 0.25 | 0.0174 / 0.82 |
| 24 | 0.0132 / 0.27 | 0.0147 / 0.83 |
| 25 | 0.0137 / 0.13 | 0.0126 / 0.87 |
| 26 | 0.0134 / 0.13 | 0.0106 / 0.89 |
| 27 | 0.0099 / 0.14 | 0.0096 / 0.91 |
| 28 | 0.0069 / 0.21 | 0.0101 / 0.93 |
| 29 | 0.0077 / 0.13 | 0.0072 / 0.93 |
| 30 | 0.0091 / 0.11 | 0.0064 / 0.95 |
| 31 | 0.0071 / 0.14 | 0.0054 / 0.95 |
| 32 | 0.0079 / 0.12 | 0.0046 / 0.97 |
| 33 | 0.0090 / 0.14 | 0.0047 / 0.97 |
| 34 | 0.0079 / 0.17 | 0.0104 / 0.99 |
| 35 | 0.0055 / 0.39 | 0.0417 / 1.00 |

Top 1% of the sources of a window by future q/k/v weight (summed over layers): median share of that weight 0.786. Tokens that hold most of the top-1% weight:

| token | share of the top-1% weight | share of the top-1% sources | share of all sources |
|---|---|---|---|
| `'<|im_start|>'` | 0.898 | 0.015 | 0.0003 |
| `' '` | 0.035 | 0.155 | 0.0567 |
| `' the'` | 0.006 | 0.029 | 0.0208 |
| `'1'` | 0.004 | 0.039 | 0.0369 |
| `'('` | 0.003 | 0.023 | 0.0044 |
| `'2'` | 0.003 | 0.030 | 0.0293 |
| `'6'` | 0.003 | 0.021 | 0.0148 |
| `' ='` | 0.003 | 0.024 | 0.0173 |
| `' a'` | 0.002 | 0.008 | 0.0131 |
| `'='` | 0.002 | 0.024 | 0.0131 |
| `' �'` | 0.002 | 0.003 | 0.0021 |
| `'�'` | 0.002 | 0.001 | 0.0005 |
| `'\n'` | 0.002 | 0.015 | 0.0017 |
| `'0'` | 0.002 | 0.023 | 0.0177 |
| `','` | 0.001 | 0.030 | 0.0565 |

Future q/k/v weight in the prompt part of the sources: 0.666 (the prompt is 0.021 of the sources).

Position 0 of the sequence (one source per question) holds 0.653 of the future weight of the q/k/v entry and 0.000 of the future weight of the gate/up entry. Its input is the same vector in every sequence.

Where the difference between R_layer and R_DAR comes from at the q/k/v entry (existing selection arrays):

| quantity | position 0 | rest of the prompt | generated tokens |
|---|---|---|---|
| J_iso(R_layer) - J_iso(R_DAR), share | 0.979 [0.976, 0.982] | 0.001 [0.000, 0.001] | 0.020 [0.017, 0.024] |
| J_diag(R_layer) - J_diag(R_DAR), share (real INT4 error) | 0.967 [0.953, 0.979] | -0.000 [-0.002, 0.001] | 0.034 [0.022, 0.048] |
| J_iso of c0: share by source | 0.677 [0.646, 0.709] | 0.011 [0.007, 0.015] | 0.312 [0.281, 0.343] |
| J_iso of all: share by source | 0.578 [0.545, 0.613] | 0.017 [0.011, 0.025] | 0.405 [0.371, 0.438] |
| J_iso of layer: share by source | 0.567 [0.533, 0.602] | 0.018 [0.011, 0.026] | 0.416 [0.381, 0.449] |
| J_iso of dar: share by source | 0.001 [0.001, 0.001] | 0.042 [0.026, 0.059] | 0.958 [0.940, 0.974] |
| J_diag (real INT4 error) of c0: share by source | 0.390 [0.348, 0.438] | 0.020 [0.012, 0.030] | 0.590 [0.543, 0.631] |
| J_diag (real INT4 error) of f:zero_all: share by source | 0.460 [0.417, 0.507] | 0.021 [0.013, 0.031] | 0.518 [0.473, 0.563] |
| J_diag (real INT4 error) of f:zero_layer: share by source | 0.452 [0.413, 0.495] | 0.022 [0.013, 0.032] | 0.527 [0.485, 0.565] |
| J_diag (real INT4 error) of f:zero_dar: share by source | 0.000 [0.000, 0.000] | 0.041 [0.025, 0.058] | 0.959 [0.941, 0.975] |

Part of the squared norm of position 0's q/k/v input left outside the protected subspace (all layers): c0 0.827, all 0.338, layer 0.330, dar 0.084.

(b), (c): runs/dar/mech not complete yet.

## (d) Does the gain of R_DAR come from position 0?

Existing A4-only KL of the selection stage (error at every source of the window), first windows against later windows.
In a later window the earlier tokens, position 0 and the prompt among them, are a clean floating-point prefix.

| windows | questions | entry | C0 | R_all | R_layer | R_DAR | R_DAR / R_layer | R_DAR / R_all | R_all / C0 |
|---|---|---|---|---|---|---|---|---|---|
| first | 16 | qkv | 0.01465 | 0.01047 | 0.01078 | 0.00395 | 0.366 [0.352, 0.382] | 0.377 [0.363, 0.390] | 0.714 [0.677, 0.755] |
| first | 16 | gateup | 0.01796 | 0.01087 | 0.01078 | 0.01073 | 0.995 [0.958, 1.029] | 0.987 [0.952, 1.022] | 0.605 [0.582, 0.627] |
| first | 16 | both | 0.03289 | 0.02200 | 0.02225 | 0.01505 | 0.676 [0.661, 0.692] | 0.684 [0.659, 0.710] | 0.669 [0.640, 0.697] |
| later | 14 | qkv | 0.00529 | 0.00329 | 0.00323 | 0.00323 | 1.000 [0.952, 1.046] | 0.980 [0.947, 1.013] | 0.622 [0.587, 0.656] |
| later | 14 | gateup | 0.01523 | 0.00901 | 0.00863 | 0.00886 | 1.026 [0.995, 1.056] | 0.983 [0.945, 1.015] | 0.591 [0.568, 0.614] |
| later | 14 | both | 0.02050 | 0.01260 | 0.01272 | 0.01226 | 0.964 [0.930, 1.013] | 0.973 [0.937, 1.018] | 0.615 [0.598, 0.634] |

Error at chosen sources only (scripts/dar_first.py, configs/dar/amendment_6a.json; first window of 16 questions, 60754 targets). Check against the selection stage (mask 'all', same error and targets): the preset bound of 2% per sequence is **not met** (largest difference of one sequence 0.192). 4 of 16 sequences are reproduced to 1e-9 (their selection pass ran on the same GPU model as this job); the others differ by 0.101 in the median with either sign, and the KL summed over the 16 sequences differs by at most 0.029 over rotations and entries. The dynamic INT4 rounding makes the KL of a single sequence depend on the hardware's last bits; the tables below are means over sequences with paired intervals.

Entry qkv: mean KL per target.

| R1 | all | not0 | notprompt | only0 | onlyprompt | not0 / all | only0 / all | notprompt / all |
|---|---|---|---|---|---|---|---|---|
| c0 | 0.01468 | 0.00682 | 0.00647 | 0.00791 | 0.00824 | 0.465 [0.441, 0.486] | 0.539 [0.518, 0.557] | 0.441 [0.414, 0.470] |
| zero_all | 0.01053 | 0.00432 | 0.00411 | 0.00644 | 0.00672 | 0.410 [0.394, 0.426] | 0.611 [0.584, 0.638] | 0.391 [0.373, 0.409] |
| zero_layer | 0.01083 | 0.00426 | 0.00390 | 0.00642 | 0.00669 | 0.394 [0.378, 0.410] | 0.593 [0.578, 0.608] | 0.360 [0.341, 0.380] |
| zero_dar | 0.00394 | 0.00405 | 0.00372 | 0.00000 | 0.00023 | 1.028 [0.995, 1.058] | 0.001 [0.000, 0.001] | 0.945 [0.911, 0.980] |

| ratio | all | not0 | notprompt | only0 | onlyprompt |
|---|---|---|---|---|---|
| dar / layer | 0.364 [0.347, 0.381] | 0.950 [0.889, 1.005] | 0.955 [0.915, 0.995] | 0.000 [0.000, 0.000] | 0.035 [0.022, 0.050] |
| dar / all | 0.374 [0.360, 0.388] | 0.938 [0.905, 0.973] | 0.905 [0.876, 0.939] | 0.000 [0.000, 0.000] | 0.035 [0.022, 0.050] |
| all / c0 | 0.717 [0.678, 0.758] | 0.633 [0.590, 0.679] | 0.636 [0.579, 0.690] | 0.813 [0.785, 0.847] | 0.815 [0.785, 0.850] |

Entry both: mean KL per target.

| R1 | all | not0 | notprompt | only0 | onlyprompt | not0 / all | only0 / all | notprompt / all |
|---|---|---|---|---|---|---|---|---|
| c0 | 0.03323 | 0.02642 | 0.02443 | 0.00784 | 0.00866 | 0.795 [0.775, 0.815] | 0.236 [0.230, 0.242] | 0.735 [0.703, 0.764] |
| zero_all | 0.02136 | 0.01543 | 0.01494 | 0.00653 | 0.00732 | 0.722 [0.692, 0.750] | 0.306 [0.294, 0.320] | 0.699 [0.673, 0.726] |
| zero_layer | 0.02235 | 0.01527 | 0.01486 | 0.00636 | 0.00716 | 0.683 [0.654, 0.714] | 0.285 [0.275, 0.294] | 0.665 [0.643, 0.688] |
| zero_dar | 0.01512 | 0.01541 | 0.01431 | 0.00000 | 0.00072 | 1.019 [0.983, 1.059] | 0.000 [0.000, 0.000] | 0.946 [0.923, 0.969] |

| ratio | all | not0 | notprompt | only0 | onlyprompt |
|---|---|---|---|---|---|
| dar / layer | 0.677 [0.658, 0.694] | 1.009 [0.971, 1.047] | 0.963 [0.929, 0.995] | 0.000 [0.000, 0.000] | 0.101 [0.066, 0.139] |
| dar / all | 0.708 [0.688, 0.728] | 0.999 [0.953, 1.045] | 0.958 [0.927, 0.995] | 0.000 [0.000, 0.000] | 0.098 [0.063, 0.138] |
| all / c0 | 0.643 [0.622, 0.664] | 0.584 [0.560, 0.613] | 0.611 [0.592, 0.632] | 0.833 [0.800, 0.871] | 0.846 [0.807, 0.894] |

KL at the q/k/v entry by position of the target (error at position 0 only / error at every source):

| R1 | 0-512 | 512-1024 | 1024-2048 | 2048-4096 |
|---|---|---|---|---|
| c0 | 0.486 | 0.575 | 0.545 | 0.541 |
| zero_all | 0.623 | 0.640 | 0.598 | 0.608 |
| zero_layer | 0.609 | 0.616 | 0.574 | 0.592 |
| zero_dar | 0.001 | 0.001 | 0.000 | 0.000 |
