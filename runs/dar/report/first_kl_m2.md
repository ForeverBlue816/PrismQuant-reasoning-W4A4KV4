# First position, two-by-two on M2 (base: R_all + matched GPTQ, tag zall)

Fixed-prefix KL(BF16 || runtime), complete W4A4KV4 runtime with a continuous cache (scripts/dar_first_kl.py, configs/dar/amendment_8.json); 16 selection sequences; mean per sequence, then over sequences; paired intervals (20000 resamples, seed 20261221). B, C and D are mixed precision: one position of each sequence is exempt.

Checks: {"A_repeat_bitwise_equal": "16 of 16", "A_against_existing_full_kl": {"existing_mean": 0.0898714034875517, "A_mean": 0.09086492317043067, "largest_relative_difference_of_one_sequence": 0.09460575319338194}, "bypassed_values_per_sequence_B": [108], "extra_cache_bytes_per_sequence": {"values": 46080, "bytes_16bit": 92160, "bytes_4bit": 23040, "extra_bytes": 69120}}

## Targets: generated (16 sequences)

| group | mean KL | A - group | group / A | sequences below A |
|---|---|---|---|---|
| A | 0.09086 | – | – | – |
| B | 0.08662 | 0.00424 [0.00251, 0.00606] | 0.953 [0.933, 0.973] | 15 / 16 |
| C | 0.08805 | 0.00282 [0.00128, 0.00435] | 0.969 [0.952, 0.986] | 13 / 16 |
| D | 0.08540 | 0.00546 [0.00397, 0.00695] | 0.940 [0.921, 0.957] | 16 / 16 |
| B1 | 0.08963 | 0.00123 [-0.00060, 0.00354] | 0.986 [0.962, 1.007] | 8 / 16 |
| C1 | 0.08846 | 0.00240 [0.00095, 0.00383] | 0.974 [0.956, 0.990] | 13 / 16 |
| D1 | 0.08922 | 0.00164 [0.00014, 0.00330] | 0.982 [0.964, 0.998] | 9 / 16 |
| R_DAR A | 0.08403 | 0.00683 [0.00428, 0.00954] | 0.925 [0.896, 0.952] | 15 / 16 |

Interaction, (A - D) - (A - B) - (A - C): -0.00159 [-0.00427, 0.00100].
Position 1 instead of position 0, KL(B1) - KL(B): 0.00301 [0.00111, 0.00480].
Position 1 instead of position 0, KL(C1) - KL(C): 0.00041 [-0.00094, 0.00183].
Position 1 instead of position 0, KL(D1) - KL(D): 0.00382 [0.00216, 0.00546].
Share of R_DAR's advantage over R_all reached by B: 0.621 [0.366, 1.011].
Share of R_DAR's advantage over R_all reached by C: 0.412 [0.216, 0.635].
Share of R_DAR's advantage over R_all reached by D: 0.800 [0.563, 1.216].

## Targets: generated < 4096 (16 sequences)

| group | mean KL | A - group | group / A | sequences below A |
|---|---|---|---|---|
| A | 0.09498 | – | – | – |
| B | 0.09136 | 0.00362 [0.00108, 0.00617] | 0.962 [0.934, 0.989] | 12 / 16 |
| C | 0.09223 | 0.00274 [0.00020, 0.00510] | 0.971 [0.946, 0.998] | 12 / 16 |
| D | 0.08994 | 0.00504 [0.00285, 0.00718] | 0.947 [0.924, 0.970] | 14 / 16 |
| B1 | 0.09383 | 0.00114 [-0.00122, 0.00401] | 0.988 [0.959, 1.013] | 8 / 16 |
| C1 | 0.09312 | 0.00185 [-0.00014, 0.00359] | 0.980 [0.960, 1.001] | 12 / 16 |
| D1 | 0.09304 | 0.00194 [-0.00011, 0.00402] | 0.980 [0.958, 1.001] | 9 / 16 |
| R_DAR A | 0.08904 | 0.00594 [0.00225, 0.00968] | 0.938 [0.901, 0.975] | 12 / 16 |

Interaction, (A - D) - (A - B) - (A - C): -0.00133 [-0.00522, 0.00241].
Position 1 instead of position 0, KL(B1) - KL(B): 0.00248 [0.00025, 0.00484].
Position 1 instead of position 0, KL(C1) - KL(C): 0.00089 [-0.00083, 0.00282].
Position 1 instead of position 0, KL(D1) - KL(D): 0.00310 [0.00089, 0.00525].
Share of R_DAR's advantage over R_all reached by B: 0.610 [0.179, 1.676].
Share of R_DAR's advantage over R_all reached by C: 0.462 [0.036, 1.210].
Share of R_DAR's advantage over R_all reached by D: 0.848 [0.464, 2.051].

## Targets: generated >= 4096 (14 sequences)

| group | mean KL | A - group | group / A | sequences below A |
|---|---|---|---|---|
| A | 0.08498 | – | – | – |
| B | 0.08017 | 0.00482 [0.00277, 0.00683] | 0.943 [0.919, 0.968] | 12 / 14 |
| C | 0.08247 | 0.00252 [0.00050, 0.00450] | 0.970 [0.946, 0.994] | 11 / 14 |
| D | 0.07973 | 0.00526 [0.00397, 0.00675] | 0.938 [0.921, 0.953] | 14 / 14 |
| B1 | 0.08447 | 0.00052 [-0.00113, 0.00205] | 0.994 [0.976, 1.014] | 9 / 14 |
| C1 | 0.08193 | 0.00305 [0.00069, 0.00532] | 0.964 [0.937, 0.992] | 13 / 14 |
| D1 | 0.08411 | 0.00088 [-0.00096, 0.00275] | 0.990 [0.967, 1.011] | 9 / 14 |
| R_DAR A | 0.07840 | 0.00658 [0.00367, 0.00937] | 0.923 [0.890, 0.957] | 11 / 14 |

Interaction, (A - D) - (A - B) - (A - C): -0.00208 [-0.00554, 0.00139].
Position 1 instead of position 0, KL(B1) - KL(B): 0.00430 [0.00259, 0.00602].
Position 1 instead of position 0, KL(C1) - KL(C): -0.00054 [-0.00236, 0.00123].
Position 1 instead of position 0, KL(D1) - KL(D): 0.00438 [0.00254, 0.00622].
Share of R_DAR's advantage over R_all reached by B: 0.732 [0.447, 1.152].
Share of R_DAR's advantage over R_all reached by C: 0.383 [0.107, 0.641].
Share of R_DAR's advantage over R_all reached by D: 0.799 [0.573, 1.270].

## Targets: prompt (16 sequences)

| group | mean KL | A - group | group / A | sequences below A |
|---|---|---|---|---|
| A | 0.19703 | – | – | – |
| B | 0.16228 | 0.03475 [0.00779, 0.06562] | 0.824 [0.706, 0.955] | 11 / 16 |
| C | 0.17624 | 0.02079 [-0.00248, 0.04659] | 0.894 [0.790, 1.014] | 11 / 16 |
| D | 0.17904 | 0.01799 [-0.02077, 0.06108] | 0.909 [0.720, 1.113] | 8 / 16 |
| B1 | 0.19983 | -0.00280 [-0.04009, 0.03398] | 1.014 [0.839, 1.214] | 10 / 16 |
| C1 | 0.19187 | 0.00516 [-0.02949, 0.03513] | 0.974 [0.843, 1.168] | 9 / 16 |
| D1 | 0.20137 | -0.00433 [-0.03900, 0.02866] | 1.022 [0.867, 1.209] | 6 / 16 |
| R_DAR A | 0.15956 | 0.03748 [-0.00188, 0.07854] | 0.810 [0.648, 1.011] | 10 / 16 |

Interaction, (A - D) - (A - B) - (A - C): -0.03755 [-0.07450, -0.00848].
Position 1 instead of position 0, KL(B1) - KL(B): 0.03755 [0.00947, 0.06713].
Position 1 instead of position 0, KL(C1) - KL(C): 0.01563 [-0.00535, 0.04183].
Position 1 instead of position 0, KL(D1) - KL(D): 0.02233 [-0.01348, 0.06230].
R_DAR's advantage over R_all has an interval that includes zero here: no share is computed.

