# Layer-9 direction experiment (MXFP4 tables chosen by an answer-margin signal or by a next-token signal)

## Sets and pairing coverage

| set | questions with a conforming prefix | paired (credible wrong answer) | from earlier runs | from BF16 short samples | answer string already in the prefix |
|---|---|---|---|---|---|
| calibration | 32.0000 | 23.0000 | 8.0000 | 15.0000 | 7.0000 |
| test | 32.0000 | 4.0000 | 1.0000 | 3.0000 | 21.0000 |
| continuation | 32.0000 | 7.0000 | 0.0000 | 7.0000 | 25.0000 |

## Calibration (fit_replay.py --fit)

| table | ids (KV head 0 | KV head 1) | margin MSE vs V* | next-token MSE vs V* | chosen by |
|---|---|---|---|---|
| 0.0000 | 0 0 0 0 | 0 0 0 0 | 0.3250 | 0.0483 | RNE |
| 1.0000 | 1 1 1 1 | 1 1 1 1 | 0.4368 | 0.0511 | DC |
| 2.0000 | 21 24 19 31 | 5 12 13 28 | 0.3563 | 0.0529 | random |
| 3.0000 | 32 20 19 7 | 29 26 29 3 | 0.8098 | 0.0493 |  |
| 4.0000 | 6 11 16 5 | 4 25 18 26 | 0.2350 | 0.1161 | task |
| 5.0000 | 12 6 6 16 | 32 5 7 32 | 0.3634 | 0.0382 | LM |
| 6.0000 | 24 19 9 14 | 18 16 27 32 | 0.3910 | 0.0436 |  |
| 7.0000 | 16 4 32 20 | 13 22 15 23 | 0.4630 | 0.0482 |  |
| 8.0000 | 13 17 4 9 | 9 12 4 14 | 0.5686 | 0.0697 |  |
| 9.0000 | 29 9 10 18 | 14 17 29 27 | 0.5693 | 0.0636 |  |

Calibration questions in the fit: 23. Task table 4, LM table 5.


## Calibration set: 32 questions, 23 paired

| policy | margin distortion (m - m_ref)^2 | mean |m - m_ref| | mean margin m | share ranking the wrong answer first | flips right -> wrong vs V* | flips wrong -> right vs V* | correct-answer NLL (all questions) | NLL - V* [95%] | correct-answer distortion (NLL - NLL_ref)^2, all questions | next-token distortion (lm - lm_ref)^2 | layer-9 real-A4 error / V* output energy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Vstar | 0.0000 | 0.0000 | -0.7158 | 0.6522 | 0.0000 | 0.0000 | 2.1626 | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.0000 | n/a |
| T0 (RNE) | 0.3250 | 0.4276 | -0.8272 | 0.6522 | 1.0000 | 1.0000 | 2.2105 | 0.0479 [-0.0562, 0.1550] | 0.0951 | 0.0963 | 0.0088 |
| T1 (DC) | 0.4368 | 0.4597 | -0.9073 | 0.6957 | 3.0000 | 2.0000 | 2.2656 | 0.1030 [0.0044, 0.1998] | 0.0907 | 0.1098 | 0.0088 |
| T2 (random) | 0.3563 | 0.4642 | -1.0366 | 0.6957 | 2.0000 | 1.0000 | 2.3687 | 0.2061 [0.0861, 0.3411] | 0.1781 | 0.0404 | 0.0087 |
| T3 | 0.8098 | 0.6315 | -1.0248 | 0.6957 | 3.0000 | 2.0000 | 2.3465 | 0.1839 [0.0456, 0.3348] | 0.2097 | 0.0426 | 0.0088 |
| T4 (task) | 0.2350 | 0.3605 | -0.7453 | 0.6522 | 1.0000 | 1.0000 | 2.1825 | 0.0199 [-0.0716, 0.1082] | 0.0674 | 0.1009 | 0.0088 |
| T5 (LM) | 0.3634 | 0.4470 | -0.9479 | 0.6957 | 3.0000 | 2.0000 | 2.2731 | 0.1105 [-0.0244, 0.2621] | 0.1885 | 0.0374 | 0.0088 |
| T6 | 0.3910 | 0.4616 | -0.8664 | 0.6087 | 1.0000 | 2.0000 | 2.2475 | 0.0849 [-0.0461, 0.2163] | 0.1523 | 0.0475 | 0.0088 |
| T7 | 0.4630 | 0.5075 | -0.9621 | 0.6957 | 3.0000 | 2.0000 | 2.2780 | 0.1154 [-0.0175, 0.2632] | 0.1797 | 0.0541 | 0.0088 |
| T8 | 0.5686 | 0.4871 | -0.7805 | 0.6522 | 2.0000 | 2.0000 | 2.1616 | -9.927e-04 [-0.0980, 0.0983] | 0.0812 | 0.2690 | 0.0087 |
| T9 | 0.5693 | 0.4874 | -0.8636 | 0.6522 | 1.0000 | 1.0000 | 2.2364 | 0.0738 [-0.0398, 0.1943] | 0.1205 | 0.0999 | 0.0089 |
| INT4 | 0.7756 | 0.5986 | -0.8809 | 0.6087 | 1.0000 | 2.0000 | 2.2834 | 0.1208 [-0.0350, 0.2880] | 0.2322 | 0.0642 | 0.0061 |
| Vfloat_all | 0.3087 | 0.4404 | -0.8925 | 0.6522 | 2.0000 | 2.0000 | 2.2649 | 0.1023 [0.0081, 0.2015] | 0.0886 | 0.0591 | n/a |
| MX_RNE_all | 0.2746 | 0.4105 | -0.9581 | 0.6957 | 2.0000 | 1.0000 | 2.3104 | 0.1478 [0.0536, 0.2429] | 0.0972 | 0.0434 | n/a |
| BF16 | 0.3762 | 0.4954 | -1.0292 | 0.7391 | 3.0000 | 1.0000 | 2.1344 | -0.0282 [-0.1714, 0.1216] | 0.1796 | 0.1934 | n/a |


V* ranks the wrong answer first on 15 of 23 paired questions; BF16 on 17.


### Null control (amendment 1): the same policy with the prefix fed in 256-token chunks

| pair | margin distortion (m - m')^2 | mean |m - m'| | correct-answer distortion, all questions | next-token distortion | margin distortion vs V* within the 256-token chunking |
|---|---|---|---|---|---|
| Vstar_chunk256 vs Vstar | 0.1932 | 0.3466 | 0.0807 | 0.1049 | 0.0000 |
| T0_chunk256 vs T0 | 0.2610 | 0.3709 | 0.1406 | 0.0496 | 0.1960 |
| INT4_chunk256 vs INT4 | 0.7301 | 0.6092 | 0.2407 | 0.1066 | 0.3550 |

The first row is the distortion with no change of V at all; a table whose distortion against V* is not below it cannot be told from no change by this readout.


### V of every layer in floating point or in MXFP4, same prefix

| difference | correct-answer NLL [95%], all questions | margin [95%], paired questions | NLL of the next token of the prefix [95%], all questions |
|---|---|---|---|
| Vfloat_all - INT4 | -0.0185 [-0.1668, 0.1112] | -0.0116 [-0.2577, 0.2797] | -0.0120 [-0.1216, 0.0882] |
| MX_RNE_all - INT4 | 0.0270 [-0.0953, 0.1443] | -0.0772 [-0.3388, 0.1758] | -0.0418 [-0.1335, 0.0448] |
| MX_RNE_all - Vfloat_all | 0.0455 [-0.0518, 0.1428] | -0.0656 [-0.2529, 0.1049] | -0.0298 [-0.0964, 0.0468] |
| INT4 - BF16 | 0.1490 [-0.0148, 0.3086] | 0.1483 [-0.1006, 0.4210] | 0.1076 [-0.0088, 0.2770] |
| Vfloat_all - BF16 | 0.1305 [-0.0041, 0.2694] | 0.1367 [-0.0545, 0.3409] | 0.0956 [0.0044, 0.2008] |


### Task table against the controls (paired by question)

| difference | margin distortion [95%], paired questions | correct-answer NLL [95%], all questions | |m - m_ref| [95%] | correct-answer distortion [95%], all questions (not the selection objective) |
|---|---|---|---|---|
| task - RNE | -0.0900 [-0.2153, 0.0342] | -0.0280 [-0.1076, 0.0591] | -0.0671 [-0.1872, 0.0594] | -0.02771 [-0.06466, 0.00614] |
| task - random | -0.1213 [-0.3819, 0.1222] | -0.1862 [-0.3229, -0.0603] | -0.1037 [-0.3040, 0.0803] | -0.11079 [-0.27833, 0.01423] |
| task - LM | -0.1284 [-0.3664, 0.0703] | -0.0906 [-0.2328, 0.0345] | -0.0864 [-0.2921, 0.1041] | -0.12118 [-0.30258, 0.00572] |
| task - DC | -0.2018 [-0.5008, 0.0460] | -0.0831 [-0.1919, 0.0233] | -0.0991 [-0.2781, 0.0786] | -0.02333 [-0.06962, 0.01984] |
| task - INT4 | -0.5406 [-1.1806, -0.0426] | -0.1009 [-0.2828, 0.0613] | -0.2381 [-0.4987, -0.0084] | -0.16481 [-0.31763, -0.03926] |


Stratum, answer string already in the prefix (4 paired questions): margin distortion T0 0.6794, T1 1.1088, T2 0.1096, T3 1.1134, T4 0.5266, T5 1.0720, T6 1.0550, T7 0.9876, T8 0.6728, T9 2.1145, INT4 1.8185.


Stratum, not yet in the prefix (19 paired questions): margin distortion T0 0.2504, T1 0.2953, T2 0.4083, T3 0.7458, T4 0.1736, T5 0.2142, T6 0.2513, T7 0.3526, T8 0.5466, T9 0.2440, INT4 0.5560.


## Test set: 32 questions, 4 paired

| policy | margin distortion (m - m_ref)^2 | mean |m - m_ref| | mean margin m | share ranking the wrong answer first | flips right -> wrong vs V* | flips wrong -> right vs V* | correct-answer NLL (all questions) | NLL - V* [95%] | correct-answer distortion (NLL - NLL_ref)^2, all questions | next-token distortion (lm - lm_ref)^2 | layer-9 real-A4 error / V* output energy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Vstar | 0.0000 | 0.0000 | -1.1479 | 0.7500 | 0.0000 | 0.0000 | 1.5417 | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.0000 | n/a |
| T0 (RNE) | 0.2725 | 0.4299 | -1.2515 | 0.7500 | 0.0000 | 0.0000 | 1.5498 | 0.0081 [-0.0709, 0.0884] | 0.0531 | 0.0266 | 0.0087 |
| T1 (DC) | 0.6529 | 0.6086 | -1.5870 | 0.7500 | 0.0000 | 0.0000 | 1.5561 | 0.0144 [-0.0840, 0.1217] | 0.0873 | 0.0177 | 0.0087 |
| T2 (random) | 0.3157 | 0.3605 | -1.3479 | 0.7500 | 0.0000 | 0.0000 | 1.5573 | 0.0157 [-0.0900, 0.1232] | 0.0935 | 0.0323 | 0.0087 |
| T4 (task) | 0.0533 | 0.1964 | -1.3443 | 0.7500 | 0.0000 | 0.0000 | 1.5096 | -0.0320 [-0.0913, 0.0202] | 0.0269 | 0.0285 | 0.0088 |
| T5 (LM) | 0.0173 | 0.0975 | -1.1687 | 0.7500 | 0.0000 | 0.0000 | 1.5273 | -0.0143 [-0.0635, 0.0343] | 0.0201 | 0.0247 | 0.0087 |
| INT4 | 0.0682 | 0.2037 | -1.3098 | 0.7500 | 0.0000 | 0.0000 | 1.5183 | -0.0234 [-0.0838, 0.0305] | 0.0273 | 0.0441 | 0.0059 |
| Vfloat_all | 0.0316 | 0.1416 | -1.1753 | 0.7500 | 0.0000 | 0.0000 | 1.5477 | 0.0061 [-0.0497, 0.0638] | 0.0262 | 0.0145 | n/a |
| MX_RNE_all | 0.1670 | 0.3313 | -1.1455 | 0.7500 | 0.0000 | 0.0000 | 1.5273 | -0.0143 [-0.0850, 0.0510] | 0.0385 | 0.0236 | n/a |
| BF16 | 0.4645 | 0.4698 | -1.4422 | 0.7500 | 0.0000 | 0.0000 | 1.7379 | 0.1963 [0.0931, 0.3106] | 0.1369 | 0.0596 | n/a |


V* ranks the wrong answer first on 3 of 4 paired questions; BF16 on 3.


### Null control (amendment 1): the same policy with the prefix fed in 256-token chunks

| pair | margin distortion (m - m')^2 | mean |m - m'| | correct-answer distortion, all questions | next-token distortion | margin distortion vs V* within the 256-token chunking |
|---|---|---|---|---|---|
| Vstar_chunk256 vs Vstar | 0.0801 | 0.2487 | 0.0279 | 0.0763 | 0.0000 |
| T0_chunk256 vs T0 | 0.2036 | 0.3008 | 0.0467 | 0.0190 | 0.0613 |
| INT4_chunk256 vs INT4 | 0.0978 | 0.2823 | 0.0803 | 0.0451 | 0.0629 |

The first row is the distortion with no change of V at all; a table whose distortion against V* is not below it cannot be told from no change by this readout.


### V of every layer in floating point or in MXFP4, same prefix

| difference | correct-answer NLL [95%], all questions | margin [95%], paired questions | NLL of the next token of the prefix [95%], all questions |
|---|---|---|---|
| Vfloat_all - INT4 | 0.0294 [-0.0481, 0.1134] | 0.1345 [-0.0676, 0.3954] | 0.0072 [-0.0684, 0.0788] |
| MX_RNE_all - INT4 | 0.0090 [-0.0618, 0.0774] | 0.1643 [-0.1489, 0.5730] | -0.0354 [-0.1154, 0.0389] |
| MX_RNE_all - Vfloat_all | -0.0204 [-0.0909, 0.0478] | 0.0298 [-0.2393, 0.2206] | -0.0426 [-0.0820, -0.0109] |
| INT4 - BF16 | -0.2196 [-0.3537, -0.1040] | 0.1324 [-0.3001, 0.6186] | 0.0702 [-0.0226, 0.1750] |
| Vfloat_all - BF16 | -0.1902 [-0.2971, -0.0909] | 0.2669 [-0.1658, 0.7828] | 0.0774 [0.0256, 0.1413] |


### Task table against the controls (paired by question)

| difference | margin distortion [95%], paired questions | correct-answer NLL [95%], all questions | |m - m_ref| [95%] | correct-answer distortion [95%], all questions (not the selection objective) |
|---|---|---|---|---|
| task - RNE | -0.2193 [-0.5203, 0.0361] | -0.0402 [-0.1150, 0.0322] | -0.2336 [-0.5799, 0.1368] | -0.02618 [-0.05897, 0.00454] |
| task - random | -0.2624 [-0.8696, 0.0953] | -0.0477 [-0.1547, 0.0501] | -0.1642 [-0.6827, 0.2595] | -0.06657 [-0.14102, -0.00251] |
| task - LM | 0.0359 [-0.0194, 0.0970] | -0.0177 [-0.0623, 0.0275] | 0.0989 [-0.0493, 0.2486] | 0.00679 [-0.01181, 0.02743] |
| task - DC | -0.5997 [-1.7502, 0.0280] | -0.0464 [-0.1495, 0.0383] | -0.4122 [-1.0755, 0.0199] | -0.06034 [-0.15716, 0.00329] |
| task - INT4 | -0.0149 [-0.1245, 0.0946] | -0.0086 [-0.0830, 0.0571] | -0.0074 [-0.2785, 0.2638] | -4.099e-04 [-0.03296, 0.03596] |


Stratum, answer string already in the prefix (2 paired questions): margin distortion T0 0.3477, T1 1.1952, T2 0.5975, T4 0.0726, T5 0.0288, INT4 0.0840.


Stratum, not yet in the prefix (2 paired questions): margin distortion T0 0.1973, T1 0.1107, T2 0.0339, T4 0.0339, T5 0.0058, INT4 0.0524.


### fit_replay.py --score (the supplied tool)

```json
{
 "n_questions": 4,
 "index": {
  "RNE": 0,
  "DC": 1,
  "random": 2,
  "task": 4,
  "LM": 5
 },
 "margin_mse": {
  "RNE": 0.2725215680797819,
  "DC": 0.6529207930988081,
  "random": 0.31570144789435034,
  "task": 0.053256940100941993,
  "LM": 0.01732221686578115
 },
 "task_minus_control": {
  "RNE": [
   -0.21926462797883992,
   -0.5203279389799597,
   0.03611142564737925
  ],
  "DC": [
   -0.5996638529978661,
   -1.7502211497145566,
   0.028025367804607827
  ],
  "random": [
   -0.26244450779340833,
   -0.8695634559868493,
   0.09525397873478976
  ],
  "LM": [
   0.03593472323516085,
   -0.01940684690597013,
   0.09702186387849177
  ]
 }
}
```

### Gate

```json
{
 "task_minus_RNE_upper_below_zero": false,
 "task_minus_random_upper_below_zero": false,
 "task_nll_not_worse_than_RNE": true,
 "task_minus_LM_upper_below_zero": false,
 "continuation": false
}
```
