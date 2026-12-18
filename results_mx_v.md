# V cache at W4A4KV4 on M1 C0: A4 reversal, V-only MXFP4, direction chosen by an answer signal

Model: DeepSeek-R1-Distill-Qwen-1.5B (M1), configuration C0 (W4, A4, K4, R2, most recent 32 tokens of V in high precision). Instructions of 2026-12-18 (`docs/2026-12-18/`), baseline commit `2ce2ad2`. The original INT4 study is in `results_v_rounding.md` and is not changed by anything here.

## 1. Why does A4 reverse the layer-0 result?

When a query puts almost all its attention on one token outside the 32-token window, the attention output is that token's cached V. A4 at the input of `o_proj` and the INT4 V quantizer use the same rotated basis, the same 128-channel group and the same min/max grid, so A4 of a nearest-rounded V returns the same values as A4 of the unquantized V: nearest rounding's error is removed. Codes that joint rounding (B) or signed rounding (C) moved away from nearest stay moved after A4.

- Reproduction on the same 4 development sequences, per sequence exact: linear B/A 0.9679, real A4 B/A 1.1324; layer 9 0.9929 and 0.9999.
- B − A after real A4 = +13.24% of A's error = linear −1.57% + fixed grid of the V\* output +14.28% (square +0.53%, cross term +13.76%) + dynamic scale and offset +0.52%. C − A = +7.63% = +1.05% + 6.22% + 0.36%.
- Groups (query × KV head) whose largest outside-window weight is at least 0.99 are 2.8% of all groups and carry 26.4% of the excess. In them nearest rounding has zero error after A4 in 92.4% of groups (fixed-grid / linear error 0.0041; B 0.4425, C 0.128). Groups with weight at least 0.3 carry 88%.
- The part of the V error in which B or C differs from nearest passes A4 with factor 1.0009 (B) and 1.0010 (C) in those groups.
- The worst 1% of queries hold 4.7% of the positive excess; 78% of queries have positive excess.
- Layer 9 has no group with weight at least 0.9, and B/A stays at 1.000.
- Path check: `o_proj` inputs of the runtime and of the replay, 12,582,912 elements per sequence, 0 different; largest |direct output − (star + delta)| after real A4 5.2e-6.

Not separated: whether B is worse than a random-sign rule for a structural reason. 9,156 of the 10,867 high-weight groups read the token " is"; B and control mask C1 change codes of that token, C and C2 do not, and the size after A4 follows that (B 105.1, C 29.7 measured; 104.8 and 29.5 predicted from weight² × changed codes × scale²). Three control masks cannot tell a rule from this one token.

## 2. How far is MXFP4 nearest rounding from INT4?

Same logical payload (68 bytes per KV head and token for both). 32 development sequences of 8,192 tokens.

| | layer 0 | layer 9 | layer 18 | layer 27 | all |
|---|---|---|---|---|---|
| V squared error, MX nearest-even / INT4 nearest | 2.18 [2.12, 2.24] | 1.417 | 1.364 | 1.467 | |
| error after real A4 and `o_proj`, MX nearest-even / INT4 | 2.99 [2.86, 3.13] | 1.400 [1.388, 1.416] | 1.375 [1.363, 1.390] | 1.471 [1.449, 1.496] | geometric mean 1.706 [1.682, 1.732] |
| same, MX constant direction / MX nearest-even | 1.0027 | 1.0049 | 0.9994 | 0.9955 | 1.0006 [1.0000, 1.0012] |
| same, MX fixed Walsh direction / MX nearest-even | 0.9986 | 0.9992 | 0.9981 | 1.0023 | 0.9995 [0.9989, 1.0002] |

Teacher forcing on the same sequences, V of all 28 layers replaced:

| V cache | KL(BF16 ‖ ·) | minus INT4 [95%] | next-token NLL | minus INT4 [95%] |
|---|---|---|---|---|
| INT4 nearest (C0) | 0.0410 | | 0.3443 | |
| floating point at every layer | 0.0410 | −0.00004 [−0.00046, +0.00040] | 0.3447 | +0.0005 [−0.0006, +0.0015] |
| MXFP4 nearest-even | 0.0418 | +0.00077 [+0.00046, +0.00107] | 0.3460 | +0.0017 [+0.0008, +0.0027] |
| MXFP4 constant direction | 0.0416 | +0.00053 [+0.00020, +0.00086] | 0.3463 | +0.0020 [+0.0010, +0.0031] |
| MXFP4 Walsh direction | 0.0415 | +0.00050 [+0.00019, +0.00081] | 0.3467 | +0.0024 [+0.0013, +0.0035] |

MXFP4 nearest-even has 1.7 times the local error of INT4 and costs +1.9% of KL. Keeping V in floating point at every layer removes 0.09% of the C0 KL: the V cache is not where the C0 loss comes from. The two directions do not differ from MX nearest-even (KL −0.00024 [−0.00059, +0.00011] and −0.00027 [−0.00061, +0.00007]).

## 3. Does a direction chosen by an answer signal beat one chosen by a language signal on new questions, and does it improve final answers?

No evidence for either. The gate for the continuation run failed, so no final-answer run was made.

Layer 9, both KV heads, 10 frozen tables; calibration on 32 questions (23 with a credible wrong answer), test on 32 new questions (4 with a credible wrong answer).

| | calibration (23 paired) | test (4 paired) |
|---|---|---|
| table chosen by the answer margin (Task) | table 4 | |
| table chosen by the next-token signal (LM) | table 5 | |
| margin distortion (m − m_ref)²: Task / LM / nearest-even / random / INT4 | 0.235 / 0.363 / 0.325 / 0.356 / 0.776 | 0.053 / 0.017 / 0.273 / 0.316 / 0.068 |
| Task − nearest-even [95%] | −0.090 [−0.215, +0.034] | −0.219 [−0.520, +0.036] |
| Task − random [95%] | −0.121 [−0.382, +0.122] | −0.262 [−0.870, +0.095] |
| Task − LM [95%] | −0.128 [−0.366, +0.070] | +0.036 [−0.019, +0.097] |
| null control: V\* against V\* with the prefix fed in other chunks | 0.193 | 0.080 |
| correct-answer NLL, all 32 questions: V\* / Task / LM / nearest-even / INT4 | 2.163 / 2.183 / 2.273 / 2.210 / 2.283 | 1.542 / 1.510 / 1.527 / 1.550 / 1.518 |
| Task − nearest-even, correct-answer NLL [95%] | −0.028 [−0.108, +0.059] | −0.040 [−0.115, +0.032] |
| paired questions on which the ranking of right and wrong answer differs from V\* | Task 2, LM 5, nearest-even 2 | 0 for every table |

- Gate (frozen before scoring): upper bounds of Task − nearest-even and Task − random below zero, and correct-answer NLL not worse than nearest-even. Upper bounds on the test set +0.036 and +0.095: not met. NLL condition met (1.510 against 1.550).
- Task against LM on the test set: LM has the smaller distortion (0.017 against 0.053). No claim for the answer signal.
- The null control changes nothing in V and only the order of floating-point sums. Its distortion (0.193, 0.080) is as large as the differences between tables. On the test set the Task and LM tables are below it, nearest-even and random are above it; with 4 paired questions this is 证据不足, not a ranking.

## Evidence gaps

- Final answers: no continuation was run (gate), so there is no number for correct answers, wrong→right, right→wrong or tokens per extra correct answer under any MX table.
- Test pairing: 4 of 32. 19 questions gave the correct answer in both BF16 short samples, 8 gave a wrong answer in another format, 1 did not close. The margin result on new questions rests on 4 questions.
- MXFP4 on full generation: only teacher forcing and local replay. No MATH-500 or AIME-120 run with an MX V cache.
- Hardware: the payload is logical (packed `uint8` tensors in PyTorch). Nothing here measures speed or memory on MX hardware.
- Rule against random sign at INT4 (question 1): 3 control masks.
- One model (M1), one seed, layers 0/9/18/27 for the local replay, layer 9 only for the direction experiment.

## Next experiment worth the compute

Attribute the C0 KL of 0.0410 by the same teacher-forcing harness: restore one of A4, K4, W4 to floating point at a time on the 32 development sequences (about 6 seconds per sequence and pass; the 21 passes above took 2.2 minutes per sequence). V is now measured at 0.09% of that KL, so this says which of the other three holds the loss before any further method work. It needs no new method code beyond switching the existing quantizers off.

## Routes to stop

- Fixed-direction joint rounding of the V cache, INT4 (mean direction) and MXFP4 (constant, Walsh): local effect within 0.5%, no effect on KL, and the best case (V in floating point everywhere) removes 0.09% of the KL.
- Choosing V rounding tables by an answer-margin or next-token signal on M1: differences between tables are the size of the null control, the gate failed, and the ceiling is the same 0.09%.
- More control masks to settle "rule against random sign" at layer 0: it would not change either decision above.

---

# Details

## What was run

| step | script | job | output |
|---|---|---|---|
| A4 diagnostic, layers 0 and 9, 4 development sequences | `scripts/vr_a4_diag.py` | 1797230, 1797287 | `runs/v_rounding/a4_diag/`, `runs/v_rounding/report/a4_diag.md`, `a4_tokens.md` |
| MX runtime test | `scripts/test_mxv.py` | 1797336 (1797233 and 1797315 failed, records kept) | `runs/mx_v/tests/mx.json`, `mx.PASSED` |
| local replay, layers 0/9/18/27, 32 development sequences | `scripts/mx_local.py` | 1797337 | `runs/mx_v/local/development/`, `runs/mx_v/report/local.md` |
| teacher forcing, 21 passes, 32 development sequences | `scripts/mx_tf.py` | 1797350 | `runs/mx_v/tf/development/`, `runs/mx_v/report/tf.md` |
| question sets and wrong-answer candidates | `scripts/mx_sets.py`, `scripts/mx_wrong.py` | 1797234 | `configs/mx_v/sets.json`, `candidates.json`, `runs/mx_v/layer9/wrong_samples.json` |
| scoring self-check, 4 questions | `scripts/mx_score.py --set calibration --selfcheck 4` | 1797351 (1797338 failed on a key lookup) | `runs/mx_v/layer9/check4.json`, `check4.PASSED` |
| calibration scoring and table selection | `scripts/mx_score.py --set calibration --fit` | 1797473 | `runs/mx_v/layer9/calibration.json`, `policy.json` |
| test scoring with the frozen tables | `scripts/mx_score.py --set test --frozen runs/mx_v/layer9/policy.json` | 1797493 | `runs/mx_v/layer9/test.json`, `score.json` |
| paired continuation | `scripts/mx_continue.py` | not run (gate) | |

Design frozen in `configs/mx_v/freeze.json` (commit `0ceeda8`, before any scoring) and `configs/mx_v/amendment_1.json` (null control, commit `e946c62`, before any scoring). Commands with commit, GPU and time are in `logs/commands.log`. Seeds: catalog 901; BF16 short samples 901 and 902; bootstrap 20,000 draws, `default_rng(20261218)`, unit = sequence or question. Calibration policy: the C0 checkpoint is used as it is, no recalibration; MX scale is 2^ceil(log2(max|x| / 6)) per 32-channel block of the token being stored. The original held-out sequences and the 48 reserved prompts were not read by any step here.

## A4 diagnostic (question 1)

Stage totals at layer 0 (projected squared error against V\*, sum over the 4 sequences): linear / fixed grid of V\* / real dynamic A4.

| rounding | linear | fixed grid | real A4 |
|---|---|---|---|
| A nearest | 3665.0 | 6731.9 | 7490.8 |
| B joint | 3547.2 | 7684.2 | 8482.3 |
| C signed | 3743.3 | 7276.4 | 8062.5 |

- Dynamic part of B − A split further: offset only +0.59%, scale only −0.39%, interaction +0.33%.
- Rates A / B / C: codes that cross a level of the fixed grid 3.31 / 3.71 / 3.38%; groups with zero error after A4 47.7 / 41.8 / 46.1%; groups whose offset changes about 46%; groups whose min or max channel changes 2.3–2.9%. The min/max switch rate is nearly equal for the three roundings and is reported as a rate only, not as a cause.
- By largest outside-window weight: bin [0, 0.1) holds 81% of groups with B/A 1.0057; bins from 0.3 up hold 88% of the excess.
- Attention heads with B/A after A4 far above 1: head 10 (7.96), head 1 (3.80), head 3 (1.60), head 0 (1.49).
- Held-out order of the real-A4 ratio at layer 0, B 1.1315 > C1 1.0945 > C 1.0822 > C2 1.0697, matches the order of predicted size from the " is" token.
- Layer 9: fixed grid / linear about 9.1 and real A4 / linear about 10.5 for all three roundings; the difference from nearest is amplified about 15 times by A4 but its cross term with the rest cancels it (excess about 0).

Full tables per sequence, with denominators and raw sums: `runs/v_rounding/report/a4_diag.md`. The first run of the diagnostic (fewer columns, identical numbers in the common ones) is kept in `runs/v_rounding/a4_diag_run1/`.

## MXFP4 runtime (question 2)

`scripts/pq_mxv.py` adds a V-only MXFP4 path on top of the C0 hooks; nothing else in the runtime changes. After R2 each 128-channel KV head is cut into 4 blocks of 32 channels; a block stores 32 E2M1 codes (4 bits) and one E8M0 scale (8 bits).

| check (`runs/mx_v/tests/mx.json`) | result |
|---|---|
| torch encoder against the supplied NumPy reference, real V at layers 0/9/18/27, 10 tables | 0 different codes, scales or values |
| scale bytes equal across tables | yes |
| blocks over the 1% SSE cap | 0 (largest block SSE / nearest-even 1.0100) |
| joint rounding: SSE, codes changed, error along the protected sign vector | +0.23–0.30%, 1.7–2.0%, ×0.57–0.65 |
| payload | codes `uint8` [1, 2, 2048, 64] + scales `uint8` [1, 2, 2048, 4] = 68 bytes per KV head and token; INT4: 64 bytes of codes + FP16 scale + FP16 offset = 68 |
| window boundary | age ≥ 32 quantized (residual 2.56e-6 against the replica), moving the boundary to 31 or 33 changes the output by 0.140 or 0.109 relative |
| layers without an MX table, K path | bitwise equal to C0 |
| floating-point layer | returns its input; output equals weights × V exactly |
| prefix cache on / off, same chunk twice | bitwise equal |
| one call against 512-token chunks, one layer-0 attention call | INT4 quantized V differs in 1,270 elements, MX in 0; output differs 8.2e-4 (INT4) and 1.0e-3 (MX) relative |
| same, final hidden states of the whole network | 0.205 (INT4) and 0.207 (MX) mean relative; replacing the layer-9 V quantizer: 0.191 |

Time per call on 16,384 blocks (PyTorch on GPU, not a hardware figure): INT4 nearest 0.27 ms, INT4 joint 4.5 ms, MX nearest-even 0.85 ms, MX joint (dynamic programme) 13.2 ms. Direction tables add 8 bytes per layer in total and nothing per token.

V relative squared error at layers 0/9/18/27: MX nearest-even 1.25 / 1.37 / 1.35 / 1.37%, INT4 0.55 / 0.97 / 0.97 / 0.93%. At layer 0 the gap sits in KV head 0 (projected error MX / INT4 3.68; KV head 1 1.35). Constant direction lowers the block-mean error to 0.61–0.63 of nearest-even, and that does not reach the output.

Single-layer replacements in teacher forcing (KL minus INT4): MX nearest-even at layer 0 −0.00003 [−0.00042, +0.00038], layer 9 −0.00012 [−0.00044, +0.00018], layer 18 +0.00004 [−0.00016, +0.00024], layer 27 +0.00012 [+0.00006, +0.00017]. V\* at a single layer: all four intervals include zero. All passes: `runs/mx_v/report/tf.md`.

## Layer-9 direction experiment (question 3)

- Pool: 512 MATH train problems (seed 0); 194 excluded by id (all earlier development, held-out, answer, reserved and calibration sets), 0 by normalized text against 620 benchmark texts; 268 eligible (BF16 trace longer than 1,024 output tokens, still thinking at 1,024).
- Calibration: the 32 development ids. Test: the next 32 eligible ids in order (119 … 163). Continuation: the following 32 (164 … 206), untouched.
- Prefix: first 1,024 BF16 output tokens. Template `\n\n**Final Answer**\n\boxed{` + answer + `}`. m = mean log-probability of the correct answer tokens − that of the wrong answer; lm = log-probability of the BF16 next token after the prefix. Reference V\* = layer-9 V in floating point, everything else C0.
- Wrong answer: first earlier same-format non-equivalent prediction, else BF16 short samples with seeds 901 and 902. Calibration 23/32 paired (8 + 15), test 4/32 (1 + 3), continuation 7/32. No candidate was chosen or dropped after any table was scored.
- The correct answer string already occurs in the prefix for 7 / 21 / 25 questions of the three sets.

Calibration, all 10 tables (margin MSE against V\*, next-token MSE against V\*): table 0 nearest-even 0.325, 0.048; table 1 constant 0.437, 0.051; table 2 fixed random 0.356, 0.053; table 3 0.810, 0.049; **table 4 0.235 (Task)**, 0.116; table 5 0.363, **0.038 (LM)**; table 6 0.391, 0.044; table 7 0.463, 0.048; table 8 0.569, 0.070; table 9 0.569, 0.064. The table that is best for the margin (4) is the worst of the ten for the next token, and the table that is best for the next token (5) is fourth for the margin: the two signals do not agree on an order.

Layer-9 error after real A4 relative to the V\* output energy is 0.0087–0.0089 for all 10 tables and 0.0059–0.0061 for INT4: the tables differ in the answer readout while being equal in local error.

Null control (same policy, prefix fed in 256-token instead of 512-token chunks), margin distortion: V\* 0.193 (calibration) and 0.080 (test); nearest-even 0.261 and 0.204; INT4 0.730 and 0.098.

V of every layer, same prefix, correct-answer NLL on all 32 questions: floating point − INT4 −0.019 [−0.167, +0.111] (calibration) and +0.029 [−0.048, +0.113] (test); MX nearest-even − INT4 +0.027 [−0.095, +0.144] and +0.009 [−0.062, +0.077]. V in floating point does not improve the answer readout either.

Test strata: answer already in the prefix (2 paired) Task 0.073, LM 0.029, nearest-even 0.348; not yet in the prefix (2 paired) Task 0.034, LM 0.006, nearest-even 0.197.

All rows, the output of the supplied `fit_replay.py --score` and the gate: `runs/mx_v/report/layer9.md`.

## Commands

```
python scripts/analysis/vr_a4_report.py; python scripts/analysis/vr_a4_tokens.py
python scripts/analysis/mx_report.py local
python scripts/analysis/mx_report.py tf
python scripts/analysis/mx_report.py layer9
```

Raw per-token arrays (`*.npz`) are not in the repository; every JSON and report table is.
