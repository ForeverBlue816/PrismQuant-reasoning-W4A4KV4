# Round 2: the collapse horizon and decision points — results

Status (2026-12-13): P0, A, B, C as far as it was run, the swap test, Addendum T, W0 to W3 and the reduced
Round 4 (G1, G2) are finished. Decisions of 2026-12-13 after the review: **G2 is closed** (no further search over
fixed R4 sign masks), **G1 is kept** as the evidence for what the rotation contributes, and C0 and the all-site Haar
control were teacher-forced once more in one job on one GPU (after the decision table). W4 was stopped when Round 4
started. The FlatQuant float32 rows were stopped on 2026-12-13 and stay at what had been generated. The
generalization runs (7B model, full M2) are reported separately in `results_phase1.md`.

Scope, in the order it was set on 2026-12-11:

1. Round 2 revised: PrismQuant only (parts A to D); the FlatQuant investigation (P1 for FlatQuant, P2, P6, P7) was
   stopped. P0 was finished before the revision and is kept.
2. Addendum: the remaining C runs (C2-C5 on symmetric activations, every C run on C0) and D were cancelled and replaced
   by the decision-point swap test and, if B4 does not reproduce the hesitation increase, B5.
3. Round 3 (decision-weighted calibration, W0-W4) and Addendum T (checks for the theory, T1-T4) run together.
4. Reduced Round 4 (2026-12-12): G2, headroom of a fixed R4 sign mask, and G1, what the current rotation contributes;
   first report, then pause. No further W4 work.

Hesitation words per 1,000 generated tokens is the primary readout of every 100-problem run.

Everything from round 1 is unchanged (models, prompts, sampling, grader, seed 0, checkpoints); no round-1 number is
re-run or replaced. M1 = `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, M2 = `Qwen/Qwen3-4B-Thinking-2507`.
Reference for every measurement: BF16 with default attention for logits; the same weights in float32 with eager
attention for attention scores. PrismQuant runs in float32.

Checkpoints: M1 PrismQuant C0 and C1; M1 "RTN weights" (C0 with round-to-nearest weights on the same grid) and
M1 "symmetric activations" (C0 with symmetric per-token activation quantizers); M2 PrismQuant C0.

## P0. Analysis of existing traces

Script: `scripts/analysis/p0_traces.py`; numbers: `runs/round2/p0/p0.json`. Token positions are exact: each trace's
generated token ids were saved at generation time.

### P0(a) Collapse onset

A 256-token window (stride 64) is degenerate when the zlib-compressed size of its decoded text is under 30% of the raw
size. The onset is the first degenerate window from which at least 85% of the remaining windows are degenerate; a trace
with an onset is "collapsed". Only traces without a boxed answer are examined.

| Run | Traces | Without a boxed answer | Collapsed | Onset median | Onset IQR | Onset in 3K-6K | Correlation of onset with BF16 length (Pearson / Spearman) |
|---|---|---|---|---|---|---|---|
| M1 MATH-500 BF16 | 500 | 6 | 2 | 15,328 | 12,208 - 18,448 | 0% | n/a |
| M1 MATH-500 FlatQuant | 500 | 183 | 168 | 4,288 | 3,776 - 4,624 | 95% | +0.00 / +0.13 |
| M1 MATH-500 PrismQuant C0 | 500 | 6 | 5 | 15,296 | 14,912 - 15,552 | 0% | n/a |
| M1 MATH-500 PrismQuant C1 | 500 | 8 | 4 | 6,496 | 3,328 - 14,784 | 25% | n/a |
| M1 MATH-500 PrismQuant C2 | 500 | 16 | 13 | 28,288 | 13,824 - 31,424 | 8% | n/a |
| M1 AIME-120 BF16 | 120 | 13 | 5 | 18,240 | 17,088 - 18,688 | 0% | n/a |
| M1 AIME-120 FlatQuant | 120 | 115 | 101 | 4,352 | 3,776 - 4,672 | 92% | -0.02 / -0.09 |
| M1 AIME-120 PrismQuant C0 | 120 | 18 | 12 | 9,280 | 6,576 - 12,752 | 17% | n/a |
| M1 ablation: RTN weights | 100 | 5 | 4 | 11,360 | 10,832 - 11,696 | 0% | n/a |
| M1 ablation: per-token activations | 100 | 6 | 5 | 13,056 | 5,568 - 14,848 | 40% | n/a |
| M1 ablation: RTN + per-token activations | 100 | 11 | 11 | 7,424 | 6,272 - 10,656 | 18% | n/a |
| M1 ablation: per-token KV | 100 | 100 | 92 | 0 | 0 - 128 | 3% | +0.01 / +0.11 |
| M2 MATH-500 (200) BF16 | 200 | 1 | 0 | | | | |
| M2 MATH-500 (200) FlatQuant | 200 | 4 | 0 | | | | |
| M2 MATH-500 (200) PrismQuant C0 | 200 | 4 | 0 | | | | |

Correlations are given only for runs with at least 20 collapsed traces.

![Collapse onset, FlatQuant on M1](plots/r2_p0_onset_histogram.png)

Against the estimate from character-proportional positions (MATH-500: 174 collapsed, median about 4.7K, 67% in 3K-6K,
correlation 0.0; AIME-120: 108 collapsed, median about 4.5K; M2 FlatQuant: none):

- M1 FlatQuant, MATH-500: 168 collapsed, median 4,288, **95%** between 3K and 6K (160 of 168; 144 between 3K and 5K),
  Pearson correlation with the BF16 length of the same problem 0.00. The horizon is earlier by about 400 tokens and
  much narrower than the estimate.
- M1 FlatQuant, AIME-120: 101 collapsed, median 4,352, 92% between 3K and 6K. Same position as on MATH-500.
- M2 FlatQuant: none, as estimated.
- The per-token-KV ablation collapses at position 0 (92 of 100); the other runs have a handful of collapsed traces
  each, late and without a common position.

### P0(b) Accuracy by the BF16 trace length of the same problem

Cells are correct / problems. Ablation rows cover the 100-problem subset.

| Run | 0-1K | 1-2K | 2-3K | 3-4K | 4-6K | 6-8K | 8-12K | 12K+ |
|---|---|---|---|---|---|---|---|---|
| M1 MATH-500 BF16 | 8/9 | 162/166 | 101/106 | 61/67 | 44/53 | 29/34 | 18/30 | 9/35 |
| M1 MATH-500 FlatQuant | 7/9 | 156/166 | 75/106 | 29/67 | 19/53 | 5/34 | 1/30 | 0/35 |
| M1 MATH-500 PrismQuant C0 | 8/9 | 161/166 | 100/106 | 55/67 | 38/53 | 22/34 | 18/30 | 7/35 |
| M1 MATH-500 PrismQuant C1 | 8/9 | 164/166 | 101/106 | 59/67 | 35/53 | 21/34 | 19/30 | 8/35 |
| M1 MATH-500 PrismQuant C2 | 8/9 | 160/166 | 98/106 | 51/67 | 39/53 | 20/34 | 19/30 | 9/35 |
| M1 AIME-120 BF16 |  | 1/1 | 3/3 | 8/10 | 6/12 | 3/4 | 9/21 | 2/69 |
| M1 AIME-120 FlatQuant |  | 1/1 | 1/3 | 1/10 | 0/12 | 0/4 | 0/21 | 0/69 |
| M1 AIME-120 PrismQuant C0 |  | 1/1 | 2/3 | 6/10 | 4/12 | 1/4 | 4/21 | 3/69 |
| M1 ablation: RTN weights |  | 37/38 | 20/23 | 8/11 | 4/10 | 2/8 | 1/4 | 0/6 |
| M1 ablation: per-token activations |  | 37/38 | 19/23 | 5/11 | 4/10 | 2/8 | 3/4 | 0/6 |
| M1 ablation: RTN + per-token activations |  | 34/38 | 19/23 | 7/11 | 5/10 | 2/8 | 3/4 | 1/6 |
| M1 ablation: per-token KV |  | 0/38 | 0/23 | 0/11 | 0/10 | 0/8 | 0/4 | 0/6 |
| M2 MATH-500 (200) BF16 | 11/11 | 50/50 | 27/27 | 18/19 | 19/19 | 15/16 | 29/32 | 21/26 |
| M2 MATH-500 (200) FlatQuant | 11/11 | 49/50 | 26/27 | 19/19 | 19/19 | 15/16 | 29/32 | 16/26 |
| M2 MATH-500 (200) PrismQuant C0 | 11/11 | 50/50 | 26/27 | 19/19 | 19/19 | 15/16 | 29/32 | 18/26 |

On M1, FlatQuant matches BF16 on problems BF16 solves in under 2,000 tokens (163 of 175 against 170) and solves 1 of
the 65 problems on which BF16 needs more than 8,000 (BF16: 27). PrismQuant C0 follows BF16 in every bin (25 of those 65).

### P0(c) Hesitation words per 1,000 generated tokens (traces under 12,000 tokens)

Regex, case-insensitive, whole words: `wait|but|maybe|hmm|alternatively|actually|perhaps|however|verify|double-check|
hold on|mistake|wrong|let me (check|verify|think|reconsider|double-check)`.

| Run | Traces under 12,000 tokens | Hesitation words per 1,000 tokens |
|---|---|---|
| M1 MATH-500 BF16 | 465 | 15.9 |
| M1 MATH-500 FlatQuant | 315 | 12.2 |
| M1 MATH-500 PrismQuant C0 | 455 | 20.0 |
| M1 MATH-500 PrismQuant C1 | 454 | 19.5 |
| M1 MATH-500 PrismQuant C2 | 434 | 20.1 |
| M1 AIME-120 BF16 | 51 | 19.9 |
| M1 AIME-120 FlatQuant | 7 | 12.1 |
| M1 AIME-120 PrismQuant C0 | 50 | 26.7 |
| M1 ablation: RTN weights | 85 | 26.3 |
| M1 ablation: per-token activations | 81 | 28.6 |
| M1 ablation: RTN + per-token activations | 79 | 37.0 |
| M1 ablation: per-token KV | 11 | 0.1 |
| M2 MATH-500 (200) BF16 | 174 | 11.5 |
| M2 MATH-500 (200) FlatQuant | 154 | 12.7 |
| M2 MATH-500 (200) PrismQuant C0 | 166 | 12.8 |

On M1, every PrismQuant model hesitates more than BF16 (20.0 against 15.9 per 1,000 tokens on MATH-500, 26.7 against
19.9 on AIME-120), and the weaker ablation variants more still (26 to 37). On M2 the three models are within 1.3 of
each other.

## A. Measurements (teacher forcing)

Sequences: `data/round2/` (A1(a): 32 BF16 traces of 12,000+ tokens, cut at 16,384; A1(b): 16 BF16 traces of
1,500-2,500 tokens placed after 0, 2K, 4K, 6K, 8K and 12K tokens of earlier solved problems), for the four M1
checkpoints and M2 C0.

![KL by position and by offset, M1](plots/r2_p1_m1_kl.png)

![KL by position and by offset, M2](plots/r2_p1_m2_kl.png)

![rho_attn and attention entropy by layer and position](plots/r2_p3_attention.png)

<!-- include: runs/round2/measure/tables.md -->

**M1 PrismQuant, P1(a): mean / median KL and top-1 agreement by position**

| Position | M1 C0 | M1 C1 | M1 RTN weights | M1 symmetric activations | BF16 entropy | entropy, M1 C0 | entropy, M1 C1 | entropy, M1 RTN weights | entropy, M1 symmetric activations |
|---|---|---|---|---|---|---|---|---|---|
| 0-1K (32) | 0.054 / 0.009 / 92% | 0.041 / 0.006 / 93% | 0.080 / 0.013 / 91% | 0.158 / 0.034 / 87% | 0.54 | 0.59 | 0.57 | 0.59 | 0.68 |
| 1-2K (32) | 0.046 / 0.007 / 93% | 0.030 / 0.004 / 94% | 0.063 / 0.009 / 92% | 0.132 / 0.027 / 88% | 0.52 | 0.58 | 0.56 | 0.58 | 0.67 |
| 2-3K (32) | 0.045 / 0.006 / 93% | 0.030 / 0.003 / 94% | 0.064 / 0.009 / 92% | 0.129 / 0.023 / 88% | 0.51 | 0.57 | 0.55 | 0.58 | 0.65 |
| 3-4K (32) | 0.042 / 0.004 / 94% | 0.029 / 0.003 / 95% | 0.062 / 0.007 / 92% | 0.121 / 0.019 / 89% | 0.49 | 0.54 | 0.52 | 0.55 | 0.62 |
| 4-5K (32) | 0.041 / 0.004 / 93% | 0.028 / 0.002 / 95% | 0.060 / 0.006 / 92% | 0.118 / 0.016 / 89% | 0.49 | 0.54 | 0.52 | 0.55 | 0.61 |
| 5-6K (32) | 0.038 / 0.003 / 94% | 0.026 / 0.002 / 95% | 0.058 / 0.005 / 93% | 0.114 / 0.014 / 90% | 0.47 | 0.52 | 0.49 | 0.52 | 0.59 |
| 6-7K (32) | 0.043 / 0.006 / 93% | 0.028 / 0.003 / 94% | 0.062 / 0.008 / 92% | 0.118 / 0.021 / 89% | 0.53 | 0.58 | 0.56 | 0.59 | 0.66 |
| 7-8K (32) | 0.041 / 0.004 / 94% | 0.027 / 0.002 / 95% | 0.059 / 0.006 / 93% | 0.118 / 0.018 / 90% | 0.48 | 0.53 | 0.50 | 0.53 | 0.61 |
| 8-9K (32) | 0.043 / 0.004 / 94% | 0.027 / 0.002 / 95% | 0.060 / 0.005 / 93% | 0.120 / 0.017 / 89% | 0.47 | 0.52 | 0.50 | 0.53 | 0.60 |
| 9-10K (32) | 0.039 / 0.004 / 94% | 0.025 / 0.002 / 95% | 0.056 / 0.005 / 93% | 0.110 / 0.015 / 90% | 0.47 | 0.52 | 0.50 | 0.52 | 0.60 |
| 10-11K (32) | 0.044 / 0.005 / 94% | 0.029 / 0.003 / 95% | 0.062 / 0.007 / 93% | 0.119 / 0.020 / 89% | 0.51 | 0.56 | 0.53 | 0.56 | 0.64 |
| 11-12K (32) | 0.041 / 0.003 / 94% | 0.025 / 0.002 / 95% | 0.056 / 0.004 / 93% | 0.110 / 0.014 / 90% | 0.46 | 0.50 | 0.48 | 0.51 | 0.58 |
| 12-13K (32) | 0.038 / 0.003 / 95% | 0.023 / 0.001 / 96% | 0.052 / 0.003 / 94% | 0.104 / 0.012 / 91% | 0.42 | 0.47 | 0.44 | 0.47 | 0.55 |
| 13-14K (28) | 0.038 / 0.002 / 95% | 0.023 / 0.001 / 96% | 0.052 / 0.002 / 94% | 0.103 / 0.008 / 91% | 0.38 | 0.42 | 0.40 | 0.42 | 0.50 |
| 14-15K (25) | 0.039 / 0.003 / 94% | 0.026 / 0.001 / 96% | 0.053 / 0.003 / 93% | 0.105 / 0.013 / 90% | 0.44 | 0.49 | 0.46 | 0.49 | 0.56 |
| 15-16K (25) | 0.039 / 0.002 / 95% | 0.025 / 0.001 / 96% | 0.050 / 0.002 / 94% | 0.101 / 0.009 / 91% | 0.38 | 0.43 | 0.41 | 0.43 | 0.51 |
| 16-17K (25) | 0.038 / 0.001 / 95% | 0.023 / 0.000 / 96% | 0.052 / 0.002 / 94% | 0.100 / 0.007 / 91% | 0.36 | 0.41 | 0.38 | 0.41 | 0.48 |

**M1 PrismQuant, P1(b): mean KL on the target tokens / top-1 agreement by offset**

| Offset (tokens before the target) | M1 C0 | M1 C1 | M1 RTN weights | M1 symmetric activations |
|---|---|---|---|---|
| 0 | 0.037 / 95% | 0.027 / 95% | 0.054 / 93% | 0.109 / 90% |
| 2,000 | 0.038 / 95% | 0.026 / 95% | 0.050 / 94% | 0.110 / 90% |
| 4,000 | 0.038 / 95% | 0.026 / 95% | 0.049 / 94% | 0.106 / 91% |
| 6,000 | 0.039 / 95% | 0.026 / 96% | 0.051 / 94% | 0.112 / 91% |
| 8,000 | 0.042 / 94% | 0.027 / 96% | 0.051 / 94% | 0.116 / 90% |
| 12,000 | 0.044 / 94% | 0.028 / 96% | 0.052 / 94% | 0.120 / 90% |

**M2 PrismQuant, P1(a): mean / median KL and top-1 agreement by position**

| Position | M2 C0 | BF16 entropy | entropy, M2 C0 |
|---|---|---|---|
| 0-1K (32) | 0.139 / 0.001 / 90% | 0.25 | 0.29 |
| 1-2K (32) | 0.124 / 0.001 / 90% | 0.27 | 0.31 |
| 2-3K (32) | 0.113 / 0.001 / 91% | 0.25 | 0.29 |
| 3-4K (32) | 0.113 / 0.001 / 91% | 0.25 | 0.29 |
| 4-5K (32) | 0.106 / 0.000 / 92% | 0.24 | 0.28 |
| 5-6K (32) | 0.111 / 0.001 / 91% | 0.24 | 0.28 |
| 6-7K (32) | 0.118 / 0.001 / 91% | 0.27 | 0.31 |
| 7-8K (32) | 0.111 / 0.001 / 91% | 0.25 | 0.29 |
| 8-9K (32) | 0.113 / 0.001 / 91% | 0.25 | 0.29 |
| 9-10K (32) | 0.103 / 0.000 / 92% | 0.23 | 0.27 |
| 10-11K (32) | 0.105 / 0.000 / 92% | 0.24 | 0.28 |
| 11-12K (32) | 0.105 / 0.000 / 92% | 0.24 | 0.28 |
| 12-13K (32) | 0.107 / 0.000 / 91% | 0.25 | 0.28 |
| 13-14K (31) | 0.106 / 0.001 / 91% | 0.27 | 0.31 |
| 14-15K (26) | 0.092 / 0.000 / 93% | 0.22 | 0.25 |
| 15-16K (21) | 0.091 / 0.000 / 93% | 0.22 | 0.26 |
| 16-17K (15) | 0.103 / 0.000 / 92% | 0.24 | 0.28 |

**M2 PrismQuant, P1(b): mean KL on the target tokens / top-1 agreement by offset**

| Offset (tokens before the target) | M2 C0 |
|---|---|
| 0 | 0.076 / 94% |
| 2,000 | 0.073 / 94% |
| 4,000 | 0.072 / 94% |
| 6,000 | 0.071 / 94% |
| 8,000 | 0.071 / 94% |
| 12,000 | 0.073 / 94% |

**P3: attention statistics by query position (mean over layers and heads)**

| Checkpoint | Position | rho_attn | residual variance / BF16 score variance (median over heads) | entropy BF16 | entropy quantized | mass on BF16's top-8 keys (BF16 / quantized) | attention output norm / BF16 |
|---|---|---|---|---|---|---|---|
| M1 C0 | 1,000 | 0.979 | 0.051 | 3.84 | 3.86 | 0.56 / 0.55 | 1.01 |
| M1 C0 | 2,000 | 0.980 | 0.048 | 4.02 | 4.04 | 0.54 / 0.53 | 1.01 |
| M1 C0 | 4,000 | 0.980 | 0.044 | 4.25 | 4.27 | 0.51 / 0.50 | 1.01 |
| M1 C0 | 8,000 | 0.978 | 0.037 | 4.86 | 4.87 | 0.42 / 0.41 | 1.01 |
| M1 C0 | 12,000 | 0.981 | 0.034 | 5.01 | 5.01 | 0.40 / 0.39 | 1.01 |
| M1 C1 | 1,000 | 0.984 | 0.040 | 3.84 | 3.86 | 0.56 / 0.55 | 1.01 |
| M1 C1 | 2,000 | 0.985 | 0.037 | 4.02 | 4.04 | 0.54 / 0.53 | 1.01 |
| M1 C1 | 4,000 | 0.987 | 0.033 | 4.25 | 4.27 | 0.51 / 0.50 | 1.01 |
| M1 C1 | 8,000 | 0.987 | 0.027 | 4.86 | 4.87 | 0.42 / 0.41 | 1.01 |
| M1 C1 | 12,000 | 0.989 | 0.024 | 5.01 | 5.00 | 0.40 / 0.39 | 1.00 |
| M1 RTN weights | 1,000 | 0.971 | 0.065 | 3.84 | 3.89 | 0.56 / 0.54 | 1.03 |
| M1 RTN weights | 2,000 | 0.974 | 0.061 | 4.02 | 4.07 | 0.54 / 0.52 | 1.03 |
| M1 RTN weights | 4,000 | 0.976 | 0.056 | 4.25 | 4.29 | 0.51 / 0.49 | 1.03 |
| M1 RTN weights | 8,000 | 0.977 | 0.048 | 4.86 | 4.87 | 0.42 / 0.41 | 1.02 |
| M1 RTN weights | 12,000 | 0.982 | 0.045 | 5.01 | 4.99 | 0.40 / 0.39 | 1.02 |
| M1 symmetric activations | 1,000 | 0.943 | 0.116 | 3.84 | 3.90 | 0.56 / 0.53 | 1.03 |
| M1 symmetric activations | 2,000 | 0.946 | 0.110 | 4.02 | 4.08 | 0.54 / 0.51 | 1.03 |
| M1 symmetric activations | 4,000 | 0.951 | 0.099 | 4.25 | 4.30 | 0.51 / 0.48 | 1.03 |
| M1 symmetric activations | 8,000 | 0.952 | 0.086 | 4.86 | 4.89 | 0.42 / 0.39 | 1.02 |
| M1 symmetric activations | 12,000 | 0.957 | 0.076 | 5.01 | 5.02 | 0.40 / 0.37 | 1.02 |
| M2 C0 | 1,000 | 0.966 | 0.072 | 2.92 | 2.96 | 0.70 / 0.66 | 1.02 |
| M2 C0 | 2,000 | 0.966 | 0.074 | 3.09 | 3.13 | 0.68 / 0.64 | 1.02 |
| M2 C0 | 4,000 | 0.967 | 0.072 | 3.28 | 3.32 | 0.66 / 0.62 | 1.02 |
| M2 C0 | 8,000 | 0.968 | 0.067 | 3.50 | 3.54 | 0.64 / 0.59 | 1.02 |
| M2 C0 | 12,000 | 0.968 | 0.061 | 3.60 | 3.64 | 0.62 / 0.58 | 1.02 |

**P3: normalization-layer inputs and the output temperature**

| Checkpoint | cosine at the final norm, by position (1K / 2K / 4K / 8K / 12K) | mean cosine over all norm inputs | c0, c1 at the final norm | tau | 1 / rho (final norm) |
|---|---|---|---|---|---|
| M1 C0 | 0.977 / 0.975 / 0.973 / 0.972 / 0.971 | 0.980 | 7.53, 0.0165 | 1.012 | 1.027 |
| M1 C1 | 0.984 / 0.984 / 0.983 / 0.983 / 0.982 | 0.986 | 4.84, 0.00872 | 1.000 | 1.017 |
| M1 RTN weights | 0.967 / 0.966 / 0.963 / 0.960 / 0.959 | 0.972 | 11.5, 0.0174 | 0.994 | 1.039 |
| M1 symmetric activations | 0.938 / 0.936 / 0.931 / 0.925 / 0.925 | 0.950 | 23, 0.0348 | 1.013 | 1.074 |
| M2 C0 | 0.959 / 0.960 / 0.961 / 0.963 / 0.963 | 0.979 | 3.49, 0.0447 | 0.856 | 1.040 |

**P4: M1 C0**

| Positions | Share of positions | Share of total KL | Mean KL | Median KL | Top-1 disagreement | Hesitation-token mass, BF16 | Hesitation-token mass, quantized |
|---|---|---|---|---|---|---|---|
| BF16 probability of its token >0.99 | 51.4% | 3.4% | 0.0028 | 0.0001 | 0.0% | 0.0010 | 0.0011 |
| BF16 probability of its token 0.9-0.99 | 13.5% | 11.2% | 0.0348 | 0.0132 | 0.4% | 0.0175 | 0.0177 |
| BF16 probability of its token 0.5-0.9 | 19.8% | 40.9% | 0.0864 | 0.0494 | 7.2% | 0.0433 | 0.0434 |
| BF16 probability of its token <0.5 | 15.4% | 44.5% | 0.1212 | 0.0874 | 30.8% | 0.0713 | 0.0723 |
| first token after a blank line | 3.5% | 7.1% | 0.0846 | 0.0502 | 14.4% | 0.3289 | 0.3367 |
| all other positions | 96.5% | 92.9% | 0.0403 | 0.0032 | 5.9% | 0.0113 | 0.0112 |
| all | 100.0% | 100.0% | 0.0418 | 0.0039 | 6.2% | 0.0224 | 0.0226 |

**P4: M1 C1**

| Positions | Share of positions | Share of total KL | Mean KL | Median KL | Top-1 disagreement | Hesitation-token mass, BF16 | Hesitation-token mass, quantized |
|---|---|---|---|---|---|---|---|
| BF16 probability of its token >0.99 | 51.4% | 2.7% | 0.0014 | 0.0000 | 0.0% | 0.0010 | 0.0010 |
| BF16 probability of its token 0.9-0.99 | 13.5% | 10.2% | 0.0208 | 0.0079 | 0.2% | 0.0175 | 0.0176 |
| BF16 probability of its token 0.5-0.9 | 19.8% | 41.7% | 0.0582 | 0.0320 | 5.1% | 0.0433 | 0.0435 |
| BF16 probability of its token <0.5 | 15.4% | 45.4% | 0.0816 | 0.0559 | 26.1% | 0.0713 | 0.0730 |
| first token after a blank line | 3.5% | 6.3% | 0.0496 | 0.0278 | 10.7% | 0.3289 | 0.3356 |
| all other positions | 96.5% | 93.7% | 0.0268 | 0.0016 | 4.8% | 0.0113 | 0.0114 |
| all | 100.0% | 100.0% | 0.0276 | 0.0020 | 5.0% | 0.0224 | 0.0227 |

**P4: M1 RTN weights**

| Positions | Share of positions | Share of total KL | Mean KL | Median KL | Top-1 disagreement | Hesitation-token mass, BF16 | Hesitation-token mass, quantized |
|---|---|---|---|---|---|---|---|
| BF16 probability of its token >0.99 | 51.4% | 3.6% | 0.0042 | 0.0001 | 0.1% | 0.0010 | 0.0011 |
| BF16 probability of its token 0.9-0.99 | 13.5% | 11.2% | 0.0493 | 0.0182 | 0.7% | 0.0175 | 0.0175 |
| BF16 probability of its token 0.5-0.9 | 19.8% | 40.1% | 0.1206 | 0.0706 | 9.5% | 0.0433 | 0.0444 |
| BF16 probability of its token <0.5 | 15.4% | 45.1% | 0.1747 | 0.1294 | 34.9% | 0.0713 | 0.0780 |
| first token after a blank line | 3.5% | 7.0% | 0.1190 | 0.0745 | 16.9% | 0.3289 | 0.3352 |
| all other positions | 96.5% | 93.0% | 0.0574 | 0.0045 | 7.0% | 0.0113 | 0.0124 |
| all | 100.0% | 100.0% | 0.0595 | 0.0055 | 7.4% | 0.0224 | 0.0237 |

**P4: M1 symmetric activations**

| Positions | Share of positions | Share of total KL | Mean KL | Median KL | Top-1 disagreement | Hesitation-token mass, BF16 | Hesitation-token mass, quantized |
|---|---|---|---|---|---|---|---|
| BF16 probability of its token >0.99 | 51.4% | 6.6% | 0.0151 | 0.0005 | 0.2% | 0.0010 | 0.0012 |
| BF16 probability of its token 0.9-0.99 | 13.5% | 13.0% | 0.1141 | 0.0420 | 2.6% | 0.0175 | 0.0182 |
| BF16 probability of its token 0.5-0.9 | 19.8% | 38.9% | 0.2313 | 0.1407 | 16.9% | 0.0433 | 0.0451 |
| BF16 probability of its token <0.5 | 15.4% | 41.5% | 0.3179 | 0.2446 | 43.8% | 0.0713 | 0.0759 |
| first token after a blank line | 3.5% | 7.1% | 0.2404 | 0.1472 | 23.7% | 0.3289 | 0.3572 |
| all other positions | 96.5% | 92.9% | 0.1133 | 0.0140 | 10.1% | 0.0113 | 0.0116 |
| all | 100.0% | 100.0% | 0.1178 | 0.0166 | 10.6% | 0.0224 | 0.0237 |

**A4: the four M1 checkpoints side by side**

| Checkpoint | cosine at the final norm (rho) | 1 / rho | tau | mean rho_attn | mean cosine over all norm inputs | c0 share of the orthogonal error (mean over norms) | KL where BF16 gives its token p < 0.5 | mean KL | hesitation words per 1,000 tokens | accuracy (100 problems) | median tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BF16 | 1 | 1 | 1 | 1 | 1 | | 0 | 0 | 14.4 | 86 | 2,354 |
| M1 C0 | 0.9735 | 1.0272 | 1.012 | 0.9795 | 0.9797 | 64% | 0.121 | 0.042 | 18.5 | 83 | 2,260 |
| M1 C1 | 0.9834 | 1.0168 | 1.000 | 0.9864 | 0.9860 | 58% | 0.082 | 0.028 | 19.4 | 80 | 2,868 |
| M1 RTN weights | 0.9628 | 1.0386 | 0.994 | 0.9760 | 0.9720 | 68% | 0.175 | 0.060 | 26.3 | 72 | 2,068 |
| M1 symmetric activations | 0.9310 | 1.0741 | 1.013 | 0.9495 | 0.9500 | 50% | 0.318 | 0.118 | 28.6 | 70 | 4,233 |

<!-- /include -->

Per head and per normalization input: `runs/round2/measure/<checkpoint>/attention_per_head.csv`, `norm_inputs.csv`.

**A1.** KL does not grow with position (0.054 at 0-1K to 0.038 at 16-17K for C0) or with the amount of earlier
context (0.037 at offset 0, 0.044 at 12K for C0). The first 1,000 tokens carry the largest KL in all four checkpoints.
M2 C0 is the same (0.139 at 0-1K, 0.103 at 16-17K; 0.076 at offset 0, 0.071 at 8K), at a higher level (mean KL 0.111),
with rho 0.961 at the final norm and mean rho_attn 0.967. Its fitted output temperature is 0.856: unlike M1, the
quantized M2 is sharper than BF16 would be at the same logits. Positions where BF16 gives its token less than 0.5
are 7.6% of M2's positions and carry 31% of its KL; those between 0.5 and 0.9 are 17% and carry 50%.

**A4: do contraction and uncertain-position KL track hesitation and accuracy?** Across the two groups, yes: RTN weights
and symmetric activations have lower rho at the final norm (0.963, 0.931 against 0.974, 0.983), lower rho_attn
(0.976, 0.950 against 0.980, 0.986), higher KL at uncertain positions (0.175, 0.318 against 0.121, 0.082), more
hesitation words (26.3, 28.6 against 18.5, 19.4) and lower accuracy (72, 70 against 83, 80). Inside each group, no:
C1 has less contraction and a third less uncertain-position KL than C0 with the same hesitation rate (19.4, 18.5);
symmetric activations has 1.8 times the uncertain-position KL of RTN weights with 2.3 more hesitation words per 1,000
tokens. The fitted output temperature tau is within 1.3% of 1 in all four, although 1 / rho at the final norm is 1.02
to 1.07: the loss of logit scale is not what the next-token distribution shows.

## B. Causal test on the full-precision model

One factor injected into BF16 per run, with the magnitudes measured in A2 on (i) C0 and (ii) symmetric activations.
B3 (temperature 0.6074 and 0.6075 against 0.6) is in effect a second and third sample of BF16: 83 and 82 correct
against 86, hesitation rate 17.0 and 14.4 against 14.4. That is the noise of this 100-problem subset in both readouts.

<!-- include: runs/round2/tables_b.md -->

**B: one factor injected into BF16; magnitudes measured on PrismQuant C0**

| Run | setting | hesitation words per 1,000 tokens | correct | length ratio vs BF16 (median, both solve) | length ratio vs BF16 (token totals, both solve) | problems both solve | median tokens | at max_new_tokens |
|---|---|---|---|---|---|---|---|---|
| BF16 (round 1) |  | **14.4** | 86 / 100 | 1.00 | 1.00 | 86 | 2,354 | 2% |
| PrismQuant C0 (round 1) |  | **18.5** | 83 / 100 | 1.04 | 0.99 | 80 | 2,260 | 2% |
| B1 attention only (scores x rho_attn) |  | **13.9** | 83 / 100 | 0.94 | 1.04 | 81 | 2,538 | 2% |
| B2 normalization only (RMSNorm output x rho) |  | **15.1** | 78 / 100 | 0.90 | 0.95 | 76 | 2,218 | 5% |
| B3 output only (temperature 0.6 x tau) | temperature 0.6074 | **17.0** | 83 / 100 | 1.02 | 1.18 | 78 | 2,344 | 2% |
| B4 noise only (orthogonal, measured variance) |  | **28.8** | 72 / 100 | 1.83 | 1.75 | 70 | 4,916 | 5% |

**B: one factor injected into BF16; magnitudes measured on symmetric activations**

| Run | setting | hesitation words per 1,000 tokens | correct | length ratio vs BF16 (median, both solve) | length ratio vs BF16 (token totals, both solve) | problems both solve | median tokens | at max_new_tokens |
|---|---|---|---|---|---|---|---|---|
| BF16 (round 1) |  | **14.4** | 86 / 100 | 1.00 | 1.00 | 86 | 2,354 | 2% |
| symmetric activations (round 1) |  | **28.6** | 70 / 100 | 1.33 | 1.50 | 67 | 4,233 | 6% |
| B1 attention only (scores x rho_attn) |  | **15.3** | 84 / 100 | 1.00 | 1.17 | 79 | 2,304 | 6% |
| B2 normalization only (RMSNorm output x rho) |  | **13.1** | 83 / 100 | 0.80 | 0.95 | 80 | 1,926 | 5% |
| B3 output only (temperature 0.6 x tau) | temperature 0.6075 | **14.4** | 82 / 100 | 1.00 | 1.03 | 80 | 2,298 | 2% |
| B4 noise only (orthogonal, measured variance) |  | **60.7** | 3 / 100 | 2.76 | 4.88 | 3 | 32,768 | 58% |

<!-- /include -->

**Which factor reproduces the hesitation increase and the accuracy loss?** The noise. Attention contraction (B1),
normalization contraction (B2) and the output temperature (B3) leave the hesitation rate between 13.1 and 17.0, the
range of the two B3 samples. Orthogonal noise with the per-channel variance measured on C0 (B4) raises it to 28.8,
nearly doubles the trace length on problems both solve (median ratio 1.83) and costs 14 problems (72 correct). That
is more than C0 itself (18.5, ratio 1.04, 83 correct): B4 adds at each of the 57 normalization outputs the whole error
measured there, and the error measured at a layer already contains what the earlier layers passed on.

B4 with the noise of symmetric activations (finished 2026-12-12, one 4-hour job): 3 of 100 correct, 60.7 hesitation
words per 1,000 tokens, 58 traces at max_new_tokens, median length 32,768. The checkpoint the variances were measured
on solves 70 with a rate of 28.6. Independent noise at the measured per-channel variance, added at all 57
normalization outputs, is far more damaging than the quantization error it was measured from, here as with the C0
magnitudes (72 correct against 83).

B5 (the mean error alone) is conditional on B4 not reproducing the hesitation increase; B4 reproduces it, so B5 is
not run.

## C. Closed-form rescaling of PrismQuant

Run before the addendum: C1-C5 on RTN weights and C1 on symmetric activations.
Cancelled by the addendum: C2-C5 on symmetric activations and every C run on C0.

<!-- include: runs/round2/tables_c.md -->

**C: closed-form rescaling of the quantized model: RTN weights**

| Run | setting | hesitation words per 1,000 tokens | correct | length ratio vs BF16 (median, both solve) | length ratio vs BF16 (token totals, both solve) | problems both solve | median tokens | at max_new_tokens |
|---|---|---|---|---|---|---|---|---|
| BF16 (round 1) |  | **14.4** | 86 / 100 | 1.00 | 1.00 | 86 | 2,354 | 2% |
| RTN weights (round 1) |  | **26.3** | 72 / 100 | 0.95 | 1.05 | 70 | 2,068 | 4% |
| C1 attention only (1 / rho_attn, clipped to [1, 1.5]) |  | **25.0** | 77 / 100 | 0.99 | 1.07 | 73 | 2,828 | 6% |
| C2 normalization only (RMSNorm weight / rho) |  | **27.3** | 74 / 100 | 1.15 | 1.40 | 71 | 3,104 | 4% |
| C3 attention + normalization |  | **26.9** | 76 / 100 | 1.12 | 1.26 | 73 | 3,148 | 1% |
| C4 output only (temperature 0.6 / tau) | temperature 0.6035 | **27.0** | 74 / 100 | 0.99 | 1.19 | 70 | 2,444 | 9% |
| C5 floor-corrected normalization |  | **27.0** | 73 / 100 | 1.07 | 1.20 | 70 | 2,714 | 4% |

**C: closed-form rescaling of the quantized model: symmetric activations**

| Run | setting | hesitation words per 1,000 tokens | correct | length ratio vs BF16 (median, both solve) | length ratio vs BF16 (token totals, both solve) | problems both solve | median tokens | at max_new_tokens |
|---|---|---|---|---|---|---|---|---|
| BF16 (round 1) |  | **14.4** | 86 / 100 | 1.00 | 1.00 | 86 | 2,354 | 2% |
| symmetric activations (round 1) |  | **28.6** | 70 / 100 | 1.33 | 1.50 | 67 | 4,233 | 6% |
| C1 attention only (1 / rho_attn, clipped to [1, 1.5]) |  | **31.6** | 62 / 100 | 1.59 | 1.64 | 60 | 4,406 | 11% |

<!-- /include -->

No rescaling lowers the hesitation rate: 25.0 to 27.3 on RTN weights (26.3 without), 31.6 on symmetric activations
(28.6 without).

## D. Scale-up

Cancelled by the addendum.

## Decision-point swap test

BF16 and the quantized model run on the same prefix, each with its own KV cache; the sampled token is fed to both.
A step is uncertain when BF16's top probability (temperature 1, whole vocabulary) is below 0.5726, the value below
which 15.0% of the 1,853,402 steps of the round-1 BF16 traces of the 400 MATH-500 problems outside the subset fall
(`configs/round2/swap_threshold_m1.json`). U samples from the quantized model at uncertain steps and from BF16
otherwise; V is the reverse. Check of the wrapper (`scripts/checks/swap_smoke.py`): with threshold 0, U reproduces the
BF16 traces (a full 256-token prefix on one of 8 problems, 9 to 238 tokens on the others) and V leaves them within
2 to 18 tokens.

<!-- include: runs/round2/tables_swap.md -->

**Swap test: BF16 and RTN weights on the same prefix; uncertain = BF16 top probability below 0.5726**

| Run | share of uncertain steps | hesitation words per 1,000 tokens | correct | length ratio vs BF16 (median, both solve) | length ratio vs BF16 (token totals, both solve) | problems both solve | median tokens | at max_new_tokens |
|---|---|---|---|---|---|---|---|---|
| BF16 (round 1) |  | **14.4** | 86 / 100 | 1.00 | 1.00 | 86 | 2,354 | 2% |
| RTN weights (round 1) |  | **26.3** | 72 / 100 | 0.95 | 1.05 | 70 | 2,068 | 4% |
| U: quantized at uncertain steps, BF16 otherwise | 15.7% | **19.8** | 85 / 100 | 0.89 | 0.99 | 81 | 2,265 | 0% |
| V: BF16 at uncertain steps, quantized otherwise | 15.6% | **16.8** | 79 / 100 | 1.04 | 1.03 | 77 | 2,691 | 1% |

**Swap test: BF16 and symmetric activations on the same prefix; uncertain = BF16 top probability below 0.5726**

| Run | share of uncertain steps | hesitation words per 1,000 tokens | correct | length ratio vs BF16 (median, both solve) | length ratio vs BF16 (token totals, both solve) | problems both solve | median tokens | at max_new_tokens |
|---|---|---|---|---|---|---|---|---|
| BF16 (round 1) |  | **14.4** | 86 / 100 | 1.00 | 1.00 | 86 | 2,354 | 2% |
| symmetric activations (round 1) |  | **28.6** | 70 / 100 | 1.33 | 1.50 | 67 | 4,233 | 6% |
| U: quantized at uncertain steps, BF16 otherwise | 15.2% | **22.8** | 80 / 100 | 1.25 | 1.26 | 75 | 3,108 | 5% |
| V: BF16 at uncertain steps, quantized otherwise | 19.0% | **20.5** | 78 / 100 | 1.26 | 1.31 | 74 | 3,078 | 1% |

<!-- /include -->

The quantized model's distribution at the 15% of steps where BF16 is uncertain (U) gives 5.4 of the 11.9 extra
hesitation words of RTN weights (19.8 against 14.4 and 26.3) and 8.4 of the 14.2 of symmetric activations (22.8
against 14.4 and 28.6). Its distribution at the other 85% of steps (V) gives 2.4 and 6.1 (16.8, 20.5). Neither part
alone reaches the quantized model's rate, and for both variants the uncertain steps contribute more than the rest.
Accuracy goes the other way for RTN weights: U keeps BF16's accuracy (85 against 86) and V loses 7 problems (79);
for symmetric activations both lose 6 to 8 (80, 78). In V with symmetric activations 19.0% of the steps are flagged
instead of 15%: after quantized choices at confident steps, BF16 is uncertain more often.


## Addendum T: checks for the theory

### T1. Variance bound on the KL

<!-- include: runs/round3/theory/t1_w0c_tables.md -->

**W0(c): shift of the hesitation-token mass, P_quant(H) - P_BF16(H), mean per position, by BF16 confidence group**

| Positions (BF16 probability of its token) | share of positions | C0 | C1 | RTN weights | symmetric activations | W1a (lambda 0.5) | W1b (lambda 0.9) | W1c (lambda 0.9, GPTQ only) | BF16 mass P(H) |
|---|---|---|---|---|---|---|---|---|---|
| >0.99 | 51.4% | +0.00003 | +0.00001 | +0.00002 | +0.00014 | +0.00001 | +0.00001 | +0.00002 | 0.0010 |
| 0.9-0.99 | 13.5% | +0.00017 | +0.00012 | +0.00003 | +0.00071 | +0.00013 | +0.00007 | +0.00020 | 0.0175 |
| 0.5-0.9 | 19.8% | +0.00028 | +0.00019 | +0.00093 | +0.00159 | +0.00051 | +0.00031 | +0.00077 | 0.0433 |
| <0.5 | 15.4% | +0.00129 | +0.00163 | +0.00684 | +0.00504 | +0.00193 | +0.00107 | +0.00284 | 0.0712 |
| all | 100.0% | +0.00029 | +0.00031 | +0.00125 | +0.00126 | +0.00042 | +0.00024 | +0.00062 | 0.0224 |

**W0(c): variance of z_quant - z_BF16 over BF16's top-200 tokens, mean / median per position**

| Positions | C0 | C1 | RTN weights | symmetric activations | W1a (lambda 0.5) | W1b (lambda 0.9) | W1c (lambda 0.9, GPTQ only) |
|---|---|---|---|---|---|---|---|
| >0.99 | 0.723 / 0.648 | 0.450 / 0.395 | 0.990 / 0.897 | 1.761 / 1.605 | 0.456 / 0.400 | 0.482 / 0.424 | 0.469 / 0.412 |
| 0.9-0.99 | 0.685 / 0.613 | 0.444 / 0.392 | 0.957 / 0.872 | 1.639 / 1.493 | 0.442 / 0.389 | 0.446 / 0.392 | 0.446 / 0.392 |
| 0.5-0.9 | 0.655 / 0.592 | 0.425 / 0.379 | 0.934 / 0.858 | 1.584 / 1.452 | 0.417 / 0.369 | 0.419 / 0.369 | 0.421 / 0.373 |
| <0.5 | 0.613 / 0.552 | 0.398 / 0.353 | 0.900 / 0.825 | 1.488 / 1.365 | 0.384 / 0.340 | 0.382 / 0.335 | 0.389 / 0.344 |
| all | 0.688 / 0.616 | 0.436 / 0.385 | 0.961 / 0.873 | 1.668 / 1.517 | 0.435 / 0.383 | 0.449 / 0.395 | 0.444 / 0.391 |

**KL (whole vocabulary) by BF16 confidence group: mean KL / share of total KL / top-1 disagreement**

| Positions | C0 | C1 | RTN weights | symmetric activations | W1a (lambda 0.5) | W1b (lambda 0.9) | W1c (lambda 0.9, GPTQ only) |
|---|---|---|---|---|---|---|---|
| >0.99 | 0.0027 / 3% / 0.0% | 0.0014 / 3% / 0.0% | 0.0040 / 3% / 0.1% | 0.0154 / 7% / 0.2% | 0.0014 / 3% / 0.0% | 0.0016 / 3% / 0.0% | 0.0014 / 3% / 0.0% |
| 0.9-0.99 | 0.0356 / 11% / 0.4% | 0.0219 / 11% / 0.2% | 0.0492 / 11% / 0.7% | 0.1144 / 13% / 2.7% | 0.0218 / 11% / 0.2% | 0.0222 / 11% / 0.2% | 0.0219 / 11% / 0.2% |
| 0.5-0.9 | 0.0864 / 41% / 7.1% | 0.0581 / 42% / 5.0% | 0.1219 / 40% / 9.5% | 0.2310 / 39% / 16.8% | 0.0577 / 42% / 5.0% | 0.0572 / 42% / 4.8% | 0.0579 / 42% / 5.0% |
| <0.5 | 0.1216 / 45% / 30.6% | 0.0817 / 45% / 26.0% | 0.1748 / 45% / 34.9% | 0.3148 / 41% / 43.8% | 0.0795 / 45% / 26.0% | 0.0784 / 44% / 25.8% | 0.0800 / 45% / 25.7% |
| all | 0.0420 / 100% / 6.2% | 0.0277 / 100% / 5.0% | 0.0597 / 100% / 7.4% | 0.1174 / 100% / 10.5% | 0.0273 / 100% / 5.0% | 0.0272 / 100% / 5.0% | 0.0274 / 100% / 5.0% |

**T1: log(1 + phi(-b) V) <= KL <= phi(b) V on BF16's top-200 tokens**

| Checkpoint | positions | lower bound holds | upper bound holds | median KL / lower | median upper / KL | median KL / (V / 2) | mean KL (top-200) | median lower / KL / upper | median b | Pearson KL vs (1 - p_max) b^2 | Spearman | Pearson of logs | Pearson KL vs 1 - p_max | Pearson KL vs b^2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | 500,515 | 100.00% | 100.00% | 3.99 | 6.01 | 1.37 | 0.0419 | 0.00085 / 0.00387 / 0.02618 | 4.60 | 0.50 | 0.92 | 0.94 | 0.41 | 0.16 |
| C1 | 500,515 | 100.00% | 100.00% | 2.93 | 4.05 | 1.19 | 0.0277 | 0.00064 / 0.00205 / 0.00917 | 3.64 | 0.47 | 0.93 | 0.95 | 0.36 | 0.25 |
| RTN weights | 500,515 | 100.00% | 100.00% | 4.69 | 9.66 | 1.42 | 0.0596 | 0.00099 / 0.00546 / 0.05889 | 5.45 | 0.53 | 0.92 | 0.93 | 0.46 | 0.15 |
| symmetric activations | 500,515 | 100.00% | 100.00% | 8.34 | 22.38 | 2.02 | 0.1170 | 0.00154 / 0.01648 / 0.40283 | 7.26 | 0.52 | 0.89 | 0.90 | 0.45 | 0.11 |
| W1a (lambda 0.5) | 500,515 | 100.00% | 100.00% | 2.90 | 4.03 | 1.18 | 0.0272 | 0.00063 / 0.00205 / 0.00914 | 3.63 | 0.50 | 0.93 | 0.95 | 0.37 | 0.20 |
| W1b (lambda 0.9) | 500,515 | 100.00% | 100.00% | 2.96 | 4.07 | 1.19 | 0.0271 | 0.00064 / 0.00212 / 0.00956 | 3.68 | 0.48 | 0.93 | 0.94 | 0.36 | 0.19 |
| W1c (lambda 0.9, GPTQ only) | 500,515 | 100.00% | 100.00% | 2.99 | 4.02 | 1.20 | 0.0274 | 0.00064 / 0.00209 / 0.00944 | 3.67 | 0.49 | 0.93 | 0.94 | 0.38 | 0.20 |

<!-- /include -->

Sequences: the 32 long BF16 traces of A1(a), 500,515 positions per checkpoint. Both bounds hold at every position.
The exact KL sits a factor 3 to 8 above the lower bound and a factor 4 to 22 below the upper bound (medians); it is
1.2 to 2.0 times V / 2. KL and (1 - p_max) b^2 agree in rank (Spearman 0.89 to 0.93, Pearson of the logarithms 0.90
to 0.95) and less in value (Pearson 0.47 to 0.53).

**W0(c).** The plain variance of the logit difference over the top-200 tokens hardly depends on BF16's confidence
(C0: 0.72 where BF16 is above 0.99, 0.61 where it is below 0.5), while the KL it produces does (0.003 against 0.122).
The mass moved onto hesitation tokens is almost all at uncertain positions: where BF16 gives its token less than 0.5,
P(H) rises by 0.0013 (C0), 0.0016 (C1), 0.0068 (RTN weights) and 0.0050 (symmetric activations) from BF16's 0.0712.
Like the hesitation rate in generation (18.5, 19.4, 26.3, 28.6), this shift is larger for C1 than for C0 and several
times larger for the two weaker variants; mean KL puts C1 lowest. Between RTN weights and symmetric activations the
order of the shift (0.0068, 0.0050) is the reverse of the hesitation rates (26.3, 28.6).

### T2. N_eff

<!-- include: runs/round3/theory/t2_tables.md -->

**T2: N_eff = sum_t (1 - p_max,t) of the BF16 trace against its length**

| BF16 run | traces | Pearson | Spearman | Pearson of logs | N_eff per token (totals) | N_eff / length, 10% / 50% / 90% of traces | N_eff, 10% / 50% / 90% |
|---|---|---|---|---|---|---|---|
| e1/m1_bf16 | 500 | 0.920 | 0.933 | 0.947 | 0.139 | 0.090 / 0.134 / 0.190 | 156 / 352 / 1,435 |
| aime/m1_bf16 | 120 | 0.835 | 0.880 | 0.920 | 0.145 | 0.090 / 0.141 / 0.211 | 474 / 2,372 / 3,892 |
| e1/m2_bf16 | 200 | 0.967 | 0.978 | 0.979 | 0.086 | 0.040 / 0.074 / 0.100 | 52 / 274 / 1,284 |

| BF16 run | 0-1,000 | 1,000-2,000 | 2,000-4,000 | 4,000-8,000 | 8,000-16,000 | 16,000+ |
|---|---|---|---|---|---|---|
| e1/m1_bf16: mean N_eff / length by trace length (traces) | 0.128 (9) | 0.130 (166) | 0.139 (173) | 0.143 (87) | 0.161 (41) | 0.126 (24) |
| aime/m1_bf16: mean N_eff / length by trace length (traces) |  | 0.068 (1) | 0.119 (13) | 0.140 (16) | 0.164 (40) | 0.147 (50) |
| e1/m2_bf16: mean N_eff / length by trace length (traces) | 0.047 (11) | 0.053 (50) | 0.063 (46) | 0.084 (35) | 0.089 (45) | 0.101 (13) |

**T2: accuracy by quintile of the problem's BF16 N_eff, next to quintiles of its BF16 trace length** (correct / problems per bin, lowest to highest; AUC = probability that a failed problem ranks above a solved one)

| Run | problems | by N_eff: Q1 | Q2 | Q3 | Q4 | Q5 | AUC N_eff | by length: Q1 | Q2 | Q3 | Q4 | Q5 | AUC length |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 MATH-500 BF16 | 500 | 95 / 100 | 97 / 100 | 95 / 100 | 89 / 100 | 56 / 100 | 0.824 | 96 / 100 | 95 / 99 | 99 / 101 | 85 / 100 | 57 / 100 | 0.833 |
| M1 MATH-500 FlatQuant | 500 | 91 / 100 | 82 / 100 | 66 / 100 | 41 / 100 | 12 / 100 | 0.844 | 95 / 100 | 85 / 99 | 67 / 101 | 39 / 100 | 6 / 100 | 0.884 |
| M1 MATH-500 PrismQuant C0 | 500 | 97 / 100 | 95 / 100 | 94 / 100 | 75 / 100 | 48 / 100 | 0.849 | 97 / 100 | 94 / 99 | 96 / 101 | 74 / 100 | 48 / 100 | 0.844 |
| M1 MATH-500 PrismQuant C1 | 500 | 98 / 100 | 96 / 100 | 94 / 100 | 77 / 100 | 50 / 100 | 0.851 | 98 / 100 | 95 / 99 | 98 / 101 | 75 / 100 | 49 / 100 | 0.862 |
| M1 MATH-500 PrismQuant C2 | 500 | 97 / 100 | 93 / 100 | 87 / 100 | 78 / 100 | 49 / 100 | 0.807 | 98 / 100 | 90 / 99 | 95 / 101 | 72 / 100 | 49 / 100 | 0.821 |
| M1 AIME-120 BF16 | 120 | 19 / 24 | 9 / 24 | 4 / 24 | 0 / 24 | 0 / 24 | 0.909 | 17 / 24 | 12 / 24 | 3 / 24 | 0 / 24 | 0 / 24 | 0.911 |
| M1 AIME-120 FlatQuant | 120 | 3 / 24 | 0 / 24 | 0 / 24 | 0 / 24 | 0 / 24 | 0.974 | 3 / 24 | 0 / 24 | 0 / 24 | 0 / 24 | 0 / 24 | 0.974 |
| M1 AIME-120 PrismQuant C0 | 120 | 13 / 24 | 4 / 24 | 2 / 24 | 1 / 24 | 1 / 24 | 0.837 | 13 / 24 | 4 / 24 | 2 / 24 | 1 / 24 | 1 / 24 | 0.833 |
| M1 ablation: RTN weights | 100 | 19 / 20 | 18 / 20 | 20 / 20 | 11 / 20 | 4 / 20 | 0.889 | 20 / 20 | 18 / 20 | 18 / 20 | 12 / 20 | 4 / 20 | 0.897 |
| M1 ablation: per-token activations | 100 | 20 / 20 | 16 / 20 | 18 / 20 | 11 / 20 | 5 / 20 | 0.850 | 19 / 20 | 19 / 20 | 17 / 20 | 9 / 20 | 6 / 20 | 0.850 |
| M1 ablation: RTN + per-token activations | 100 | 17 / 20 | 17 / 20 | 19 / 20 | 10 / 20 | 8 / 20 | 0.765 | 18 / 20 | 17 / 20 | 17 / 20 | 11 / 20 | 8 / 20 | 0.754 |
| M1 ablation: per-token KV | 100 | 0 / 20 | 0 / 20 | 0 / 20 | 0 / 20 | 0 / 20 | nan | 0 / 20 | 0 / 20 | 0 / 20 | 0 / 20 | 0 / 20 | nan |
| M2 MATH-500 (200) BF16 | 200 | 40 / 40 | 40 / 40 | 39 / 40 | 37 / 40 | 34 / 40 | 0.839 | 40 / 40 | 40 / 40 | 39 / 40 | 36 / 40 | 35 / 40 | 0.855 |
| M2 MATH-500 (200) FlatQuant | 200 | 40 / 40 | 39 / 40 | 39 / 40 | 37 / 40 | 29 / 40 | 0.859 | 40 / 40 | 38 / 40 | 40 / 40 | 36 / 40 | 30 / 40 | 0.859 |
| M2 MATH-500 (200) PrismQuant C0 | 200 | 40 / 40 | 40 / 40 | 39 / 40 | 37 / 40 | 31 / 40 | 0.870 | 40 / 40 | 39 / 40 | 40 / 40 | 36 / 40 | 32 / 40 | 0.872 |

<!-- /include -->

N_eff is close to proportional to trace length: 0.139 per token on M1 MATH-500 (Pearson 0.92), 0.145 on AIME-120
(0.84), 0.086 on M2 (0.97). Binning the problems by N_eff gives the same accuracy profile as binning by trace length,
and the two rank failures equally well (C0: AUC 0.849 by N_eff, 0.844 by length; C1: 0.851, 0.862; FlatQuant: 0.844,
0.884).

### T3 and T4. Paragraph chain and length quantiles

<!-- include: runs/round3/theory/t3_t4_tables.md -->

**T3: paragraph-level chain**

Paragraphs are the pieces of a trace between blank lines. H = the paragraph begins with a hesitation word, P = any other paragraph. Q is the transition matrix between consecutive paragraphs (order [H, P]), a = 1 - row sum of Q is the probability that the trace ends after the paragraph, N = (I - Q)^-1. A trace that hit max_new_tokens is censored: its last paragraph has no outgoing event. Lengths are paragraphs per trace. The identity residual is max |N_q - N - N_q (Q_q - Q) N| against BF16 on the same problems.

| Run | traces | censored | paragraphs | H share | Q_HH | Q_HP | Q_PH | Q_PP | a_H | a_P | spectral radius | N_HH | N_HP | N_PH | N_PP | predicted paragraphs (pi0 N 1) | observed mean paragraphs (all) | observed mean paragraphs (uncensored) | identity residual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **M1 MATH-500** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| M1 MATH-500 BF16 | 500 | 8 | 65,344 | 0.283 | 0.592 | 0.408 | 0.161 | 0.829 | 0.0000 | 0.0105 | 0.9925 | 40.0 | 95.3 | 37.5 | 95.3 | 132.8 | 130.7 | 117.4 |  |
| M1 MATH-500 FlatQuant | 500 | 41 | 638,210 | 0.070 | 0.583 | 0.417 | 0.031 | 0.968 | 0.0000 | 0.0008 | 0.9993 | 99.3 | 1,293.3 | 96.9 | 1,293.4 | 1,390.3 | 1,276.4 | 1,176.3 | 3.6e-12 |
| M1 MATH-500 PrismQuant C0 | 500 | 6 | 77,188 | 0.339 | 0.626 | 0.374 | 0.192 | 0.798 | 0.0000 | 0.0097 | 0.9936 | 55.7 | 103.2 | 53.1 | 103.2 | 156.3 | 154.4 | 142.7 | 6.3e-13 |
| M1 MATH-500 PrismQuant C1 | 500 | 8 | 77,887 | 0.304 | 0.587 | 0.413 | 0.180 | 0.811 | 0.0000 | 0.0091 | 0.9937 | 50.5 | 110.2 | 48.1 | 110.2 | 158.3 | 155.8 | 145.1 | 2.8e-13 |
| M1 MATH-500 PrismQuant C2 | 500 | 17 | 97,109 | 0.325 | 0.614 | 0.386 | 0.186 | 0.807 | 0.0000 | 0.0074 | 0.9950 | 67.9 | 135.7 | 65.3 | 135.7 | 201.1 | 194.2 | 164.3 | 6.7e-13 |
| **M1 AIME-120** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| M1 AIME-120 BF16 | 120 | 13 | 66,023 | 0.321 | 0.646 | 0.354 | 0.168 | 0.830 | 0.0000 | 0.0024 | 0.9984 | 201.2 | 418.7 | 198.4 | 418.7 | 617.1 | 550.2 | 446.0 |  |
| M1 AIME-120 FlatQuant | 120 | 43 | 466,216 | 0.052 | 0.590 | 0.410 | 0.022 | 0.977 | 0.0000 | 0.0002 | 0.9998 | 317.2 | 5,738.9 | 314.8 | 5,739.4 | 6,054.2 | 3,885.1 | 4,034.2 | 4.7e-11 |
| M1 AIME-120 PrismQuant C0 | 120 | 18 | 71,809 | 0.389 | 0.731 | 0.269 | 0.171 | 0.826 | 0.0000 | 0.0023 | 0.9986 | 277.7 | 430.2 | 274.0 | 430.2 | 704.2 | 598.4 | 462.0 | 3.2e-12 |
| **M1 ablations (100 problems)** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| BF16 on the same 100 problems (e1/m1_bf16) | 100 | 2 | 10,762 | 0.259 | 0.548 | 0.452 | 0.158 | 0.830 | 0.0000 | 0.0123 | 0.9909 | 30.7 | 81.4 | 28.5 | 81.4 | 109.8 | 107.6 | 98.9 |  |
| M1 ablation: RTN weights | 100 | 4 | 20,951 | 0.438 | 0.665 | 0.335 | 0.262 | 0.730 | 0.0000 | 0.0082 | 0.9954 | 98.7 | 122.6 | 95.7 | 122.6 | 218.3 | 209.5 | 147.4 | 2.6e-13 |
| M1 ablation: per-token activations | 100 | 6 | 24,021 | 0.447 | 0.698 | 0.302 | 0.244 | 0.749 | 0.0000 | 0.0071 | 0.9961 | 117.6 | 141.3 | 114.3 | 141.3 | 255.6 | 240.2 | 208.4 | 4.0e-13 |
| M1 ablation: RTN + per-token activations | 100 | 12 | 46,600 | 0.494 | 0.715 | 0.285 | 0.279 | 0.718 | 0.0000 | 0.0037 | 0.9981 | 265.5 | 267.7 | 262.0 | 267.7 | 529.7 | 466.0 | 215.2 | 9.4e-13 |
| M1 ablation: per-token KV | 100 | 24 | 92,504 | 0.001 | 0.164 | 0.836 | 0.001 | 0.999 | 0.0000 | 0.0008 | 0.9992 | 2.0 | 1,216.0 | 0.8 | 1,216.0 | 1,216.8 | 925.0 | 892.5 | 3.0e-12 |
| **M2** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| M2 MATH-500 (200) BF16 | 200 | 1 | 22,178 | 0.121 | 0.313 | 0.687 | 0.094 | 0.895 | 0.0000 | 0.0102 | 0.9910 | 14.9 | 98.0 | 13.5 | 98.0 | 111.4 | 110.9 | 107.3 |  |
| M2 MATH-500 (200) FlatQuant | 200 | 4 | 27,871 | 0.162 | 0.351 | 0.649 | 0.125 | 0.866 | 0.0000 | 0.0084 | 0.9930 | 24.6 | 119.2 | 23.0 | 119.2 | 142.2 | 139.4 | 130.5 | 1.7e-13 |
| M2 MATH-500 (200) PrismQuant C0 | 200 | 4 | 28,440 | 0.141 | 0.327 | 0.673 | 0.111 | 0.881 | 0.0000 | 0.0080 | 0.9931 | 22.0 | 124.6 | 20.5 | 124.6 | 145.1 | 142.2 | 131.0 | 1.4e-14 |
| **Round-2 runs (M1 MATH-500, 100 problems)** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| BF16 on the same 100 problems (e1/m1_bf16) | 100 | 2 | 10,762 | 0.259 | 0.548 | 0.452 | 0.158 | 0.830 | 0.0000 | 0.0123 | 0.9909 | 30.7 | 81.4 | 28.5 | 81.4 | 109.8 | 107.6 | 98.9 |  |
| round2/b/c0_b1 | 100 | 2 | 18,400 | 0.477 | 0.816 | 0.184 | 0.168 | 0.821 | 0.0000 | 0.0102 | 0.9948 | 95.1 | 98.1 | 89.7 | 98.1 | 187.8 | 184.0 | 133.7 | 5.1e-13 |
| round2/b/c0_b2 | 100 | 5 | 15,446 | 0.280 | 0.602 | 0.398 | 0.155 | 0.837 | 0.0000 | 0.0085 | 0.9939 | 48.0 | 117.1 | 45.5 | 117.1 | 162.6 | 154.5 | 126.3 | 2.8e-14 |
| round2/b/c0_b3 | 100 | 2 | 18,791 | 0.369 | 0.726 | 0.274 | 0.160 | 0.831 | 0.0000 | 0.0083 | 0.9948 | 74.4 | 121.0 | 70.8 | 121.0 | 191.8 | 187.9 | 150.0 | 3.1e-13 |
| round2/b/c0_b4 | 100 | 5 | 29,198 | 0.530 | 0.713 | 0.287 | 0.324 | 0.669 | 0.0000 | 0.0069 | 0.9968 | 166.6 | 144.3 | 163.1 | 144.3 | 307.4 | 292.0 | 225.3 | 1.4e-12 |
| round2/b/sym_b1 | 100 | 6 | 20,487 | 0.334 | 0.644 | 0.356 | 0.179 | 0.814 | 0.0000 | 0.0069 | 0.9954 | 75.7 | 145.0 | 72.9 | 145.0 | 217.9 | 204.9 | 113.9 | 4.0e-13 |
| round2/b/sym_b2 | 100 | 5 | 16,233 | 0.368 | 0.652 | 0.348 | 0.203 | 0.788 | 0.0000 | 0.0093 | 0.9942 | 65.9 | 107.9 | 63.0 | 107.9 | 170.9 | 162.3 | 113.5 | 3.4e-13 |
| round2/b/sym_b3 | 100 | 2 | 14,377 | 0.281 | 0.595 | 0.405 | 0.159 | 0.832 | 0.0000 | 0.0095 | 0.9932 | 43.8 | 105.4 | 41.3 | 105.4 | 146.7 | 143.8 | 126.7 | 2.7e-13 |
| round2/c/rtn_c1 | 100 | 6 | 21,805 | 0.393 | 0.704 | 0.296 | 0.192 | 0.801 | 0.0000 | 0.0071 | 0.9957 | 94.6 | 140.7 | 91.3 | 140.7 | 232.0 | 218.1 | 151.8 | 8.5e-13 |
| round2/c/rtn_c2 | 100 | 4 | 25,907 | 0.466 | 0.703 | 0.297 | 0.260 | 0.733 | 0.0000 | 0.0069 | 0.9963 | 129.2 | 144.1 | 125.8 | 144.1 | 269.9 | 259.1 | 187.8 | 8.0e-13 |
| round2/c/rtn_c3 | 100 | 1 | 21,444 | 0.482 | 0.727 | 0.273 | 0.254 | 0.737 | 0.0000 | 0.0089 | 0.9954 | 108.1 | 112.2 | 104.5 | 112.2 | 216.6 | 214.4 | 202.7 | 8.2e-13 |
| round2/c/rtn_c4 | 100 | 9 | 26,635 | 0.396 | 0.604 | 0.396 | 0.259 | 0.735 | 0.0000 | 0.0057 | 0.9966 | 118.4 | 176.9 | 115.9 | 176.9 | 292.7 | 266.4 | 163.1 | 6.0e-13 |
| round2/c/rtn_c5 | 100 | 4 | 23,174 | 0.461 | 0.616 | 0.384 | 0.329 | 0.664 | 0.0000 | 0.0077 | 0.9959 | 113.9 | 130.1 | 111.3 | 130.1 | 241.4 | 231.7 | 168.6 | 6.8e-13 |
| round2/c/sym_c1 | 100 | 11 | 50,058 | 0.411 | 0.787 | 0.213 | 0.149 | 0.848 | 0.0000 | 0.0030 | 0.9982 | 236.0 | 331.3 | 231.3 | 331.3 | 562.6 | 500.6 | 230.9 | 2.0e-12 |
| round2/swap/rtn_u | 100 | 0 | 12,066 | 0.302 | 0.605 | 0.395 | 0.171 | 0.818 | 0.0000 | 0.0119 | 0.9918 | 39.0 | 84.2 | 36.4 | 84.2 | 120.7 | 120.7 | 120.7 | 1.6e-13 |
| round2/swap/rtn_v | 100 | 1 | 16,763 | 0.288 | 0.570 | 0.430 | 0.174 | 0.817 | 0.0000 | 0.0083 | 0.9941 | 51.2 | 120.5 | 48.8 | 120.5 | 169.3 | 167.6 | 161.8 | 2.1e-13 |
| round2/swap/sym_u | 100 | 5 | 18,103 | 0.450 | 0.726 | 0.274 | 0.225 | 0.766 | 0.0000 | 0.0095 | 0.9948 | 89.5 | 104.8 | 85.8 | 104.8 | 190.7 | 181.0 | 140.5 | 7.7e-13 |
| round2/swap/sym_v | 100 | 1 | 21,900 | 0.361 | 0.587 | 0.413 | 0.234 | 0.759 | 0.0001 | 0.0070 | 0.9955 | 82.3 | 141.2 | 79.9 | 141.3 | 221.2 | 219.0 | 213.2 | 5.1e-13 |

**T4: trace length quantiles (generated tokens)**

Ratios are to BF16 on the same problems.

| Run | q50 | q75 | q90 | q95 | q50 / BF16 | q75 / BF16 | q90 / BF16 | q95 / BF16 |
|---|---|---|---|---|---|---|---|---|
| **M1 MATH-500** |  |  |  |  |  |  |  |  |
| M1 MATH-500 BF16 | 2,569.0 | 4,706.5 | 9,575.6 | 15,704.5 | 1.00 | 1.00 | 1.00 | 1.00 |
| M1 MATH-500 FlatQuant | 2,518.0 | 21,703.0 | 30,264.4 | 32,768.0 | 0.98 | 4.61 | 3.16 | 2.09 |
| M1 MATH-500 PrismQuant C0 | 2,905.5 | 4,880.5 | 10,409.5 | 17,533.5 | 1.13 | 1.04 | 1.09 | 1.12 |
| M1 MATH-500 PrismQuant C1 | 3,146.5 | 6,458.8 | 11,431.1 | 17,613.4 | 1.22 | 1.37 | 1.19 | 1.12 |
| M1 MATH-500 PrismQuant C2 | 3,376.5 | 7,253.8 | 13,984.8 | 23,566.2 | 1.31 | 1.54 | 1.46 | 1.50 |
| **M1 AIME-120** |  |  |  |  |  |  |  |  |
| M1 AIME-120 BF16 | 14,371.0 | 21,256.2 | 32,768.0 | 32,768.0 | 1.00 | 1.00 | 1.00 | 1.00 |
| M1 AIME-120 FlatQuant | 25,760.5 | 32,768.0 | 32,768.0 | 32,768.0 | 1.79 | 1.54 | 1.00 | 1.00 |
| M1 AIME-120 PrismQuant C0 | 13,777.5 | 21,107.0 | 32,768.0 | 32,768.0 | 0.96 | 0.99 | 1.00 | 1.00 |
| **M1 ablations (100 problems)** |  |  |  |  |  |  |  |  |
| BF16 on the same 100 problems (e1/m1_bf16) | 2,353.5 | 4,350.8 | 7,928.4 | 12,659.2 | 1.00 | 1.00 | 1.00 | 1.00 |
| M1 ablation: RTN weights | 2,067.5 | 6,176.5 | 13,222.2 | 18,686.1 | 0.88 | 1.42 | 1.67 | 1.48 |
| M1 ablation: per-token activations | 4,233.0 | 9,330.8 | 17,170.3 | 32,768.0 | 1.80 | 2.14 | 2.17 | 2.59 |
| M1 ablation: RTN + per-token activations | 4,561.0 | 9,399.0 | 32,768.0 | 32,768.0 | 1.94 | 2.16 | 4.13 | 2.59 |
| M1 ablation: per-token KV | 20,110.5 | 25,456.2 | 32,768.0 | 32,768.0 | 8.54 | 5.85 | 4.13 | 2.59 |
| **M2** |  |  |  |  |  |  |  |  |
| M2 MATH-500 (200) BF16 | 3,641.5 | 8,507.8 | 13,932.1 | 17,929.7 | 1.00 | 1.00 | 1.00 | 1.00 |
| M2 MATH-500 (200) FlatQuant | 4,659.5 | 11,277.2 | 16,795.4 | 21,933.3 | 1.28 | 1.33 | 1.21 | 1.22 |
| M2 MATH-500 (200) PrismQuant C0 | 3,556.5 | 9,166.0 | 16,156.6 | 23,450.5 | 0.98 | 1.08 | 1.16 | 1.31 |
| **Round-2 runs (M1 MATH-500, 100 problems)** |  |  |  |  |  |  |  |  |
| BF16 on the same 100 problems (e1/m1_bf16) | 2,353.5 | 4,350.8 | 7,928.4 | 12,659.2 | 1.00 | 1.00 | 1.00 | 1.00 |
| round2/b/c0_b1 | 2,538.5 | 5,011.0 | 12,606.6 | 23,023.2 | 1.08 | 1.15 | 1.59 | 1.82 |
| round2/b/c0_b2 | 2,218.0 | 5,419.2 | 16,165.0 | 19,951.5 | 0.94 | 1.25 | 2.04 | 1.58 |
| round2/b/c0_b3 | 2,343.5 | 5,899.8 | 11,934.2 | 25,431.8 | 1.00 | 1.36 | 1.51 | 2.01 |
| round2/b/c0_b4 | 4,916.0 | 9,861.0 | 21,332.7 | 27,169.6 | 2.09 | 2.27 | 2.69 | 2.15 |
| round2/b/sym_b1 | 2,303.5 | 5,014.2 | 15,025.4 | 32,768.0 | 0.98 | 1.15 | 1.90 | 2.59 |
| round2/b/sym_b2 | 1,926.0 | 3,817.8 | 17,002.5 | 29,724.2 | 0.82 | 0.88 | 2.14 | 2.35 |
| round2/b/sym_b3 | 2,298.5 | 4,649.2 | 12,468.6 | 19,407.5 | 0.98 | 1.07 | 1.57 | 1.53 |
| round2/c/rtn_c1 | 2,828.5 | 6,612.8 | 15,953.3 | 32,768.0 | 1.20 | 1.52 | 2.01 | 2.59 |
| round2/c/rtn_c2 | 3,104.5 | 8,743.2 | 15,936.2 | 24,412.1 | 1.32 | 2.01 | 2.01 | 1.93 |
| round2/c/rtn_c3 | 3,148.0 | 8,272.2 | 13,950.8 | 18,261.1 | 1.34 | 1.90 | 1.76 | 1.44 |
| round2/c/rtn_c4 | 2,444.0 | 8,077.0 | 22,358.6 | 32,768.0 | 1.04 | 1.86 | 2.82 | 2.59 |
| round2/c/rtn_c5 | 2,713.5 | 7,261.2 | 15,047.7 | 19,929.9 | 1.15 | 1.67 | 1.90 | 1.57 |
| round2/c/sym_c1 | 4,405.5 | 12,957.0 | 32,768.0 | 32,768.0 | 1.87 | 2.98 | 4.13 | 2.59 |
| round2/swap/rtn_u | 2,265.0 | 4,126.2 | 10,469.2 | 12,695.2 | 0.96 | 0.95 | 1.32 | 1.00 |
| round2/swap/rtn_v | 2,691.0 | 4,688.2 | 12,528.1 | 21,834.5 | 1.14 | 1.08 | 1.58 | 1.72 |
| round2/swap/sym_u | 3,108.0 | 5,408.5 | 18,175.4 | 25,497.6 | 1.32 | 1.24 | 2.29 | 2.01 |
| round2/swap/sym_v | 3,078.0 | 7,002.8 | 17,846.4 | 24,075.0 | 1.31 | 1.61 | 2.25 | 1.90 |

<!-- /include -->

Every trace starts with a progress paragraph, and over all 32 runs only 5 traces end after a hesitation
paragraph (a_H = 0), so the predicted length is the P row of N. The chain reproduces the observed mean paragraph count
of the runs with few censored traces within 2% (M1 MATH-500 BF16: 132.8 predicted, 130.7 observed; C0: 156.3, 154.4;
C1: 158.3, 155.8) and overshoots where many traces hit the token limit. Against BF16, PrismQuant raises P -> H
(0.161 to 0.192 for C0, 0.180 for C1; 0.262 for RTN weights, 0.244 for per-token activations) and lowers the
probability of ending after a progress paragraph (0.0105 to 0.0097, 0.0091; 0.0082, 0.0071). The identity
N_q - N = N_q (Q_q - Q) N holds to 5e-11 in every run.

## Round 3: decision-weighted PrismQuant

### W0. Diagnostics

![Decision weights](plots/r3_w0_weights.png)

<!-- include: runs/round3/w0/tables.md -->

**W0(a): w_t = 1 - sum_i p_t(i)^2 on the C1 calibration tokens (32 x 8,192 = 262,144 positions)**

| mean | std | 10% | 25% | median | 75% | 85% | 90% | 95% | 99% | positions with w < 0.01 | w < 0.1 | w > 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.218 | 0.288 | 0.0000 | 0.0001 | 0.0227 | 0.4565 | 0.6208 | 0.7060 | 0.7983 | 0.8921 | 46.1% | 58.3% | 22.1% |

| Top positions by w | 1% | 5% | 10% | 15% | 25% | 50% |
|---|---|---|---|---|---|---|
| share of the total weight | 4.2% | 19.6% | 36.8% | 52.1% | 76.6% | 99.5% |

| Position in the sequence (1,024-token blocks) | 0-1K | 1-2K | 2-3K | 3-4K | 4-5K | 5-6K | 6-7K | 7-8K |
|---|---|---|---|---|---|---|---|---|
| mean w | 0.249 | 0.232 | 0.228 | 0.223 | 0.207 | 0.209 | 0.203 | 0.194 |

**W0(b): unweighted S against decision-weighted S_w at the rotation sites**

| Site | layer | k | principal angles between the top-k eigenspaces: mean / median / max (degrees) | angles above 10 / above 45 degrees | relative Frobenius difference | same, both at unit trace | trace S_w / trace S | energy of S_w in the top-k space of S / in its own |
|---|---|---|---|---|---|---|---|---|
| R1: output of the block's first RMSNorm | all layers pooled (what R1 uses) | 12 | 22.3 / 17.4 / 66.3 | 9 / 1 | 0.613 | 0.647 | 0.93 | 32.6% / 34.8% |
| R1: output of the block's first RMSNorm | 0 (first) | 12 | 33.2 / 12.4 / 89.6 | 7 / 4 | 0.374 | 0.371 | 0.96 | 62.4% / 65.7% |
| R2: v_proj output, per head | 0 (first) | 1 | 9.9 / 9.9 / 9.9 | 0 / 0 | 0.392 | 0.322 | 0.85 | 29.5% / 30.3% |
| R4: down_proj input | 0 (first) | 70 | 41.8 / 27.9 / 89.9 | 47 / 29 | 1.081 | 0.894 | 1.18 | 37.3% / 44.4% |
| R1: output of the block's first RMSNorm | 9 (one third) | 12 | 24.8 / 17.0 / 87.1 | 8 / 1 | 0.503 | 0.525 | 0.95 | 49.3% / 51.8% |
| R2: v_proj output, per head | 9 (one third) | 1 | 53.2 / 53.2 / 53.2 | 1 / 1 | 0.404 | 0.419 | 0.92 | 4.0% / 5.2% |
| R4: down_proj input | 9 (one third) | 70 | 48.9 / 45.9 / 89.9 | 65 / 36 | 0.742 | 0.788 | 0.90 | 15.4% / 20.6% |
| R1: output of the block's first RMSNorm | 18 (two thirds) | 12 | 20.7 / 15.8 / 55.3 | 9 / 1 | 0.622 | 0.653 | 0.93 | 42.2% / 44.9% |
| R2: v_proj output, per head | 18 (two thirds) | 1 | 54.5 / 54.5 / 54.5 | 1 / 1 | 0.429 | 0.442 | 0.93 | 2.7% / 4.7% |
| R4: down_proj input | 18 (two thirds) | 70 | 44.9 / 41.1 / 89.7 | 64 / 33 | 0.763 | 0.792 | 0.92 | 19.5% / 24.5% |
| R1: output of the block's first RMSNorm | 27 (last) | 12 | 27.8 / 23.8 / 77.9 | 10 / 2 | 0.630 | 0.671 | 0.93 | 41.3% / 45.2% |
| R2: v_proj output, per head | 27 (last) | 1 | 13.9 / 13.9 / 13.9 | 1 / 0 | 0.345 | 0.387 | 0.80 | 10.4% / 10.9% |
| R4: down_proj input | 27 (last) | 70 | 28.0 / 16.9 / 89.5 | 48 / 17 | 0.635 | 0.397 | 1.28 | 87.4% / 88.9% |

<!-- /include -->

**W0(a).** The weight is concentrated: 46% of the calibration positions have w below 0.01, and the top 15% of positions
carry 52% of the total weight.

**W0(b).** Weighting changes the statistics the rotations are built from. For R1 (all layers pooled, k = 12) the
top-12 eigenspaces of S and S_w are 22 degrees apart on average and 66 degrees at the largest angle, with a relative
Frobenius difference of 0.61. For R2 the leading per-head direction turns by 53 to 55 degrees in the middle of the
network and by 10 to 14 degrees in the first and last block. For R4 (k = 70) the mean angle is 28 to 49 degrees.

**W0(c)** is in the first three tables of T1 above (same pass).

### W1. Weighted calibration

In the statistics passes the activation rows of token t are multiplied by sqrt(v_t), v_t = (1 - lambda) +
lambda * w_t / mean(w), before they enter the accumulators: the R1 sketch and its permutation energies, the per-head
V second moments (R2), the R4 sketch and its permutation energies, and the GPTQ Hessian. The forward passes are not
touched and no file of the pipeline is edited (`use_token_weights` in `scripts/pq_pipeline.py` wraps the collectors'
input). W1a: lambda 0.5; W1b: lambda 0.9; W1c: lambda 0.9 in the GPTQ Hessian only.

<!-- include: runs/round3/w1_tables.md -->

| Checkpoint | lambda | weighted statistics | v_t: min / max | share of the weight on the top 15% of positions | rotation-only control (rotated, unquantized model against the reference) | weighted calls: R1 sketch / R2 / R1 energy / R4 sketch / R4 energy / GPTQ Hessian |
|---|---|---|---|---|---|---|
| W1a (lambda 0.5) | 0.5 | rotations and GPTQ Hessian | 0.500 / 2.768 | 33.5% | passed, max logit difference 5.1e-04 | 2688 / 2688 / 1792 / 5376 / 1792 / 6272 |
| W1b (lambda 0.9) | 0.9 | rotations and GPTQ Hessian | 0.100 / 4.182 | 48.3% | passed, max logit difference 5.3e-04 | 2688 / 2688 / 1792 / 5376 / 1792 / 6272 |
| W1c (lambda 0.9, GPTQ only) | 0.9 | GPTQ Hessian only | 0.100 / 4.182 | 48.3% | passed, max logit difference 5.4e-04 | 0 / 0 / 0 / 0 / 0 / 6272 |

<!-- /include -->

All three pass the pipeline's rotation-only control. The call counts are those of the pipeline's passes (for the R1
sketch: 3 passes over 32 sequences and 28 layers), and W1c weights no rotation statistic.


### W2. Evaluation against C1

<!-- include: runs/round3/w2_tables.md -->

**W2(a): teacher forcing on the 32 long BF16 traces (500,515 positions)**

| Checkpoint | mean KL | KL where BF16 gives its token >0.99 | 0.9-0.99 | 0.5-0.9 | <0.5 | top-1 disagreement at <0.5 | all positions | P_quant(H) - P_BF16(H) at <0.5 | all positions | variance of the logit difference (top-200), mean |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 (unweighted) | 0.0277 | 0.0014 | 0.0219 | 0.0581 | 0.0817 | 26.0% | 5.0% | +0.00163 | +0.00031 | 0.436 |
| W1a (lambda 0.5) | 0.0273 | 0.0014 | 0.0218 | 0.0577 | 0.0795 | 26.0% | 5.0% | +0.00193 | +0.00042 | 0.435 |
| W1b (lambda 0.9) | 0.0272 | 0.0016 | 0.0222 | 0.0572 | 0.0784 | 25.8% | 5.0% | +0.00107 | +0.00024 | 0.449 |
| W1c (lambda 0.9, GPTQ only) | 0.0274 | 0.0014 | 0.0219 | 0.0579 | 0.0800 | 25.7% | 5.0% | +0.00284 | +0.00062 | 0.444 |

**W2(b): generation on the 100-problem subset**

| Run | | hesitation words per 1,000 tokens | correct | length ratio vs BF16 (median, both solve) | length ratio vs BF16 (token totals, both solve) | problems both solve | median tokens | at max_new_tokens |
|---|---|---|---|---|---|---|---|---|
| BF16 (round 1) |  | **14.4** | 86 / 100 | 1.00 | 1.00 | 86 | 2,354 | 2% |
| C1 (unweighted) (round 1) |  | **19.4** | 80 / 100 | 1.17 | 1.23 | 77 | 2,868 | 1% |
| W1a (lambda 0.5) |  | **17.3** | 79 / 100 | 1.11 | 1.13 | 77 | 2,733 | 4% |
| W1b (lambda 0.9) |  | **18.4** | 79 / 100 | 1.09 | 1.22 | 76 | 2,822 | 4% |
| W1c (lambda 0.9, GPTQ only) |  | **19.9** | 81 / 100 | 1.10 | 1.20 | 78 | 2,866 | 1% |

<!-- /include -->

**W2(a).** Weighting moves the teacher-forcing numbers little: KL at uncertain positions goes from 0.0817 to 0.0795
(W1a), 0.0784 (W1b) and 0.0800 (W1c), top-1 disagreement there from 26.0% to 25.7-26.0%. The shift of hesitation-token
mass at uncertain positions falls with W1b (0.0011 against 0.0016) and rises with W1a (0.0019) and W1c (0.0028).

**W2(b).** Hesitation rate: W1a 17.3, W1b 18.4, W1c 19.9, against 19.4 for C1 and 14.4 for BF16. Weighting the
rotations and the Hessian lowers it by 1.0 to 2.1; weighting the Hessian alone does not. Accuracy is 79, 79 and 81
against 80. The two B3 runs put the spread of this subset at 14.4 to 17.0 in hesitation rate and 82 to 86 in
accuracy for one and the same model, so these differences are inside it. W1a goes to W3.


### W3. Scale-up

W1a (lowest hesitation rate in W2(b), `configs/round3/w3_best.json`) on the full MATH-500 and on AIME-120. C1 has no
AIME-120 run from round 1; it is generated here for the paired counts.

<!-- include: runs/round3/w3_tables.md -->

**W3: MATH-500 (500 problems)**

| Run | correct | accuracy | hesitation words per 1,000 tokens | median tokens | mean tokens | at max_new_tokens |
|---|---|---|---|---|---|---|
| W1a (lambda 0.5) | 418 / 500 | 83.6 | 20.4 | 3,072 | 5,887 | 2.4% |
| C1 | 415 / 500 | 83.0 | 19.5 | 3,146 | 5,348 | 1.6% |
| BF16 | 432 / 500 | 86.4 | 15.9 | 2,569 | 4,551 | 1.6% |

| Paired counts, W1a (lambda 0.5) against | both correct | only W1a (lambda 0.5) | only the other | neither |
|---|---|---|---|---|
| C1 | 387 | 31 | 28 | 54 |
| BF16 | 394 | 24 | 38 | 44 |

**W3: AIME-120**

| Run | correct | accuracy | hesitation words per 1,000 tokens | median tokens | mean tokens | at max_new_tokens |
|---|---|---|---|---|---|---|
| W1a (lambda 0.5) | 18 / 120 | 15.0 | 29.0 | 15,688 | 16,604 | 12.5% |
| C1 | 24 / 120 | 20.0 | 22.9 | 15,074 | 16,307 | 10.0% |
| BF16 | 32 / 120 | 26.7 | 19.9 | 14,371 | 15,374 | 10.8% |

| Paired counts, W1a (lambda 0.5) against | both correct | only W1a (lambda 0.5) | only the other | neither |
|---|---|---|---|---|
| C1 | 11 | 7 | 13 | 89 |
| BF16 | 14 | 4 | 18 | 84 |

<!-- /include -->

On the full sets the weighting does not lower the hesitation rate: 20.4 against 19.5 for C1 on MATH-500, 29.0 against
22.9 on AIME-120. Accuracy on MATH-500 is 83.6 against 83.0 (31 problems only W1a solves, 28 only C1) and on AIME-120
15.0 against 20.0 (7 and 13). The lower rate of W1a on the 100-problem subset (17.3 against 19.4) is not reproduced on
the 500 problems that contain it.

### W4 (optional). The W1b weighting under symmetric activations

The W1b checkpoint run with symmetric per-token activations, against C1 with the same activations (same tokens,
unweighted). Both are run-time settings of existing checkpoints. The round-1 row "C0, symmetric activations" is the
checkpoint of parts A to C.

W4 was stopped on 2026-12-12 by the Round 4 instructions ("Do not launch additional W4 work") before either run
started; there are no W4 results.

<!-- include: runs/round3/w4_tables.md -->

_Pending._

<!-- /include -->


## Round 4 (reduced): rotation headroom

Two questions on M1 C0, both answered by teacher forcing on identical prefixes; no generation run was started.
G2: can a calibration rule pick a better fixed R4 sign mask than the one C0 has? G1: what does the calibrated rotation
contribute against a random orthogonal transform and against no rotation?

**Answers.** G2: no. The eight masks per layer differ by 0.1% to 0.4% in local output error (0.2% to 1.0% with
refitted W4 weights), the calibration choice is not stable, and the bundle of selected masks moves the KL by +0.0001
on 0.0404, the same as repeating C0's own GPTQ fit. G1: the rotation matters a great deal and the calibration matters
moderately. KL(BF16 || variant) is 0.0404 for C0, 0.0488 with Haar matrices at every site (+21%), 0.1892 with no
rotation (4.7 times); replacing R4 alone gives 0.0424 with Haar (+5%) and 0.0582 with identity (+44%).

### W3 context

Recomputed from the graded traces. The 400-question slice removes the W2 selection questions; it also supplied the
BF16 swap threshold. Intervals: 20,000 paired bootstrap draws over questions, one decoding seed.

<!-- include: runs/round4/w3_context.md -->

| Split | questions | W1a / C1 correct | W1a / C1 tokens per correct | relative change [95% interval] |
|---|---|---|---|---|
| MATH-500 | 500 | 418 / 415 | 7,042 / 6,443 | +9.3% [-2.7%, +22.9%] |
| MATH excluding W2 | 400 | 335 / 335 | 7,129 / 6,456 | +10.4% [-2.8%, +25.8%] |
| AIME-120 | 120 | 18 / 24 | 110,694 / 81,533 | +35.8% [-13.3%, +124.8%] |

MATH-500, W1a minus C1: +269,676 tokens in total; +226,135 of them (83.9%) in the part of each trace past 12,000 tokens (L = min(L, 12,000) + max(L - 12,000, 0)), +43,541 in the part up to it.

Same 100 questions under W1a: W2 run 79 correct, 17.26 markers per 1,000 tokens (88 traces under 12,000 tokens); W3 run 83 correct, 19.97 (89 traces). Prompt strings identical: True; correctness differs on 12 questions; 0 of 100 outputs are identical.

<!-- /include -->

The decomposition is an accounting identity on the observed outputs, not the effect of a stopping rule. W2 and W3
ran the same 100 prompts with the same seed in different batch layouts and on different GPUs: no output is identical.

### Frozen comparison

Written to `configs/round4/freeze.json` and pushed (commit 0eb0657) before any held-out score existed;
`runs/round4/g2/selection.json` was written by the G2 job before it read the first held-out prompt.

- Checkpoint M1 C0, reference BF16 with default attention, seed 0, 512-token chunks, float32 runtime, activation and
  weight groups of 128, KV with the 32-token window, GPTQ calibration data of C0 (128 WikiText-2 windows).
- Held-out: the 22 P1(a) prompts whose problems are not among the 32 C1 calibration problems (345,238 measured
  positions). They were used before for diagnostics. IDs in the freeze file.
- Mask selection: the 32 C1 calibration sequences (train-pool prompts with BF16 traces, 8,192 tokens each), disjoint
  from the held-out prompts by problem. C0's own WikiText-2 windows (the first 32) are replayed as a second selector
  and reported, not used.
- R4 sites, preselected: layers 0, 9, 18, 27 (zero-based).
- Rule: per layer, the mask with the lowest mean over calibration prompts of the relative down_proj output squared
  error (A4 only, full-precision weights in the mask's basis), C0 among the candidates. Controls: the mask with the
  lowest mean group range, the mask with the highest error, and alternative 1 as the random mask.
- KL(BF16 || variant) over the whole vocabulary at T = 1; two bins: historical, p_BF16(observed next token) < 0.5,
  and prospective, max p_BF16 < 0.5726. Variants paired by prompt; intervals from 20,000 bootstrap draws over prompts.
- Reserved, untouched: 48 train-pool prompts outside every set used so far (BF16 traces of 809 to 8,073 tokens).

### G2. A better fixed R4 mask?

R4 at one layer is x -> H(s * P G x): Householder maps G, permutation P, a sign vector s, a Hadamard transform in
groups of 128. C0's s is a seeded random vector. The seven alternatives per layer are the sign vectors the pipeline
would draw for base seeds 1 to 7, with the signs of the first slot of every group (the slot that carries the protected
directions and becomes the group mean) copied from C0. G, P and the groups are C0's.

<!-- include: runs/round4/g2_tables.md -->

**Checks.**

- Full-precision equivalence with the mask mirrored in the down_proj weight basis (all four layers switched to mask j, 128 tokens): relative logit error 7.48e-06 to 7.77e-06 over the eight masks (C0's own mask: 7.55e-06); maximum absolute logit difference 2.40e-04.
- Unfused reference: W_orig x against the fused full-precision weight on R4 x with R1 undone, relative error 7.1e-07 at most over the four layers.
- Invariance at fixed input, before quantization, over every position of the three sets: group means differ from C0's by at most 6.2e-07 of the largest group mean (the DC slot, which carries the protected directions, and its sign are frozen, so the protected energy is the same number); total energy differs from the input's by at most 3.4e-06 (relative).
- MSE after the inverse rotation equals the MSE in the rotated basis: ratio within 3.0e-07 of 1 (first chunk of every sequence).
- Masks equivalent to a permutation of the outputs inside each group (product with C0's mask is a Walsh function in every group): 0 of 28 removed. The alternatives differ from C0 in 48.5% to 50.4% of the signs.
- GPTQ refit with C0's own mask against the C0 checkpoint (same weights, same calibration stream): relative difference 6.8e-03, 5.8e-03, 6.5e-03, 9.9e-03 at layers 0, 9, 18, 27; identical entries 44.49%, 49.01%, 45.29%, 37.32%.
- Degenerate groups, summed over the eight masks: calib_c1: 0 zero-range, 0 scale-underflow; calib_wiki: 0 zero-range, 0 scale-underflow; heldout: 0 zero-range, 0 scale-underflow.

**Per mask, calibration prompts (32 C1 sequences, mean over prompts).** Range: mean group range (max - min) after the rotation. MSE: activation quantization error per element. Output error: sum_t |error at the down_proj output|^2 / sum_t |reference output|^2. Range-matched: the A4-only output error divided by the activation MSE, relative to C0 (the part of a mask's effect that its step size does not explain).

| layer | mask | range | MSE | MSE / step^2 | output error, A4 only | range-matched vs C0 | output error, W4A4 (refit) | output error, W4 only (refit) | held-out: A4 only | held-out: W4A4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | C0 | 0.2975 | 3.627e-01 | 0.0821 | 0.00273 | 1.0000 | 0.00693 | 0.00420 | 0.00274 | 0.00718 |
| 0 | alt 1 (random) | 0.2975 | 3.626e-01 | 0.0821 | 0.00273 | 0.9998 | 0.00693 | 0.00420 | 0.00273 | 0.00718 |
| 0 | alt 2 | 0.2976 | 3.627e-01 | 0.0821 | 0.00273 | 0.9998 | 0.00690 | 0.00417 | 0.00273 | 0.00714 |
| 0 | alt 3 | 0.2975 | 3.627e-01 | 0.0821 | 0.00273 | 0.9997 | 0.00690 | 0.00416 | 0.00273 | 0.00715 |
| 0 | alt 4 (worst) | 0.2976 | 3.629e-01 | 0.0821 | 0.00273 | 1.0000 | 0.00693 | 0.00419 | 0.00274 | 0.00719 |
| 0 | alt 5 (winner) | 0.2975 | 3.625e-01 | 0.0821 | 0.00273 | 0.9997 | 0.00690 | 0.00417 | 0.00273 | 0.00715 |
| 0 | alt 6 (range-only) | 0.2975 | 3.626e-01 | 0.0821 | 0.00273 | 0.9998 | 0.00692 | 0.00419 | 0.00273 | 0.00717 |
| 0 | alt 7 | 0.2975 | 3.626e-01 | 0.0821 | 0.00273 | 1.0001 | 0.00691 | 0.00418 | 0.00273 | 0.00716 |
| 9 | C0 (range-only) | 0.6998 | 1.737e+00 | 0.0821 | 0.00583 | 1.0000 | 0.01338 | 0.00755 | 0.00570 | 0.01313 |
| 9 | alt 1 (worst, random) | 0.7000 | 1.738e+00 | 0.0821 | 0.00583 | 1.0000 | 0.01338 | 0.00755 | 0.00570 | 0.01311 |
| 9 | alt 2 | 0.7000 | 1.738e+00 | 0.0821 | 0.00583 | 0.9998 | 0.01337 | 0.00754 | 0.00570 | 0.01310 |
| 9 | alt 3 | 0.6999 | 1.738e+00 | 0.0821 | 0.00583 | 1.0000 | 0.01337 | 0.00754 | 0.00570 | 0.01310 |
| 9 | alt 4 | 0.6999 | 1.738e+00 | 0.0821 | 0.00583 | 1.0001 | 0.01339 | 0.00756 | 0.00570 | 0.01311 |
| 9 | alt 5 (winner) | 0.6999 | 1.737e+00 | 0.0821 | 0.00583 | 0.9999 | 0.01337 | 0.00753 | 0.00570 | 0.01311 |
| 9 | alt 6 | 0.6999 | 1.738e+00 | 0.0821 | 0.00583 | 0.9998 | 0.01339 | 0.00756 | 0.00570 | 0.01313 |
| 9 | alt 7 | 0.6999 | 1.738e+00 | 0.0821 | 0.00583 | 0.9998 | 0.01338 | 0.00755 | 0.00570 | 0.01311 |
| 18 | C0 | 1.2207 | 5.231e+00 | 0.0821 | 0.00656 | 1.0000 | 0.01528 | 0.00872 | 0.00656 | 0.01538 |
| 18 | alt 1 (winner, range-only, random) | 1.2204 | 5.229e+00 | 0.0821 | 0.00655 | 0.9999 | 0.01529 | 0.00873 | 0.00655 | 0.01539 |
| 18 | alt 2 | 1.2207 | 5.231e+00 | 0.0821 | 0.00656 | 0.9999 | 0.01527 | 0.00871 | 0.00656 | 0.01538 |
| 18 | alt 3 | 1.2206 | 5.230e+00 | 0.0821 | 0.00656 | 0.9999 | 0.01526 | 0.00871 | 0.00656 | 0.01536 |
| 18 | alt 4 (worst) | 1.2206 | 5.231e+00 | 0.0821 | 0.00656 | 1.0001 | 0.01526 | 0.00870 | 0.00656 | 0.01536 |
| 18 | alt 5 | 1.2205 | 5.229e+00 | 0.0821 | 0.00655 | 0.9998 | 0.01526 | 0.00871 | 0.00656 | 0.01538 |
| 18 | alt 6 | 1.2206 | 5.231e+00 | 0.0821 | 0.00656 | 0.9998 | 0.01526 | 0.00871 | 0.00656 | 0.01536 |
| 18 | alt 7 | 1.2208 | 5.231e+00 | 0.0821 | 0.00656 | 0.9998 | 0.01527 | 0.00871 | 0.00656 | 0.01537 |
| 27 | C0 | 4.1781 | 6.913e+01 | 0.0821 | 0.00076 | 1.0000 | 0.00182 | 0.00106 | 0.00088 | 0.00169 |
| 27 | alt 1 (winner, range-only, random) | 4.1761 | 6.908e+01 | 0.0821 | 0.00076 | 1.0001 | 0.00178 | 0.00102 | 0.00088 | 0.00168 |
| 27 | alt 2 (worst) | 4.1849 | 6.935e+01 | 0.0821 | 0.00077 | 1.0001 | 0.00180 | 0.00103 | 0.00088 | 0.00169 |
| 27 | alt 3 | 4.1779 | 6.909e+01 | 0.0821 | 0.00076 | 1.0000 | 0.00181 | 0.00104 | 0.00088 | 0.00169 |
| 27 | alt 4 | 4.1811 | 6.916e+01 | 0.0821 | 0.00076 | 1.0001 | 0.00180 | 0.00104 | 0.00088 | 0.00169 |
| 27 | alt 5 | 4.1783 | 6.911e+01 | 0.0821 | 0.00076 | 1.0001 | 0.00178 | 0.00102 | 0.00088 | 0.00168 |
| 27 | alt 6 | 4.1808 | 6.923e+01 | 0.0821 | 0.00076 | 1.0001 | 0.00178 | 0.00101 | 0.00088 | 0.00169 |
| 27 | alt 7 | 4.1787 | 6.911e+01 | 0.0821 | 0.00076 | 1.0002 | 0.00180 | 0.00104 | 0.00088 | 0.00168 |

**Frozen choice per layer and its stability.** Winner, range-only and worst come from the 32 calibration prompts (A4 only, full-precision weights). Resampled: share of 2,000 resamples of the calibration prompts in which the same winner is chosen. Rank correlation (Spearman, eight masks) of the calibration ordering with the ordering on the other half, on C0's WikiText-2 calibration windows, and on the held-out prompts.

| layer | winner | range-only | worst | winner on halves (first / second / even / odd) | resampled: winner kept | winner on WikiText-2 windows | rank corr. between halves | calibration vs WikiText-2 | calibration vs held-out (A4 only) | calibration vs held-out (W4A4) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | alt 5 | alt 6 | alt 4 | alt 1 / alt 2 / alt 1 / alt 5 | 58% | alt 5 | +0.05 | +0.40 | +0.74 | +0.36 |
| 9 | alt 5 | C0 | alt 1 | alt 5 / alt 6 / C0 / alt 7 | 34% | alt 3 | +0.19 | -0.12 | -0.48 | -0.62 |
| 18 | alt 1 | alt 1 | alt 4 | alt 1 / alt 5 / alt 1 / alt 5 | 50% | alt 5 | +0.74 | +0.33 | +0.36 | -0.10 |
| 27 | alt 1 | alt 1 | alt 2 | alt 1 / alt 3 / alt 1 / alt 1 | 55% | alt 6 | +0.81 | -0.40 | +0.98 | +0.43 |

**Held-out prompts (22), local down_proj output error against C0, same inputs.** Relative change of the mean over prompts; interval: paired bootstrap over prompts of the mean prompt-level difference, divided by C0's mean. Token-weighted: errors and reference energies summed over all tokens of all prompts.

| layer | choice | mask | A4 only: change vs C0 [95%] | prompts lower / 22 | A4 only, token-weighted | W4A4 (refit): change vs C0 [95%] | prompts lower / 22 | W4A4, token-weighted |
|---|---|---|---|---|---|---|---|---|
| 0 | winner | alt 5 | -0.05% [-0.12%, +0.02%] | 14 | -0.05% | -0.39% [-0.56%, -0.23%] | 20 | -0.39% |
| 0 | range-only | alt 6 | -0.07% [-0.15%, +0.00%] | 13 | -0.07% | -0.04% [-0.20%, +0.12%] | 14 | -0.05% |
| 0 | worst | alt 4 | +0.02% [-0.02%, +0.07%] | 10 | +0.03% | +0.14% [+0.02%, +0.27%] | 9 | +0.14% |
| 0 | random (alt 1) | alt 1 | -0.08% [-0.18%, +0.01%] | 15 | -0.07% | +0.07% [-0.07%, +0.20%] | 8 | +0.07% |
| 9 | winner | alt 5 | +0.02% [-0.02%, +0.06%] | 10 | +0.02% | -0.11% [-0.22%, -0.01%] | 14 | -0.11% |
| 9 | range-only | C0 | 0 (C0) | - | 0 | 0 (C0) | - | 0 |
| 9 | worst | alt 1 | +0.01% [-0.03%, +0.04%] | 11 | +0.01% | -0.18% [-0.27%, -0.09%] | 18 | -0.18% |
| 9 | random (alt 1) | alt 1 | +0.01% [-0.03%, +0.04%] | 11 | +0.01% | -0.18% [-0.27%, -0.09%] | 18 | -0.18% |
| 18 | winner | alt 1 | -0.05% [-0.09%, -0.01%] | 15 | -0.05% | +0.03% [-0.03%, +0.09%] | 11 | +0.03% |
| 18 | range-only | alt 1 | -0.05% [-0.09%, -0.01%] | 15 | -0.05% | +0.03% [-0.03%, +0.09%] | 11 | +0.03% |
| 18 | worst | alt 4 | -0.03% [-0.06%, -0.01%] | 15 | -0.04% | -0.14% [-0.18%, -0.10%] | 20 | -0.14% |
| 18 | random (alt 1) | alt 1 | -0.05% [-0.09%, -0.01%] | 15 | -0.05% | +0.03% [-0.03%, +0.09%] | 11 | +0.03% |
| 27 | winner | alt 1 | -0.05% [-0.13%, +0.03%] | 15 | -0.05% | -0.53% [-0.66%, -0.40%] | 21 | -0.52% |
| 27 | range-only | alt 1 | -0.05% [-0.13%, +0.03%] | 15 | -0.05% | -0.53% [-0.66%, -0.40%] | 21 | -0.52% |
| 27 | worst | alt 2 | +0.38% [+0.30%, +0.49%] | 0 | +0.38% | -0.27% [-0.40%, -0.13%] | 18 | -0.26% |
| 27 | random (alt 1) | alt 1 | -0.05% [-0.13%, +0.03%] | 15 | -0.05% | -0.53% [-0.66%, -0.40%] | 21 | -0.52% |

**Context only.** Best-to-worst spread of the eight masks on the held-out prompts (mean over prompts), and the per-token oracle (for every token the mask with the lowest error; no fixed mask can do this).

| layer | A4 only: best / C0 / worst | spread (worst / best - 1) | per-token oracle vs C0 | W4A4: best / C0 / worst | spread | per-token oracle vs C0 |
|---|---|---|---|---|---|---|
| 0 | 0.00273 / 0.00274 / 0.00274 | 0.1% | -6.6% | 0.00714 / 0.00718 / 0.00719 | 0.6% | -5.5% |
| 9 | 0.00570 / 0.00570 / 0.00570 | 0.1% | -6.6% | 0.01310 / 0.01313 / 0.01313 | 0.3% | -5.5% |
| 18 | 0.00655 / 0.00656 / 0.00656 | 0.1% | -6.7% | 0.01536 / 0.01538 / 0.01539 | 0.2% | -5.5% |
| 27 | 0.00088 / 0.00088 / 0.00088 | 0.4% | -6.2% | 0.00168 / 0.00169 / 0.00169 | 1.0% | -5.9% |

<!-- /include -->

- **Local headroom is absent.** Group range differs between masks by at most 0.2% (layer 27; 0.03% elsewhere), the
  error per squared step is 0.0821 for every mask at every layer (1/12 = 0.0833 for uniform rounding), and the
  A4-only output error spreads by 0.1% at layers 0, 9, 18 and 0.4% at layer 27 on the held-out prompts.
- **The choice does not transfer.** The winner is kept in 34% to 58% of the resampled calibration sets; the two
  halves pick different winners at every layer; the WikiText-2 windows pick a different mask at three of four layers.
  Selected minus C0 on the held-out prompts, A4 only: -0.05%, +0.02%, -0.05%, -0.05%.
- **With refitted W4 weights** the selected masks change the local W4A4 error by -0.39%, -0.11%, +0.03%, -0.53%.
  The "worst" masks change it by +0.14%, -0.18%, -0.14%, -0.27%, and repeating C0's own fit changes 51% to 63% of the
  weight entries (relative difference 0.6% to 1.0%): differences of this size come with any refit.
- A per-token oracle over the eight masks would lower the error by 5.5% to 6.7%; a fixed mask cannot do that.

**Bundles at W4A4KV4, same prefixes.** The selected masks at all four layers with their refitted down_proj matrices,
against C0; controls: C0's masks with the repeated fit, the range-only masks, alternative 1 everywhere, the worst
masks.

<!-- include: runs/round4/g2_kl_tables.md -->

Measured positions: 345,238 on 22 prompts. Historical bin (p_BF16 of the observed next token < 0.5): 49,275 (14.3%). Prospective bin (max p_BF16 < 0.5726): 53,469 (15.5%). In both: 43,805 (88.9% of the historical bin, 81.9% of the prospective bin).

| variant | bin | KL: token-weighted | difference vs C0 [95%] | KL: mean over prompts | prompt-level difference [95%] | prompts lower / 22 | top-1 disagreement | difference vs C0 [95%] |
|---|---|---|---|---|---|---|---|---|
| C0 | all | 0.0404 | - | 0.0405 | - | - | 5.88% | - |
| C0 | historical | 0.1234 | - | 0.1261 | - | - | 30.93% | - |
| C0 | prospective | 0.1242 | - | 0.1271 | - | - | 30.61% | - |
| C0 masks, GPTQ fit repeated | all | 0.0405 | +0.0001 [-0.0003, +0.0006] | 0.0406 | +0.0002 [-0.0003, +0.0006] | 9 | 5.83% | -0.05 pt [-0.13, +0.03] |
| C0 masks, GPTQ fit repeated | historical | 0.1233 | -0.0002 [-0.0014, +0.0010] | 0.1257 | -0.0004 [-0.0020, +0.0011] | 9 | 30.73% | -0.20 pt [-0.63, +0.22] |
| C0 masks, GPTQ fit repeated | prospective | 0.1240 | -0.0002 [-0.0014, +0.0008] | 0.1266 | -0.0005 [-0.0019, +0.0008] | 12 | 30.45% | -0.16 pt [-0.60, +0.26] |
| selected masks (bundle) | all | 0.0405 | +0.0001 [-0.0003, +0.0005] | 0.0405 | +0.0001 [-0.0004, +0.0005] | 13 | 5.83% | -0.04 pt [-0.12, +0.04] |
| selected masks (bundle) | historical | 0.1237 | +0.0003 [-0.0011, +0.0017] | 0.1262 | +0.0001 [-0.0014, +0.0016] | 10 | 30.63% | -0.30 pt [-0.77, +0.25] |
| selected masks (bundle) | prospective | 0.1239 | -0.0003 [-0.0017, +0.0009] | 0.1266 | -0.0005 [-0.0019, +0.0008] | 10 | 30.24% | -0.37 pt [-0.83, +0.14] |
| range-only masks (bundle) | all | 0.0403 | -0.0000 [-0.0004, +0.0003] | 0.0405 | -0.0000 [-0.0004, +0.0004] | 13 | 5.78% | -0.09 pt [-0.16, -0.04] |
| range-only masks (bundle) | historical | 0.1235 | +0.0001 [-0.0016, +0.0015] | 0.1257 | -0.0004 [-0.0027, +0.0016] | 11 | 30.63% | -0.30 pt [-0.63, +0.04] |
| range-only masks (bundle) | prospective | 0.1244 | +0.0002 [-0.0012, +0.0014] | 0.1269 | -0.0002 [-0.0022, +0.0015] | 10 | 30.29% | -0.32 pt [-0.67, +0.02] |
| random masks: alt 1 (bundle) | all | 0.0404 | +0.0000 [-0.0003, +0.0003] | 0.0405 | +0.0000 [-0.0003, +0.0003] | 13 | 5.82% | -0.05 pt [-0.12, +0.02] |
| random masks: alt 1 (bundle) | historical | 0.1227 | -0.0008 [-0.0020, +0.0003] | 0.1249 | -0.0012 [-0.0027, +0.0002] | 11 | 30.74% | -0.19 pt [-0.62, +0.28] |
| random masks: alt 1 (bundle) | prospective | 0.1239 | -0.0003 [-0.0013, +0.0006] | 0.1265 | -0.0007 [-0.0018, +0.0004] | 11 | 30.43% | -0.19 pt [-0.62, +0.23] |
| worst masks (bundle) | all | 0.0405 | +0.0002 [-0.0002, +0.0005] | 0.0407 | +0.0002 [-0.0002, +0.0005] | 9 | 5.84% | -0.04 pt [-0.11, +0.04] |
| worst masks (bundle) | historical | 0.1243 | +0.0009 [-0.0004, +0.0021] | 0.1267 | +0.0006 [-0.0008, +0.0020] | 7 | 30.70% | -0.23 pt [-0.68, +0.28] |
| worst masks (bundle) | prospective | 0.1248 | +0.0006 [-0.0006, +0.0018] | 0.1274 | +0.0003 [-0.0008, +0.0015] | 10 | 30.30% | -0.31 pt [-0.76, +0.19] |

<!-- /include -->

Every bundle is within 0.0002 of C0 overall and within 0.0009 in either bin, with intervals that contain zero; the
selected bundle (+0.0001) equals the repeated C0 fit (+0.0001), and the worst bundle is +0.0002. Prompt-level
differences range from -0.0021 to +0.0023 for every bundle including the repeated fit.

Scale of run-to-run differences: the C0 pass of round 3 and its repeat in this round (same checkpoint, another GPU
model) differ by 0.0288 per position on average (mean KL 0.0404; linear correlation 0.61, correlation of the logs
0.94) and by at most 0.0014 in a prompt mean. BF16's top probability is bit-identical at 99.3% of the positions, so
the difference is in the quantized model. A mask effect would have to exceed that to be visible.

### G1. What does the current rotation contribute?

The pipeline's randomized Hadamard has no construction for the MLP width 8960, so the random family is the Haar
measure: dense orthogonal matrices from the QR decomposition of a Gaussian matrix (float64, sign-fixed, seed 0), one
R1 for the residual stream, one R2 per layer applied to every head, one R4 per layer. Identity is the same pipeline
with no rotation at the site (RMSNorm fusion unchanged). Each variant passed the pipeline's rotation-only control
before GPTQ (maximum logit difference to the unrotated model 0.00007 to 0.0005, perplexity difference below 0.00002)
and was quantized by a full GPTQ pass in its own basis (WikiText-2, as C0).

<!-- include: runs/round4/g1_kl_tables.md -->

Measured positions: 345,238 on 22 prompts. Historical bin (p_BF16 of the observed next token < 0.5): 49,275 (14.3%). Prospective bin (max p_BF16 < 0.5726): 53,469 (15.5%). In both: 43,805 (88.9% of the historical bin, 81.9% of the prospective bin).

| variant | bin | KL: token-weighted | difference vs C0 [95%] | KL: mean over prompts | prompt-level difference [95%] | prompts lower / 22 | top-1 disagreement | difference vs C0 [95%] |
|---|---|---|---|---|---|---|---|---|
| C0 | all | 0.0404 | - | 0.0405 | - | - | 5.88% | - |
| C0 | historical | 0.1234 | - | 0.1261 | - | - | 30.93% | - |
| C0 | prospective | 0.1242 | - | 0.1271 | - | - | 30.61% | - |
| Haar at R1, R2, R4 | all | 0.0488 | +0.0085 [+0.0072, +0.0097] | 0.0491 | +0.0086 [+0.0073, +0.0098] | 0 | 6.47% | +0.59 pt [+0.48, +0.71] |
| Haar at R1, R2, R4 | historical | 0.1516 | +0.0282 [+0.0259, +0.0305] | 0.1539 | +0.0279 [+0.0258, +0.0301] | 0 | 33.41% | +2.48 pt [+2.02, +2.95] |
| Haar at R1, R2, R4 | prospective | 0.1528 | +0.0286 [+0.0265, +0.0308] | 0.1555 | +0.0284 [+0.0264, +0.0305] | 0 | 33.11% | +2.50 pt [+2.07, +2.95] |
| identity at R1, R2, R4 | all | 0.1892 | +0.1488 [+0.1358, +0.1611] | 0.1898 | +0.1493 [+0.1364, +0.1615] | 0 | 12.88% | +7.00 pt [+6.33, +7.63] |
| identity at R1, R2, R4 | historical | 0.5199 | +0.3965 [+0.3827, +0.4127] | 0.5265 | +0.4005 [+0.3856, +0.4168] | 0 | 50.57% | +19.64 pt [+18.99, +20.38] |
| identity at R1, R2, R4 | prospective | 0.5231 | +0.3989 [+0.3846, +0.4155] | 0.5304 | +0.4032 [+0.3879, +0.4198] | 0 | 50.29% | +19.67 pt [+19.10, +20.35] |
| Haar at R4 only (C0's R1, R2) | all | 0.0424 | +0.0020 [+0.0014, +0.0027] | 0.0426 | +0.0021 [+0.0014, +0.0027] | 3 | 5.98% | +0.10 pt [+0.02, +0.19] |
| Haar at R4 only (C0's R1, R2) | historical | 0.1315 | +0.0081 [+0.0061, +0.0100] | 0.1337 | +0.0076 [+0.0053, +0.0098] | 2 | 31.34% | +0.41 pt [-0.06, +0.92] |
| Haar at R4 only (C0's R1, R2) | prospective | 0.1322 | +0.0080 [+0.0059, +0.0099] | 0.1346 | +0.0075 [+0.0053, +0.0096] | 1 | 31.05% | +0.44 pt [-0.03, +0.92] |
| identity at R4 only (C0's R1, R2) | all | 0.0582 | +0.0179 [+0.0161, +0.0194] | 0.0584 | +0.0179 [+0.0163, +0.0195] | 0 | 7.22% | +1.34 pt [+1.17, +1.50] |
| identity at R4 only (C0's R1, R2) | historical | 0.1776 | +0.0542 [+0.0525, +0.0558] | 0.1804 | +0.0543 [+0.0527, +0.0559] | 0 | 36.57% | +5.64 pt [+5.08, +6.17] |
| identity at R4 only (C0's R1, R2) | prospective | 0.1788 | +0.0546 [+0.0528, +0.0565] | 0.1820 | +0.0548 [+0.0530, +0.0568] | 0 | 36.18% | +5.56 pt [+4.98, +6.13] |

<!-- /include -->

| variant | KL, all positions | ratio to C0 | KL, historical bin | top-1 disagreement |
|---|---|---|---|---|
| C0 (calibrated R1, R2, R4) | 0.0404 | 1.00 | 0.1234 | 5.88% |
| Haar at R4 only | 0.0424 | 1.05 | 0.1315 | 5.98% |
| Haar at R1, R2, R4 | 0.0488 | 1.21 | 0.1516 | 6.47% |
| identity at R4 only | 0.0582 | 1.44 | 0.1776 | 7.22% |
| identity at R1, R2, R4 | 0.1892 | 4.69 | 0.5199 | 12.88% |

- Against no rotation, C0 removes 79% of the KL (0.1892 to 0.0404); removing R4 alone costs 0.0179.
- Against Haar matrices, C0 is lower by 0.0085 at all sites (22 of 22 prompts) and by 0.0020 when only R4 is
  replaced (19 of 22 prompts).
- The all-site comparison does not separate R1 from R2, and the single-site differences are not additive parts of it.

### Decision table

| Observation | Next decision | Applies |
|---|---|---|
| Frozen choice improves held-out reconstruction and KL over C0 and a simple control | Confirm on fresh prompts, then a small free-generation pilot | no |
| Substantial effects in both directions but calibration cannot pick the better choice | Investigate the selector | no: the effects are not substantial (spread 0.1% to 1.0%) |
| Local error improves but total KL barely moves | Check a joint bundle once | no: the local error does not improve beyond refit differences; the joint bundle was run and is at +0.0001 |
| **No transferable gain for the fixed R4 masks** | **Stop this mask family. Says nothing about R1, R2 or continuous rotations** | **yes** |
| Estimates too imprecise on 22 prompts | Add independent prompts | no: intervals are +-0.0005 on 0.0404 overall; the 48 reserved prompts were not used |

Decisions taken on this table (2026-12-13): G2 is closed, with no further search over fixed R4 sign masks. G1 stays
as the evidence for the contribution of the rotation. Not started and not planned: Fisher collection, new rotation
optimization, N3, N2(a). N4 and N1(a) wait until the Phase 1 generalization runs are complete. The confirmation on
fresh prompts and the generation pilot were not triggered.

**Same-GPU repeat of C0 and the all-site Haar control** (one job, `scripts/r4_pair.py`, existing checkpoints, job 1785686).
With both passes on one GPU the all-site Haar control is +0.0088 [+0.0074, +0.0101] above C0 in KL over all positions
(first runs, on different GPUs: +0.0085 [+0.0072, +0.0097]), worse than C0 on 22 of 22 prompts. The C0 pass reproduces
its first run on the same GPU type exactly (every per-position KL identical).

<!-- include: runs/round4/pair_same_gpu.md -->

Both passes in one job on one NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (C0 5.6 min, Haar 7.0 min).

Measured positions: 345,238 on 22 prompts. Historical bin (p_BF16 of the observed next token < 0.5): 49,275 (14.3%). Prospective bin (max p_BF16 < 0.5726): 53,469 (15.5%). In both: 43,805 (88.9% of the historical bin, 81.9% of the prospective bin).

| variant | bin | KL: token-weighted | difference vs C0 [95%] | KL: mean over prompts | prompt-level difference [95%] | prompts lower / 22 | top-1 disagreement | difference vs C0 [95%] |
|---|---|---|---|---|---|---|---|---|
| C0 | all | 0.0404 | - | 0.0405 | - | - | 5.88% | - |
| C0 | historical | 0.1234 | - | 0.1261 | - | - | 30.93% | - |
| C0 | prospective | 0.1242 | - | 0.1271 | - | - | 30.61% | - |
| Haar at R1, R2, R4 | all | 0.0491 | +0.0088 [+0.0074, +0.0101] | 0.0493 | +0.0088 [+0.0074, +0.0102] | 0 | 6.49% | +0.61 pt [+0.49, +0.74] |
| Haar at R1, R2, R4 | historical | 0.1513 | +0.0278 [+0.0255, +0.0304] | 0.1535 | +0.0275 [+0.0251, +0.0300] | 0 | 33.50% | +2.57 pt [+2.02, +3.15] |
| Haar at R1, R2, R4 | prospective | 0.1523 | +0.0281 [+0.0256, +0.0307] | 0.1547 | +0.0276 [+0.0249, +0.0302] | 0 | 33.26% | +2.65 pt [+2.14, +3.14] |

Each pass next to its first run:

| checkpoint | first run: GPU | KL, first run | KL, same-GPU job | difference | mean abs per-position difference | largest prompt-mean difference | BF16 p_max identical positions |
|---|---|---|---|---|---|---|---|
| C0 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 0.0404 | 0.0404 | +0.0000 | 0.0000 | 0.0000 | 100.0% |
| Haar at R1, R2, R4 | NVIDIA RTX A6000 | 0.0488 | 0.0491 | +0.0003 | 0.0365 | 0.0019 | 12.9% |

<!-- /include -->

GPU time of Round 4 (one GPU per job):

<!-- include: runs/round4/gpu_time.md -->

| job | id | state | elapsed (one GPU) |
|---|---|---|---|
| rq-r4g2 | 1783950 | COMPLETED | 00:24:31 |
| rq-quant-m1g1r4haar | 1783953 | COMPLETED | 00:13:46 |
| rq-quant-m1g1r4id | 1783954 | COMPLETED | 00:08:13 |
| rq-r4t-c0 | 1783955 | COMPLETED | 00:04:50 |
| rq-r4t-g1r4haar | 1784011 | COMPLETED | 00:14:07 |
| rq-r4t-g2sel | 1784012 | COMPLETED | 00:10:49 |
| rq-r4t-g1r4id | 1784041 | COMPLETED | 00:05:06 |
| rq-r4t-g2worst | 1784065 | COMPLETED | 00:10:42 |
| rq-r4t-g2rand | 1784066 | COMPLETED | 00:05:54 |
| rq-r4t-g2c0refit | 1784081 | COMPLETED | 00:05:17 |
| rq-r4t-g2range | 1784064 | COMPLETED | 00:06:01 |
| rq-quant-m1g1haar | 1785054 | COMPLETED | 00:07:58 |
| rq-quant-m1g1id | 1785055 | COMPLETED | 00:06:46 |
| rq-r4t-g1haar | 1785066 | COMPLETED | 00:13:58 |
| rq-r4t-g1id | 1785067 | COMPLETED | 00:07:00 |
| total | | | 2.42 GPU-hours |

<!-- /include -->


## FlatQuant baseline in float32

FlatQuant's code calibrates in float32 and evaluates in the checkpoint's bfloat16 with its own attention
implementation. The existing checkpoints were to be evaluated once more in float32 (M1 MATH-500, M1 AIME-120, M2
200-problem subset) as baseline rows. **Stopped on 2026-12-13** (FlatQuant is kept at its existing results): M1 MATH-500
has 250 of 500 traces and is not a benchmark result; M1 AIME-120 and M2 were not started. The traces are kept in
`runs/round2/flatquant_fp32/`. On the 214 questions graded while it ran, float32 had 126 correct (58.9%) and the round-1
configuration 131 (61.2%).

## Deviations

1. **Onset definition.** The onset window itself must be degenerate (the definition as written would also accept a
   non-degenerate window followed by 85% degenerate ones).
2. **Hesitation regex.** Matched as whole words (`\b...\b`), so that "but" does not match inside "attribute".
3. **Long BF16 traces.** The M1 pool traces of round 1 were generated with an 8,192-token limit, so none reaches 12,000
   tokens. The 89 pool problems whose trace hit that limit are generated again with a 16,384-token limit (same seed and
   settings); for M2, which has no pool traces, all 512 pool problems are generated with a 16,384-token limit.
4. **Earlier turns in A1(b)** are concatenated token sequences, each problem's own prompt and BF16 trace as generated;
   the chat templates would drop the reasoning of earlier turns. Offsets are met within 16 tokens.
5. **Reference for attention scores.** transformers' eager attention in bfloat16 rounds the pre-softmax scores and
   gives wrong next-token distributions at about 7% of positions (`scripts/checks/bf16_reference.py`: 197 of 3,000
   positions differ from float32 by more than 0.2 in the probability of the next token; default attention differs at
   none). Scores are therefore taken from the BF16 weights computed in float32; logits come from the BF16 model with
   default attention, as in round 1.
6. **Scaling W_Q and the RMSNorm weight (B1, B2, C1, C2)** is applied to the output of q_proj and of the RMSNorm,
   which is the same function as folding the factor into the weights.
7. **C5 threshold.** C5 is written when the c0 term is at least 10% of the orthogonal error (mean over norms); it is
   50% to 68% in the four M1 checkpoints.
8. **Swap test.** The threshold is chosen on the BF16 traces of the 400 MATH-500 problems outside the 100-problem
   subset; "top probability" is taken at temperature 1 over the whole vocabulary.
9. **T1 and W0(c) need a forward pass.** The A3 pass stored per-position summaries (KL, probabilities, hesitation-token
   mass), not logits. `scripts/r3_top200.py` runs both models again over the A3 sequences and stores, per position,
   the statistics on BF16's top-200 tokens (V, b, the exact KL, the plain variance of the logit difference).
10. **T2 needs a forward pass.** p_max of the round-1 BF16 traces was not stored; `scripts/r2_swap.py neff`
    teacher-forces BF16 over its own traces.
11. **T3 definitions.** Paragraphs are the pieces between blank lines of the whole generated text (special tokens and
    the think tags removed). A paragraph is "hesitation" when its first word, after leading punctuation and markdown
    symbols, matches the hesitation regex of P0(c). A trace that hit max_new_tokens contributes no event from its last
    paragraph.
12. **W0(b).** S and S_w come from the activations of the BF16 forward pass (the pipeline computes R4 statistics in
    float32); k = width / 128 for R1 and R4 and 1 for R2, as nar_kmax uses.
13. **Queue order.** The B runs with the magnitudes of C0, the M2 pool of long traces (for M2 C0 in part A) and the
    FlatQuant float32 rows ran behind the round-3 work.
14. **W1 weighting is applied from outside the pipeline.** The collectors of the rotation statistics and the GPTQ
    Hessian receive the activation rows already multiplied by sqrt(v_t); the pipeline's files are unchanged.
15. **W3 adds C1 on AIME-120**, which round 1 did not run, for the paired counts.
16. **Round 4, mask selection set.** The masks are selected on the 32 C1 calibration sequences (reasoning traces),
    not on C0's WikiText-2 windows; the WikiText-2 choice is reported next to it. GPTQ refits use C0's calibration data.
17. **Round 4, GPTQ refit.** Only down_proj of the changed layer is refitted, on the calibration stream of the C0 run
    (earlier layers and the first three groups of that layer at their C0 weights). In the W4A4 columns mask 0 is the
    repeated fit, so that all eight masks went through the same procedure; in the bundles a layer that keeps C0's mask
    keeps C0's matrix.
18. **Round 4, random family.** Haar matrices instead of the pipeline's Hadamard rotation, which does not exist for
    width 8960. The rotation set is replaced from outside the pipeline (`scripts/r4_rotations.py`); the pipeline's
    fold, control, GPTQ and runtime code is unchanged. R4-only variants were added to the all-site ones.
19. **Round 4, bins.** Bin membership is taken from the BF16 pass stored with the C0 run of this round; on another GPU
    model the BF16 pass puts 2,077 of 345,238 positions (0.6%) on the other side of the 0.5726 threshold.
20. **Round 4, held-out positions of the local replay** are the positions of the KL pass (the BF16 trace tokens of
    each sequence); the calibration sets use every position.

