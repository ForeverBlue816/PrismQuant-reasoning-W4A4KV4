# Round 2: the collapse horizon and decision points — results

Status: **in progress** (last update 2026-12-11). Scope revised on 2026-12-11: round 2 covers PrismQuant only
(parts A to D below); the FlatQuant investigation (P1 for FlatQuant, P2, P6, P7) was stopped. P0 was finished before
the revision and is kept. Part A is queued; B and C start from A's measurements; D follows C.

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

Queued. Sequences: `data/round2/` (A1(a): 32 BF16 traces of 12,000+ tokens per model, cut at 16,384; A1(b): 16 BF16
traces of 1,500-2,500 tokens placed after 0, 2K, 4K, 6K, 8K and 12K tokens of earlier solved problems).

## B. Causal test on the full-precision model

Pending (needs A2).

## C. Closed-form rescaling of PrismQuant

Pending (needs A2).

## D. Scale-up

Pending (needs C).

## FlatQuant baseline in float32

FlatQuant's code calibrates in float32 and evaluates in the checkpoint's bfloat16 with its own attention
implementation. The existing checkpoints are evaluated once more in float32 (M1 MATH-500, M1 AIME-120, M2 200-problem
subset) as baseline rows. Lowest priority; pending.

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
