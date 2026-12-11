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
