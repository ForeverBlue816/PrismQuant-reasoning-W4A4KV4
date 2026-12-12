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

