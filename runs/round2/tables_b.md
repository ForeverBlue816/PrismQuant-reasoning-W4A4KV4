**B: one factor injected into BF16; magnitudes measured on symmetric activations**

| Run | setting | hesitation words per 1,000 tokens | correct | length ratio vs BF16 (median, both solve) | length ratio vs BF16 (token totals, both solve) | problems both solve | median tokens | at max_new_tokens |
|---|---|---|---|---|---|---|---|---|
| BF16 (round 1) |  | **14.4** | 86 / 100 | 1.00 | 1.00 | 86 | 2,354 | 2% |
| symmetric activations (round 1) |  | **28.6** | 70 / 100 | 1.33 | 1.50 | 67 | 4,233 | 6% |
| B1 attention only (scores x rho_attn) |  | **15.3** | 84 / 100 | 1.00 | 1.17 | 79 | 2,304 | 6% |
| B2 normalization only (RMSNorm output x rho) |  | **13.1** | 83 / 100 | 0.80 | 0.95 | 80 | 1,926 | 5% |
| B3 output only (temperature 0.6 x tau) | temperature 0.6075 | **14.4** | 82 / 100 | 1.00 | 1.03 | 80 | 2,298 | 2% |

