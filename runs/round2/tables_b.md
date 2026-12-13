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

