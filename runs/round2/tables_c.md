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

