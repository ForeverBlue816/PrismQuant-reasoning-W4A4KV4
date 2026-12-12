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

