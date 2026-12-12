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

