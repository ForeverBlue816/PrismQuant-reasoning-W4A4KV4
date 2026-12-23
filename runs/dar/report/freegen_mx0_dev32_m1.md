# Closed loop on 32 questions (mx0_dev32_m1)

Fixed model from the question, seed 0, up to 32,768 new tokens. Within B = finally correct and at most B generated tokens.

| run | finally correct | budget area | within 2048 | within 4096 | within 8192 | within 12288 | within 16384 | within 24576 | within 32768 | mean tokens | tokens per correct | at the limit | wrong, ended by itself | repeated tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m1_c0 | 26 / 32 | 70.87 | 10 | 22 | 25 | 25 | 26 | 26 | 26 | 5924 | 7292 | 2 | 4 | 2 |
| m1_mx0_dev32 | 19 / 32 | 45.02 | 5 | 10 | 16 | 19 | 19 | 19 | 19 | 11410 | 19216 | 8 | 5 | 7 |
| m1_bf16 | 29 / 32 | 77.12 | 13 | 21 | 28 | 28 | 29 | 29 | 29 | 3459 | 3817 | 0 | 3 | 0 |
| m1_g1haar | 24 / 32 | 50.81 | 3 | 10 | 19 | 20 | 23 | 24 | 24 | 7997 | 10662 | 3 | 5 | 3 |

| difference (paired by question) | budget area (pp) | within 16,384 (pp) | within 32,768 (pp) | tokens, all questions | tokens, both correct | only the first / only the reference correct |
|---|---|---|---|---|---|---|
| m1_mx0_dev32 - m1_c0 | -25.85 [-39.45, -13.12] | -21.88 [-37.50, -6.25] | -21.88 [-37.50, -6.25] | +5485 [+1425, +9862] | +963 [-236, +2084] (n=18) | 1 / 8 |
| m1_bf16 - m1_c0 | +6.25 [-4.98, +17.81] | +9.38 [-3.12, +21.88] | +9.38 [-3.12, +21.88] | -2465 [-5626, +103] | -123 [-1219, +883] (n=25) | 4 / 1 |
| m1_g1haar - m1_c0 | -20.05 [-31.29, -9.96] | -9.38 [-25.00, +6.25] | -6.25 [-21.88, +9.38] | +2072 [-699, +4911] | +2310 [+933, +4065] (n=22) | 2 / 4 |
