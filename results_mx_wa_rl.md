# First RL trial on M1 with MXFP4 weights and activations: 64 questions (negative)

The small trial that preceded `results_mx_scale.md`: 64 training questions, 256 rollouts, 15 updates, same method
and model.

| | dev-32 | AIME-120 |
|---|---:|---:|
| BF16 | 29 | 32 |
| MX0, before RL | 19 | 10 |
| after 64 questions | 17 | 8 |
| difference to MX0, points [95%] | -6.2 [-25.0, 12.5] | -1.7 [-6.7, 2.5] |
| won / lost against MX0 | 3 / 5 | 3 / 5 |
| difference to BF16, points [95%] | -37.5 [-53.1, -21.9] | -20.0 [-27.5, -13.3] |
| tokens against MX0 [95%] | -1,807 [-6,381, 2,598] | -2,960 [-5,145, -727] |

64 questions gave shorter responses on AIME-120 and no gain in accuracy. With 1,024 questions the same method gains 6.6 points on
MATH-500 (`results_mx_scale.md`). The trial was not run on MATH-500.
