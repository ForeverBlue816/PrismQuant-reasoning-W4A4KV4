# Does the direction of an error change the future beyond its size? (m1, construction + selection)

Cell = one sequence, layer, position. Matched pair = two candidates of a cell whose ||e||^2 and whose D0 both differ by at most 10%. Cells whose C0 D+ is below 10 x the self-test noise are dropped. e = the error at the module output in residual coordinates.


## Site down: 16 sequences, candidates c0, f:all, f:early, f:late, f:qa, f:qb, haar, identity, mask1, mask2

| layer | cells | above resolution | matched pairs | sequences with a matched pair | matched pairs: median larger/smaller D+ | 90th percentile | all pairs: median larger/smaller D+ | median largest/smallest D+ over the candidates of a cell | candidate pairs (>= 8 sequences) whose mean log ratio excludes zero |
|---|---|---|---|---|---|---|---|---|---|
| 0.0000 | 128.0000 | 111.0000 | 75.0000 | 14.0000 | 1.4991 | 4.6848 | 2.2889 | 25.1717 | 0 of 0 |
| 9.0000 | 128.0000 | 117.0000 | 88.0000 | 16.0000 | 1.7312 | 3.6808 | 1.8769 | 9.2686 | 0 of 1 |
| 18.0000 | 128.0000 | 117.0000 | 103.0000 | 15.0000 | 1.6572 | 3.1382 | 1.9335 | 11.5348 | 0 of 1 |


Out-of-fold fit of log D+ (4 folds over sequences): size and D0: 0.3354; size and D0 (residual sd of log D+): 1.4708; size, D0 and candidate: 0.3329; size, D0 and candidate (residual sd of log D+): 1.4735.


C0 error at the quartile points, 256 steps: median of mean d_k over a range of k, relative to D0.

| layer | k 1-8 | 9-32 | 33-64 | 65-128 | 129-256 |
|---|---|---|---|---|---|
| 0.0000 | 0.7819 | 0.2067 | 0.1447 | 0.0322 | 0.0251 |
| 9.0000 | 0.5386 | 0.1411 | 0.0488 | 0.0133 | 0.0088 |
| 18.0000 | 0.1488 | 0.0105 | 0.0022 | 3.76e-04 | 2.93e-04 |
