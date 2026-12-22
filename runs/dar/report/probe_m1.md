# Gradient probe against the measured future effect (m1, construction sequences)

score = 0.5 x mean over probes of (g^T e)^2. Cell = (sequence, position, layer) above the resolution. Candidates compared inside a cell: the pool, haar and identity.


## Track r4

| site | layer | cells | C0: median score / D+ | 10th percentile | 90th percentile | C0: Spearman of score and D+ across the positions of a sequence (median) | C0: mean score / mean D+ |
|---|---|---|---|---|---|---|---|
| down | 0.0000 | 111.0000 | 0.9398 | 0.2450 | 2.2632 | 0.8929 | 0.8463 |
| down | 9.0000 | 117.0000 | 0.7907 | 0.1942 | 2.0922 | 0.9286 | 1.0246 |
| down | 18.0000 | 117.0000 | 0.6220 | 0.1297 | 2.2999 | 0.8690 | 1.0978 |


Within-cell Spearman across candidates, median over 345 cells: future score vs D+ 0.7381 (4 probes), 0.4524 (1 probe); now score vs D0 0.8810. Share of cells with a positive correlation: 0.9739.

Out-of-fold R^2 of log D+ over (cell, candidate), 4 folds over sequences: size and D0: 0.3592; size, D0 and probe score: 0.8061; probe score alone: 0.7803.

Choice per unit on three folds, measured D+ on the fourth: layer 0 fold 0: score f:qb, size f:all; layer 0 fold 1: score f:all, size f:all; layer 0 fold 2: score f:all, size f:all; layer 0 fold 3: score f:all, size f:all; layer 9 fold 0: score f:all, size f:all; layer 9 fold 1: score f:all, size f:all; layer 9 fold 2: score f:all, size f:all; layer 9 fold 3: score f:late, size f:all; layer 18 fold 0: score f:late, size f:all; layer 18 fold 1: score f:early, size f:all; layer 18 fold 2: score f:early, size f:all; layer 18 fold 3: score f:early, size f:all.

```json
{
 "median_within_cell_spearman_4_probes": 0.7380952380952381,
 "at_least_0.5": true,
 "held_out_Dplus_of_the_score_choice_over_C0": 0.908910248995314,
 "held_out_Dplus_of_the_size_choice_over_C0": 1.1230662073337456,
 "score_choice_not_worse": 1.0,
 "qualifies": true
}
```


## Track r1

| site | layer | cells | C0: median score / D+ | 10th percentile | 90th percentile | C0: Spearman of score and D+ across the positions of a sequence (median) | C0: mean score / mean D+ |
|---|---|---|---|---|---|---|---|
| gateup | 0.0000 | 123.0000 | 0.7376 | 0.2113 | 1.8975 | 0.8333 | 1.0758 |
| gateup | 9.0000 | 126.0000 | 0.9349 | 0.2688 | 2.8653 | 0.8810 | 1.0161 |
| gateup | 18.0000 | 122.0000 | 0.6238 | 0.0746 | 1.7217 | 0.8571 | 0.8008 |
| qkv | 0.0000 | 123.0000 | 0.8859 | 0.2229 | 2.2133 | 0.8571 | 1.2743 |
| qkv | 9.0000 | 119.0000 | 0.7637 | 0.2165 | 2.0294 | 0.7738 | 0.9876 |
| qkv | 18.0000 | 120.0000 | 0.7649 | 0.1105 | 1.9042 | 0.8333 | 1.1632 |


Within-cell Spearman across candidates, median over 733 cells: future score vs D+ 0.6667 (4 probes), 0.3810 (1 probe); now score vs D0 0.8571. Share of cells with a positive correlation: 0.9618.

Out-of-fold R^2 of log D+ over (cell, candidate), 4 folds over sequences: size and D0: 0.3283; size, D0 and probe score: 0.8040; probe score alone: 0.7898.

Choice per unit on three folds, measured D+ on the fourth: global R1 fold 0: score f:all, size f:qb; global R1 fold 1: score f:late, size f:late; global R1 fold 2: score f:late, size f:early; global R1 fold 3: score f:late, size f:early.

```json
{
 "median_within_cell_spearman_4_probes": 0.6666666666666669,
 "at_least_0.5": true,
 "held_out_Dplus_of_the_score_choice_over_C0": 0.8527627989972931,
 "held_out_Dplus_of_the_size_choice_over_C0": 0.8051996562037481,
 "score_choice_not_worse": 0.0,
 "qualifies": false
}
```
