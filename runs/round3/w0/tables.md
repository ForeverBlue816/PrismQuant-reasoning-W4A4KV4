**W0(a): w_t = 1 - sum_i p_t(i)^2 on the C1 calibration tokens (32 x 8,192 = 262,144 positions)**

| mean | std | 10% | 25% | median | 75% | 85% | 90% | 95% | 99% | positions with w < 0.01 | w < 0.1 | w > 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.218 | 0.288 | 0.0000 | 0.0001 | 0.0227 | 0.4565 | 0.6208 | 0.7060 | 0.7983 | 0.8921 | 46.1% | 58.3% | 22.1% |

| Top positions by w | 1% | 5% | 10% | 15% | 25% | 50% |
|---|---|---|---|---|---|---|
| share of the total weight | 4.2% | 19.6% | 36.8% | 52.1% | 76.6% | 99.5% |

| Position in the sequence (1,024-token blocks) | 0-1K | 1-2K | 2-3K | 3-4K | 4-5K | 5-6K | 6-7K | 7-8K |
|---|---|---|---|---|---|---|---|---|
| mean w | 0.249 | 0.232 | 0.228 | 0.223 | 0.207 | 0.209 | 0.203 | 0.194 |

**W0(b): unweighted S against decision-weighted S_w at the rotation sites**

| Site | layer | k | principal angles between the top-k eigenspaces: mean / median / max (degrees) | angles above 10 / above 45 degrees | relative Frobenius difference | same, both at unit trace | trace S_w / trace S | energy of S_w in the top-k space of S / in its own |
|---|---|---|---|---|---|---|---|---|
| R1: output of the block's first RMSNorm | all layers pooled (what R1 uses) | 12 | 22.3 / 17.4 / 66.3 | 9 / 1 | 0.613 | 0.647 | 0.93 | 32.6% / 34.8% |
| R1: output of the block's first RMSNorm | 0 (first) | 12 | 33.2 / 12.4 / 89.6 | 7 / 4 | 0.374 | 0.371 | 0.96 | 62.4% / 65.7% |
| R2: v_proj output, per head | 0 (first) | 1 | 9.9 / 9.9 / 9.9 | 0 / 0 | 0.392 | 0.322 | 0.85 | 29.5% / 30.3% |
| R4: down_proj input | 0 (first) | 70 | 41.8 / 27.9 / 89.9 | 47 / 29 | 1.081 | 0.894 | 1.18 | 37.3% / 44.4% |
| R1: output of the block's first RMSNorm | 9 (one third) | 12 | 24.8 / 17.0 / 87.1 | 8 / 1 | 0.503 | 0.525 | 0.95 | 49.3% / 51.8% |
| R2: v_proj output, per head | 9 (one third) | 1 | 53.2 / 53.2 / 53.2 | 1 / 1 | 0.404 | 0.419 | 0.92 | 4.0% / 5.2% |
| R4: down_proj input | 9 (one third) | 70 | 48.9 / 45.9 / 89.9 | 65 / 36 | 0.742 | 0.788 | 0.90 | 15.4% / 20.6% |
| R1: output of the block's first RMSNorm | 18 (two thirds) | 12 | 20.7 / 15.8 / 55.3 | 9 / 1 | 0.622 | 0.653 | 0.93 | 42.2% / 44.9% |
| R2: v_proj output, per head | 18 (two thirds) | 1 | 54.5 / 54.5 / 54.5 | 1 / 1 | 0.429 | 0.442 | 0.93 | 2.7% / 4.7% |
| R4: down_proj input | 18 (two thirds) | 70 | 44.9 / 41.1 / 89.7 | 64 / 33 | 0.763 | 0.792 | 0.92 | 19.5% / 24.5% |
| R1: output of the block's first RMSNorm | 27 (last) | 12 | 27.8 / 23.8 / 77.9 | 10 / 2 | 0.630 | 0.671 | 0.93 | 41.3% / 45.2% |
| R2: v_proj output, per head | 27 (last) | 1 | 13.9 / 13.9 / 13.9 | 1 / 0 | 0.345 | 0.387 | 0.80 | 10.4% / 10.9% |
| R4: down_proj input | 27 (last) | 70 | 28.0 / 16.9 / 89.5 | 48 / 17 | 0.635 | 0.397 | 1.28 | 87.4% / 88.9% |
