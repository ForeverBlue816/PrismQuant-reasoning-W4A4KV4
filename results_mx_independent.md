# Independent MXFP4 study: does spreading the peers' scale switches help? (stopped at the local gate)

Instruction `docs/2026-12-26/START_HERE.md`; preregistration `configs/mx_independent/prereg.json` (written before any real
activation was measured; its five technical revisions are listed there). M1 = DeepSeek-R1-Distill-Qwen-1.5B from BF16, original
coordinates, weights and inputs of the seven linears of every layer, K/V in BF16. **The gate failed on the confirmation set.
No generation, no formal benchmark and no RL was run.**

## Confirmation set (32 questions, 158,249 tokens, scored once)

Ratio to `mid7`, geometric mean over the sites, 95% interval over questions (2,000 resamples). D_delta: downstream squared
error caused by the upstream perturbation (upstream W and A quantized with `mid7`). D_0: static error on clean inputs.

| encoder | D_delta P99 | D_delta mean | D_0 mean | encoder time (CPU, fake quantization) |
|---|---:|---:|---:|---:|
| ceil6 | 1.101 [1.099, 1.104] | 1.130 | 1.092 | 0.96 |
| stats8 | 0.968 [0.966, 0.969] | 0.959 | 1.080 | 0.99 |
| mid7 | 1 | 1 | 1 | 1 |
| mse3 | 0.965 [0.964, 0.966] | 0.957 | 0.997 | 6.99 |
| **ordered** (candidate) | **1.010 [1.010, 1.010]** | **1.015** | **1.013** | 4.02 |
| lane (no sort) | 1.019 [1.018, 1.019] | 1.025 | 1.017 | 1.34 |
| ceiling: peers' switch term removed entirely | 0.989 [0.988, 0.990] | 0.986 | – | – |

Gate: `ordered` P99 <= 0.90 with the interval below 1 (measured 1.010, not met); D_0 <= 1.02 (1.013, met); not dominated by
`stats8` or `mse3` (dominated by `mse3`, not met). The construction set (32 questions, 122,989 tokens) gave the same ratios
to within 0.003. With `ceil6` upstream: `ordered` 1.011, `mse3` 0.965.

## Answers

1. **How much of the downstream error comes from scale switches?** Switches are common: the block exponent changes in 33% of the
   blocks and 20 peers change in such a block. The error they cause is mostly cancelled by the rest of the block: the peer
   term alone is 1.15 times the total, the rest 1.83, the cross term -1.98. Removing the peer term entirely lowers the P99
   by 1.1% and the mean by 1.4%. No encoder that only spreads these switches can do better than about that.
2. **How much does the new rule reduce it?** It does not: P99 +1.0%, mean +1.5%, static error +1.3%.
3. **Accuracy within a budget?** Not run (gate).
4. **Extra cost?** `ordered` needs a sort of up to 32 values in the blocks with a maximum in [6, 7) (22% of all blocks): 4.0 times
   the time of `mid7` in the CPU simulation. No kernel was written.

**Strongest counterexample: `mse3`**, the best squared error among three exponents, is better than `ordered` on both quantities.

**Where the theorem holds.** With only the block maximum moved by one BF16 step, `ordered` lowers the P99 by 13% (up) and 14% (down).
In the network the upstream perturbation is 38% of the input norm (median; 5-95%: 21-59%), far outside that regime; already at
random perturbations of 0.1% to 5% the ratio is 0.98 to 1.03.

| perturbation of a clean input (16 sites), P99 to mid7 | ceil6 | stats8 | mse3 | ordered | lane |
|---|---:|---:|---:|---:|---:|
| maximum + 1 BF16 step | 0.962 | 0.910 | 0.991 | 0.870 | 0.866 |
| maximum - 1 BF16 step | 0.973 | 0.900 | 0.900 | 0.859 | 0.857 |
| relative RMS 0.1% | 1.086 | 0.920 | 1.179 | 1.028 | 1.035 |
| relative RMS 1% | 1.089 | 0.926 | 1.012 | 0.981 | 1.003 |
| relative RMS 5% | 1.095 | 0.917 | 0.974 | 0.982 | 1.002 |

## Not run

Complete W4A4 generation, 8K and 32K budgets, MATH-500, AIME-120, M2, RL: empty by the rule of the preregistration.

## Files and commands

| file | sha256 |
|---|---|
| `models/mx_ind/m1_mid7.pt` (packed weights, 17 bytes a block) | `69724e5f94f29f50633d89dc25535ec8a7badea20b4dc79b48abfa1456e6bbe4` |
| `models/mx_ind/m1_ceil6.pt` | `bb774daf3dc8b90b9d2ac628248137d74a4f1361f798ec8873f7aa1bfdeb361e` |

These are baseline weight files, not a released model. Base model revision `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`.

```bash
python scripts/test_mx_ind.py                                             # quantizers and packing against the reference
python scripts/mx_ind_local.py --set confirmation --shard i/4 --out runs/mx_ind/local/confirmation
python scripts/analysis/mx_ind_report.py confirmation                     # runs/mx_ind/report/local_confirmation.{md,json}
```
