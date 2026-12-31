# M1 with MXFP4 weights and activations after RL: locked model and final results

M1 = DeepSeek-R1-Distill-Qwen-1.5B, MXFP4 weights and activations in all 196 linear layers, PrismQuant C0 rotations and C0
INT4 KV cache. MX0 is the same model before RL. Instruction: `docs/2026-12-23c/START_HERE.md`. The checkpoint was chosen on 64
separate development questions and locked before any of the three sets below was run.

**The locked model is below BF16 on all three sets.** Against MX0 it gains 6.6 points on MATH-500 [2.6, 10.6] and needs about
half the tokens. On AIME-120 there is no gain in accuracy.

## 1. Results

| | dev-32 | AIME-120 | MATH-500 |
|---|---:|---:|---:|
| BF16, correct | 29 (90.6%) | 32 (26.7%) | 432 (86.4%) |
| MX0, correct | 19 (59.4%) | 10 (8.3%) | 304 (60.8%) |
| **locked RL model, correct** | **24 (75.0%)** | **11 (9.2%)** | **337 (67.4%)** |
| RL - MX0, points [95%] | +15.6 [-3.1, 34.4] | +0.8 [-3.3, 5.0] | **+6.6 [2.6, 10.6]** |
| questions won / lost against MX0 | 8 / 3 | 4 / 3 | 68 / 35 |
| RL - BF16, points [95%] | -15.6 [-28.1, -3.1] | -17.5 [-25.0, -10.0] | -19.0 [-23.0, -15.0] |
| questions won / lost against BF16 | 0 / 5 | 1 / 22 | 12 / 107 |
| finished and correct within 8K / 16K / 32K tokens: BF16 | 28 / 29 / 29 | 21 / 32 / 32 | 407 / 428 / 432 |
| same, MX0 | 16 / 19 / 19 | 9 / 10 / 10 | 280 / 301 / 303 |
| same, **RL** | **23 / 24 / 24** | **9 / 11 / 11** | **329 / 334 / 337** |
| mean tokens, BF16 / MX0 / RL | 3,459 / 11,410 / 3,415 | 15,374 / 24,422 / 17,219 | 4,551 / 11,860 / 6,298 |
| tokens, RL - MX0 [95%] | -7,994 [-12,286, -3,961] | -7,203 [-9,675, -4,711] | -5,562 [-6,569, -4,565] |
| cut off at 32,768 tokens, BF16 / MX0 / RL | 0% / 25.0% / 0% | 10.8% / 60.0% / 32.5% | 1.6% / 24.2% / 8.2% |

One response per question, temperature 0.6, top-p 0.95, limit 32,768 tokens, seed 0. Intervals: paired bootstrap over questions.

| training | |
|---|---:|
| questions / rollouts / generated tokens | 1,024 / 4,096 / 29.7 M |
| effective updates | 63 of 64 batches |
| training wall-clock, 4 GPUs | 47.4 h (23.2 + 24.2) |
| training GPU hours | 190 |
| GPU hours with checks, exports, development scoring and these evaluations | 220 |

### Where the gain comes from (MATH-500)

| | questions | MX0 correct | RL correct | BF16 correct |
|---|---:|---:|---:|---:|
| both finish | 365 | 294 | 290 | 334 |
| MX0 is cut off, RL finishes | 94 | 1 | **47** | 70 |
| MX0 finishes, RL is cut off | 14 | 9 | 0 | 11 |
| both are cut off | 27 | 0 | 0 | 17 |

The gain is repaired termination. Where both models finish, RL is not better (290 against 294, 22 won, 26 lost). RL makes 94
responses finish that MX0 never finished, and half of those are correct. At a limit of 8,192 tokens the gain is therefore larger,
+9.8 points [5.8, 13.8]. AIME-120 shows the other side: of 43 responses that RL newly finishes, 2 are correct. The errors that
MXFP4 adds inside finished reasoning (a net 44 questions against BF16 in the first row) are untouched by this training.

`scripts/analysis/mx_scale_final.py` gives this split for all sets (`final/report.json`).

## 2. Locked model

| | |
|---|---|
| file | `/projects/nar/nar-validation/reasoning-w4a4kv4/models/mxwa/m1_dp_m1_g4_q16_01_b064.pt` (696 MB) |
| sha256 | `f0718c484cc702982cd12d2dd7a835bf1b4e6531d1da4c556e44b7af7459560f` |
| quant config | `runs/quantize/m1_mxwa_dp_m1_g4_q16_01_b064.json`, used as `mxwa_dp_m1_g4_q16_01_b064` |
| lock and check | `runs/dar/mx_scale/dp_m1_g4_q16_01/LOCKED.json`, `final/VERIFIED.json` |
| base model | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, revision `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` |
| C0 rotations | `gptq_nar_kmax_seed0_g128_asym` (28 layer files, sha256 in `final/c0_layers.sha256`), PrismQuant code `57b509d7a9757d1f2620421dd5f75ce5013f4ebf` |

Checked on the file itself: hash equals the lock; codes, exponents and decoded weights equal the training state; 1.82 M of
771 M gate and up weights differ from MX0. The command below was run and exited with 0:

```
export RQ_ROOT=/projects/nar/nar-validation/reasoning-w4a4kv4 RQ_FAST_RUNTIME=0
$PQ_PYTHON scripts/gen_eval.py --backend prismquant --model m1 --checkpoint c0 \
    --quant-config mxwa_dp_m1_g4_q16_01_b064 --seed 0 --max-new-tokens 256 --batch-size 2 \
    --data runs/dar/mx_scale/dp_m1_g4_q16_01/final/load_check/two.jsonl --out <new folder>
```

`two.jsonl` holds two questions of the local pool and stays local, because that dataset states no licence. Any file in the format of
`data/aime120.jsonl` works.
