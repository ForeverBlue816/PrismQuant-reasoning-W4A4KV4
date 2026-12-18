# Joint rounding of the V cache at INT4 (W4A4KV4, M1 C0): result

Status: complete, 2026-12-18. Pre-registration: `configs/v_rounding/freeze.json` (written 2026-12-14, commit cd8a728, unchanged).
Model: DeepSeek-R1-Distill-Qwen-1.5B, PrismQuant checkpoint C0, not refit. Only the rounding of the V codes outside the
32-token full-precision window changes; W4, A4, K4, R2, the window and the float32 runtime are the pipeline's.

Variants: **A** nearest rounding (the pipeline), **B** joint rounding (integer sum of a 128-value group closest to the real
sum: protects the constant direction u), **C** the same along a fixed random sign vector (control; C1, C2 = two more
masks), **V\*** the layer's V not quantized (reference of the local replay).

**Decision under the frozen rule: stop.** B lowers the error along the group mean as designed and nothing downstream
improves: through the real A4 the projected error of B is higher than A's at all four layers and higher than the random
control's; on the answer readout B and the random control are equal. The 48 reserved confirmation prompts were not used.
The continuation of this line with MXFP4 and with directions chosen by a reasoning signal is in `results_mx_v.md`.

## The four questions

**1. Does joint rounding reduce the error along the constant direction on real V?** Yes, as the theory says.
Held-out (22 prompts, 12.6k to 17.2k tokens), layers 0 / 9 / 18 / 27:

| | layer 0 | layer 9 | layer 18 | layer 27 | theory (g = 128) |
|---|---|---|---|---|---|
| error along u, A / B | 118.6 [110.4, 127.8] | 126.0 [125.4, 126.5] | 126.5 [126.0, 127.0] | 126.3 [125.8, 126.9] | 128 |
| error in the complement, B / A | 1.0157 | 1.0157 | 1.0158 | 1.0158 | 1.0156 |
| total error, B / A | 1.0080 [1.0077, 1.0083] | 1.0079 | 1.0079 | 1.0079 | 1.0078 |
| codes changed / groups changed | 2.08% / 88.1% | 2.01% / 87.7% | 2.01% / 87.8% | 2.02% / 87.7% | |

The four development sequences gave 113.3 / 127.4 / 125.8 / 124.8 and +0.77 to +0.80% in total. Clipped elements 0.76 to
0.78%, no degenerate group.

**2. Is the protected direction the one the later computation is sensitive to?** No.
- R2 does send the leading direction of the calibration second moment of V to the constant vector (cos² = 1.000000 at all
  four layers; calibration energy share 27.2% / 5.9% / 7.9% / 6.5%). R2 is one factor per layer shared by both KV heads,
  and on the real traces the energy sits in one KV head only: share of V energy along u per KV head (head 0 / head 1):
  layer 0 53.29% / 0.54%, layer 9 0.76% / 5.24%, layer 18 0.78% / 1.76%, layer 27 12.67% / 0.77% (1/g = 0.78%).
- Energy is not sensitivity. rho = |B u|² / |B|²_F of the map from a V group to the layer output (attention weights of
  the six query heads times the o_proj columns): weighted mean 0.0059 / 0.0119 / 0.0082 / 0.0078, against the balance
  point 2/(g+1) = 0.0155 and the isotropic value 1/g = 0.0078. Groups above the balance point: 0.0% / 5.1% / 0.0% / 0.6%.
  At layer 0, where head 0 holds 53% of its energy along u, the weighted rho is the lowest of the four layers.

**3. Does rho > 2/(g+1) predict a gain?** The linear prediction fits on average; a gain above the threshold was not
observed, with few samples there.

| layer | predicted B / A (all groups) | measured (frozen linear map) | bin [0.0155, 0.05): groups, predicted, measured |
|---|---|---|---|
| 0 | 1.0096 | 1.0043 | none |
| 9 | 1.0037 | 1.0024 | 35,889 groups, 0.9992, 1.0006 |
| 18 | 1.0074 | 1.0078 | none |
| 27 | 1.0078 | 1.0064 | 4,508 groups, 0.9998, 1.0133 |

Per single query (pairs): layer 9 predicted 0.9986, measured 1.0024 (98,213 pairs); layer 18 0.9999, 1.0157 (977);
layer 27 0.9992, 1.0038 (348,082). No bin above 0.05 exists in the data, so the upper side of the threshold is not
tested. The prediction is for one group through a frozen linear map; it does not predict the error after all heads
are summed and requantized by the dynamic A4 (next point).

**4. Does it improve accuracy, length or cost?** Not measured by free generation: the frozen rule for going on was
not met, so no generation was run.

Projected error of the attention output against V\*, held-out, ratio of sums with paired 95% intervals over prompts:

| layer | B / A, frozen linear map | B / A, real A4 + o_proj | C / A, real A4 | B / C, real A4 |
|---|---|---|---|---|
| 0 | 0.9795 [0.9731, 0.9863] | **1.1315 [1.1190, 1.1444]** | 1.0822 [1.0668, 1.0970] | 1.0456 [1.0349, 1.0558] |
| 9 | 1.0000 [0.9989, 1.0009] | 1.0028 [1.0019, 1.0036] | 1.0005 [0.9996, 1.0013] | 1.0023 [1.0013, 1.0033] |
| 18 | 1.0097 [1.0086, 1.0109] | 1.0073 [1.0064, 1.0082] | 1.0043 [1.0038, 1.0049] | 1.0029 [1.0022, 1.0036] |
| 27 | 1.0041 [1.0010, 1.0075] | 1.0067 [1.0050, 1.0082] | 1.0043 [1.0032, 1.0056] | 1.0023 [1.0009, 1.0038] |
| geometric mean | | **1.0357 [1.0327, 1.0387]** | 1.0223 [1.0186, 1.0258] | 1.0131 [1.0104, 1.0156] |

Development (4 sequences): B / A through the real A4 1.1324 / 0.9999 / 1.0085 / 1.0048, geometric mean 1.0350
[1.0282, 1.0433]; B / C 1.0148 [1.0100, 1.0203]. The held-out set reproduces it.

End to end, teacher forcing on fixed prefixes, against BF16 (A run twice in the same job: identical, difference 0):

| set | metric | A | B | C | B - A | C - A | B - C |
|---|---|---|---|---|---|---|---|
| held-out, 22 prompts, 345,238 positions | KL(BF16 ‖ ·) | 0.0406 | 0.0405 | 0.0403 | -0.0001 [-0.0005, +0.0003] | -0.0003 [-0.0007, +0.0001] | +0.0002 [-0.0002, +0.0006] |
| | KL where p_BF16(next) < 0.5 | 0.1249 | 0.1237 | 0.1232 | -0.0011 [-0.0023, -0.0001] | -0.0017 [-0.0030, -0.0005] | +0.0006 [-0.0007, +0.0018] |
| | NLL of the next token | 0.3058 | 0.3058 | 0.3053 | -0.0000 [-0.0009, +0.0009] | -0.0005 [-0.0011, +0.0001] | +0.0004 [-0.0004, +0.0013] |
| answer set, 32 prompts, 74,993 positions | KL(BF16 ‖ ·) | 0.0395 | 0.0391 | 0.0395 | -0.0004 [-0.0010, +0.0002] | -0.0000 [-0.0008, +0.0007] | -0.0004 [-0.0010, +0.0002] |
| | KL where p_BF16(next) < 0.5 | 0.1261 | 0.1241 | 0.1259 | -0.0020 [-0.0042, +0.0002] | -0.0002 [-0.0023, +0.0022] | -0.0018 [-0.0042, +0.0005] |
| | KL where max p_BF16 < 0.5726 | 0.1285 | 0.1267 | 0.1287 | -0.0019 [-0.0037, -0.0002] | +0.0002 [-0.0021, +0.0026] | -0.0020 [-0.0040, -0.0002] |
| | NLL of the next token | 0.2970 | 0.2958 | 0.2969 | -0.0012 [-0.0024, +0.0001] | -0.0001 [-0.0022, +0.0018] | -0.0011 [-0.0026, +0.0006] |
| | **answer NLL** (112 tokens inside the final \boxed{}) | 0.0017 | 0.0003 | 0.0003 | -0.0014 [-0.0041, -0.0000] | -0.0014 [-0.0040, -0.0000] | -0.0000 [-0.0001, +0.0000] |

Answer NLL: BF16 0.0003. B is below A on 16 prompts and above on 16; the mean difference comes from one prompt
(pool117: A 0.0495, B 0.0086, C 0.0095 per token; without it B - A = -0.00013, C - A = -0.00011). The random-sign
control gives the same change as B, so the change is not tied to the mean direction. Only 2 of the 22 held-out traces
end in a correct boxed answer, which is why the answer readout is taken on the answer set; that set is selected on
BF16 being correct and its answer tokens are near-certain for every variant (median NLL 4e-6 to 6e-6), so this readout
has little room to separate the variants and does not stand for free-generation accuracy.

## The frozen rule, applied

Continue only if B is better than A **and** than C, each with a paired 95% interval excluding zero, on the real-A4
projected error or on the answer NLL, by more than |A_repeat - A|.

| criterion | B against A | B against C | met |
|---|---|---|---|
| real-A4 projected error (geometric mean over layers) | 1.0357 [1.0327, 1.0387]: worse | 1.0131 [1.0104, 1.0156]: worse | no |
| answer NLL | -0.0014 [-0.0041, -0.0000] | -0.0000 [-0.0001, +0.0000]: no difference | no |
| noise |A_repeat - A| | 0 (bitwise the same) | | |

Stop condition of the freeze ("only the group-mean error falls and neither the projected error nor the answer readout
improves, or C is as good") holds. No head subset was selected: the groups above the balance point are 0 to 5% of the
groups and show no gain. The reserved 48 prompts stay untouched.

## Strongest counter-example

Layer 0, the one layer where the premise looks best: KV head 0 has 53% of its V energy along the protected direction,
B cuts the error along it 119 times, and the frozen linear map does say B is better (0.9795 [0.9731, 0.9863]). Through
the real A4 the same error vectors come out 13.2% **worse** than nearest rounding ([1.1190, 1.1444]; development
1.1324), and the random-sign control, which protects nothing in particular, is also worse (1.0822) but less so. The
linear gain is real and is more than cancelled by the requantization of the o_proj input. The diagnostic of this
reversal (split of the squared error into the linear part, the fixed-grid part and the dynamic-grid part, on the same
development sequences) is in `runs/v_rounding/report/a4_diag.md` and summarized on the first page of `results_mx_v.md`.

The second counter-example is against the selection idea itself: in the per-token bin above the balance point at layer
27 the prediction is 0.9998 and the measurement 1.0133.

## Recommendation

- **Stop** the fixed mean-direction joint rounding for the INT4 V cache. It does what it says on V and loses after A4.
- Do not extend to 7B, do not run the confirmation prompts or free generation for this variant.
- What the result does point at: nearest rounding of V and the A4 grid of the o_proj input are not independent (see the
  A4 diagnostic). A rounding rule for V has to be judged after A4, not on V and not through a frozen linear map.

## Checks, data and commands

- Tests: `runs/v_rounding/tests/` (unit, synthetic replay, runtime acceptance). Runtime acceptance passed on the second
  run; the first run failed on my own tolerance only and is kept as `runtime.run1_failed_tolerance.json`. Nearest rounding
  is bitwise the pipeline's over 2,352 attention calls; incremental against reference path: nearest 3.2e-4 largest /
  1.15e-6 mean relative difference, joint 3.0e-4 / 1.13e-6, signed 3.2e-4 / 1.14e-6; 2.0% of codes changed on both paths.
- Development check (`scripts/analysis/vr_devcheck.py`): 11 of 11 measurement checks passed on 2026-12-18 02:24 UTC; it
  says the data and the run agree, nothing about the hypothesis.
- Per-prompt data: `runs/v_rounding/local/{development,heldout}/<id>.json` (+ `.npz` on the cluster),
  `runs/v_rounding/tf/{development,heldout,answer_set}/` (per-position arrays on the cluster, `answer_spans.json`).
- Tables: `runs/v_rounding/report/{development,heldout}.{md,json}`.

```bash
python scripts/test_vround.py; python scripts/test_vr_sink.py; python scripts/test_vround_runtime.py --out runs/v_rounding/tests/runtime.json
python scripts/vr_local.py --set development --out runs/v_rounding/local/development
python scripts/vr_tf.py --set development --out runs/v_rounding/tf
python scripts/analysis/vr_devcheck.py
python scripts/vr_local.py --set heldout --out runs/v_rounding/local/heldout
python scripts/vr_tf.py --set heldout --out runs/v_rounding/tf
python scripts/vr_tf.py --set answer_set --out runs/v_rounding/tf
python scripts/analysis/vr_report.py heldout --tf-sets heldout answer_set
```

Jobs: 1797123 (runtime test), 1797137 / 1797141 (development), 1797144 / 1797168 / 1797199 (held-out, answer set); seed 0
for the traces, sign masks from base 20261214 (seed 0 main; 1 and 2 for sensitivity, local replay only); bootstrap
20,000 resamples over prompts, `numpy default_rng(20261214)`.

Deviations from the plan: none in the method. The jobs waited three days (2026-12-15 to 12-18) on the preemptible queue
and behind a failed tolerance of my own test; nothing was changed in the frozen design because of it.
