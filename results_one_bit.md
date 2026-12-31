# One-bit coded sampling on M1: decision report

Instruction `docs/2026-12-30/START_HERE.md`; preregistration `configs/one_bit/prereg.json` (written before the data, amendment 1
before any construction or screening response). Model: M1 = DeepSeek-R1-Distill-Qwen-1.5B, PrismQuant C0, W4A4KV4, unchanged.
Idea: two responses to one question share one random bit at one early uncertain token. The bit is oriented by a code word that sees the
length of the native INT4 codes at the layer-14 gate/up input. If the orientation is informative, the pair covers more questions.

**Decision: stop. The offline gate failed, so no paired response was generated.** The 256 fresh questions stay unused.

## The four questions

1. **Does the INT4 code length carry information beyond the output entropy? None was found.** On 128 new questions the INT4
   code word gains +0.27 points of Pass@2 [-0.80, 1.42], and beats the entropy control of equal capacity by +0.22 (90% interval
   -0.80 to 1.28). A random context of equal capacity gives +0.14. Within a question, code length and correctness correlate
   at -0.016 [-0.11, 0.08], and the same after removing entropy.
2. **Does the offline gain appear in real pairs? Not tested.** The gate for paired generation was not met. There is no evidence in
   either direction from paired runs.
3. **Can the first answer or a legitimate checker turn it into a benefit? Not shown.** The offline first-finished gain is
   +0.95 points [-1.24, 3.15]. Selection by a checker needs a coverage gain first, and there is none.
4. **Is the time cost worth it? No.** The method itself is almost free: same tokens, same 600 forward calls, 56 s against 53 s. The
   benefit is the problem. Even an ideal code word fitted to every question separately is estimated at +0.87 points
   [-1.60, 3.48].

## Offline result

Sampling at temperature 0.75 (chosen on 32 other questions), 4 independent responses per question, limit 16,384 tokens. Code words
were fitted on 64 construction questions and applied unchanged to 128 screening questions. Unit: points of Pass@2 over two
independent responses. All intervals are over questions.

| context of the code word | construction | screening [95%] | without the largest question | p, refit / own permutation |
|---|---:|---:|---:|---:|
| **INT4 code length** | +0.76 | **+0.27 [-0.80, 1.42]** | +0.10 | 0.52 / 0.28 |
| entropy, as in the instruction | +0.15 | -0.01 [-0.71, 0.74] | -0.14 | 0.28 / 0.22 |
| entropy level (amendment 1) | +0.70 | +0.05 [-0.72, 0.85] | -0.07 | 0.88 / 0.62 |
| no context | +0.15 | -0.01 [-0.70, 0.74] | -0.14 | 0.26 / 0.24 |
| random context | +0.78 | +0.14 [-0.66, 0.96] | +0.01 | 0.08 / 0.16 |

The construction gain of INT4 is itself what permuted labels give (p = 0.78), and a random context reaches the same value.

| gate | result |
|---|---|
| screening gain positive | yes |
| positive without the largest question | yes |
| above the 95th percentile of refitted permutations (0.37) | no |
| above the 95th percentile of its own permutations (0.59) | no |
| better than entropy, one-sided 95% | no |
| better than entropy level, one-sided 95% | no |

With limits of 4,096 and 8,192 tokens the INT4 gain is -0.03 and +0.03.

## Why there is so little to gain

| | construction, 64 questions | screening, 128 questions |
|---|---:|---:|
| single response | 66.8% | 68.4% |
| Pass@2, independent responses | 76.6% | 75.9% |
| questions with both right and wrong responses | 23 | 34 |
| largest gain that any shared bit could give, mean p(1 - p) | 9.8 points | 7.6 points |

- The gain of a code word is one quarter of the squared accuracy difference between its two branches. The bit acts at one token near
  position 68 of about 6,900, so this difference is small and its square is smaller.
- The coded token needs a largest probability of at most 0.75. There the entropy is above its own recent median in every response,
  so the entropy context of the instruction is a constant. Amendment 1 added a control that does vary.
- The interval still allows a gain of up to 1.4 points for this code word. Separating a gain of 0.3 points from zero would take at
  least 14 times as many questions, for a benefit too small to matter.

## Checks

On the real model, recording changes no token and no forward call; code lengths recomputed from the layer input agree to 1e-15, and the
coded draw keeps the sampling distribution to 2e-16. In simulation the analysis finds a planted effect and passes a null world at
its nominal rate. Total cost: 11 GPU hours in dedicated jobs, plus workers inside other allocations of this project.

Data: `runs/one_bit/report/{screen,codes}.json`. Code: `scripts/ob_*.py`, `scripts/analysis/ob_report.py`.
