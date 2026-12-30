# Closed-form INT4 decoder on M2: reflection and Procrustes rotation (stopped at the validation gate)

Instruction `docs/2026-12-28/START_HERE.md`; preregistration `configs/closed_form/prereg.json` (revision 1 was written before
any trajectory existed; two technical notes are listed there). M2 = Qwen3-4B-Thinking-2507, PrismQuant C0 rotation R1, INT4
activations at the 72 R1 entries (q/k/v and gate/up of 36 layers). **The gate failed for both methods. No matched GPTQ, no
closed loop and no benchmark was run, so there is no evidence about accuracy.**

Unit below: predicted first-order change of the budget area (2 Ki to 32 Ki tokens) in percentage points against the original
decoder, mean over questions, 95% interval over questions. Data: 64 construction and 64 validation questions, 4 BF16
trajectories each (512 trajectories, 482 correct, 8,100 tokens on average).

## Answers

1. **Does the real grid keep the error of every group equal? Yes.** With ideal metadata t = 1 and t = -1 give the same squared
   error to 1e-14 (FP64). With the deployed FP16 scale and offset the groups differ by 0.065% (median) and 0.53% (99th percentile).
2. **With R1 fixed, does reflection beat least squares and a constant gain? No evidence for it.** The construction questions
   chose t = +1, the original decoder, for both entries. The mirror predicts -9.4 on construction and +4.9 [-4.2, 14.2] on
   validation: the sign is not stable. Least squares (t = 0) is exactly half of the mirror at first order. The constant gain
   of the same mean size (0.981) gives -7.0 and +3.0 [-5.4, 11.5], the same pattern.
3. **Does the closed-form O contribute on new questions? No.** Construction +44.6, validation -0.9 [-6.0, 4.2].
4. **Is a full GPTQ worth it? No.** The registered gate is not met, so the expensive stage was not started.

## Validation

| decoder | construction | validation | without the largest question | questions + / - |
|---|---:|---:|---:|---:|
| instruction: O* and t* (t* = +1, so O* only) | +44.6 | **-0.9 [-6.0, 4.2]** | +0.6 | 22 / 17 |
| joint: static orthogonal M (revision 1) | 0 | **0** (M = I) | 0 | - |
| mirror, t = -1 | -9.4 | +4.9 [-4.2, 14.2] | +3.0 | 22 / 17 |
| least squares, t = 0 | -4.7 | +2.5 [-2.1, 7.1] | +1.5 | 22 / 17 |
| constant gain 0.981 | -7.0 | +3.0 [-5.4, 11.5] | +1.2 | 20 / 19 |

| gate (2,000 permutations each) | instruction | joint |
|---|---:|---:|
| validation gain | -0.9 | 0 |
| 97.5th percentile, construction utilities permuted and refitted | 5.7 | 9.0 |
| 97.5th percentile, validation utilities permuted | 4.2 | 0 |
| p (refit / own) | 0.88 / 0.35 | 0.67 / 1.00 |
| passed | no | no |

The joint method failed by its own rule: every regularization had a negative cross-validated gain on the construction
questions (-11.6 without regularization, rising to -0.1 at the strongest), so it returned the original decoder.

## Why it failed

- **The solution does not transfer.** Solutions from two halves of the construction questions overlap by -0.49 (1 = same), and
  each loses on the other half (-9.5 and -6.7). Solved on validation and tested on construction: -6.0. The gradients of the
  two sets, restricted to rotations, have a slightly negative inner product. The +44.6 on construction is a fit to noise.
- **There is little to steer.** The error of the group means is 0.78% of the squared error (1/128 = 0.78% for white rounding
  noise). Together with the systematic gain part, 2.5% can be moved at equal squared error.
- **The mirror is close to a constant gain.** Regression of the error on the signal: +0.0004 (t = 1), -0.0087 (t = 0), -0.0178
  (t = -1).

## Limits

- **Small effects are not excluded.** The validation null of the locked O* reaches 4.2 points at the 97.5th percentile, and
  the interval of the mirror is 9 points wide on each side. Real gains below about 4 points would not have been seen.
- **Not a finding: the positive validation numbers of the mirror, least squares and constant gain.** They were controls, their
  intervals include zero, and the construction questions give the opposite sign.
- **The first order is not enough at full size.** On the one trajectory used to check the derivatives, the full step changed
  log P by -22.6 (first order +15.1) and by -1.12 (first order +1.64). A pass would have needed a full-step check.

Files: `runs/closed_form/check/` (grid and derivatives), `runs/closed_form/report/local.json` (all numbers above),
`runs/closed_form/report/lock.npz` (solutions). Code: `scripts/cf_core.py`, `scripts/cf_collect.py`, `scripts/analysis/cf_report.py`.
