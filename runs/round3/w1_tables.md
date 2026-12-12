| Checkpoint | lambda | weighted statistics | v_t: min / max | share of the weight on the top 15% of positions | rotation-only control (rotated, unquantized model against the reference) | weighted calls: R1 sketch / R2 / R1 energy / R4 sketch / R4 energy / GPTQ Hessian |
|---|---|---|---|---|---|---|
| W1a (lambda 0.5) | 0.5 | rotations and GPTQ Hessian | 0.500 / 2.768 | 33.5% | passed, max logit difference 5.1e-04 | 2688 / 2688 / 1792 / 5376 / 1792 / 6272 |
| W1b (lambda 0.9) | 0.9 | rotations and GPTQ Hessian | 0.100 / 4.182 | 48.3% | passed, max logit difference 5.3e-04 | 2688 / 2688 / 1792 / 5376 / 1792 / 6272 |
| W1c (lambda 0.9, GPTQ only) | 0.9 | GPTQ Hessian only | 0.100 / 4.182 | 48.3% | passed, max logit difference 5.4e-04 | 0 / 0 / 0 / 0 / 0 / 6272 |
