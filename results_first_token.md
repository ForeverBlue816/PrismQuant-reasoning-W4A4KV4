# The first position of a sequence at W4A4KV4 (M2, exploratory)

Question: how much of the damage comes from quantizing position 0, the first token of the sequence? Definition and checks:
`configs/dar/amendment_8.json`. M2 = Qwen3-4B-Thinking-2507 with re-estimated R1 and matched GPTQ (R_all). B, C and D are mixed precision:
position 0 is exempt from A4 at the q/k/v input (B), keeps its K and V in floating point (C), or both (D).

| 16 sequences, complete runtime | KL to BF16, generated tokens | reduction against A [95%] | share of A |
|---|---:|---:|---:|
| A, everything quantized | 0.0909 | - | - |
| B, no A4 at position 0 | 0.0866 | 0.0042 [0.0025, 0.0061] | 4.7% |
| C, float K/V at position 0 | 0.0881 | 0.0028 [0.0013, 0.0044] | 3.1% |
| D, both | 0.0854 | 0.0055 [0.0040, 0.0070] | 6.0% |
| D at position 1 instead (control) | 0.0892 | 0.0016 [0.0001, 0.0033] | 1.8% |
| R_DAR, everything quantized | 0.0840 | 0.0068 [0.0043, 0.0095] | 7.5% |

| 32 development questions, free generation | correct | mean tokens |
|---|---:|---:|
| BF16 | 30 | 8,148 |
| A | 29 | 7,285 |
| B / C / D | 28 / 29 / 29 | 7,451 / 6,527 / 7,093 |
| R_DAR | 29 | 8,782 |

- Position 0 is special: exempting it helps more than exempting position 1 (difference 0.0038 [0.0022, 0.0055]). It explains only 6% of the KL.
- Exempting position 0 gives 80% [56%, 122%] of the KL advantage of R_DAR over R_all. That advantage is mostly protection of one token, and it does not
  reach the closed loop: R_DAR produces the longest responses and the smallest budget area (50.0 against 56.6 for A).
- Decision: no first-token exception as a method. The remaining 94% of the KL sits elsewhere, and accuracy does not change.

Data: `runs/dar/report/first_kl_m2.md`, `runs/dar/report/freegen_m2_dev32.md`, `runs/dar/first4/gen/`.
