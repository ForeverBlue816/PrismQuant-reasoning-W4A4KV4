# DAR-Zero, M1: matched GPTQ, fixed-prefix KL on the selection set (16 sequences, 129667 positions)

KL(BF16 || checkpoint) at the measured positions; mean per sequence, then over sequences. Only R1 differs between
the checkpoints (C0's R2 and R4, the C0 GPTQ recipe redone in each basis).

## full W4A4KV4

| checkpoint | mean KL | vs C0 | vs R_all + GPTQ | sequences lower than R_all |
|---|---|---|---|---|
| C0 (original R1) | 0.04175 | – | – | – |
| R_all + GPTQ | 0.03624 | -13.2% [-14.9%, -11.5%] | – | – |

## activation quantizers off (W4, K4, V4)

| checkpoint | mean KL | vs C0 | vs R_all + GPTQ | sequences lower than R_all |
|---|---|---|---|---|
| C0 (original R1) | 0.01885 | – | – | – |
| R_all + GPTQ | 0.01895 | +0.5% [-1.4%, +2.4%] | – | – |

## Rules

- amendment 6 (exploratory): full W4A4KV4 KL, R_all + GPTQ against C0: -13.2% [-14.9%, -11.5%] -> development questions: **yes**
