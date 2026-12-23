# DAR-Zero, M2: matched GPTQ, fixed-prefix KL on the selection set (16 sequences, 108811 positions)

KL(BF16 || checkpoint) at the measured positions; mean per sequence, then over sequences. Only R1 differs between
the checkpoints (C0's R2 and R4, the C0 GPTQ recipe redone in each basis).

## full W4A4KV4

| checkpoint | mean KL | vs C0 | vs R_all + GPTQ | sequences lower than R_all |
|---|---|---|---|---|
| C0 (original R1) | 0.11059 | – | – | – |
| R_all + GPTQ | 0.08987 | -18.7% [-20.3%, -17.0%] | – | – |
| R_DAR + GPTQ | 0.08403 | -24.0% [-25.9%, -21.8%] | -6.5% [-8.7%, -4.0%] | 14 / 16 |

## activation quantizers off (W4, K4, V4)

| checkpoint | mean KL | vs C0 | vs R_all + GPTQ | sequences lower than R_all |
|---|---|---|---|---|
| C0 (original R1) | 0.05360 | – | – | – |
| R_all + GPTQ | 0.05239 | -2.2% [-4.9%, +0.8%] | – | – |
| R_DAR + GPTQ | 0.04980 | -7.1% [-9.6%, -4.6%] | -5.0% [-8.2%, -1.7%] | 13 / 16 |

## Rules

- amendment 4: full W4A4KV4 KL, R_DAR + GPTQ against R_all + GPTQ: -6.5% [-8.7%, -4.0%] -> free generation by this gate: **no**
