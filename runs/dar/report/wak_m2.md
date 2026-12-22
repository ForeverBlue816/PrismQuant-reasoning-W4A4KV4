# W / A / K attribution (m2, 8 sequences)

Source: `scripts/dar_wak.py --model m2 --passes core --sequences data/dar/m2_attribution8.jsonl --out runs/dar/wak/m2_attr8`. KL(BF16 || pass), mean over the measured positions of a sequence, then over sequences; differences paired by sequence. V is INT4 as in C0 in every pass but `allfloat` and `fp32_plain`.

| pass | KL | KL - C0 [95%] | NLL | NLL - C0 [95%] | top-1 disagreement with BF16 |
|---|---|---|---|---|---|
| W4A4K4 | 0.1130 | 0.0000 [0.0000, 0.0000] | 0.2643 | 0.0000 [0.0000, 0.0000] | 0.0879 |
| C0_repeat | 0.1130 | 0.0000 [0.0000, 0.0000] | 0.2643 | 0.0000 [0.0000, 0.0000] | 0.0879 |
| W4AfK4 | 0.0556 | -0.0574 [-0.0615, -0.0526] | 0.2025 | -0.0618 [-0.0671, -0.0557] | 0.0603 |
| W4A4Kf | 0.1116 | -0.0014 [-0.0033, 8.37e-04] | 0.2615 | -0.0028 [-0.0051, -3.95e-04] | 0.0856 |
| WfA4K4 | 0.0485 | -0.0645 [-0.0705, -0.0578] | 0.1949 | -0.0694 [-0.0773, -0.0613] | 0.0564 |


## KL by position after the prompt (generated-token index)

| positions | W4A4K4 | WfA4K4 | W4AfK4 | W4A4Kf |
|---|---|---|---|---|
| 0-512 | 0.1370 | 0.0651 | 0.0639 | 0.1354 |
| 512-1024 | 0.1306 | 0.0590 | 0.0644 | 0.1274 |
| 1024-2048 | 0.1059 | 0.0443 | 0.0561 | 0.1078 |
| 2048-4096 | 0.1035 | 0.0448 | 0.0513 | 0.1033 |
| 4096-8192 | 0.1143 | 0.0480 | 0.0554 | 0.1117 |
