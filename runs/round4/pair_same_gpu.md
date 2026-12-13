Both passes in one job on one NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (C0 5.6 min, Haar 7.0 min).

Measured positions: 345,238 on 22 prompts. Historical bin (p_BF16 of the observed next token < 0.5): 49,275 (14.3%). Prospective bin (max p_BF16 < 0.5726): 53,469 (15.5%). In both: 43,805 (88.9% of the historical bin, 81.9% of the prospective bin).

| variant | bin | KL: token-weighted | difference vs C0 [95%] | KL: mean over prompts | prompt-level difference [95%] | prompts lower / 22 | top-1 disagreement | difference vs C0 [95%] |
|---|---|---|---|---|---|---|---|---|
| C0 | all | 0.0404 | - | 0.0405 | - | - | 5.88% | - |
| C0 | historical | 0.1234 | - | 0.1261 | - | - | 30.93% | - |
| C0 | prospective | 0.1242 | - | 0.1271 | - | - | 30.61% | - |
| Haar at R1, R2, R4 | all | 0.0491 | +0.0088 [+0.0074, +0.0101] | 0.0493 | +0.0088 [+0.0074, +0.0102] | 0 | 6.49% | +0.61 pt [+0.49, +0.74] |
| Haar at R1, R2, R4 | historical | 0.1513 | +0.0278 [+0.0255, +0.0304] | 0.1535 | +0.0275 [+0.0251, +0.0300] | 0 | 33.50% | +2.57 pt [+2.02, +3.15] |
| Haar at R1, R2, R4 | prospective | 0.1523 | +0.0281 [+0.0256, +0.0307] | 0.1547 | +0.0276 [+0.0249, +0.0302] | 0 | 33.26% | +2.65 pt [+2.14, +3.14] |

Each pass next to its first run:

| checkpoint | first run: GPU | KL, first run | KL, same-GPU job | difference | mean abs per-position difference | largest prompt-mean difference | BF16 p_max identical positions |
|---|---|---|---|---|---|---|---|
| C0 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 0.0404 | 0.0404 | +0.0000 | 0.0000 | 0.0000 | 100.0% |
| Haar at R1, R2, R4 | NVIDIA RTX A6000 | 0.0488 | 0.0491 | +0.0003 | 0.0365 | 0.0019 | 12.9% |

