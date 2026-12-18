# MXFP4 V cache, local replay (development, 32 sequences of 8,192 tokens)

Source: `scripts/mx_local.py --out runs/mx_v/local/development`. Tables: {"MX_RNE": [[0, 0, 0, 0], [0, 0, 0, 0]], "MX_DC": [[1, 1, 1, 1], [1, 1, 1, 1]], "MX_W": [[21, 24, 19, 31], [5, 12, 13, 28]]}. Logical payload per KV head and token: MXFP4 68 bytes, INT4 with FP16 scale and offset 68 bytes.


## Layer 0

### V error (all tokens)

| variant | SSE / V energy | block-mean error / RNE | head-mean error / RNE | error along table-2 Walsh rows / RNE | SSE / INT4 | SSE / MX RNE | codes changed vs RNE | largest block SSE / RNE | blocks over the 1% cap |
|---|---|---|---|---|---|---|---|---|---|
| INT4 | 0.00582 [0.00563, 0.00601] | 0.4410 | 0.4238 | 0.3719 | 1.0000 [1.0000, 1.0000] | 0.4587 [0.4461, 0.4712] |  |  |  |
| MX_RNE | 0.01269 [0.01261, 0.01276] | 1.0000 | 1.0000 | 1.0000 | 2.1800 [2.1222, 2.2417] | 1.0000 [1.0000, 1.0000] | 0.0000 | 1.0000 | 0.0000 |
| MX_DC | 0.01272 [0.01264, 0.01279] | 0.6276 | 0.7086 | 0.9272 | 2.1852 [2.1272, 2.2470] | 1.0023 [1.0023, 1.0024] | 0.0171 | 1.0100 | 0.0000 |
| MX_W | 0.01272 [0.01265, 0.01280] | 1.0337 | 1.2310 | 0.6088 | 2.1858 [2.1277, 2.2477] | 1.0026 [1.0026, 1.0027] | 0.0184 | 1.0100 | 0.0000 |

### By KV head

| variant | KV head | SSE / V energy | linear projected error / INT4 |
|---|---|---|---|
| INT4 | 0.0000 | 0.0041 | 1.0000 |
| INT4 | 1.0000 | 0.0092 | 1.0000 |
| MX_RNE | 0.0000 | 0.0124 | 3.6775 |
| MX_RNE | 1.0000 | 0.0133 | 1.3517 |
| MX_DC | 0.0000 | 0.0124 | 3.6953 |
| MX_DC | 1.0000 | 0.0133 | 1.3555 |
| MX_W | 0.0000 | 0.0124 | 3.6673 |
| MX_W | 1.0000 | 0.0133 | 1.3412 |

### Output error against V* (queries after the prompt, sources outside the 32-token window)

| variant | attention output / INT4 | through o_proj (linear) / INT4 | through real A4 and o_proj / INT4 | linear / MX RNE | real A4 / MX RNE | real-A4 error / energy of the V* output | real A4 / linear |
|---|---|---|---|---|---|---|---|
| INT4 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.4276 [0.4178, 0.4374] | 0.3341 [0.3195, 0.3492] | 4.320e-04 | 1.8723 |
| MX_RNE | 2.8057 [2.7436, 2.8737] | 2.3387 [2.2863, 2.3938] | 2.9935 [2.8633, 3.1301] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0013 | 2.3966 |
| MX_DC | 2.8081 [2.7464, 2.8757] | 2.3499 [2.2969, 2.4053] | 3.0017 [2.8711, 3.1380] | 1.0048 [1.0022, 1.0072] | 1.0027 [1.0008, 1.0044] | 0.0013 | 2.3917 |
| MX_W | 2.8037 [2.7417, 2.8716] | 2.3304 [2.2785, 2.3858] | 2.9893 [2.8615, 3.1240] | 0.9965 [0.9945, 0.9985] | 0.9986 [0.9967, 1.0002] | 0.0013 | 2.4017 |

A4 error of the V* output itself (A4(x*) - x*) through o_proj, relative to the energy of the V* output: 0.0046.


## Layer 9

### V error (all tokens)

| variant | SSE / V energy | block-mean error / RNE | head-mean error / RNE | error along table-2 Walsh rows / RNE | SSE / INT4 | SSE / MX RNE | codes changed vs RNE | largest block SSE / RNE | blocks over the 1% cap |
|---|---|---|---|---|---|---|---|---|---|
| INT4 | 0.00971 [0.00969, 0.00974] | 0.7042 | 0.6952 | 0.7037 | 1.0000 [1.0000, 1.0000] | 0.7056 [0.7040, 0.7071] |  |  |  |
| MX_RNE | 0.01377 [0.01375, 0.01378] | 1.0000 | 1.0000 | 1.0000 | 1.4173 [1.4143, 1.4204] | 1.0000 [1.0000, 1.0000] | 0.0000 | 1.0000 | 0.0000 |
| MX_DC | 0.01380 [0.01379, 0.01381] | 0.6112 | 0.6104 | 1.0153 | 1.4210 [1.4179, 1.4240] | 1.0026 [1.0026, 1.0026] | 0.0180 | 1.0100 | 0.0000 |
| MX_W | 0.01380 [0.01379, 0.01381] | 1.0149 | 1.0147 | 0.6108 | 1.4210 [1.4179, 1.4240] | 1.0026 [1.0026, 1.0026] | 0.0180 | 1.0100 | 0.0000 |

### By KV head

| variant | KV head | SSE / V energy | linear projected error / INT4 |
|---|---|---|---|
| INT4 | 0.0000 | 0.0099 | 1.0000 |
| INT4 | 1.0000 | 0.0096 | 1.0000 |
| MX_RNE | 0.0000 | 0.0137 | 1.5732 |
| MX_RNE | 1.0000 | 0.0138 | 1.7017 |
| MX_DC | 0.0000 | 0.0137 | 1.6096 |
| MX_DC | 1.0000 | 0.0139 | 1.7033 |
| MX_W | 0.0000 | 0.0137 | 1.5663 |
| MX_W | 1.0000 | 0.0139 | 1.7046 |

### Output error against V* (queries after the prompt, sources outside the 32-token window)

| variant | attention output / INT4 | through o_proj (linear) / INT4 | through real A4 and o_proj / INT4 | linear / MX RNE | real A4 / MX RNE | real-A4 error / energy of the V* output | real A4 / linear |
|---|---|---|---|---|---|---|---|
| INT4 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.5977 [0.5895, 0.6047] | 0.7142 [0.7062, 0.7203] | 0.0050 | 10.5972 |
| MX_RNE | 1.6851 [1.6648, 1.7090] | 1.6732 [1.6537, 1.6965] | 1.4002 [1.3882, 1.4161] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0071 | 8.8683 |
| MX_DC | 1.6977 [1.6768, 1.7222] | 1.6824 [1.6624, 1.7062] | 1.4070 [1.3948, 1.4231] | 1.0055 [1.0048, 1.0062] | 1.0049 [1.0043, 1.0054] | 0.0071 | 8.8629 |
| MX_W | 1.6853 [1.6649, 1.7091] | 1.6723 [1.6532, 1.6952] | 1.3991 [1.3873, 1.4145] | 0.9995 [0.9988, 1.0002] | 0.9992 [0.9986, 0.9998] | 0.0071 | 8.8656 |

A4 error of the V* output itself (A4(x*) - x*) through o_proj, relative to the energy of the V* output: 0.0110.


## Layer 18

### V error (all tokens)

| variant | SSE / V energy | block-mean error / RNE | head-mean error / RNE | error along table-2 Walsh rows / RNE | SSE / INT4 | SSE / MX RNE | codes changed vs RNE | largest block SSE / RNE | blocks over the 1% cap |
|---|---|---|---|---|---|---|---|---|---|
| INT4 | 0.00983 [0.00981, 0.00985] | 0.7325 | 0.7301 | 0.7319 | 1.0000 [1.0000, 1.0000] | 0.7331 [0.7315, 0.7345] |  |  |  |
| MX_RNE | 0.01341 [0.01339, 0.01342] | 1.0000 | 1.0000 | 1.0000 | 1.3642 [1.3614, 1.3671] | 1.0000 [1.0000, 1.0000] | 0.0000 | 1.0000 | 0.0000 |
| MX_DC | 0.01344 [0.01343, 0.01345] | 0.6090 | 0.6091 | 1.0144 | 1.3677 [1.3649, 1.3706] | 1.0026 [1.0026, 1.0026] | 0.0175 | 1.0100 | 0.0000 |
| MX_W | 0.01344 [0.01343, 0.01345] | 1.0150 | 1.0157 | 0.6083 | 1.3677 [1.3649, 1.3706] | 1.0026 [1.0026, 1.0026] | 0.0175 | 1.0100 | 0.0000 |

### By KV head

| variant | KV head | SSE / V energy | linear projected error / INT4 |
|---|---|---|---|
| INT4 | 0.0000 | 0.0099 | 1.0000 |
| INT4 | 1.0000 | 0.0098 | 1.0000 |
| MX_RNE | 0.0000 | 0.0134 | 1.3913 |
| MX_RNE | 1.0000 | 0.0134 | 1.6388 |
| MX_DC | 0.0000 | 0.0135 | 1.3950 |
| MX_DC | 1.0000 | 0.0134 | 1.6337 |
| MX_W | 0.0000 | 0.0135 | 1.3950 |
| MX_W | 1.0000 | 0.0134 | 1.6402 |

### Output error against V* (queries after the prompt, sources outside the 32-token window)

| variant | attention output / INT4 | through o_proj (linear) / INT4 | through real A4 and o_proj / INT4 | linear / MX RNE | real A4 / MX RNE | real-A4 error / energy of the V* output | real A4 / linear |
|---|---|---|---|---|---|---|---|
| INT4 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.6570 [0.6502, 0.6626] | 0.7275 [0.7195, 0.7338] | 0.0038 | 17.3946 |
| MX_RNE | 1.5202 [1.5059, 1.5375] | 1.5221 [1.5092, 1.5379] | 1.3745 [1.3628, 1.3898] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0052 | 15.7082 |
| MX_DC | 1.5159 [1.5020, 1.5329] | 1.5214 [1.5085, 1.5375] | 1.3737 [1.3616, 1.3896] | 0.9996 [0.9990, 1.0002] | 0.9994 [0.9987, 1.0001] | 0.0052 | 15.7053 |
| MX_W | 1.5169 [1.5030, 1.5339] | 1.5247 [1.5120, 1.5403] | 1.3719 [1.3601, 1.3873] | 1.0017 [1.0007, 1.0028] | 0.9981 [0.9975, 0.9988] | 0.0052 | 15.6516 |

A4 error of the V* output itself (A4(x*) - x*) through o_proj, relative to the energy of the V* output: 0.0134.


## Layer 27

### V error (all tokens)

| variant | SSE / V energy | block-mean error / RNE | head-mean error / RNE | error along table-2 Walsh rows / RNE | SSE / INT4 | SSE / MX RNE | codes changed vs RNE | largest block SSE / RNE | blocks over the 1% cap |
|---|---|---|---|---|---|---|---|---|---|
| INT4 | 0.00935 [0.00932, 0.00938] | 0.6750 | 0.6534 | 0.6809 | 1.0000 [1.0000, 1.0000] | 0.6819 [0.6801, 0.6836] |  |  |  |
| MX_RNE | 0.01371 [0.01370, 0.01373] | 1.0000 | 1.0000 | 1.0000 | 1.4666 [1.4628, 1.4703] | 1.0000 [1.0000, 1.0000] | 0.0000 | 1.0000 | 0.0000 |
| MX_DC | 0.01375 [0.01373, 0.01376] | 0.6136 | 0.6118 | 1.0153 | 1.4703 [1.4665, 1.4741] | 1.0025 [1.0025, 1.0025] | 0.0177 | 1.0100 | 0.0000 |
| MX_W | 0.01375 [0.01373, 0.01376] | 1.0156 | 1.0138 | 0.6122 | 1.4703 [1.4665, 1.4741] | 1.0025 [1.0025, 1.0025] | 0.0177 | 1.0100 | 0.0000 |

### By KV head

| variant | KV head | SSE / V energy | linear projected error / INT4 |
|---|---|---|---|
| INT4 | 0.0000 | 0.0088 | 1.0000 |
| INT4 | 1.0000 | 0.0099 | 1.0000 |
| MX_RNE | 0.0000 | 0.0137 | 1.9641 |
| MX_RNE | 1.0000 | 0.0137 | 1.4372 |
| MX_DC | 0.0000 | 0.0138 | 1.9243 |
| MX_DC | 1.0000 | 0.0137 | 1.4349 |
| MX_W | 0.0000 | 0.0138 | 1.9996 |
| MX_W | 1.0000 | 0.0137 | 1.4504 |

### Output error against V* (queries after the prompt, sources outside the 32-token window)

| variant | attention output / INT4 | through o_proj (linear) / INT4 | through real A4 and o_proj / INT4 | linear / MX RNE | real A4 / MX RNE | real-A4 error / energy of the V* output | real A4 / linear |
|---|---|---|---|---|---|---|---|
| INT4 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.5260 [0.5115, 0.5396] | 0.6800 [0.6684, 0.6902] | 7.978e-04 | 11.4959 |
| MX_RNE | 1.7323 [1.7057, 1.7619] | 1.9011 [1.8532, 1.9550] | 1.4707 [1.4488, 1.4960] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0012 | 8.8931 |
| MX_DC | 1.7108 [1.6856, 1.7385] | 1.8552 [1.8106, 1.9056] | 1.4641 [1.4424, 1.4889] | 0.9758 [0.9719, 0.9802] | 0.9955 [0.9937, 0.9975] | 0.0012 | 9.0725 |
| MX_W | 1.7352 [1.7089, 1.7645] | 1.9386 [1.8879, 1.9947] | 1.4740 [1.4518, 1.4998] | 1.0197 [1.0155, 1.0242] | 1.0023 [1.0010, 1.0036] | 0.0012 | 8.7411 |

A4 error of the V* output itself (A4(x*) - x*) through o_proj, relative to the energy of the V* output: 0.0018.


## Geometric mean over the four layers (real A4 projected error)

| ratio | geometric mean over layers [95% interval over sequences] |
|---|---|
| MX_RNE / INT4 | 1.7061 [1.6815, 1.7323] |
| MX_DC / INT4 | 1.7072 [1.6826, 1.7334] |
| MX_DC / MX_RNE | 1.0006 [1.0000, 1.0012] |
| MX_W / INT4 | 1.7053 [1.6814, 1.7306] |
| MX_W / MX_RNE | 0.9995 [0.9989, 1.0002] |
