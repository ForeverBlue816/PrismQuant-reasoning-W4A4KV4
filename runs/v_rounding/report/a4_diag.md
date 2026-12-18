# A4 diagnostic: why joint rounding of V loses through the real A4

Source: `scripts/vr_a4_diag.py --out runs/v_rounding/a4_diag`; development sequences dev1, dev6, dev10, dev17 (8,192 tokens each); layers [0, 9]. Q/K, attention weights, the 32-token window, o_proj and the query positions are those of one pass of the C0 model; only V of the layer changes. Reference for every variant: V* (this layer's V not quantized). L = linear, F = requantized on the A4 grid of x*, D = real dynamic A4. All sums are over measured queries; ratios are ratios of sums.


## Layer 0

### Reproduction

Denominators (A) are raw sums of squared projected error.

| prompt | A linear SSE | A real-A4 SSE | B/A linear | B/A real A4 | C/A linear | C/A real A4 | local replay B/A linear | local replay B/A real A4 | rel. diff of A real-A4 SSE |
|---|---|---|---|---|---|---|---|---|---|
| dev1 | 1339.4616 | 1855.1948 | 0.9529 | 1.1991 | 1.0354 | 1.1508 | 0.9529 | 1.1991 | 0.0000 |
| dev6 | 740.7194 | 2026.7259 | 0.9821 | 1.1005 | 1.0096 | 1.0390 | 0.9821 | 1.1005 | 2.220e-16 |
| dev10 | 786.6173 | 1857.8006 | 0.9705 | 1.0972 | 1.0221 | 1.0641 | 0.9705 | 1.0972 | 0.0000 |
| dev17 | 798.1700 | 1751.1188 | 0.9772 | 1.1359 | 1.0082 | 1.0536 | 0.9772 | 1.1359 | 2.220e-16 |
| all | 3664.9683 | 7490.8401 | 0.9679 | 1.1324 | 1.0214 | 1.0763 |  |  |  |

### Three stages per variant

| variant | linear L | fixed grid F | real A4 D | F/L | D/F | D/L | runtime output through A4 | runtime / D |
|---|---|---|---|---|---|---|---|---|
| A | 3664.9683 | 6731.8746 | 7490.8401 | 1.8368 | 1.1127 | 2.0439 | 7490.8463 | 1.0000 |
| B | 3547.2241 | 7684.1688 | 8482.3496 | 2.1662 | 1.1039 | 2.3913 | 8482.3590 | 1.0000 |
| C | 3743.3452 | 7276.3599 | 8062.5089 | 1.9438 | 1.1080 | 2.1538 | 8062.5712 | 1.0000 |

### B - A, split of the real-A4 squared error

Columns after the raw amounts are shares of A's real-A4 SSE (the denominator). total = linear + fixed-grid increment + dynamic increment; fixed-grid increment = grid sq + grid cross; dynamic increment = regrid sq + regrid cross.

| prompt | A real-A4 SSE | B-A raw | total | linear | fixed-grid increment | dynamic increment | grid sq | grid cross | regrid sq | regrid cross |
|---|---|---|---|---|---|---|---|---|---|---|
| dev1 | 1855.1948 | 369.3092 | 0.1991 | -0.0340 | 0.2266 | 0.0065 | 0.0088 | 0.2178 | 0.0176 | -0.0111 |
| dev6 | 2026.7259 | 203.7136 | 0.1005 | -0.0065 | 0.1065 | 5.465e-04 | 0.0081 | 0.0984 | -6.602e-05 | 6.125e-04 |
| dev10 | 1857.8006 | 180.5238 | 0.0972 | -0.0125 | 0.0993 | 0.0103 | -0.0033 | 0.1026 | -0.0023 | 0.0126 |
| dev17 | 1751.1188 | 237.9629 | 0.1359 | -0.0104 | 0.1424 | 0.0039 | 0.0074 | 0.1350 | -0.0075 | 0.0114 |
| all | 7490.8401 | 991.5095 | 0.1324 | -0.0157 | 0.1428 | 0.0052 | 0.0053 | 0.1376 | 0.0020 | 0.0032 |

### C - A, split of the real-A4 squared error

Columns after the raw amounts are shares of A's real-A4 SSE (the denominator). total = linear + fixed-grid increment + dynamic increment; fixed-grid increment = grid sq + grid cross; dynamic increment = regrid sq + regrid cross.

| prompt | A real-A4 SSE | C-A raw | total | linear | fixed-grid increment | dynamic increment | grid sq | grid cross | regrid sq | regrid cross |
|---|---|---|---|---|---|---|---|---|---|---|
| dev1 | 1855.1948 | 279.8552 | 0.1508 | 0.0255 | 0.1229 | 0.0024 | 0.0138 | 0.1091 | 0.0072 | -0.0048 |
| dev6 | 2026.7259 | 78.9437 | 0.0390 | 0.0035 | 0.0313 | 0.0041 | 0.0106 | 0.0207 | 0.0173 | -0.0132 |
| dev10 | 1857.8006 | 119.0637 | 0.0641 | 0.0093 | 0.0497 | 0.0050 | 0.0043 | 0.0454 | 0.0020 | 0.0030 |
| dev17 | 1751.1188 | 93.8062 | 0.0536 | 0.0037 | 0.0469 | 0.0029 | 0.0056 | 0.0413 | 0.0053 | -0.0023 |
| all | 7490.8401 | 571.6688 | 0.0763 | 0.0105 | 0.0622 | 0.0036 | 0.0087 | 0.0536 | 0.0082 | -0.0046 |

### From the fixed grid to the dynamic grid: offset and scale released one at a time

| variant | fixed grid F | offset only - F | scale only - F | interaction | D - F |
|---|---|---|---|---|---|
| A | 6731.8746 | 1160.7899 | 674.6850 | -1076.5094 | 758.9655 |
| B | 7684.1688 | 1205.0278 | 645.2535 | -1052.1005 | 798.1808 |
| C | 7276.3599 | 1164.1815 | 683.4087 | -1061.4412 | 786.1490 |
| (B - A) / A real-A4 SSE | 0.1271 | 0.0059 | -0.0039 | 0.0033 | 0.0052 |
| (C - A) / A real-A4 SSE | 0.0727 | 4.528e-04 | 0.0012 | 0.0020 | 0.0036 |

### Rates (share of elements, or of query x head groups)

| variant | codes crossed on the fixed grid | elements outside the fixed grid | codes changed, real A4 | offset changed | scale changed | arg-min channel changed | arg-max channel changed | groups with zero error after A4 | runtime output: elements differing after A4 |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.0331 | 0.0079 | 0.0380 | 0.4581 | 0.4533 | 0.0229 | 0.0283 | 0.4773 | 2.144e-04 |
| B | 0.0371 | 0.0076 | 0.0424 | 0.4624 | 0.4561 | 0.0245 | 0.0281 | 0.4180 | 2.735e-04 |
| C | 0.0338 | 0.0079 | 0.0390 | 0.4598 | 0.4539 | 0.0230 | 0.0288 | 0.4613 | 2.142e-04 |

### Queries: where the excess sits

Shares of A's real-A4 SSE unless stated.

| difference | queries | share of queries with positive excess | sum of positive excess | sum of negative excess | signed net | top 1% of queries: share of all positive excess | top 1%: amount | top 1%: linear | top 1%: fixed-grid increment | top 1%: dynamic increment |
|---|---|---|---|---|---|---|---|---|---|---|
| B - A | 3.216e+04 | 0.7822 | 0.1493 | -0.0170 | 0.1324 | 0.0467 | 0.0070 | -1.273e-04 | 0.0060 | 0.0011 |
| C - A | 3.216e+04 | 0.6024 | 0.1051 | -0.0288 | 0.0763 | 0.0609 | 0.0064 | 6.642e-04 | 0.0047 | 0.0010 |

### Per head, before o_proj (squared error of the o_proj input, summed over queries)

| head | mean largest outside-window weight | A linear | A F/L | A D/L | B linear | B F/L | B D/L | C linear | C F/L | C D/L | B/A after A4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| head 0 (KV 0) | 0.4414 | 436.4763 | 0.7442 | 0.7505 | 440.0378 | 1.1036 | 1.1129 | 433.5375 | 0.7472 | 0.7556 | 1.4949 |
| head 1 (KV 0) | 0.4450 | 249.0405 | 0.1760 | 0.1828 | 252.3431 | 0.6777 | 0.6854 | 249.0528 | 0.1930 | 0.2009 | 3.8002 |
| head 2 (KV 0) | 0.0152 | 4.7175 | 22.4433 | 28.5813 | 4.8725 | 22.0732 | 28.4006 | 4.8327 | 22.1041 | 28.3374 | 1.0263 |
| head 3 (KV 0) | 0.0749 | 39.3282 | 0.6812 | 0.6969 | 39.7795 | 1.0845 | 1.1055 | 39.3014 | 0.7030 | 0.7234 | 1.6046 |
| head 4 (KV 0) | 0.0285 | 71.6409 | 5.0872 | 5.5746 | 69.8119 | 5.1633 | 5.6662 | 71.9363 | 5.1031 | 5.5931 | 0.9905 |
| head 5 (KV 0) | 0.0202 | 6.3115 | 18.4011 | 22.7490 | 6.3921 | 18.2875 | 23.0424 | 6.3282 | 18.3796 | 22.9734 | 1.0258 |
| head 6 (KV 1) | 2.541e-04 | 0.2441 | 1.5583 | 1.4092 | 0.2460 | 1.6881 | 1.5575 | 0.2470 | 1.7073 | 1.5675 | 1.1141 |
| head 7 (KV 1) | 0.1807 | 106.0046 | 4.3612 | 4.7272 | 108.5904 | 4.2429 | 4.6473 | 113.7634 | 4.1277 | 4.5242 | 1.0071 |
| head 8 (KV 1) | 5.070e-12 | 5.107e-16 | 0.0000 | 0.0000 | 5.134e-16 | 0.0000 | 0.0000 | 5.123e-16 | 0.0000 | 0.0000 | n/a |
| head 9 (KV 1) | 0.0581 | 100.1468 | 6.5322 | 7.0596 | 101.0000 | 6.4907 | 7.0000 | 101.5294 | 6.4694 | 6.9831 | 1.0000 |
| head 10 (KV 1) | 0.1202 | 377.9914 | 0.0291 | 0.0305 | 378.7480 | 0.2409 | 0.2422 | 384.0022 | 0.4365 | 0.4378 | 7.9557 |
| head 11 (KV 1) | 0.0028 | 0.3523 | 97.9699 | 143.5706 | 0.3578 | 97.4470 | 143.1834 | 0.3600 | 96.5033 | 142.4772 | 1.0129 |

### By the largest attention weight on one source outside the window (query x head groups)

| largest outside weight | share of groups | A linear | A F/L | A D/L | B linear | B F/L | B D/L | C linear | C F/L | C D/L | B/A after A4 | A: groups with zero error after A4 | B: same | share of the head-level B - A excess |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [0, 0.1) | 0.8085 | 133.8858 | 8.2564 | 9.5352 | 133.0099 | 8.3355 | 9.6523 | 135.5660 | 8.2329 | 9.5150 | 1.0057 | 0.5183 | 0.5170 | 0.0183 |
| [0.1, 0.3) | 0.0482 | 184.8866 | 2.2511 | 2.3334 | 185.9982 | 2.4496 | 2.5377 | 184.9057 | 2.2857 | 2.3729 | 1.0941 | 0.0396 | 0.0000 | 0.1031 |
| [0.3, 0.5) | 0.0443 | 234.3653 | 1.1383 | 1.1695 | 236.2631 | 1.4112 | 1.4553 | 236.3902 | 1.2094 | 1.2509 | 1.2544 | 0.1140 | 0.0000 | 0.1770 |
| [0.5, 0.7) | 0.0356 | 243.7403 | 1.1166 | 1.1542 | 246.6995 | 1.3502 | 1.3965 | 248.5904 | 1.2329 | 1.2880 | 1.2246 | 0.2123 | 3.636e-04 | 0.1604 |
| [0.7, 0.9) | 0.0191 | 184.4081 | 0.3537 | 0.3616 | 185.6016 | 0.6474 | 0.6566 | 185.7746 | 0.5531 | 0.5614 | 1.8275 | 0.4376 | 2.718e-04 | 0.1400 |
| [0.9, 0.99) | 0.0161 | 176.1063 | 0.0999 | 0.1007 | 177.3397 | 0.4032 | 0.4048 | 177.6270 | 0.3094 | 0.3103 | 4.0486 | 0.5822 | 1.606e-04 | 0.1372 |
| [0.99, 1) | 0.0282 | 234.8616 | 0.0041 | 0.0041 | 237.2671 | 0.4425 | 0.4425 | 236.0368 | 0.1280 | 0.1281 | 110.1056 | 0.9240 | 2.761e-04 | 0.2641 |

### The difference from nearest rounding, before and after A4

gap = x_j - x_A (the codes that the variant changes, weighted by attention). Projected squared error of the gap before A4, after the fixed grid and after the real A4; j's real-A4 SSE minus A's = gap after A4 + cross term with A's error after A4.

| variant | gap, linear | gap, fixed grid | gap, real A4 | fixed / linear | real A4 / linear | cross term with A | j - A (raw) | gap after A4 / A real-A4 SSE | cross / A real-A4 SSE | share of query x head groups whose gap passes A4 unchanged |
|---|---|---|---|---|---|---|---|---|---|---|
| B | 1267.9500 | 2509.5974 | 3237.4221 | 1.9793 | 2.5533 | -2245.9125 | 991.5095 | 0.4322 | -0.2998 | 0.3909 |
| C | 772.6593 | 1983.5934 | 2643.5095 | 2.5672 | 3.4213 | -2071.8408 | 571.6688 | 0.3529 | -0.2766 | 0.3949 |

By the largest outside-window attention weight, per head before o_proj:

| largest outside weight | B gap linear | B gap after A4 / linear | B cross / linear | B groups unchanged by A4 | C gap linear | C gap after A4 / linear | C cross / linear | C groups unchanged by A4 | B gap / C gap (linear) |
|---|---|---|---|---|---|---|---|---|---|
| [0, 0.1) | 34.9176 | 13.4163 | -13.2096 | 0.4426 | 35.4063 | 12.9691 | -12.5939 | 0.4443 | 0.9862 |
| [0.1, 0.3) | 80.8598 | 1.9697 | -1.4675 | 0.0012 | 18.2003 | 3.7960 | -3.3915 | 0.0074 | 4.4428 |
| [0.3, 0.5) | 100.5461 | 1.3707 | -0.6771 | 0.0110 | 26.9608 | 1.8361 | -1.0347 | 0.0161 | 3.7293 |
| [0.5, 0.7) | 82.8838 | 1.1760 | -0.4136 | 0.0710 | 47.6877 | 1.3452 | -0.5305 | 0.0796 | 1.7381 |
| [0.7, 0.9) | 66.8427 | 1.0930 | -0.2675 | 0.1919 | 39.3266 | 1.0756 | -0.1194 | 0.2147 | 1.6997 |
| [0.9, 0.99) | 62.3099 | 1.0257 | -0.1581 | 0.3404 | 39.5599 | 1.0144 | -0.0693 | 0.3777 | 1.5751 |
| [0.99, 1) | 104.9718 | 1.0009 | -0.0097 | 0.7383 | 29.6278 | 1.0010 | -0.0129 | 0.7655 | 3.5430 |

### Head-mean part and the rest of the pre-projection error, each projected alone (they do not add: cross term left out)

| variant | linear mean | linear rest | fixed mean | fixed rest | real A4 mean | real A4 rest |
|---|---|---|---|---|---|---|
| A | 26.3923 | 3619.8850 | 60.3483 | 6676.5704 | 62.7793 | 7429.7216 |
| B | 0.0636 | 3547.6655 | 75.0884 | 7555.5828 | 77.5621 | 8344.5121 |
| C | 28.2020 | 3685.3704 | 59.3599 | 7221.3071 | 61.1058 | 8002.3846 |

### Path checks

| prompt | o_proj inputs compared (elements) | differing from A4(runtime output of A) | dynamic replica mismatches | max |runtime output - (star + delta)| | max |runtime V* output - star| | elements where A4(runtime V*) != A4(star) |
|---|---|---|---|---|---|---|
| dev1 | 1.258e+07 | 0.0000 | 0.0000 | 1.341e-06 | 0.0000 | 0.0000 |
| dev6 | 1.258e+07 | 0.0000 | 0.0000 | 1.021e-06 | 0.0000 | 0.0000 |
| dev10 | 1.258e+07 | 0.0000 | 0.0000 | 8.196e-07 | 0.0000 | 0.0000 |
| dev17 | 1.258e+07 | 0.0000 | 0.0000 | 1.103e-06 | 0.0000 | 0.0000 |


## Layer 9

### Reproduction

Denominators (A) are raw sums of squared projected error.

| prompt | A linear SSE | A real-A4 SSE | B/A linear | B/A real A4 | C/A linear | C/A real A4 | local replay B/A linear | local replay B/A real A4 | rel. diff of A real-A4 SSE |
|---|---|---|---|---|---|---|---|---|---|
| dev1 | 1218.3306 | 1.356e+04 | 0.9909 | 0.9964 | 0.9963 | 0.9948 | 0.9909 | 0.9964 | 2.220e-16 |
| dev6 | 1353.5067 | 1.397e+04 | 0.9918 | 0.9995 | 0.9968 | 0.9961 | 0.9918 | 0.9995 | 2.220e-16 |
| dev10 | 1414.5233 | 1.447e+04 | 0.9953 | 1.0023 | 0.9987 | 1.0017 | 0.9953 | 1.0023 | 0.0000 |
| dev17 | 1409.6382 | 1.451e+04 | 0.9933 | 1.0012 | 0.9969 | 0.9945 | 0.9933 | 1.0012 | 1.110e-16 |
| all | 5395.9988 | 5.651e+04 | 0.9929 | 0.9999 | 0.9972 | 0.9968 |  |  |  |

### Three stages per variant

| variant | linear L | fixed grid F | real A4 D | F/L | D/F | D/L | runtime output through A4 | runtime / D |
|---|---|---|---|---|---|---|---|---|
| A | 5395.9988 | 4.890e+04 | 5.651e+04 | 9.0617 | 1.1557 | 10.4723 | 5.651e+04 | 1.0000 |
| B | 5357.7177 | 4.883e+04 | 5.650e+04 | 9.1138 | 1.1572 | 10.5462 | 5.650e+04 | 1.0000 |
| C | 5381.0003 | 4.884e+04 | 5.633e+04 | 9.0765 | 1.1533 | 10.4679 | 5.633e+04 | 1.0000 |

### B - A, split of the real-A4 squared error

Columns after the raw amounts are shares of A's real-A4 SSE (the denominator). total = linear + fixed-grid increment + dynamic increment; fixed-grid increment = grid sq + grid cross; dynamic increment = regrid sq + regrid cross.

| prompt | A real-A4 SSE | B-A raw | total | linear | fixed-grid increment | dynamic increment | grid sq | grid cross | regrid sq | regrid cross |
|---|---|---|---|---|---|---|---|---|---|---|
| dev1 | 1.356e+04 | -49.3967 | -0.0036 | -8.222e-04 | -4.102e-05 | -0.0028 | -3.227e-04 | 2.817e-04 | -0.0093 | 0.0065 |
| dev6 | 1.397e+04 | -7.0655 | -5.058e-04 | -7.905e-04 | 2.487e-04 | 3.607e-05 | -3.334e-05 | 2.820e-04 | -0.0019 | 0.0019 |
| dev10 | 1.447e+04 | 33.3584 | 0.0023 | -4.609e-04 | -7.972e-05 | 0.0028 | -7.806e-04 | 7.009e-04 | -8.964e-04 | 0.0037 |
| dev17 | 1.451e+04 | 18.0605 | 0.0012 | -6.493e-04 | -0.0022 | 0.0041 | -0.0024 | 2.250e-04 | -0.0025 | 0.0065 |
| all | 5.651e+04 | -5.0434 | -8.925e-05 | -6.774e-04 | -5.257e-04 | 0.0011 | -9.003e-04 | 3.745e-04 | -0.0036 | 0.0047 |

### C - A, split of the real-A4 squared error

Columns after the raw amounts are shares of A's real-A4 SSE (the denominator). total = linear + fixed-grid increment + dynamic increment; fixed-grid increment = grid sq + grid cross; dynamic increment = regrid sq + regrid cross.

| prompt | A real-A4 SSE | C-A raw | total | linear | fixed-grid increment | dynamic increment | grid sq | grid cross | regrid sq | regrid cross |
|---|---|---|---|---|---|---|---|---|---|---|
| dev1 | 1.356e+04 | -69.8423 | -0.0052 | -3.332e-04 | -0.0018 | -0.0031 | -0.0015 | -2.942e-04 | -0.0079 | 0.0048 |
| dev6 | 1.397e+04 | -54.9870 | -0.0039 | -3.074e-04 | 1.584e-04 | -0.0038 | 1.959e-04 | -3.745e-05 | -0.0016 | -0.0022 |
| dev10 | 1.447e+04 | 24.2295 | 0.0017 | -1.266e-04 | 0.0025 | -7.003e-04 | 0.0021 | 4.060e-04 | -9.526e-04 | 2.523e-04 |
| dev17 | 1.451e+04 | -80.3534 | -0.0055 | -3.001e-04 | -0.0038 | -0.0014 | -0.0043 | 4.430e-04 | -0.0042 | 0.0028 |
| all | 5.651e+04 | -180.9532 | -0.0032 | -2.654e-04 | -7.294e-04 | -0.0022 | -8.673e-04 | 1.379e-04 | -0.0036 | 0.0014 |

### From the fixed grid to the dynamic grid: offset and scale released one at a time

| variant | fixed grid F | offset only - F | scale only - F | interaction | D - F |
|---|---|---|---|---|---|
| A | 4.890e+04 | 1.222e+04 | 7466.6278 | -1.208e+04 | 7611.5218 |
| B | 4.883e+04 | 1.240e+04 | 7438.6885 | -1.217e+04 | 7674.4674 |
| C | 4.884e+04 | 1.206e+04 | 7328.5697 | -1.191e+04 | 7486.7824 |
| (B - A) / A real-A4 SSE | -0.0012 | 0.0032 | -4.944e-04 | -0.0016 | 0.0011 |
| (C - A) / A real-A4 SSE | -9.948e-04 | -0.0028 | -0.0024 | 0.0030 | -0.0022 |

### Rates (share of elements, or of query x head groups)

| variant | codes crossed on the fixed grid | elements outside the fixed grid | codes changed, real A4 | offset changed | scale changed | arg-min channel changed | arg-max channel changed | groups with zero error after A4 | runtime output: elements differing after A4 |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.0488 | 0.0084 | 0.0593 | 0.9120 | 0.8817 | 0.0298 | 0.0299 | 0.0178 | 7.404e-04 |
| B | 0.0486 | 0.0084 | 0.0591 | 0.9123 | 0.8816 | 0.0299 | 0.0294 | 0.0178 | 7.281e-04 |
| C | 0.0485 | 0.0084 | 0.0589 | 0.9108 | 0.8812 | 0.0297 | 0.0294 | 0.0179 | 6.899e-04 |

### Queries: where the excess sits

Shares of A's real-A4 SSE unless stated.

| difference | queries | share of queries with positive excess | sum of positive excess | sum of negative excess | signed net | top 1% of queries: share of all positive excess | top 1%: amount | top 1%: linear | top 1%: fixed-grid increment | top 1%: dynamic increment |
|---|---|---|---|---|---|---|---|---|---|---|
| B - A | 3.216e+04 | 0.4922 | 0.0372 | -0.0373 | -8.925e-05 | 0.0962 | 0.0036 | 1.933e-05 | 0.0012 | 0.0023 |
| C - A | 3.216e+04 | 0.4861 | 0.0369 | -0.0401 | -0.0032 | 0.0966 | 0.0036 | 6.062e-05 | 0.0012 | 0.0023 |

### Per head, before o_proj (squared error of the o_proj input, summed over queries)

| head | mean largest outside-window weight | A linear | A F/L | A D/L | B linear | B F/L | B D/L | C linear | C F/L | C D/L | B/A after A4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| head 0 (KV 0) | 0.0414 | 44.1493 | 15.1381 | 18.0395 | 44.4371 | 15.1316 | 18.0472 | 44.3834 | 15.0818 | 17.9704 | 1.0069 |
| head 1 (KV 0) | 0.0762 | 61.1054 | 9.7932 | 11.6293 | 61.4901 | 9.7365 | 11.5779 | 61.4950 | 9.7472 | 11.5606 | 1.0018 |
| head 2 (KV 0) | 0.0555 | 43.0775 | 13.7602 | 16.8248 | 43.2862 | 13.7734 | 16.8216 | 43.3398 | 13.7192 | 16.7216 | 1.0047 |
| head 3 (KV 0) | 0.0585 | 127.6813 | 8.8226 | 10.1161 | 127.8974 | 8.8359 | 10.1210 | 128.6264 | 8.7945 | 10.1156 | 1.0022 |
| head 4 (KV 0) | 0.0493 | 34.9167 | 13.5153 | 16.4130 | 35.1118 | 13.4727 | 16.4221 | 35.0978 | 13.4945 | 16.2954 | 1.0061 |
| head 5 (KV 0) | 0.0690 | 47.2117 | 12.2240 | 14.8153 | 47.6306 | 12.1907 | 14.7769 | 47.5782 | 12.1399 | 14.7704 | 1.0063 |
| head 6 (KV 1) | 0.0565 | 87.6970 | 9.7985 | 11.3974 | 87.2386 | 9.8409 | 11.5008 | 87.2808 | 9.8566 | 11.4070 | 1.0038 |
| head 7 (KV 1) | 0.1403 | 673.9562 | 5.5415 | 6.0182 | 677.5080 | 5.5367 | 6.0124 | 677.8434 | 5.5262 | 5.9853 | 1.0043 |
| head 8 (KV 1) | 0.1089 | 433.2024 | 6.4544 | 7.1054 | 434.7985 | 6.4337 | 7.0926 | 434.7930 | 6.4319 | 7.0599 | 1.0019 |
| head 9 (KV 1) | 0.0694 | 73.9309 | 11.5154 | 13.7003 | 72.6206 | 11.5913 | 13.7949 | 72.3583 | 11.6585 | 13.8428 | 0.9891 |
| head 10 (KV 1) | 0.0809 | 89.1206 | 11.2218 | 13.3125 | 87.2375 | 11.3304 | 13.3926 | 86.7820 | 11.3901 | 13.4411 | 0.9848 |
| head 11 (KV 1) | 0.0850 | 61.6804 | 11.3680 | 13.8668 | 57.9443 | 11.7741 | 14.4194 | 57.3388 | 11.8948 | 14.5615 | 0.9769 |

### By the largest attention weight on one source outside the window (query x head groups)

| largest outside weight | share of groups | A linear | A F/L | A D/L | B linear | B F/L | B D/L | C linear | C F/L | C D/L | B/A after A4 | A: groups with zero error after A4 | B: same | share of the head-level B - A excess |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [0, 0.1) | 0.7447 | 462.2070 | 13.7651 | 16.4967 | 463.2670 | 13.7411 | 16.4932 | 463.9422 | 13.7258 | 16.4050 | 1.0021 | 0.0238 | 0.0239 | -15.9123 |
| [0.1, 0.3) | 0.2368 | 837.8985 | 6.7383 | 7.5459 | 833.5952 | 6.7493 | 7.5492 | 832.8777 | 6.7455 | 7.5436 | 0.9953 | 3.284e-05 | 5.473e-05 | 29.7400 |
| [0.3, 0.5) | 0.0167 | 330.9500 | 4.4290 | 4.6187 | 332.4202 | 4.4266 | 4.6210 | 332.2557 | 4.4232 | 4.6019 | 1.0049 | 0.0000 | 0.0000 | -7.5631 |
| [0.5, 0.7) | 0.0016 | 115.5194 | 3.6512 | 3.6892 | 116.5880 | 3.6489 | 3.6970 | 116.4816 | 3.6342 | 3.6773 | 1.0114 | 0.0000 | 0.0000 | -4.8627 |
| [0.7, 0.9) | 2.384e-04 | 31.1547 | 2.6289 | 2.6284 | 31.3304 | 2.6063 | 2.6264 | 31.3597 | 2.6632 | 2.6500 | 1.0049 | 0.0000 | 0.0000 | -0.4018 |
| [0.9, 0.99) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | n/a | -0.0000 |
| [0.99, 1) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | n/a | -0.0000 |

### The difference from nearest rounding, before and after A4

gap = x_j - x_A (the codes that the variant changes, weighted by attention). Projected squared error of the gap before A4, after the fixed grid and after the real A4; j's real-A4 SSE minus A's = gap after A4 + cross term with A's error after A4.

| variant | gap, linear | gap, fixed grid | gap, real A4 | fixed / linear | real A4 / linear | cross term with A | j - A (raw) | gap after A4 / A real-A4 SSE | cross / A real-A4 SSE | share of query x head groups whose gap passes A4 unchanged |
|---|---|---|---|---|---|---|---|---|---|---|
| B | 1312.2259 | 1.391e+04 | 1.993e+04 | 10.5979 | 15.1912 | -1.994e+04 | -5.0434 | 0.3528 | -0.3529 | 0.0000 |
| C | 1368.5686 | 1.451e+04 | 2.069e+04 | 10.6058 | 15.1211 | -2.088e+04 | -180.9532 | 0.3662 | -0.3694 | 0.0000 |

By the largest outside-window attention weight, per head before o_proj:

| largest outside weight | B gap linear | B gap after A4 / linear | B cross / linear | B groups unchanged by A4 | C gap linear | C gap after A4 / linear | C cross / linear | C groups unchanged by A4 | B gap / C gap (linear) |
|---|---|---|---|---|---|---|---|---|---|
| [0, 0.1) | 111.7128 | 28.3294 | -28.1873 | 0.0000 | 116.8325 | 28.0881 | -28.2073 | 0.0000 | 0.9562 |
| [0.1, 0.3) | 200.6207 | 9.4904 | -9.6383 | 0.0000 | 217.2515 | 9.1399 | -9.3229 | 0.0000 | 0.9234 |
| [0.3, 0.5) | 79.7290 | 3.5524 | -3.4577 | 0.0000 | 85.4303 | 3.4406 | -3.4352 | 0.0000 | 0.9333 |
| [0.5, 0.7) | 29.1403 | 1.9645 | -1.7979 | 0.0000 | 26.6496 | 2.0535 | -1.9724 | 0.0000 | 1.0935 |
| [0.7, 0.9) | 7.7540 | 1.3973 | -1.3456 | 0.0000 | 7.1959 | 1.3843 | -1.2154 | 0.0000 | 1.0776 |
| [0.9, 0.99) | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 |
| [0.99, 1) | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 |

### Head-mean part and the rest of the pre-projection error, each projected alone (they do not add: cross term left out)

| variant | linear mean | linear rest | fixed mean | fixed rest | real A4 mean | real A4 rest |
|---|---|---|---|---|---|---|
| A | 61.4019 | 5333.3567 | 565.6573 | 4.833e+04 | 643.5459 | 5.586e+04 |
| B | 0.4588 | 5357.2890 | 505.3840 | 4.832e+04 | 582.4175 | 5.592e+04 |
| C | 61.3806 | 5319.4729 | 565.2841 | 4.828e+04 | 641.1784 | 5.569e+04 |

### Path checks

| prompt | o_proj inputs compared (elements) | differing from A4(runtime output of A) | dynamic replica mismatches | max |runtime output - (star + delta)| | max |runtime V* output - star| | elements where A4(runtime V*) != A4(star) |
|---|---|---|---|---|---|---|
| dev1 | 1.258e+07 | 0.0000 | 0.0000 | 4.172e-06 | 0.0000 | 0.0000 |
| dev6 | 1.258e+07 | 0.0000 | 0.0000 | 5.215e-06 | 0.0000 | 0.0000 |
| dev10 | 1.258e+07 | 0.0000 | 0.0000 | 5.007e-06 | 0.0000 | 0.0000 |
| dev17 | 1.258e+07 | 0.0000 | 0.0000 | 5.186e-06 | 0.0000 | 0.0000 |
