# A4 diagnostic: source tokens behind the peaked far attention


## Layer 0

Groups (query x head) with largest outside-window weight >= 0.99: 10,867 (2.82%); their source is position 0 (the BOS token) in 0.

| | B | C | C1 | C2 |
|---|---|---|---|---|
| predicted gap energy in these groups: sum of w^2 x codes changed x scale^2 | 104.752 | 29.495 | 86.423 | 19.554 |
| measured gap after the real A4 (per head, before o_proj) | 105.066 | 29.656 | not run | not run |
| codes changed, all tokens of the sequences (both KV heads) | 172,358 | 164,083 | 161,563 | 171,653 |
| same, weighted by scale^2 | 1535.294 | 1413.606 | 1491.844 | 1574.008 |


Source tokens by their share of B's predicted gap:

| token | id | groups | distinct positions | B | C | C1 | C2 |
|---|---|---|---|---|---|---|---|
| ' is' | 374 | 9156 | 552 | 85.454 | 0.000 | 71.212 | 0.000 |
| ' ' | 220 | 801 | 441 | 12.355 | 24.711 | 12.355 | 18.533 |
| ')' | 8 | 273 | 121 | 2.569 | 0.428 | 0.428 | 0.000 |
| ' the' | 279 | 444 | 154 | 1.815 | 2.420 | 0.605 | 0.605 |
| ' a' | 264 | 130 | 53 | 1.193 | 0.796 | 0.199 | 0.199 |
| '1' | 16 | 32 | 26 | 1.064 | 1.064 | 1.596 | 0.000 |
| '.' | 13 | 25 | 25 | 0.281 | 0.040 | 0.000 | 0.161 |
| '<｜User｜>' | 151644 | 4 | 1 | 0.010 | 0.029 | 0.019 | 0.048 |
| ' are' | 525 | 1 | 1 | 0.010 | 0.002 | 0.005 | 0.005 |
| ',' | 11 | 1 | 1 | 0.000 | 0.005 | 0.004 | 0.004 |


## Layer 9

Groups (query x head) with largest outside-window weight >= 0.99: 0 (0.00%); their source is position 0 (the BOS token) in 0.
