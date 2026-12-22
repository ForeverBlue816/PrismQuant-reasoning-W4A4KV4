# Blind test of the frozen choices (m1)

Primary metric: sum over the units of a track of the mean D+ of the chosen candidate, per sequence; ratio of the means over sequences, 95% interval by paired bootstrap over sequences.


## Track r4: 24 sequences, C0 mean D+ 8.28e-07

| strategy | ||e||^2 / C0 | D0 / C0 | D+ / C0 | choices |
|---|---|---|---|---|
| C0 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | layer 0: c0; layer 9: c0; layer 18: c0 |
| Local | 0.8661 [0.8506, 0.8806] | 0.9864 [0.7593, 1.2870] | 0.8449 [0.7257, 0.9716] | layer 0: f:qa; layer 9: f:all; layer 18: f:all |
| Now | 0.8724 [0.8557, 0.8886] | 0.8507 [0.6218, 1.1061] | 0.9442 [0.8389, 1.0596] | layer 0: f:early; layer 9: f:gfut; layer 18: f:early |
| Local_c | 0.8661 [0.8506, 0.8806] | 0.9864 [0.7593, 1.2870] | 0.8449 [0.7257, 0.9716] | layer 0: f:qa; layer 9: f:all; layer 18: f:all |
| Now_c | 0.8724 [0.8557, 0.8886] | 0.8507 [0.6218, 1.1061] | 0.9442 [0.8389, 1.0596] | layer 0: f:early; layer 9: f:gfut; layer 18: f:early |
| Future | 0.8801 [0.8646, 0.8947] | 0.9434 [0.6548, 1.2858] | 0.9270 [0.8337, 1.0375] | layer 0: f:qa; layer 9: f:late; layer 18: f:qb |
| strongest immediate control |  |  | 0.8840 [0.7643, 1.0232] | layer 0: Local_c; layer 9: Local_c; layer 18: Now_c |
| Shuffle shift 1 |  |  | 0.9866 [0.8752, 1.1007] |  |
| Shuffle shift 5 |  |  | 0.9457 [0.7936, 1.0980] |  |
| Shuffle shift 11 |  |  | 0.9134 [0.8289, 1.0007] |  |

Future / strongest immediate control: 1.0487 [0.9112, 1.1942].

```json
{
 "future_at_least_5pct_below_c0": true,
 "future_at_least_5pct_below_strongest_immediate": false,
 "interval_against_strongest_immediate_below_one": false,
 "future_below_median_shuffle": true,
 "all_rules_choose_the_same": false,
 "selectable": false
}
```


## Track r1: 24 sequences, C0 mean D+ 7.55e-06

| strategy | ||e||^2 / C0 | D0 / C0 | D+ / C0 | choices |
|---|---|---|---|---|
| C0 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | global R1 (gateup@0, gateup@9, gateup@18, qkv@0, qkv@9, qkv@18): c0 |
| Local | 0.9176 [0.9033, 0.9313] | 0.7054 [0.5298, 0.9334] | 0.9116 [0.7805, 1.0841] | global R1 (gateup@0, gateup@9, gateup@18, qkv@0, qkv@9, qkv@18): f:late |
| Now | 0.9076 [0.8940, 0.9207] | 0.6230 [0.4866, 0.8296] | 0.9574 [0.8659, 1.0562] | global R1 (gateup@0, gateup@9, gateup@18, qkv@0, qkv@9, qkv@18): f:all |
| Local_c | 0.9176 [0.9033, 0.9313] | 0.7054 [0.5298, 0.9334] | 0.9116 [0.7805, 1.0841] | global R1 (gateup@0, gateup@9, gateup@18, qkv@0, qkv@9, qkv@18): f:late |
| Now_c | 0.9076 [0.8940, 0.9207] | 0.6230 [0.4866, 0.8296] | 0.9574 [0.8659, 1.0562] | global R1 (gateup@0, gateup@9, gateup@18, qkv@0, qkv@9, qkv@18): f:all |
| Future | 0.9176 [0.9033, 0.9313] | 0.7054 [0.5298, 0.9334] | 0.9116 [0.7805, 1.0841] | global R1 (gateup@0, gateup@9, gateup@18, qkv@0, qkv@9, qkv@18): f:late |
| strongest immediate control |  |  | 0.9116 [0.7805, 1.0841] | global R1 (gateup@0, gateup@9, gateup@18, qkv@0, qkv@9, qkv@18): Local_c |
| Shuffle shift 1 |  |  | 0.9015 [0.8226, 0.9934] |  |
| Shuffle shift 5 |  |  | 0.9574 [0.8659, 1.0562] |  |
| Shuffle shift 11 |  |  | 0.9116 [0.7805, 1.0841] |  |

Future / strongest immediate control: 1.0000 [1.0000, 1.0000].

```json
{
 "future_at_least_5pct_below_c0": true,
 "future_at_least_5pct_below_strongest_immediate": false,
 "interval_against_strongest_immediate_below_one": false,
 "future_below_median_shuffle": false,
 "all_rules_choose_the_same": false,
 "selectable": false
}
```
