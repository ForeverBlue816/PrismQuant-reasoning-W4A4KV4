# Selection of static rotations on the selection set (m1)

Mean over the positions of a sequence, then over sequences. Future: smallest D+ among the candidates whose mean D0 is at most 1.05 x C0's. Ties: C0, then the pool order.


## Track r4: frozen (2026-12-22T09:13:24Z commit d3b10f7); see the report written at that time.


## Track r1


### global R1 (gateup@0, gateup@9, gateup@18, qkv@0, qkv@9, qkv@18): C0 mean D0 3.75e-04, mean D+ 9.32e-06

| candidate | ||e||^2 / C0 | D0 / C0 | D+ / C0 | D+ / C0 [95% over sequences] | feasible | chosen by |
|---|---|---|---|---|---|---|
| c0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 [1.0000, 1.0000] | True | C0 |
| f:all | 0.9058 | 0.8756 | 0.9264 | 0.9264 [0.8442, 1.0192] | True | Now, Now_c |
| f:early | 0.9012 | 0.9932 | 1.0289 | 1.0289 [0.9219, 1.1557] | True |  |
| f:late | 0.8955 | 1.0434 | 0.8461 | 0.8461 [0.7655, 0.9428] | True | Local, Local_c, Future |
| f:qa | 0.9192 | 1.1056 | 1.1128 | 1.1128 [1.0461, 1.1915] | False |  |
| f:qb | 0.9144 | 1.0735 | 1.0110 | 1.0110 [0.8641, 1.2135] | False |  |

Shuffle (errors of another sequence at the position of the same rank): shift 1: f:qb (D+ / C0 of the candidates: 1.0000, 0.9364, 0.8337, 0.9444, 0.9203, 0.8153); shift 5: f:all (D+ / C0 of the candidates: 1.0000, 0.8537, 0.9458, 0.8777, 0.8562, 0.8840); shift 11: f:late (D+ / C0 of the candidates: 1.0000, 0.7647, 0.8053, 0.7557, 0.8447, 0.7925).


All rules choose the same rotation in every unit of this track: False.
