# Selection of static rotations on the selection set (m1)

Mean over the positions of a sequence, then over sequences. Future: smallest D+ among the candidates whose mean D0 is at most 1.05 x C0's. Ties: C0, then the pool order.


## Track r4


### layer 0: C0 mean D0 2.21e-06, mean D+ 2.64e-07

| candidate | ||e||^2 / C0 | D0 / C0 | D+ / C0 | D+ / C0 [95% over sequences] | feasible | chosen by |
|---|---|---|---|---|---|---|
| c0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 [1.0000, 1.0000] | True | C0 |
| f:all | 0.8041 | 0.9458 | 1.4665 | 1.4665 [0.5149, 2.3800] | True |  |
| f:early | 0.8194 | 0.8519 | 0.5079 | 0.5079 [0.2474, 0.9954] | True | Now, Now_c |
| f:late | 0.8047 | 1.0726 | 0.8985 | 0.8985 [0.5861, 1.1626] | False |  |
| f:qa | 0.7933 | 0.9159 | 0.5062 | 0.5062 [0.2847, 0.9149] | True | Local, Local_c, Future |
| f:qb | 0.8358 | 2.2219 | 1.0080 | 1.0080 [0.6321, 1.3164] | False |  |
| f:gnow | 0.8625 | 1.0892 | 2.2178 | 2.2178 [0.7846, 3.6181] | False |  |
| f:gfut | 0.8434 | 0.8953 | 0.8237 | 0.8237 [0.4940, 1.1228] | True |  |

Shuffle (errors of another sequence at the position of the same rank): shift 1: f:all (D+ / C0 of the candidates: 1.0000, 0.7376, 0.9541, 1.4829, 3.9542, 3.3490, 3.3625, 1.6337); shift 5: f:late (D+ / C0 of the candidates: 1.0000, 0.4866, 0.7756, 0.4456, 0.9172, 0.5792, 0.5222, 0.5393); shift 11: f:gnow (D+ / C0 of the candidates: 1.0000, 1.6980, 1.0988, 1.3515, 0.9699, 1.0708, 0.9424, 0.9751).


### layer 9: C0 mean D0 9.37e-06, mean D+ 7.46e-07

| candidate | ||e||^2 / C0 | D0 / C0 | D+ / C0 | D+ / C0 [95% over sequences] | feasible | chosen by |
|---|---|---|---|---|---|---|
| c0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 [1.0000, 1.0000] | True | C0 |
| f:all | 0.8904 | 0.8155 | 0.8835 | 0.8835 [0.7346, 1.0867] | True | Local, Local_c |
| f:early | 0.9015 | 0.8714 | 0.8744 | 0.8744 [0.7175, 1.0695] | True |  |
| f:late | 0.8919 | 0.7751 | 0.7859 | 0.7859 [0.5727, 1.0686] | True | Future |
| f:qa | 0.9035 | 1.2104 | 0.8968 | 0.8968 [0.7536, 1.0807] | False |  |
| f:qb | 0.9111 | 1.0346 | 0.7909 | 0.7909 [0.5754, 1.1685] | True |  |
| f:gnow | 0.9163 | 1.3596 | 0.9327 | 0.9327 [0.7225, 1.2624] | False |  |
| f:gfut | 0.9218 | 0.7683 | 1.0451 | 1.0451 [0.8706, 1.2342] | True | Now, Now_c |

Shuffle (errors of another sequence at the position of the same rank): shift 1: c0 (D+ / C0 of the candidates: 1.0000, 1.1408, 0.7311, 0.8300, 0.8655, 0.7784, 0.8245, 0.8628); shift 5: f:qa (D+ / C0 of the candidates: 1.0000, 1.0561, 0.8418, 0.8926, 0.8636, 0.9580, 0.9109, 1.1907); shift 11: f:late (D+ / C0 of the candidates: 1.0000, 0.7573, 0.8261, 0.7107, 1.0136, 0.7678, 0.8862, 0.7501).


### layer 18: C0 mean D0 6.65e-05, mean D+ 3.80e-07

| candidate | ||e||^2 / C0 | D0 / C0 | D+ / C0 | D+ / C0 [95% over sequences] | feasible | chosen by |
|---|---|---|---|---|---|---|
| c0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 [1.0000, 1.0000] | True | C0 |
| f:all | 0.8533 | 0.8789 | 1.0037 | 1.0037 [0.8304, 1.2254] | True | Local, Local_c |
| f:early | 0.8641 | 0.7999 | 0.9859 | 0.9859 [0.7943, 1.2871] | True | Now, Now_c |
| f:late | 0.8642 | 0.8386 | 1.0010 | 1.0010 [0.7966, 1.2619] | True |  |
| f:qa | 0.8699 | 0.9640 | 0.9372 | 0.9372 [0.7448, 1.2421] | True |  |
| f:qb | 0.8745 | 0.9147 | 0.8739 | 0.8739 [0.6687, 1.1608] | True | Future |
| f:gnow | 0.9062 | 0.9681 | 0.9803 | 0.9803 [0.8154, 1.2013] | True |  |
| f:gfut | 0.8832 | 0.9995 | 0.9905 | 0.9905 [0.7890, 1.2818] | True |  |

Shuffle (errors of another sequence at the position of the same rank): shift 1: f:qb (D+ / C0 of the candidates: 1.0000, 0.7799, 0.9382, 0.7715, 0.8656, 0.7217, 0.8933, 0.8798); shift 5: f:all (D+ / C0 of the candidates: 1.0000, 0.7406, 0.8463, 0.9570, 0.8862, 0.9208, 0.9711, 0.7288); shift 11: f:late (D+ / C0 of the candidates: 1.0000, 0.8029, 0.6920, 0.7726, 0.9081, 0.9015, 0.9167, 0.8062).


All rules choose the same rotation in every unit of this track: False.
