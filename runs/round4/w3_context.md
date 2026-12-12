| Split | questions | W1a / C1 correct | W1a / C1 tokens per correct | relative change [95% interval] |
|---|---|---|---|---|
| MATH-500 | 500 | 418 / 415 | 7,042 / 6,443 | +9.3% [-2.7%, +22.9%] |
| MATH excluding W2 | 400 | 335 / 335 | 7,129 / 6,456 | +10.4% [-2.8%, +25.8%] |
| AIME-120 | 120 | 18 / 24 | 110,694 / 81,533 | +35.8% [-13.3%, +124.8%] |

MATH-500, W1a minus C1: +269,676 tokens in total; +226,135 of them (83.9%) in the part of each trace past 12,000 tokens (L = min(L, 12,000) + max(L - 12,000, 0)), +43,541 in the part up to it.

Same 100 questions under W1a: W2 run 79 correct, 17.26 markers per 1,000 tokens (88 traces under 12,000 tokens); W3 run 83 correct, 19.97 (89 traces). Prompt strings identical: True; correctness differs on 12 questions; 0 of 100 outputs are identical.
