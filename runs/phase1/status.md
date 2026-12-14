Status at 2026-12-14 05:47 UTC. GPU time is the elapsed time of all jobs of the run, one GPU per job, including jobs that were preempted or failed.

| model | benchmark | questions | method | completed (distinct questions) | graded | correct | jobs: finished / other | running or queued job ids | GPU-hours |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-7B | MATH-500 | all 500 | BF16 | 500 of 500 | yes | 461 | 4 / 9 | - | 7.1 |
| DeepSeek-R1-Distill-Qwen-7B | MATH-500 | all 500 | PrismQuant C0 | 500 of 500 | yes | 458 | 8 / 0 | - | 8.0 |
| DeepSeek-R1-Distill-Qwen-7B | MATH-500 | all 500 | FlatQuant | not run (FlatQuant is kept at its existing results) | | | | | |
| DeepSeek-R1-Distill-Qwen-7B | AIME-120 | all 120 | BF16 | 120 of 120 | yes | 55 | 2 / 2 | - | 11.3 |
| DeepSeek-R1-Distill-Qwen-7B | AIME-120 | all 120 | PrismQuant C0 | 108 of 120 | no |  | 3 / 1 | 1787649 (pending) | 5.3 |
| DeepSeek-R1-Distill-Qwen-7B | AIME-120 | all 120 | FlatQuant | not run (FlatQuant is kept at its existing results) | | | | | |
| Qwen3-4B-Thinking-2507 | MATH-500 | additional 300 | BF16 | 300 of 300 | yes | 288 | 3 / 1 | - | 6.6 |
| Qwen3-4B-Thinking-2507 | MATH-500 | additional 300 | PrismQuant C0 | 288 of 300 | no |  | 5 / 27 | 1787648 (pending) | 22.5 |
| Qwen3-4B-Thinking-2507 | MATH-500 | additional 300 | FlatQuant | 132 of 300 | no |  | 0 / 9 | - | 13.2 |
| Qwen3-4B-Thinking-2507 | MATH-500 | original 200 | BF16 | 200 of 200 | yes | 190 | 2 / 18 | - | 19.3 |
| Qwen3-4B-Thinking-2507 | MATH-500 | original 200 | PrismQuant C0 | 200 of 200 | yes | 187 | 4 / 8 | - | 12.8 |
| Qwen3-4B-Thinking-2507 | MATH-500 | original 200 | FlatQuant | 200 of 200 | yes | 184 | 4 / 2 | - | 24.6 |
| Qwen3-4B-Thinking-2507 | AIME-120 | all 120 | BF16 | 56 of 120 | no |  | 0 / 11 | 1787650 (running), 1787651 (pending) | 11.6 |
| Qwen3-4B-Thinking-2507 | AIME-120 | all 120 | PrismQuant C0 | 14 of 120 | no |  | 0 / 2 | 1787652 (running), 1787653 (pending), 1787654 (pending), 1787975 (pending) | 8.7 |
| Qwen3-4B-Thinking-2507 | AIME-120 | all 120 | FlatQuant | not run (FlatQuant is kept at its existing results) | | | | | |
| DeepSeek-R1-Distill-Qwen-1.5B | MATH-500 | all 500 | BF16 | 500 of 500 | yes | 432 | 2 / 10 | - | 6.1 |
| DeepSeek-R1-Distill-Qwen-1.5B | MATH-500 | all 500 | PrismQuant C0 | 500 of 500 | yes | 409 | 3 / 5 | - | 23.6 |
| DeepSeek-R1-Distill-Qwen-1.5B | MATH-500 | all 500 | FlatQuant | 500 of 500 | yes | 292 | 4 / 6 | - | 29.3 |
| DeepSeek-R1-Distill-Qwen-1.5B | AIME-120 | all 120 | BF16 | 120 of 120 | yes | 32 | 2 / 6 | - | 5.3 |
| DeepSeek-R1-Distill-Qwen-1.5B | AIME-120 | all 120 | PrismQuant C0 | 120 of 120 | yes | 21 | 4 / 22 | - | 10.6 |
| DeepSeek-R1-Distill-Qwen-1.5B | AIME-120 | all 120 | FlatQuant | 120 of 120 | yes | 3 | 4 / 1 | - | 15.8 |

| task | state | job ids (state, elapsed) |
|---|---|---|
| rq-quant-m3c0 | done | 1783982 (out_of_memory, 0 min), 1784082 (out_of_memory, 19 min), 1784214 (cancelled, 0 min), 1784433 (out_of_memory, 5 min), 1784603 (out_of_memory, 5 min), 1784824 (out_of_memory, 5 min), 1784937 (out_of_memory, 5 min), 1784978 (cancelled, 0 min), 1785403 (completed, 25 min) |
| rq-verify-m3c0 | done | 1785475 (completed, 18 min) |
| rq-r4pair | done | 1785686 (completed, 13 min) |
