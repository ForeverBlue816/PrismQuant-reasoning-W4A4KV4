# Fast reasoning line: stopped on 2026-12-31 by instruction, before any timing

Replaced as the main line by `docs/2026-12-31b/START_HERE.md`. What exists:

- `runs/fast_reasoning/replay/replay.json`: the self-copy replay on native token ids is complete (3 sets).
- `scripts/fr_*.py`: a packed W4A4KV4 engine for Qwen3-4B (Triton) with a BF16 counterpart. The first decoder layer
  gives bitwise equal results for passes of 1, 4 and 16 rows. The full test over all layers (`fr_check.py bits`) was
  interrupted and has not passed yet; its last completed run, before the final kernel change, failed.
- Not done: comparison with the reference runtime, timing, cost replay, generation. There is no speed result.

The gate of `configs/fast_reasoning/prereg.json` was therefore neither passed nor failed.
