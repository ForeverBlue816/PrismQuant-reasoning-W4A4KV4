# PrismQuant on reasoning LLMs (W4A4KV4)

A minimal test of [PrismQuant](https://github.com/ForeverBlue816/PrismQuant) on long-reasoning models at W4A4KV4,
against [FlatQuant](https://github.com/ruikangliu/FlatQuant), on MATH-500, with AIME-120 and one-factor ablations
as additional runs.

**Results, tables and the list of deviations: [results.md](results.md).**

Later rounds: [results_round2.md](results_round2.md) (rounds 2 to 4: the collapse horizon, decision-weighted
calibration, rotation controls) and [results_phase1.md](results_phase1.md) (Phase 1, in progress: a 7B model and all
of MATH-500 for M2, BF16 against PrismQuant C0).

Models: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` and `Qwen/Qwen3-4B-Thinking-2507`.

| Path | Content |
|---|---|
| `results.md` | one table per experiment, plots, deviations |
| `runs/` | per-run summaries, metadata and graded traces (`graded_traces.jsonl.gz`): `e1/`, `e2/`, `e3/`, `aime/`, `ablation/`, `quantize/` |
| `plots/` | KL-by-position plots |
| `configs/` | fixed problem subsets |
| `data/` | calibration problem pool and calibration token tensors for E3; AIME-120 problems (`aime120.jsonl`) |
| `scripts/` | evaluation harness, grader, FlatQuant and PrismQuant drivers, KL analysis |
| `slurm/`, `logs/commands.log` | job wrappers and the exact command of every run |
| `third_party/math_eval` | answer checker from `ZubinGou/math-evaluation-harness` |

Model checkpoints are not stored here. The PrismQuant driver (`scripts/pq_pipeline.py`) calls the PrismQuant research
pipeline, which is not part of this repository.
