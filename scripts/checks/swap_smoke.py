#!/usr/bin/env python3
"""Check of the swap wrapper (scripts/r2_swap.py): with threshold 0 no step is uncertain, so mode U must sample
every token from BF16 and mode V every token from the quantized model. The first tokens of each trace are compared
with the round-1 traces of the same problems (same seed, same per-problem random stream)."""
import glob
import json
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
out, tokens, count = Path(sys.argv[1]), 256, 8
(out / "thr0.json").write_text(json.dumps({"threshold": 0.0}))


def traces(directory) -> dict:
    rows = {}
    for path in glob.glob(str(Path(directory) / "traces*.jsonl")):
        for line in open(path):
            if line.strip():
                row = json.loads(line)
                rows[row["idx"]] = row
    return rows


for mode, reference in (("U", "runs/e1/m1_bf16"), ("V", "runs/ablation/m1_rtn_weights")):
    target = out / mode
    subprocess.run([sys.executable, str(EXP / "scripts/gen_eval.py"), "--backend", "prismquant", "--model", "m1",
                    "--checkpoint", "rtn", "--subset-file", "configs/m1_ablation_subset_seed0_100.json",
                    "--swap", mode, "--swap-threshold", str(out / "thr0.json"), "--out", str(target),
                    "--max-new-tokens", str(tokens), "--limit", str(count), "--batch-size", str(count)], check=True, cwd=EXP)
    new, old = traces(target), traces(EXP / reference)
    for idx, row in sorted(new.items()):
        ours, theirs = row["output_ids"], old[idx]["output_ids"][:tokens]
        same = next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
        print(f"[smoke] mode {mode} problem {idx}: {same} of {len(ours)} tokens equal to {reference}; "
              f"uncertain steps {row['n_uncertain_steps']}", flush=True)
