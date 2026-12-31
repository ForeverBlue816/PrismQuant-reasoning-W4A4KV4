#!/usr/bin/env python3
"""Rule of configs/mechanism/validation.json for opening the validation programs of one model: rm_ready.py --model m2

BF16 alone, on the development programs in the validation wording, must answer at least `minimum_bf16_long_update` percent
of the long-distance updates (register and algebra pooled). Exit code 0: open. 75: not measured yet. 2: too hard, stop."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rm_state import EXP, collect  # noqa: E402

cli = argparse.ArgumentParser()
cli.add_argument("--model", required=True)
cli = cli.parse_args()
rule = json.loads((EXP / "configs/mechanism/validation.json").read_text())["opening_rule"]
if not list((EXP / f"runs/mechanism/dev_w1_{cli.model}").glob("DONE*")):
    sys.exit(75)
programs = [json.loads(line) for f in ("register", "algebra") for line in open(EXP / f"data/mechanism/dev/w1_{cli.model}_{f}.jsonl")]
rows, _ = collect(programs, [EXP / f"runs/mechanism/dev_w1_{cli.model}"])
right = {h: 100 * float(np.mean([r["bf16"][9] for r in rows if r["band"] == 2 and r["hold"] == h])) for h in (False, True)}
print(cli.model, "BF16 long distance, validation wording: update", round(right[False], 1), "hold", round(right[True], 1))
sys.exit(0 if right[False] >= rule["minimum_bf16_long_update"][cli.model] else 2)
