#!/usr/bin/env python3
"""Round 4 follow-up: C0 and the all-site Haar control teacher-forced in one job on one GPU (scripts/r4_pair.py).
The same table as G1 on the 22 held-out prompts, and each pass next to its first run (made on different GPUs).
Writes runs/round4/pair_same_gpu.md and pair_same_gpu.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r4_report as r4  # noqa: E402

PAIR = r4.OUT / "tf_same_gpu"


def load(root: Path, tag: str, ids: list[str]) -> dict:
    return {name: dict(np.load(root / f"m1_{tag}" / "m1_p1a" / f"{name}.t200.npz")) for name in ids}


def main() -> None:
    ids = json.loads((r4.EXP / "configs/round4/freeze.json").read_text())["heldout"]["ids"]
    first = {tag: load(r4.OUT / "tf", tag, ids) for tag in ("c0", "g1haar")}
    r4.load_tf = lambda tag, names: load(PAIR, tag, names)
    lines, result = r4.kl_table({"g1haar": "Haar at R1, R2, R4"}, ids)
    record = json.loads((PAIR / "pair.json").read_text())
    gpus = {tag: json.loads((r4.OUT / "tf" / f"m1_{tag}" / "meta.json").read_text())["gpu"] for tag in first}
    lines = [f"Both passes in one job on one {record['gpu']} (C0 {record['passes'][0]['seconds'] / 60:.1f} min, "
             f"Haar {record['passes'][1]['seconds'] / 60:.1f} min).", ""] + lines
    lines += ["Each pass next to its first run:", "",
              "| checkpoint | first run: GPU | KL, first run | KL, same-GPU job | difference | mean abs per-position difference | "
              "largest prompt-mean difference | BF16 p_max identical positions |", "|---|---|---|---|---|---|---|---|"]
    again = {}
    for tag, label in (("c0", "C0"), ("g1haar", "Haar at R1, R2, R4")):
        new = load(PAIR, tag, ids)
        a, b = np.concatenate([first[tag][n]["kl"] for n in ids]), np.concatenate([new[n]["kl"] for n in ids])
        prompt = max(abs(first[tag][n]["kl"].mean() - new[n]["kl"].mean()) for n in ids)
        same = np.concatenate([first[tag][n]["p_max"] == new[n]["p_max"] for n in ids]).mean()
        again[tag] = {"first": float(a.mean()), "same_gpu": float(b.mean()), "mean_abs_position_difference": float(np.abs(a - b).mean()),
                      "largest_prompt_mean_difference": float(prompt), "bf16_p_max_identical": float(same), "first_gpu": gpus[tag]}
        lines.append(f"| {label} | {gpus[tag]} | {a.mean():.4f} | {b.mean():.4f} | {b.mean() - a.mean():+.4f} | {np.abs(a - b).mean():.4f} | "
                     f"{prompt:.4f} | {100 * same:.1f}% |")
    lines.append("")
    (r4.OUT / "pair_same_gpu.md").write_text("\n".join(lines) + "\n")
    (r4.OUT / "pair_same_gpu.json").write_text(json.dumps({"table": result, "repeat": again, "job": record}, indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
