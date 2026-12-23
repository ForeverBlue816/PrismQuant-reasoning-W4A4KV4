#!/usr/bin/env python3
"""Report of the two-by-two of the first position (configs/dar/amendment_8.json; data of scripts/dar_first_kl.py).

Mean KL(BF16 || runtime) per sequence, then over the sequences, for the groups A, B, C, D, the equal-cost control at
absolute position 1 and R_DAR + GPTQ in group A. Parts of the targets: generated (as every earlier table), generated
with absolute position < 4096 and >= 4096, prompt. Paired by sequence, 20,000 resamples, numpy default_rng(20261221).

Writes runs/dar/report/first_kl_<model>.md and .json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
SEED, RESAMPLES = 20261221, 20000
PARTS = ("generated", "generated < 4096", "generated >= 4096", "prompt")


def part_means(path: Path, names: list[str]) -> dict:
    data = np.load(path)
    first = int(data["measure_start"])
    length = data[f"kl_{names[0]}"].shape[0]
    position = np.arange(1, length + 1)                       # absolute position of the target token of entry j
    masks = {"generated": position >= first, "generated < 4096": (position >= first) & (position < 4096),
             "generated >= 4096": (position >= first) & (position >= 4096), "prompt": position < first}
    return {name: {part: (float(data[f"kl_{name}"][mask].astype(np.float64).mean()) if mask.any() else np.nan) for part, mask in masks.items()}
            for name in names}


def interval(values: np.ndarray, index: np.ndarray) -> list[float]:
    """values [sequences] or a function of resampled rows; here: mean with a percentile interval."""
    return [float(values.mean()), *np.percentile(values[index].mean(axis=1), [2.5, 97.5]).tolist()]


def ratio(numerator: np.ndarray, denominator: np.ndarray, index: np.ndarray) -> list[float]:
    return [float(numerator.mean() / denominator.mean()), *np.percentile(numerator[index].mean(axis=1) / denominator[index].mean(axis=1), [2.5, 97.5]).tolist()]


def fmt(cell: list[float], digits: int = 5) -> str:
    return f"{cell[0]:.{digits}f} [{cell[1]:.{digits}f}, {cell[2]:.{digits}f}]"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m2")
    parser.add_argument("--base", default="zall")
    parser.add_argument("--other", default="zdar")
    cli = parser.parse_args()
    base, other = EXP / f"runs/dar/first4/{cli.model}_{cli.base}", EXP / f"runs/dar/first4/{cli.model}_{cli.other}"
    meta = json.loads((base / "meta.json").read_text())
    names, ids = list(meta["passes"]), meta["sequences"]
    ids = [uid for uid in ids if (base / f"{uid}.npz").exists()]
    table = {uid: part_means(base / f"{uid}.npz", names) for uid in ids}
    have_other = all((other / f"{uid}.npz").exists() for uid in ids)
    if have_other:
        for uid in ids:
            table[uid]["R_DAR A"] = part_means(other / f"{uid}.npz", ["A"])["A"]
    index = np.random.default_rng(SEED).integers(0, len(ids), size=(RESAMPLES, len(ids)))
    result = {"model": cli.model, "base": cli.base, "sequences": len(ids), "parts": {}, "checks": {}}
    lines = [f"# First position, two-by-two on {cli.model.upper()} (base: R_all + matched GPTQ, tag {cli.base})", "",
             "Fixed-prefix KL(BF16 || runtime), complete W4A4KV4 runtime with a continuous cache (scripts/dar_first_kl.py, "
             f"configs/dar/amendment_8.json); {len(ids)} selection sequences; mean per sequence, then over sequences; paired intervals "
             f"({RESAMPLES} resamples, seed {SEED}). B, C and D are mixed precision: one position of each sequence is exempt.", ""]
    checks = [json.loads(line) for line in open(base / "checks.jsonl")]
    repeat = [c.get("repeat_bitwise_equal") for c in checks if "repeat_bitwise_equal" in c]
    existing = [(c["existing_full_kl"], c["A_generated_kl"]) for c in checks if "existing_full_kl" in c]
    result["checks"] = {"A_repeat_bitwise_equal": f"{sum(repeat)} of {len(repeat)}",
                        "A_against_existing_full_kl": None if not existing else {
                            "existing_mean": float(np.mean([e[0] for e in existing])), "A_mean": float(np.mean([e[1] for e in existing])),
                            "largest_relative_difference_of_one_sequence": float(max(abs(a / e - 1) for e, a in existing))},
                        "bypassed_values_per_sequence_B": sorted({c.get("B_bypassed_values") for c in checks}),
                        "extra_cache_bytes_per_sequence": meta["extra_cache_bytes_per_sequence"]}
    lines += ["Checks: " + json.dumps(result["checks"]), ""]
    order = [name for name in names if name != "A_repeat"] + (["R_DAR A"] if have_other else [])
    for part in PARTS:
        column = {name: np.array([table[uid][name][part] for uid in ids]) for name in order}
        keep = ~np.isnan(column["A"])
        if keep.sum() < 2:
            continue
        sub = np.random.default_rng(SEED).integers(0, int(keep.sum()), size=(RESAMPLES, int(keep.sum())))
        column = {name: values[keep] for name, values in column.items()}
        cell = {"sequences": int(keep.sum()), "mean": {name: float(values.mean()) for name, values in column.items()}, "against_A": {}}
        lines += [f"## Targets: {part} ({int(keep.sum())} sequences)", "", "| group | mean KL | A - group | group / A | sequences below A |", "|---|---|---|---|---|"]
        for name in order:
            if name == "A":
                lines.append(f"| A | {column['A'].mean():.5f} | – | – | – |")
                continue
            difference, share = interval(column["A"] - column[name], sub), ratio(column[name], column["A"], sub)
            cell["against_A"][name] = {"difference": difference, "ratio": share, "sequences_below_A": int((column[name] < column["A"]).sum())}
            lines.append(f"| {name} | {column[name].mean():.5f} | {fmt(difference)} | {fmt(share, 3)} | {int((column[name] < column['A']).sum())} / {int(keep.sum())} |")
        if all(name in column for name in ("B", "C", "D")):
            interaction = interval((column["A"] - column["D"]) - (column["A"] - column["B"]) - (column["A"] - column["C"]), sub)
            cell["interaction_D_minus_B_minus_C"] = interaction
            lines += ["", f"Interaction, (A - D) - (A - B) - (A - C): {fmt(interaction)}."]
            for one in ("B", "C", "D"):
                if f"{one}1" in column:
                    control = interval(column[f"{one}1"] - column[one], sub)
                    cell.setdefault("position0_against_position1", {})[one] = control
                    lines.append(f"Position 1 instead of position 0, KL({one}1) - KL({one}): {fmt(control)}.")
        if "R_DAR A" in column:
            advantage = interval(column["A"] - column["R_DAR A"], sub)
            cell["R_DAR_advantage"] = advantage
            if advantage[1] > 0:      # a share is computed only if the advantage exists with an interval off zero
                for one in ("B", "C", "D"):
                    if one in column:
                        recovered = ratio(column["A"] - column[one], column["A"] - column["R_DAR A"], sub)
                        cell.setdefault("share_of_R_DAR_advantage", {})[one] = recovered
                        lines.append(f"Share of R_DAR's advantage over R_all reached by {one}: {fmt(recovered, 3)}.")
            else:
                lines.append("R_DAR's advantage over R_all has an interval that includes zero here: no share is computed.")
        lines.append("")
        result["parts"][part] = cell
    report = EXP / "runs/dar/report"
    (report / f"first_kl_{cli.model}.json").write_text(json.dumps(result, indent=1))
    (report / f"first_kl_{cli.model}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
