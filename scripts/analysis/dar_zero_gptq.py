#!/usr/bin/env python3
"""DAR-Zero after the GPTQ gate: full W4A4KV4 KL of the matched checkpoints on the selection sequences. CPU only.

  dar_zero_gptq.py --model m2      -> runs/dar/report/zero_gptq_<model>.{md,json}

Inputs: runs/dar/wak/<model>_zero_<tag>/<sequence>.npz for tag in c0, zall (R_all), zdar (the locked candidate), written by
scripts/dar_wak.py --passes wa (kl_W4A4K4: the checkpoint as it is; kl_W4AfK4: its activation quantizers off).
Per sequence the mean over the measured positions; over sequences the mean. Relative differences are ratios of means
with a paired bootstrap over sequences (20,000 resamples, seed 20261221).

Rule of configs/dar/amendment_4.json (section_3_dar_zero, gates): free generation on the 32 development questions if the
full KL of the locked candidate is at least 10% below R_all's.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
TAGS = {"c0": "C0 (original R1)", "zall": "R_all + GPTQ", "zdar": "R_DAR + GPTQ"}
PASSES = {"kl_W4A4K4": "full W4A4KV4", "kl_W4AfK4": "activation quantizers off (W4, K4, V4)"}
RESAMPLES, SEED = 20000, 20261221


def relative(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """mean(a) / mean(b) - 1 with a paired bootstrap interval."""
    rng = np.random.default_rng(SEED)
    index = rng.integers(0, len(a), size=(RESAMPLES, len(a)))
    ratios = a[index].mean(1) / b[index].mean(1) - 1
    low, high = np.percentile(ratios, [2.5, 97.5])
    return float(a.mean() / b.mean() - 1), float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m2")
    cli = parser.parse_args()
    roots = {tag: EXP / f"runs/dar/wak/{cli.model}_zero_{tag}" for tag in TAGS}
    roots = {tag: root for tag, root in roots.items() if tag != "zdar" or root.exists()}      # M1: R_all only (amendment 6)
    tags = {tag: TAGS[tag] for tag in roots}
    ids = sorted(path.stem for path in roots["c0"].glob("*.npz"))
    for tag, root in roots.items():
        missing = [name for name in ids if not (root / f"{name}.npz").exists()]
        if missing or not (root / "DONE").exists():
            raise SystemExit(f"{tag}: not complete ({len(missing)} sequences missing)")
    data = {tag: {key: np.array([float(np.load(root / f"{name}.npz")[key].mean()) for name in ids]) for key in PASSES}
            for tag, root in roots.items()}
    positions = int(sum(np.load(roots["c0"] / f"{name}.npz")["kl_W4A4K4"].shape[0] for name in ids))
    pct = lambda triple: f"{triple[0] * 100:+.1f}% [{triple[1] * 100:+.1f}%, {triple[2] * 100:+.1f}%]"  # noqa: E731
    lines = [f"# DAR-Zero, {cli.model.upper()}: matched GPTQ, fixed-prefix KL on the selection set ({len(ids)} sequences, {positions} positions)", "",
             "KL(BF16 || checkpoint) at the measured positions; mean per sequence, then over sequences. Only R1 differs between",
             "the checkpoints (C0's R2 and R4, the C0 GPTQ recipe redone in each basis).", ""]
    result = {"model": cli.model, "sequences": ids, "positions": positions, "passes": {}}
    for key, label in PASSES.items():
        lines += [f"## {label}", "", "| checkpoint | mean KL | vs C0 | vs R_all + GPTQ | sequences lower than R_all |", "|---|---|---|---|---|"]
        result["passes"][key] = {}
        for tag, name in tags.items():
            values = data[tag][key]
            vs_c0 = relative(values, data["c0"][key]) if tag != "c0" else None
            vs_all = relative(values, data["zall"][key]) if tag == "zdar" else None
            lower = int((values < data["zall"][key]).sum()) if tag == "zdar" else None
            lines.append(f"| {name} | {values.mean():.5f} | {pct(vs_c0) if vs_c0 else '–'} | {pct(vs_all) if vs_all else '–'} | "
                         f"{f'{lower} / {len(ids)}' if lower is not None else '–'} |")
            result["passes"][key][tag] = {"mean": float(values.mean()), "per_sequence": values.tolist(), "vs_c0": vs_c0, "vs_all": vs_all,
                                          "sequences_lower_than_all": lower}
        lines.append("")
    out = EXP / "runs/dar/report"
    lines += ["## Rules", ""]
    if "zdar" in tags:      # amendment 4, section 3: the gate of the future-aware candidate
        gate = result["passes"]["kl_W4A4K4"]["zdar"]["vs_all"]
        passed = gate[0] <= -0.10
        result["free_generation_gate"] = {"rule": "full W4A4KV4 KL of the locked candidate at least 10% below R_all's", "relative": gate, "passed": bool(passed)}
        lines.append(f"- amendment 4: full W4A4KV4 KL, R_DAR + GPTQ against R_all + GPTQ: {pct(gate)} -> free generation by this gate: **{'yes' if passed else 'no'}**")
    else:                   # amendment 6 (exploratory), M1: R_all against C0
        gate = result["passes"]["kl_W4A4K4"]["zall"]["vs_c0"]
        passed = gate[0] <= -0.10
        result["amendment_6_release"] = {"rule": "full W4A4KV4 KL of R_all + GPTQ at least 10% below C0's", "relative": gate, "passed": bool(passed)}
        lines.append(f"- amendment 6 (exploratory): full W4A4KV4 KL, R_all + GPTQ against C0: {pct(gate)} -> development questions: **{'yes' if passed else 'no'}**")
        if passed:
            (out / f"release_freegen_{cli.model}_zall").write_text(json.dumps(result["amendment_6_release"]))
    lines.append("")
    (out / f"zero_gptq_{cli.model}.md").write_text("\n".join(lines))
    (out / f"zero_gptq_{cli.model}.json").write_text(json.dumps(result, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
