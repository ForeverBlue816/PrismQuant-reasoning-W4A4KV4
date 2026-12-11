#!/usr/bin/env python3
"""Round 2, parts B and C: intervention files from the part-A measurements of one checkpoint (CPU only).

    python scripts/analysis/r2_interventions.py runs/round2/measure/m1_prismquant_c0

Writes configs/round2/interventions/<checkpoint>__<B1..B4|C1..C5>.json (read by scripts/r2_intervene.py).

  B (injected into BF16)                       C (applied to the quantized model)
  B1 attention scores x rho_attn(l, h)         C1 attention scores x clip(1 / rho_attn(l, h), 1, 1.5)
  B2 RMSNorm outputs x rho_l                   C2 RMSNorm outputs x 1 / rho_l
  B3 temperature 0.6 x tau                     C3 C1 and C2
  B4 orthogonal noise after each RMSNorm       C4 temperature 0.6 / tau
                                               C5 floor-corrected normalization (written only if the c0 term
                                                  is at least 10% of the orthogonal error, mean over norms)
rho_attn: regression slope of the quantized on the BF16 pre-softmax scores, mean over all sampled queries.
rho_l: cosine between the BF16 and the quantized input of normalization l. tau: output temperature.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
BASE_TEMPERATURE = {"m1": 0.6, "m2": 0.6}


def main(directory: Path) -> None:
    summary = json.loads((directory / "summary.json").read_text())
    name = directory.name
    model = name.split("_")[0]
    sub = directory / f"{model}_p1a"
    measured = np.load(sub / "attention.npz")
    p3, tau = summary["p3"], summary["p1a"]["tau"]
    rho_attn = np.array(p3["rho_attn_by_head"])                     # [layers, heads]
    norms = p3["norm_inputs"]
    rho = np.array(norms["cosine"])                                  # [2 * layers + 1]
    out = EXP / "configs/round2/interventions"
    out.mkdir(parents=True, exist_ok=True)
    noise = out / f"{name}__noise.npy"
    np.save(noise, measured["perp_channel_variance"].astype(np.float32))
    base = BASE_TEMPERATURE[model]
    c0, c1, slope = np.array(norms["c0"]), np.array(norms["c1"]), np.array(norms["slope"])
    c0_share = float(np.mean(norms["c0_share"][1:]))                 # index 0 is the embedding output: no error
    specs = {
        "B1": {"attention_scale": rho_attn.tolist()},
        "B2": {"norm_scale": rho.tolist()},
        "B3": {"temperature": base * tau},
        "B4": {"norm_noise": str(noise.relative_to(EXP))},
        "C1": {"attention_scale": np.clip(1 / rho_attn, 1.0, 1.5).tolist()},
        "C2": {"norm_scale": (1 / rho).tolist()},
        "C3": {"attention_scale": np.clip(1 / rho_attn, 1.0, 1.5).tolist(), "norm_scale": (1 / rho).tolist()},
        "C4": {"temperature": base / tau},
    }
    if c0_share >= 0.10:
        specs["C5"] = {"norm_floor": {"c0": np.maximum(c0, 0).tolist(),
                                      "gain": np.sqrt(np.maximum(1 + c1 / slope ** 2, 0.25)).tolist()}}
    for key, spec in specs.items():
        spec.update({"name": f"{name}__{key}", "source": {"measurements": str(directory.relative_to(EXP)), "tau": tau,
                                                          "rho_attn_mean": float(rho_attn.mean()), "rho_final_norm": float(rho[-1]),
                                                          "c0_share_mean": c0_share}})
        (out / f"{name}__{key}.json").write_text(json.dumps(spec))
    print(f"{name}: tau {tau:.4f}, mean rho_attn {rho_attn.mean():.4f} (min {rho_attn.min():.3f}), rho at the final norm "
          f"{rho[-1]:.4f}, c0 share {c0_share:.2f}; wrote {', '.join(specs)}")


def b5(directory: Path) -> None:
    """B5: the measured mean error per channel after each RMSNorm (unit-rms states), added to BF16 as a constant.
    Reads an attention pass that recorded `mean_error` (runs/round2/measure_b5/<checkpoint>)."""
    name = directory.name
    measured = np.load(directory / f"{name.split('_')[0]}_p1a" / "attention.npz")
    mean, variance = measured["mean_error"].astype(np.float32), measured["perp_channel_variance"]
    out = EXP / "configs/round2/interventions"
    offset = out / f"{name}__offset.npy"
    np.save(offset, mean)
    share = (mean[1:] ** 2).sum(-1) / variance[1:].sum(-1)           # index 0 is the embedding output: no error
    spec = {"norm_offset": str(offset.relative_to(EXP)), "name": f"{name}__B5",
            "source": {"measurements": str(directory.relative_to(EXP)),
                       "mean_share_of_orthogonal_error_power": float(share.mean())}}
    (out / f"{name}__B5.json").write_text(json.dumps(spec))
    print(f"{name}: B5 offset rms {float(np.sqrt((mean[1:] ** 2).mean())):.4f} (unit-rms state); the mean is "
          f"{100 * share.mean():.1f}% of the error power orthogonal to the state (mean over norms, "
          f"range {100 * share.min():.1f}-{100 * share.max():.1f}%)")


if __name__ == "__main__":
    arguments = sys.argv[1:]
    builder = main
    if arguments and arguments[0] == "--b5":
        builder, arguments = b5, arguments[1:]
    for arg in arguments:
        builder((EXP / arg).resolve() if not Path(arg).is_absolute() else Path(arg))
