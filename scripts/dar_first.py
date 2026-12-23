#!/usr/bin/env python3
"""Where the A4 error of the R1 entries hurts: by position of the source (configs/dar/amendment_6a.json).

A diagnostic of the mechanism analysis, forward passes only; no rotation is built and nothing is tuned. Model, sites,
windows and quantizer are those of scripts/dar_zero.py (the floating-point model, the real dynamic INT4 error of the
rotated vector injected at the sites). Only the first window of every selection sequence is used, because only there
is position 0 a source (in later windows the earlier tokens are a clean floating-point prefix).

For 4 rotations (C0, R_all, R_layer, R_DAR) x 2 entry sets (q/k/v, both) x 5 masks of the sources that receive the error:
  all         every source                  (must reproduce kl_sum of runs/dar/zero/<model>/sel)
  not0        every source but position 0
  notprompt   only sources of the generated part
  only0       only position 0
  onlyprompt  only sources of the prompt
the KL(clean || perturbed) at every target of the window.

  dar_first.py --model m2 --out runs/dar/first/m2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import dar_fwd as fwd  # noqa: E402
import dar_zero as dz  # noqa: E402

ROTATIONS = ["c0", "f:zero_all", "f:zero_layer", "f:zero_dar"]
ENTRIES = {"qkv": ("qkv",), "both": ("qkv", "gateup")}
MASKS = ["all", "not0", "notprompt", "only0", "onlyprompt"]


class MaskInject(dz.Inject):
    """The error of dz.Inject at the positions of a boolean mask [T]."""
    def __init__(self, matrix, entries, mask: torch.Tensor, quantizer):
        super().__init__(matrix, entries, int(mask.shape[0]), quantizer)
        self.mask = mask

    def site(self, layer, entry, u):
        if entry not in self.entries or not bool(self.mask.any()):
            return u
        out = u.clone()
        out[:, self.mask] = self.qdq(u[:, self.mask])
        return out


def masks_of(window: dict, measure_start: int, length: int) -> dict[str, torch.Tensor]:
    position = torch.arange(length, device="cuda")
    source = position < window["sources"]
    return {"all": source, "not0": source & (position > 0), "notprompt": source & (position >= measure_start),
            "only0": source & (position == 0), "onlyprompt": source & (position < measure_start)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    setup = dz.Setup(cli.model)
    (out / "meta.json").write_text(json.dumps({"command": " ".join(sys.argv), "args": vars(cli), "rotations": ROTATIONS,
                                               "entries": list(ENTRIES), "masks": MASKS, **setup.rq.environment_record()},
                                              indent=1, default=str))
    saved = EXP / f"runs/dar/zero/{cli.model}/sel"
    worst, started = 0.0, time.time()
    for row in setup.rows("selection", cli.rows):
        path = out / f"{row['id']}.npz"
        window = dz.windows_of(row)[0]
        if path.exists() or window["sources"] == 0 or window["hi"] <= window["lo"]:
            continue
        piece = torch.tensor(row["ids"], device="cuda")[window["start"]:window["stop"]]
        lo, hi = window["lo"], window["hi"]
        with torch.no_grad():
            _x, logp, _cache = dz.clean_pass(setup, piece, window, None, record=False)
            masks = masks_of(window, row["measure_start"], piece.shape[0])
            kl = torch.zeros((len(ROTATIONS), len(MASKS), len(ENTRIES), hi - lo), dtype=torch.float32)
            for c, name in enumerate(ROTATIONS):
                for m, mask in enumerate(MASKS):
                    for k, entries in enumerate(ENTRIES.values()):
                        hidden, _ = fwd.run(setup.net, piece, 0, None, taps=MaskInject(setup.matrix(name), entries, masks[mask], setup.quantizer))
                        other = torch.log_softmax(setup.net.logits(hidden[0, lo:hi]).float(), dim=-1)
                        kl[c, m, k] = (logp.exp() * (logp - other)).sum(-1).float().cpu()
                        del hidden, other
        # the 'all' mask against the selection stage (same error, same targets)
        reference = np.load(saved / f"{row['id']}_w0.npz")
        real, configs = list(reference["real"]), list(reference["configs"])
        ours = kl[:, 0].double().sum(-1).numpy()
        theirs = np.array([[reference["kl_sum"][real.index(name), configs.index(entry)] for entry in ENTRIES] for name in ROTATIONS])
        difference = float(np.abs(ours / theirs - 1).max())
        worst = max(worst, difference)
        np.savez_compressed(path, kl=kl.numpy(), rotations=np.array(ROTATIONS), masks=np.array(MASKS), entries=np.array(list(ENTRIES)),
                            lo=lo, hi=hi, sources=window["sources"], measure_start=row["measure_start"], against_selection=difference)
        mean = kl.double().mean(-1)
        print(f"[dar_first] {row['id']} targets {hi - lo} q/k/v KL " + "; ".join(
            f"{name.split('_')[-1]} " + " ".join(f"{mask} {mean[c, m, 0]:.5f}" for m, mask in enumerate(MASKS)) for c, name in enumerate(ROTATIONS))
            + f" | against selection {difference:.1e} {(time.time() - started) / 60:.1f} min", flush=True)
    (out / "check.json").write_text(json.dumps({"all_mask_against_selection_max_relative_difference": worst, "passed": worst < 2e-2}, indent=1))
    if not cli.rows:
        (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
