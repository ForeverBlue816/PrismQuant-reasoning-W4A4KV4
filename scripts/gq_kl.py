#!/usr/bin/env python3
"""KL(BF16 || method) and top-1 agreement on held-out BF16 trajectories, every position from the first reasoning token,
teacher forced, chunk 1,024: gq_kl.py --model m2 --tag c0 --modes min fit --rows data/gq/m2_kl16.jsonl --out runs/gq/kl/m2_c0
One npz per sequence: kl_<mode>, agree_<mode>, position."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import json
import numpy as np
import torch

BORN = time.time()
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import dar_runtime  # noqa: E402
import gq_core  # noqa: E402
import r2_measure as rm  # noqa: E402
import rm_measure  # noqa: E402


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", required=True)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--modes", nargs="+", default=["min"])
    cli.add_argument("--rows", required=True)
    cli.add_argument("--minutes", type=float)
    cli.add_argument("--out", required=True)
    cli = cli.parse_args()
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(EXP / cli.rows)]
    reference = rm.load_reference(argparse.Namespace(model=cli.model), "default")
    net, hooks, info = dar_runtime.load(cli.model, cli.tag, float_weights=False, wrap=gq_core.wrap(rm_measure.tail_attention))
    (out / "meta.json").write_text(json.dumps({"command": " ".join(sys.argv), "quantized": info}, indent=1, default=str))
    longest = 0
    for row in rows:
        target = out / f"{row['id']}.npz"
        if target.exists():
            continue
        begin = time.time()
        if cli.minutes and begin - BORN + 1.15 * longest > 60 * cli.minutes:
            print("[gq_kl] time budget used")
            return
        ids, first = torch.tensor(row["ids"]), row["first"] - 1
        ref, nets = rm.Stepper(reference), {}
        for mode in cli.modes:
            nets[mode] = rm.Stepper(net)
        store = {f"{k}_{m}": [] for k in ("kl", "agree") for m in cli.modes}
        for start in range(0, len(ids), 1024):
            piece = ids[start:start + 1024].unsqueeze(0)
            lo = max(first - start, 0)
            p = torch.log_softmax(reference.lm_head(ref(piece, start)[lo:]).float(), -1).cuda() if lo < piece.shape[1] else (ref(piece, start), None)[1]
            for mode in cli.modes:
                hooks.a_float, hooks.mx_cache = {f"mode:{mode}"}, {}
                h = nets[mode](piece, start)
                if p is None:
                    continue
                q = torch.log_softmax(net.lm_head(h[lo:]).float(), -1)
                store[f"kl_{mode}"].append((p.exp() * (p - q)).sum(-1).cpu())
                store[f"agree_{mode}"].append((p.argmax(-1) == q.argmax(-1)).cpu())
        data = {k: torch.cat(v).numpy() for k, v in store.items()}
        tmp = out / f".{row['id']}.tmp.npz"
        np.savez_compressed(tmp, position=np.arange(first, len(ids)), **data)
        os.replace(tmp, target)
        longest = max(longest, time.time() - begin)
        print(f"[gq_kl] {row['id']} {time.time() - begin:.0f}s " + " ".join(f"{m} {data[f'kl_{m}'].mean():.4f}" for m in cli.modes), flush=True)
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
