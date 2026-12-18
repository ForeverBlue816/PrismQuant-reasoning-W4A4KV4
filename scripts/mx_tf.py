#!/usr/bin/env python3
"""MXFP4 for the V cache: teacher forcing on the development sequences (task of 2026-12-18, section 3).

The BF16 reference and the C0 model (W4, A4, K4, R2, INT4 V unless stated) are teacher-forced over the same tokens in
512-token chunks, one pass per V setting, each with its own KV cache:

  INT4                 the C0 runtime as it is
  Vstar@L, MX_RNE@L, MX_DC@L, MX_W@L   only layer L (0, 9, 18, 27) changed: V not quantized / MXFP4 with table 0, 1, 2
  Vfloat_all           V of every layer kept in floating point (K, weights and activations still quantized)
  MX_RNE_all, MX_DC_all, MX_W_all      MXFP4 at every layer, the same table at every layer

Per measured position: full-vocabulary KL(BF16 || pass) at T=1, top-1 agreement with BF16, NLL of the observed next
token; BF16's p_max, p_next and NLL. One file per sequence: <out>/<id>.npz. No policy is chosen here.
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "mx_ref"))
import pq_mxv  # noqa: E402
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402
import vr_local  # noqa: E402

LAYERS = (0, 9, 18, 27)


def passes(tables, layers_total: int) -> dict:
    out = {"INT4": {}}
    for layer in LAYERS:
        out[f"Vstar@{layer}"] = {"float_layers": [layer]}
        for name, index in (("MX_RNE", 0), ("MX_DC", 1), ("MX_W", 2)):
            out[f"{name}@{layer}"] = {"tables": {layer: tables[index]}}
    out["Vfloat_all"] = {"float_layers": list(range(layers_total))}
    for name, index in (("MX_RNE", 0), ("MX_DC", 1), ("MX_W", 2)):
        out[f"{name}_all"] = {"tables": {layer: tables[index] for layer in range(layers_total)}}
    return out


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="*", help="development rows (default: all 32)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    exp_root = HERE.parent
    freeze = json.loads((exp_root / "configs/v_rounding/freeze.json").read_text())
    out = exp_root / cli.out
    out.mkdir(parents=True, exist_ok=True)
    from fit_replay import catalog
    tables = catalog().tolist()
    model, hooks, info = pq_mxv.load_runtime()
    reference = rm.load_reference(argparse.Namespace(model="m1"), "default")
    plan = passes(tables, len(model.model.layers))
    rows = cli.rows if cli.rows is not None else list(range(len(freeze["sets"]["development"]["pool_idx"])))
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "quantized": info, "passes": plan, "eps": 0.01,
            "reference": "BF16, default attention", "set": "development", "rows": rows, "started": time.strftime("%F %T"),
            **rq.environment_record()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    started = time.time()
    for count, row in enumerate(vr_local.load_sequences(argparse.Namespace(set="development", rows=rows), exp_root, freeze)):
        target = out / f"{row['id']}.npz"
        if target.exists():
            continue
        ids = row["ids"][:cli.limit] if cli.limit else row["ids"]
        first = row["measure_start"]
        tensor = torch.tensor(ids, dtype=torch.long)
        spans, log_ref, store = [], [], {"p_max": [], "p_next": [], "nll_bf16": []}
        stepper = rm.Stepper(reference)
        for start in range(0, len(ids), cli.chunk):
            piece = tensor[start:start + cli.chunk].unsqueeze(0)
            hidden = stepper(piece, start)
            low, high = max(first - 1 - start, 0), min(piece.shape[1], len(ids) - 1 - start)      # logits at j predict token j + 1
            spans.append((low, high))
            if high <= low:
                log_ref.append(None)
                continue
            a = torch.log_softmax(reference.lm_head(hidden[low:high]).float(), dim=-1)
            nxt = tensor[start + low + 1:start + high + 1].to("cuda").unsqueeze(1)
            store["p_max"].append(a.max(-1).values.exp())
            store["p_next"].append(a.gather(1, nxt).squeeze(1).exp())
            store["nll_bf16"].append(-a.gather(1, nxt).squeeze(1))
            log_ref.append(a)
        del stepper
        for name, policy in plan.items():
            hooks.set_policy(**policy)
            stepper = rm.Stepper(model)
            store.update({f"kl_{name}": [], f"agree_{name}": [], f"nll_{name}": []})
            for index, start in enumerate(range(0, len(ids), cli.chunk)):
                piece = tensor[start:start + cli.chunk].unsqueeze(0)
                hidden = stepper(piece, start)
                low, high = spans[index]
                if high <= low:
                    continue
                a = log_ref[index]
                c = torch.log_softmax(model.lm_head(hidden[low:high]).float().to("cuda"), dim=-1)
                nxt = tensor[start + low + 1:start + high + 1].to("cuda").unsqueeze(1)
                store[f"kl_{name}"].append((a.exp() * (a - c)).sum(-1))
                store[f"agree_{name}"].append(a.argmax(-1) == c.argmax(-1))
                store[f"nll_{name}"].append(-c.gather(1, nxt).squeeze(1))
                del c
            del stepper
        hooks.set_policy()
        arrays = {key: torch.cat(parts).double().cpu().numpy().astype(np.float32) for key, parts in store.items()}
        assert arrays["kl_INT4"].shape[0] == len(ids) - first
        np.savez_compressed(target, **arrays)
        del log_ref, store
        torch.cuda.empty_cache()
        print(f"[mx_tf] {count + 1} {row['id']} {len(ids)} tokens KL INT4 {arrays['kl_INT4'].mean():.4f} Vfloat_all {arrays['kl_Vfloat_all'].mean():.4f} "
              f"MX_RNE_all {arrays['kl_MX_RNE_all'].mean():.4f} MX_DC_all {arrays['kl_MX_DC_all'].mean():.4f} MX_W_all {arrays['kl_MX_W_all'].mean():.4f} "
              f"Vstar@0 {arrays['kl_Vstar@0'].mean():.4f} Vstar@9 {arrays['kl_Vstar@9'].mean():.4f} {(time.time() - started) / 60:.1f} min", flush=True)
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
