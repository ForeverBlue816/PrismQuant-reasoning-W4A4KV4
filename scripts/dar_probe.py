#!/usr/bin/env python3
"""Gradient probe of the future effect of one error (task of 2026-12-21, section 6.2; configs/dar/freeze.json
section_6_2 and amendment 3).

Same backbone, sites, sequences and positions as scripts/dar_perturb.py. At position t of layer L a zero tensor z is
added at the injection point (down: the output of down_proj; gateup, qkv: the output of the RMSNorm that feeds the
entry) and the window t .. t + 64 is run with gradients on the clean prefix cache. For every probe

    y_k ~ p_clean(. | u_<=t+k)  (sampled, no gradient),   s_k = +-1
    g_fut = d/dz  sum_{k=1..64} s_k log p_k(y_k) / sqrt(64)
    g_now = d/dz  s_0 log p_0(y_0)

so that E[(g_fut^T e)^2] = e^T G+ e with G+ = mean_k J_k^T F_k J_k, and 0.5 (g^T e)^2 estimates D+ (D0 for g_now) of a
small error e at the injection point. Nothing here knows a candidate: the gradients are stored, the scores are formed
in scripts/analysis/dar_select.py from the errors stored by dar_perturb.py.

Check written per sequence (first position, every layer): the loss of probe 0 is evaluated again with z = a g / |g|,
a chosen so that the predicted change is 0.01; predicted and actual change are stored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dar_perturb  # noqa: E402
import dar_wak  # noqa: E402
import rq_common as rq  # noqa: E402

H = dar_perturb.H_MAIN


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--site", default="down", choices=list(dar_perturb.SITES))
    parser.add_argument("--sequences", required=True)
    parser.add_argument("--rows", type=int, nargs="*")
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--positions", type=int, default=8)
    parser.add_argument("--probes", type=int, default=4)
    parser.add_argument("--probe-batch", type=int, help="probes per forward pass (default: all; 1 for M2 on a 48 GB card)")
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    exp_root = HERE.parent
    out = exp_root / cli.out
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForCausalLM, DynamicCache
    model = AutoModelForCausalLM.from_pretrained(rq.snapshot_path(rq.MODELS[cli.model]["id"]), torch_dtype=torch.float32).cuda().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    blocks = model.model.layers
    rows = dar_wak.load_rows(cli, exp_root)
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "layers": cli.layers, "site": cli.site, "H": H, "probes": cli.probes,
            "seed": dar_perturb.SEED, "sequences": [row["id"] for row in rows], "started": time.strftime("%F %T"), **rq.environment_record()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    state = {"layer": None, "z": None}

    def leave(layer):
        def hook(_module, _inputs, output):
            if state["layer"] == layer:
                pad = torch.zeros_like(output[:, 1:, :])
                return output + torch.cat([state["z"].unsqueeze(1).to(output.dtype), pad], dim=1)
        return hook

    for layer in cli.layers:
        target = blocks[layer].mlp.down_proj if cli.site == "down" else dar_perturb.site_modules(blocks[layer], cli.site)[0]
        target.register_forward_hook(leave(layer))
    hidden_size = model.config.hidden_size
    started = time.time()
    for count, row in enumerate(rows):
        path = out / f"{row['id']}.npz"
        if path.exists():
            continue
        ids = torch.tensor(row["ids"], dtype=torch.long)
        main_pos, _long = dar_perturb.positions_for(row["id"], row["measure_start"], len(ids), cli.positions)
        cache, done = DynamicCache(), 0
        g_now, g_fut, checks = [], [], []
        for rank, t in enumerate(sorted(main_pos)):
            with torch.no_grad():
                while done < t:
                    piece = ids[done:min(done + 512, t)].unsqueeze(0).to("cuda")
                    positions = torch.arange(done, done + piece.shape[1], device="cuda").unsqueeze(0)
                    cache = model.model(input_ids=piece, position_ids=positions, past_key_values=cache, use_cache=True).past_key_values
                    done += piece.shape[1]
            tokens = ids[t:t + H + 1]
            now_layers, fut_layers = [], []
            for layer in cli.layers:
                seed = int(hashlib.sha256(f"dar-probe-{dar_perturb.SEED}-{row['id']}-{t}-{layer}".encode()).hexdigest()[:15], 16)
                generator = torch.Generator(device="cuda").manual_seed(seed)

                def losses(z):
                    state.update(layer=layer, z=z)
                    hidden = dar_perturb.window(model, cache, tokens, t, z.shape[0])
                    state.update(layer=None, z=None)
                    return torch.log_softmax(model.lm_head(hidden).double(), dim=-1)          # [probe, H + 1, vocabulary]

                parts_now, parts_fut = [], []
                step_size = cli.probe_batch or cli.probes
                for first in range(0, cli.probes, step_size):
                    count_here = min(step_size, cli.probes - first)
                    z = torch.zeros((count_here, hidden_size), device="cuda", requires_grad=True)
                    with torch.enable_grad():
                        lp = losses(z)
                        with torch.no_grad():
                            y = torch.multinomial(lp.detach().exp().reshape(-1, lp.shape[-1]).float(), 1, generator=generator).reshape(count_here, H + 1, 1)
                            signs = (torch.randint(0, 2, (count_here, H + 1), device="cuda", generator=generator) * 2 - 1).double()
                        picked = lp.gather(-1, y).squeeze(-1) * signs                              # [probe, H + 1]
                        loss_now = picked[:, 0].sum()
                        loss_fut = picked[:, 1:].sum() / (H ** 0.5)
                        parts_now.append(torch.autograd.grad(loss_now, z, retain_graph=True)[0])
                        parts_fut.append(torch.autograd.grad(loss_fut, z)[0])
                    if rank == 0 and first == 0:
                        with torch.no_grad():
                            base_value = float(picked[0, 1:].sum() / (H ** 0.5))
                            g = parts_fut[0][0]
                            step = 0.01 / float(g.norm())
                            shifted = torch.zeros_like(z)
                            shifted[0] = g / g.norm() * step
                            lp_shift = losses(shifted)
                            value = float((lp_shift.gather(-1, y).squeeze(-1) * signs)[0, 1:].sum() / (H ** 0.5))
                            checks.append({"id": row["id"], "t": t, "layer": layer, "predicted_change": 0.01, "actual_change": value - base_value,
                                           "gradient_norm": float(g.norm()), "step_norm": step})
                            del lp_shift
                    del lp, picked
                grad_now, grad_fut = torch.cat(parts_now), torch.cat(parts_fut)
                now_layers.append(grad_now.float().cpu())
                fut_layers.append(grad_fut.float().cpu())
            g_now.append(torch.stack(now_layers))
            g_fut.append(torch.stack(fut_layers))
        np.savez_compressed(path, t_main=np.array(sorted(main_pos)), g_now=torch.stack(g_now).numpy(), g_fut=torch.stack(g_fut).numpy())   # [position, layer, probe, hidden]
        (out / f"{row['id']}.check.json").write_text(json.dumps(checks, indent=1))
        print(f"[dar_probe] {count + 1}/{len(rows)} {row['id']} check " + " ".join(f"L{c['layer']}: {c['actual_change']:.4f}" for c in checks)
              + f" {(time.time() - started) / 60:.1f} min", flush=True)
        del cache
        torch.cuda.empty_cache()
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
