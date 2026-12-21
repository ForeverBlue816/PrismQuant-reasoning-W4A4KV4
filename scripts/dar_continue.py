#!/usr/bin/env python3
"""Free continuation after one activation-quantization error (task of 2026-12-21, section 7.1).

Backbone, sites, error and candidates as in scripts/dar_perturb.py. One position per sequence, fixed before anything
is run: the middle one of the three quartile points of dar_perturb.positions_for. The clean prefix up to t - 1 is
shared; at t the real error of a candidate is applied once at one layer; from t on every row generates on its own
with the project's sampler (rq_common._sample: temperature, nucleus) and THE SAME uniform number at every step
(paired random numbers, one stream per sequence and seed), for --steps tokens or until EOS. No error after t.

Rows of a batch: clean, blank (a second clean row: must never leave the clean row), then the candidates.
Per row: the generated tokens, the first step at which the token differs from the clean row's, the step of EOS,
the share of repeated 8-grams. After the first divergence the histories differ; nothing is compared position by
position beyond it.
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
import pq_pipeline  # noqa: E402,F401
import rq_common as rq  # noqa: E402
import dar_perturb  # noqa: E402
import dar_wak  # noqa: E402


def repeated_share(tokens: list[int], n: int = 8) -> float:
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return 0.0 if not grams else 1.0 - len(set(grams)) / len(grams)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--tag", default="c0")
    parser.add_argument("--site", default="down", choices=list(dar_perturb.SITES))
    parser.add_argument("--sequences", required=True)
    parser.add_argument("--rows", type=int, nargs="*")
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--candidates", nargs="+", default=["c0", "haar"])
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    exp_root = HERE.parent
    out = exp_root / cli.out
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    path = rq.snapshot_path(rq.MODELS[cli.model]["id"])
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    stop = rq.eos_ids(model, tokenizer)
    sampling = rq.MODELS[cli.model]["sampling"]
    rotations = dar_perturb.Rotations(cli.model, cli.tag, model.config, exp_root)
    label = dar_perturb.SITES[cli.site]
    blocks = model.model.layers
    names = ["clean", "blank"] + list(cli.candidates)
    rows = dar_wak.load_rows(cli, exp_root)
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "rows": names, "layers": cli.layers, "site": cli.site, "sampling": sampling,
            "position": "middle quartile point of dar_perturb.positions_for", "sequences": [row["id"] for row in rows],
            "started": time.strftime("%F %T"), **rq.environment_record()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    state = {"capture": None, "apply": None}
    spec = {layer: dar_perturb.site_modules(blocks[layer], cli.site) for layer in cli.layers}

    def enter(layer):
        def hook(_module, inputs):
            if state["capture"] is not None:
                state["capture"][layer] = inputs[0][:, 0, :].detach().clone()
        return hook

    def leave(layer):
        def hook(_module, _inputs, output):
            if cli.site != "down" and state["capture"] is not None:
                state["capture"][layer] = output[:, 0, :].detach().clone()
            if state["apply"] is not None and state["apply"][0] == layer:
                output = output.clone()
                if cli.site == "down":
                    output[:, 0, :] += state["apply"][1].to(output.dtype)
                else:
                    output[:, 0, :] = state["apply"][1].to(output.dtype)
                return output
        return hook

    for layer in cli.layers:
        module, on_input, _where, _weight = spec[layer]
        if on_input:
            module.register_forward_pre_hook(enter(layer))
        module.register_forward_hook(leave(layer))
    started = time.time()
    for count, row in enumerate(rows):
        target = out / f"{row['id']}.json"
        if target.exists():
            continue
        ids = torch.tensor(row["ids"], dtype=torch.long)
        _main, long = dar_perturb.positions_for(row["id"], row["measure_start"], len(ids), 8)
        t = long[1]
        cache, done = DynamicCache(), 0
        while done < t:
            piece = ids[done:min(done + 512, t)].unsqueeze(0).to("cuda")
            positions = torch.arange(done, done + piece.shape[1], device="cuda").unsqueeze(0)
            cache = model.model(input_ids=piece, position_ids=positions, past_key_values=cache, use_cache=True).past_key_values
            done += piece.shape[1]
        state["capture"] = {}
        dar_perturb.window(model, cache, ids[t:t + 1], t, 1)
        x_clean, state["capture"] = state["capture"], None
        result = {"id": row["id"], "t": t, "layers": {}}
        for layer in cli.layers:
            x = x_clean[layer][0].float()
            _module, _on_input, where, norm_weight = spec[layer]
            scale = torch.ones_like(x) if norm_weight is None else norm_weight.float()
            changes = [torch.zeros_like(x), torch.zeros_like(x)]
            for name in cli.candidates:
                x_hat, _spread, _trip = rotations.qdq(name, layer, x / scale, label)
                changes.append(x_hat * scale - x)
            changes = torch.stack(changes)
            first = changes @ where.weight.float().T if cli.site == "down" else x.unsqueeze(0) + changes
            batch = first.shape[0]
            per_seed = {}
            for seed in cli.seeds:
                generator = torch.Generator(device="cpu").manual_seed(
                    int(hashlib.sha256(f"dar-continue-{dar_perturb.SEED}-{row['id']}-{seed}".encode()).hexdigest()[:15], 16))
                uniforms = torch.rand(cli.steps, generator=generator, dtype=torch.float64)
                branch = dar_perturb.branch_cache(cache, batch)
                tokens = ids[t:t + 1].unsqueeze(0).expand(batch, 1).to("cuda")
                generated = torch.zeros((batch, cli.steps), dtype=torch.long)
                ended = torch.full((batch,), -1, dtype=torch.long)
                for step in range(cli.steps):
                    state["apply"] = (layer, first) if step == 0 else None
                    positions = torch.full((batch, 1), t + step, device="cuda")
                    output = model.model(input_ids=tokens, position_ids=positions, past_key_values=branch, use_cache=True)
                    state["apply"] = None
                    branch = output.past_key_values
                    logits = model.lm_head(output.last_hidden_state[:, -1, :]).float()
                    picked = rq._sample(logits, uniforms[step].expand(batch).to("cuda"), sampling["temperature"], sampling["top_p"], sampling["top_k"])
                    generated[:, step] = picked.cpu()
                    for b in range(batch):
                        if ended[b] < 0 and int(picked[b]) in stop:
                            ended[b] = step
                    if bool((ended >= 0).all()):
                        generated = generated[:, :step + 1]
                        break
                    tokens = picked.unsqueeze(1)
                del branch
                rows_out = {}
                clean = generated[0].tolist()
                clean = clean[:int(ended[0]) + 1] if ended[0] >= 0 else clean
                for b, name in enumerate(names):
                    own = generated[b].tolist()
                    own = own[:int(ended[b]) + 1] if ended[b] >= 0 else own
                    limit = min(len(own), len(clean))
                    differ = [i for i in range(limit) if own[i] != clean[i]]
                    first_step = differ[0] if differ else (limit if len(own) != len(clean) else -1)
                    rows_out[name] = {"first_divergence": first_step, "eos_step": int(ended[b]), "length": len(own),
                                      "repeated_8gram_share": repeated_share(own), "tokens": own}
                per_seed[str(seed)] = rows_out
            result["layers"][str(layer)] = per_seed
        target.write_text(json.dumps(result))
        line = " ".join(f"L{layer}: " + ",".join(str(result["layers"][str(layer)][str(cli.seeds[0])][n]["first_divergence"]) for n in names[1:]) for layer in cli.layers)
        print(f"[dar_continue] {count + 1}/{len(rows)} {row['id']} t={t} first divergence (blank, candidates) {line} {(time.time() - started) / 60:.1f} min", flush=True)
        del cache
        torch.cuda.empty_cache()
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
