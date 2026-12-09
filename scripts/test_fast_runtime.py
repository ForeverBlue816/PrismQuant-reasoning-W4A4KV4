#!/usr/bin/env python3
"""Step-by-step comparison of the incremental KV runtime with the reference hooks.

A left-padded batch of saved BF16 traces is teacher-forced one token at a time (the decoding
path) through the same quantized model under three sets of hooks, and the next-token logits
are compared at every step:

  reference vs incremental          what this test is for
  reference vs reference, batch 1   yardstick: how much the reference itself moves when only
                                    the batch composition changes
A row is dropped mid-way (KV-cache compaction) to exercise the state bookkeeping.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq_common as rq  # noqa: E402


@torch.inference_mode()
def forced_logits(model, tokenizer, rows, steps: int, drop_at: int | None, hooks):
    prompts = [tokenizer(row["prompt"], add_special_tokens=False)["input_ids"] for row in rows]
    device = model.model.embed_tokens.weight.device
    batch, width = len(rows), max(len(p) for p in prompts)
    ids = torch.zeros((batch, width), dtype=torch.long)
    mask = torch.zeros((batch, width + steps), dtype=torch.long)
    for row, prompt in enumerate(prompts):
        ids[row, width - len(prompt):] = torch.tensor(prompt)
        mask[row, width - len(prompt):] = 1
    ids, mask = ids.to(device), mask.to(device)
    position = (mask[:, :width].cumsum(-1) - 1).clamp_(min=0)
    logits, cache = rq._backbone_step(model, ids, mask[:, :width], position, rq._new_cache())
    next_position = position[:, -1] + 1
    alive = list(range(batch))
    out = {row: [logits[row].cpu()] for row in alive}
    for step in range(steps):
        if drop_at is not None and step == drop_at and len(alive) > 1:
            keep = [slot for slot in range(len(alive)) if slot != 1]
            index = torch.tensor(keep, device=device)
            cache.batch_select_indices(index)
            if hasattr(hooks, "select"):
                hooks.select(index)
            mask, next_position = mask[index], next_position[index]
            alive = [alive[slot] for slot in keep]
        tokens = torch.tensor([rows[row]["output_ids"][step] for row in alive], device=device)
        logits, cache = rq._backbone_step(model, tokens.unsqueeze(1), mask[:, :width + step + 1],
                                          next_position.unsqueeze(1), cache)
        next_position = next_position + 1
        for slot, row in enumerate(alive):
            out[row].append(logits[slot].cpu())
    return {row: torch.stack(values) for row, values in out.items()}


def compare(name, a, b):
    worst, mean, agree, kl, count = 0.0, 0.0, 0, 0.0, 0
    for row in a:
        steps = min(a[row].shape[0], b[row].shape[0])
        x, y = a[row][:steps].double(), b[row][:steps].double()
        worst = max(worst, float((x - y).abs().max()))
        mean += float((x - y).abs().mean()) * steps
        agree += int((x.argmax(-1) == y.argmax(-1)).sum())
        px = torch.log_softmax(x, -1)
        kl += float((px.exp() * (px - torch.log_softmax(y, -1))).sum(-1).sum())
        count += steps
    result = {"pair": name, "positions": count, "max_abs_logit_diff": worst, "mean_abs_logit_diff": mean / count,
              "top1_agreement": agree / count, "mean_kl": kl / count}
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--checkpoint", default="c0")
    parser.add_argument("--traces", required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    import pq_fast_runtime
    import pq_pipeline
    from nar import e14_w4a4kv4 as e14
    from nar import experiment as base

    rows = [json.loads(line) for line in open(args.traces) if line.strip()]
    rows = sorted((row for row in rows if row["n_tokens"] > args.steps + 8), key=lambda row: row["n_prompt_tokens"])
    rows = [rows[0], rows[len(rows) // 2], rows[-1]]          # three different prompt lengths -> padding
    tokenizer = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[args.model]["id"]))
    os.environ["RQ_FAST_RUNTIME"] = "0"
    model, hooks, info = pq_pipeline.load_runtime(args.model, args.checkpoint, "w4a4kv4")
    settings = dict(activation_kind=hooks.activation_kind, quantize_kv=True)
    rotations = hooks.rotations
    drop = args.steps // 2
    results = []

    reference = forced_logits(model, tokenizer, rows, args.steps, drop, hooks)
    single = forced_logits(model, tokenizer, rows[:1], args.steps, None, hooks)
    hooks.close()
    fast = pq_fast_runtime.build(e14, base, "kivi")(model, rotations, **settings)
    fast.install()
    incremental = forced_logits(model, tokenizer, rows, args.steps, drop, fast)
    fast.close()
    results.append(compare("kivi: reference vs incremental", reference, incremental))
    results.append(compare("kivi: reference batch 3 vs reference batch 1 (yardstick)", {0: reference[0]}, single))

    token_ref = pq_pipeline.per_token_kv_hooks(e14, base)(model, rotations, **settings)
    token_ref.install()
    reference = forced_logits(model, tokenizer, rows, args.steps, drop, token_ref)
    token_ref.close()
    token_fast = pq_fast_runtime.build(e14, base, "token")(model, rotations, **settings)
    token_fast.install()
    incremental = forced_logits(model, tokenizer, rows, args.steps, drop, token_fast)
    token_fast.close()
    results.append(compare("token: reference vs incremental", reference, incremental))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"command": " ".join(sys.argv), "steps": args.steps, "drop_row_at": drop,
                                          "prompt_tokens": [row["n_prompt_tokens"] for row in rows],
                                          "results": results, **rq.environment_record()}, indent=2, default=str))


if __name__ == "__main__":
    main()
