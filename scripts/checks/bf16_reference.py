#!/usr/bin/env python3
"""Check: does the BF16 reference give the same distribution whichever way the sequence is fed?

One sequence, BF16 probability of every generated token, computed five ways: one forward pass (default
attention), chunks of 512 with a KV cache (default and eager attention), token by token with a KV cache,
and one forward pass in float32.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rq_common as rq  # noqa: E402
from transformers import AutoModelForCausalLM, DynamicCache  # noqa: E402

row = json.loads(open(sys.argv[1]).readline())
limit = int(sys.argv[2])
ids = row["ids"][:row["measure_start"] + limit]
first = row["measure_start"]
tensor = torch.tensor(ids).unsqueeze(0).cuda()
path = rq.snapshot_path(rq.MODELS["m1"]["id"])


@torch.inference_mode()
def probabilities(model, chunk):
    out = []
    if chunk is None:
        logits = model(input_ids=tensor).logits[0].float()
    else:
        cache, parts = DynamicCache(), []
        for start in range(0, len(ids), chunk):
            piece = tensor[:, start:start + chunk]
            positions = torch.arange(start, start + piece.shape[1]).unsqueeze(0).cuda()
            result = model.model(input_ids=piece, position_ids=positions, past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            parts.append(model.lm_head(result.last_hidden_state[0]).float())
        logits = torch.cat(parts)
    logp = torch.log_softmax(logits[first - 1:len(ids) - 1], dim=-1)
    return logp.gather(1, tensor[0, first:].unsqueeze(1)).squeeze(1).exp().cpu().numpy()


results = {}
for name, dtype, attention, chunk in (("full bf16", torch.bfloat16, None, None), ("chunk512 bf16", torch.bfloat16, None, 512),
                                      ("chunk512 bf16 eager", torch.bfloat16, "eager", 512),
                                      ("token-by-token bf16", torch.bfloat16, None, 1), ("full fp32", torch.float32, None, None)):
    kwargs = {"attn_implementation": attention} if attention else {}
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **kwargs).cuda().eval()
    results[name] = probabilities(model, chunk)
    del model
    torch.cuda.empty_cache()
    p = results[name]
    print(f"{name:22s} mean nll {-np.log(np.maximum(p, 1e-30)).mean():.4f}  share p<0.01 {np.mean(p < 0.01):.4f}  "
          f"p at 338/487/2290/2723: {[round(float(p[i]), 4) for i in (338, 487, 2290, 2723) if i < len(p)]}", flush=True)
base = results["full fp32"]
for name, p in results.items():
    print(f"{name:22s} max |p - p_fp32| {np.abs(p - base).max():.4f}  positions with |diff| > 0.2: {int((np.abs(p - base) > 0.2).sum())}")
