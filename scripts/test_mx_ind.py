#!/usr/bin/env python3
"""CPU tests of scripts/mx_ind.py against docs/2026-12-26/kit/mx_overlap.py and on a tiny random Qwen2."""
import sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "docs/2026-12-26/kit")]
import mx_ind as mi
import mx_overlap as kit

torch.manual_seed(0)
n = 60000
x = torch.randn(n, 64) * torch.exp2(torch.randint(-20, 20, (n, 1)).float())
x[: n // 3] = torch.randn(n // 3, 64) ** 3
x[n // 3: n // 2, 0] = 6 + torch.randint(0, 40, (n // 2 - n // 3,)) / 32      # inside and around the band
x[n // 3: n // 2, 1:] = torch.randint(-48, 49, (n // 2 - n // 3, 63)) / 8     # many exact ties
x[0] = 0
x = x.to(torch.bfloat16)
for mode in mi.MODES:
    codes, scale = kit.encode(x.float().numpy(), mode)
    reference = torch.from_numpy(kit.decode(codes, scale))
    mine = mi.qdq(x, mode)
    assert mine.dtype == torch.bfloat16 and torch.equal(mine.double(), reference), mode
    packed, exps = mi.encode(x, mode)
    assert torch.equal(packed, torch.from_numpy(kit.pack(codes))) and torch.equal(exps, torch.from_numpy(scale)), mode
    assert torch.equal(mi.decode(packed, exps), mine), mode
print("quantizers, packed codes and exponents equal the reference bit for bit:", mi.MODES)

from transformers import Qwen2Config, Qwen2ForCausalLM
config = Qwen2Config(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)
model = Qwen2ForCausalLM(config).to(torch.bfloat16).eval()
ids = torch.randint(0, 97, (1, 40))
with torch.no_grad():
    plain = model(ids).logits
    hooks = mi.Hooks(model, None)
    hooks.capture = {}
    assert torch.equal(plain, model(ids).logits) and hooks.calls == 8 and len(hooks.capture) == 8
    captured = dict(hooks.capture)
    hooks.close()
    hooks = mi.Hooks(model, "ordered")
    seen = {}
    for index, name, module in mi.linears(model):      # runs after the quantizing hook
        module.register_forward_pre_hook(lambda _m, a, key=(index, name): seen.__setitem__(key, a[0]))
    quantized = model(ids).logits
    assert hooks.calls == 8 and len(seen) == 14 and not torch.equal(plain, quantized)
    assert seen[0, "self_attn.q_proj"] is seen[0, "self_attn.k_proj"] is seen[0, "self_attn.v_proj"]
    assert seen[0, "mlp.gate_proj"] is seen[0, "mlp.up_proj"]
    assert torch.equal(seen[0, "self_attn.q_proj"][0], mi.qdq(captured[0, "qkv"], "ordered"))
    # nothing outlives the forward: inputs and quantized inputs are freed after their last linear
    import gc, weakref
    for handle in list(hooks.handles):
        handle.remove()
    hooks = mi.Hooks(model, "mid7")
    alive = []
    probes = [module.register_forward_pre_hook(lambda _m, a: alive.append(weakref.ref(a[0]))) for _i, _n, module in mi.linears(model)]
    seen.clear(); captured.clear()
    model(ids); seen.clear(); gc.collect()
    assert len(alive) == 14 and not any(ref() is not None for ref in alive)
print("hooks: off = identical logits; on = one shared quantization a site, seven linears a layer")
