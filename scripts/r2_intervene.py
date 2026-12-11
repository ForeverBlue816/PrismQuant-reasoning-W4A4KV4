"""Round 2, parts B and C: closed-form interventions applied to a loaded model (BF16 or PrismQuant).

An intervention file (JSON, written by scripts/analysis/r2_interventions.py) may hold:

  attention_scale   [layers][heads]  factor on the pre-softmax scores of each head. Applied to the output of
                                     q_proj (the scores are linear in the query), which equals folding the
                                     factor into the rows of W_Q and its bias.
  norm_scale        [2 * layers + 1] factor on the output of each RMSNorm (index 2l: first norm of layer l,
                                     2l + 1: second norm, last: final norm); equals scaling the norm's weight.
  norm_noise        path of an .npy  [2 * layers + 1, width] per-channel variance of noise added after each
                                     RMSNorm, in units of the unit-rms state, orthogonal to the state of each
                                     token; the signal itself is left as it is.
  norm_offset       path of an .npy  [2 * layers + 1, width] constant added after each RMSNorm, in units of the
                                     unit-rms state (multiplied by the norm's weight): the measured mean error
                                     of the quantized model at that norm, per channel (B5).
  norm_floor        {c0, gain}       each [2 * layers + 1]: the RMSNorm divides by sqrt(max(rms(x)^2 - c0, 0.5 * rms(x)^2))
                                     instead of rms(x), and its output is multiplied by gain.
  temperature       sampling temperature replacing the model card's.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def apply(model, path: str, seed: int = 0) -> dict:
    spec = json.loads(Path(path).read_text())
    layers = model.model.layers
    config = model.config
    heads = config.num_attention_heads
    applied = {"file": str(path), "name": spec.get("name"), "source": spec.get("source")}
    if spec.get("attention_scale") is not None:
        table = torch.tensor(spec["attention_scale"], dtype=torch.float32)
        assert table.shape == (len(layers), heads), table.shape
        if getattr(layers[0].self_attn, "q_norm", None) is not None:
            raise NotImplementedError("attention_scale: q_proj is followed by a normalization in this architecture")
        for index, block in enumerate(layers):
            factors = table[index]

            def hook(_module, _inputs, output, factors=factors):
                shape = output.shape
                scaled = output.reshape(*shape[:-1], heads, -1) * factors.to(output).view(heads, 1)
                return scaled.reshape(shape)
            block.self_attn.q_proj.register_forward_hook(hook)
        applied["attention_scale"] = {"min": float(table.min()), "max": float(table.max()), "mean": float(table.mean())}
    norms = [norm for block in layers for norm in (block.input_layernorm, block.post_attention_layernorm)] + [model.model.norm]
    scale = spec.get("norm_scale")
    variance = np.load(spec["norm_noise"]) if spec.get("norm_noise") else None
    if scale is not None or variance is not None:
        assert scale is None or len(scale) == len(norms)
        assert variance is None or variance.shape[0] == len(norms)
        generator = torch.Generator(device="cuda").manual_seed(seed)
        for index, norm in enumerate(norms):
            factor = None if scale is None else float(scale[index])
            sigma = None if variance is None else torch.tensor(variance[index], dtype=torch.float32, device="cuda").sqrt()

            def hook(module, inputs, output, factor=factor, sigma=sigma):
                if sigma is not None:
                    weight = module.weight.float()
                    state = inputs[0].float()
                    unit = state * torch.rsqrt(state.pow(2).mean(-1, keepdim=True) + 1e-6)     # the state at unit rms
                    noise = torch.randn(unit.shape, generator=generator, device=unit.device) * sigma
                    noise = noise - (noise * unit).sum(-1, keepdim=True) / unit.pow(2).sum(-1, keepdim=True) * unit
                    output = (output.float() + weight * noise).to(output.dtype)
                if factor is not None:
                    output = output * factor
                return output
            norm.register_forward_hook(hook)
        if scale is not None:
            applied["norm_scale"] = {"min": float(min(scale)), "max": float(max(scale)), "mean": float(np.mean(scale))}
        if variance is not None:
            applied["norm_noise"] = {"file": spec["norm_noise"], "mean_variance": float(variance.mean())}
    if spec.get("norm_offset"):
        offsets = np.load(spec["norm_offset"])
        assert offsets.shape[0] == len(norms)
        for index, norm in enumerate(norms):
            def hook(module, _inputs, output, offset=torch.tensor(offsets[index], dtype=torch.float32, device="cuda")):
                return (output.float() + module.weight.float() * offset).to(output.dtype)
            norm.register_forward_hook(hook)
        applied["norm_offset"] = {"file": spec["norm_offset"], "rms": float(np.sqrt((offsets ** 2).mean()))}
    if spec.get("norm_floor") is not None:
        floors, gains = spec["norm_floor"]["c0"], spec["norm_floor"]["gain"]
        assert len(floors) == len(gains) == len(norms)
        for index, norm in enumerate(norms):
            def hook(module, inputs, output, floor=float(floors[index]), gain=float(gains[index])):
                state = inputs[0].float()
                power = state.pow(2).mean(-1, keepdim=True)
                scaled = state * torch.rsqrt(torch.maximum(power - floor, 0.5 * power) + 1e-6) * gain
                return (module.weight.float() * scaled).to(output.dtype)
            norm.register_forward_hook(hook)
        applied["norm_floor"] = {"mean_c0": float(np.mean(floors)), "mean_gain": float(np.mean(gains))}
    if spec.get("temperature") is not None:
        applied["temperature"] = float(spec["temperature"])
    return applied
