"""V-only rounding variants of the PrismQuant W4A4KV4 runtime (lattice rounding of the V cache).

The reference runtime quantizes the rotated value vector of every token and KV head as one group of head_dim numbers:
y = (x - z) / s with fp16 scale s and offset z from the group's minimum and maximum, code q = clamp(round(y), 0, 15),
x_hat = q s + z. The most recent 32 tokens are read at full precision. This module changes only how q is chosen for
the values outside that window; the scale, the offset, the clipping, the dequantization, the K path, the window, the
weights and the activation quantizers are the pipeline's own.

  nearest  the pipeline's rounding, reimplemented here so that the three modes share one code path (variant A)
  joint    codes with the integer sum closest to sum(y): floor every y, then add one to the k = round(sum y) -
           sum floor(y) entries with the largest fractional parts, ties by channel index (variant B). The group
           mean of the clipped input is kept to within s / (2 g).
  signed   the same after reflecting a fixed half of the channels, y -> 15 - y, and reflecting the codes back
           (variant C): protects the direction of that sign vector instead of the constant vector. One mask per
           layer and KV head from a fixed seed, reused for every token and prompt.

Degenerate groups (zero range, or a scale that rounds to zero in fp16) keep the pipeline's own branch in every mode.
Nothing is stored beyond the 4-bit codes, the scale and the offset.

Switches (pq_pipeline.load_runtime quant_config): w4a4kv4_vnearest, w4a4kv4_vjoint, w4a4kv4_vsign (mask seed 0),
w4a4kv4_vsign1, w4a4kv4_vsign2. The default w4a4kv4 does not touch this module.
"""
from __future__ import annotations

import torch

CONFIGS = {"w4a4kv4_vnearest": ("nearest", None), "w4a4kv4_vjoint": ("joint", None),
           "w4a4kv4_vsign": ("signed", 0), "w4a4kv4_vsign1": ("signed", 1), "w4a4kv4_vsign2": ("signed", 2)}
SIGN_BASE = 20261214
QMAX = 15


def sign_mask(seed: int, layer: int, head: int, group: int) -> torch.Tensor:
    """Fixed +-1 mask for one layer and KV head: half of the channels are -1 (even group size)."""
    generator = torch.Generator().manual_seed(SIGN_BASE + 1_000_003 * seed + 1_009 * layer + head)
    signs = torch.ones(group)
    signs[torch.randperm(group, generator=generator)[: group // 2]] = -1
    return signs


def joint_codes(y: torch.Tensor, flip: torch.Tensor | None = None) -> torch.Tensor:
    """Integer codes on the last axis for normalized values y (any float dtype; computed in float64).

    flip: bool, broadcastable to y; True marks the channels reflected for the signed variant."""
    v = y.double().clamp(0, QMAX)
    if flip is not None:
        v = torch.where(flip, QMAX - v, v)
    low = v.floor()
    fraction = v - low
    count = torch.round(v.sum(-1, keepdim=True)) - low.sum(-1, keepdim=True)
    order = torch.argsort(-fraction, dim=-1, stable=True)          # largest fractional part first, ties by channel index
    rank = torch.argsort(order, dim=-1)
    codes = low + (rank < count)
    if flip is not None:
        codes = torch.where(flip, QMAX - codes, codes)
    return codes


def v_qdq(base, value: torch.Tensor, group: int, mode: str, flip: torch.Tensor | None = None, detail: bool = False):
    """Quantize-dequantize value over groups of `group` on the last axis.

    The first lines are nar.experiment.dynamic_asym_int4 operation for operation; only the choice of the codes
    differs between the modes. With detail=True also returns scale, offset, the normalized input, the nearest codes,
    the codes used and the degenerate-group mask (all in the grouped shape)."""
    original_dtype = value.dtype
    xg = base.group_view(value.float(), group)
    lo = xg.amin(dim=-1, keepdim=True)
    hi = xg.amax(dim=-1, keepdim=True)
    raw_scale = (hi - lo) / QMAX
    scale16 = torch.where(raw_scale > 0, raw_scale, torch.ones_like(raw_scale)).to(torch.float16)
    degenerate = ~(raw_scale > 0) | ~(scale16 > 0)
    scale16 = torch.where(scale16 > 0, scale16, torch.ones_like(scale16))
    zero16 = lo.to(torch.float16)
    scale = scale16.float()
    zero = zero16.float()
    y = (xg - zero) / scale
    nearest = torch.round(y).clamp_(0, QMAX)
    if mode == "nearest":
        q = nearest
    elif mode in ("joint", "signed"):
        if (flip is None) != (mode == "joint"):
            raise ValueError("signed needs a mask, joint takes none")
        q = torch.where(degenerate, nearest, joint_codes(y, flip).to(y.dtype))
    else:
        raise ValueError(mode)
    deq = (q * scale + zero).reshape_as(value).to(original_dtype)
    if detail:
        return deq, {"scale": scale, "zero": zero, "y": y, "nearest": nearest, "codes": q, "degenerate": degenerate}
    return deq


def audit_update(audit: dict, info: dict, flip: torch.Tensor | None, path: str) -> None:
    """Counters of one V write (tests): groups, changed codes, clipping, the sum constraint, one example."""
    y, q, nearest, live = info["y"], info["codes"], info["nearest"], ~info["degenerate"]
    clipped = y.double().clamp(0, QMAX)
    changed = (q != nearest) & live
    error = q.double() - clipped
    if flip is not None:
        error = torch.where(flip, -error, error)
    entry = audit.setdefault(path, {"writes": 0, "groups": 0, "degenerate_groups": 0, "elements": 0, "codes_changed": 0,
                                    "groups_changed": 0, "clipped_elements": 0, "code_min": QMAX, "code_max": 0,
                                    "max_abs_protected_sum_error": 0.0, "max_abs_nearest_sum_error": 0.0, "example": None})
    entry["writes"] += 1
    entry["groups"] += int(live.sum())
    entry["degenerate_groups"] += int((~live).sum())
    entry["elements"] += int(live.sum()) * y.shape[-1]
    entry["codes_changed"] += int(changed.sum())
    entry["groups_changed"] += int(changed.any(-1).sum())
    entry["clipped_elements"] += int((((y < 0) | (y > QMAX)) & live).sum())
    if q.numel():
        entry["code_min"] = min(entry["code_min"], int(q.min()))
        entry["code_max"] = max(entry["code_max"], int(q.max()))
        protected = (error.sum(-1) * live.squeeze(-1)).abs()
        entry["max_abs_protected_sum_error"] = max(entry["max_abs_protected_sum_error"], float(protected.max()))
        plain = nearest.double() - clipped
        if flip is not None:
            plain = torch.where(flip, -plain, plain)
        entry["max_abs_nearest_sum_error"] = max(entry["max_abs_nearest_sum_error"],
                                                 float((plain.sum(-1) * live.squeeze(-1)).abs().max()))
    if entry["example"] is None and bool(changed.any()):
        where = changed.any(-1).nonzero()[0]
        pick = tuple(int(i) for i in where)
        channels = changed[pick].nonzero().flatten()[:8]
        entry["example"] = {
            "group_index": list(pick), "channels_changed_in_group": int(changed[pick].sum()),
            "first_changed_channels": channels.tolist(),
            "y": [round(float(v), 4) for v in clipped[pick][channels]],
            "nearest_codes": [int(v) for v in nearest[pick][channels]], "codes": [int(v) for v in q[pick][channels]],
            "sum_y": float(clipped[pick].sum()), "sum_nearest": int(nearest[pick].sum()), "sum_codes": int(q[pick].sum()),
            "signed_sum_y": None if flip is None else float(torch.where(flip.expand_as(clipped)[pick], -clipped[pick], clipped[pick]).sum()),
        }


def build(e14, base, mode: str, seed: int | None = None, incremental: bool = False):
    """Hooks class with the V rounding `mode`. incremental=False: the reference path (every call quantizes the whole
    context); True: the incremental decoding path of pq_fast_runtime on top of it (multi-token calls go to the
    reference path of this class)."""

    class VRound(e14.RuntimeHooks):
        v_mode, v_seed = mode, seed

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.layer_of: dict[int, int] = {}
            self._flip: dict[tuple, torch.Tensor] = {}
            self.v_audit: dict | None = None        # tests: counters per path
            self.v_keep_weights = False             # tests: keep the attention weights of the last reference call
            self.last_weights = None

        def install(self) -> None:
            super().install()
            for layer, block in enumerate(self.model.model.layers):
                self.layer_of[id(block.self_attn)] = layer

        def set_mode(self, v_mode: str, v_seed: int | None = None) -> None:
            self.v_mode, self.v_seed = v_mode, v_seed
            if hasattr(self, "reset"):
                self.reset()                        # cached quantized values belong to the previous mode

        def v_flip(self, module, kv_heads: int, device) -> torch.Tensor | None:
            if self.v_mode != "signed":
                return None
            layer, group = self.layer_of[id(module)], self.rotations.head_dim
            key = (self.v_seed, layer, kv_heads, str(device))
            if key not in self._flip:
                masks = torch.stack([sign_mask(self.v_seed, layer, head, group) for head in range(kv_heads)])
                self._flip[key] = (masks < 0).view(1, kv_heads, 1, 1, group).to(device)
            return self._flip[key]

        def value_qdq(self, module, value: torch.Tensor, path: str = "reference") -> torch.Tensor:
            """value: [batch, kv_heads, tokens, head_dim], rotated, before quantization."""
            flip = self.v_flip(module, value.shape[1], value.device)
            if self.v_audit is None:
                return v_qdq(base, value, self.rotations.head_dim, self.v_mode, flip)
            deq, info = v_qdq(base, value, self.rotations.head_dim, self.v_mode, flip, detail=True)
            audit_update(self.v_audit, info, flip, path)
            return deq

        def attention(self, module, query, key, value, attention_mask, **kwargs):
            """e14.RuntimeHooks.attention with one change: the V quantizer is self.value_qdq."""
            from transformers.models.llama.modeling_llama import repeat_kv

            scaling = kwargs.get("scaling", getattr(module, "scaling", self.rotations.head_dim ** -0.5))
            key_full_mask, value_full_mask = e14._residual_masks(query.shape[-2], key.shape[-2], query.device)
            if attention_mask is not None and attention_mask.dtype == torch.bool:
                attention_mask = torch.zeros(attention_mask.shape, dtype=query.dtype, device=query.device
                                             ).masked_fill_(~attention_mask, torch.finfo(query.dtype).min)
            quantized_key = e14._kivi_key_qdq(key, e14._key_validity(attention_mask, key.shape[0], key.shape[-2]))
            quantized_value = self.value_qdq(module, value)
            key = repeat_kv(key, module.num_key_value_groups)
            value = repeat_kv(value, module.num_key_value_groups)
            quantized_key = repeat_kv(quantized_key, module.num_key_value_groups)
            quantized_value = repeat_kv(quantized_value, module.num_key_value_groups)

            weights = torch.matmul(query, quantized_key.transpose(-1, -2))
            correction = torch.matmul(query, (key - quantized_key).transpose(-1, -2))
            weights.add_(correction.masked_fill_(~key_full_mask, 0)).mul_(scaling)
            causal = torch.arange(key.shape[-2], device=query.device).unsqueeze(0) <= torch.arange(
                key.shape[-2] - query.shape[-2], key.shape[-2], device=query.device).unsqueeze(1)
            weights.masked_fill_(~causal.unsqueeze(0).unsqueeze(0), torch.finfo(weights.dtype).min)
            if attention_mask is not None:
                weights.add_(attention_mask[..., : key.shape[-2]])
            weights = torch.nn.functional.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
            if self.v_keep_weights:
                self.last_weights = weights

            output = torch.matmul(weights, quantized_value)
            recent_weights = weights.masked_fill(~value_full_mask, 0)
            output.add_(torch.matmul(recent_weights, value - quantized_value))
            return output.transpose(1, 2).contiguous(), None

    if not incremental:
        return VRound
    import pq_fast_runtime

    class VRoundIncremental(pq_fast_runtime.build(e14, base, "kivi", hooks_base=VRound)):
        def _value_qdq(self, module, tensor):
            return self.value_qdq(module, tensor, path="incremental")

    return VRoundIncremental
