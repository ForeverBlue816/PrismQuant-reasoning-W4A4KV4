#!/usr/bin/env python3
"""V-only MXFP4 for the PrismQuant runtime (task of 2026-12-18): torch version of the supplied NumPy reference.

Reference: scripts/mx_ref/PrismQuant_MXFP4_V.py (quantize / dequantize) and scripts/mx_ref/fit_direction.py (encode).
This file repeats their arithmetic operation for operation in float64 on the device, so that whole sequences can be
encoded on the GPU; scripts/test_mxv.py compares codes, scale bytes and decoded values with the reference on real V.

Format: after R2 every KV head (128 values of one token) is cut along the channels into 4 blocks of 32; a block stores
32 E2M1 elements (sign, 2-bit exponent, 1-bit mantissa: 0, 0.5, 1, 1.5, 2, 3, 4, 6 times the scale) and one E8M0 scale
2^e, e = ceil(log2(amax / 6)) clipped to [-127, 127]. 17 bytes a block, 68 bytes a head, 4.25 bit a value. No offset.

Rounding policies (ids, one integer per block): 0 = nearest, ties to even (RNE); k = 1..32 = joint rounding that
protects the direction of row k-1 of the order-32 Hadamard matrix (row 0 = the constant direction): among the two
representable neighbours of every element, the codes whose error has the smallest component along the sign vector,
with a block SSE of at most (1 + eps) times the SSE of RNE; RNE itself when nothing better is feasible. Every policy
uses the same scale. The decoder needs the nibbles and the scale bytes only.

Runtime: build() returns a hooks class on top of scripts/pq_vround.py (INT4 nearest everywhere by default) whose
value_qdq, the one place where the pipeline quantizes V, uses per layer either INT4 (default), MXFP4 with a fixed table
(one row of 4 ids per KV head) or no quantization (V*). The time mask, the full-precision correction of the most
recent 32 tokens, K, the weights, A4 and R2 are the pipeline's own and are not touched.
"""
from __future__ import annotations

import torch

N = 32
LEVEL = (-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12)      # ticks of one half, before the scale
MAG = (0, 1, 2, 3, 4, 6, 8, 12)
_OFFSET = 400
_CONST: dict[str, dict] = {}


def hadamard(n: int = N) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.int8)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def _const(device) -> dict:
    key = str(device)
    if key not in _CONST:
        _CONST[key] = {
            "level": torch.tensor(LEVEL, dtype=torch.float64, device=device),
            "mag": torch.tensor(MAG, dtype=torch.float64, device=device),
            "pow2": torch.tensor([2.0 ** k for k in range(-_OFFSET, _OFFSET)], dtype=torch.float64, device=device),   # exact
            "hadamard": hadamard().to(device=device, dtype=torch.float64)}
    return _CONST[key]


def _prepare(xs: torch.Tensor, const: dict):
    """xs [n, 32] float64 (already multiplied by the signs). Returns exponent e, y in ticks, lower / upper neighbour
    and the RNE choice, as _prepare of the reference."""
    a = xs.abs().amax(dim=1)
    f, k = torch.frexp(a)                                     # a = f * 2**k, f in [0.5, 1)
    e = torch.where(a == 0, torch.full_like(k, -127), k - 3 + (f > 0.75).to(k.dtype)).clamp(-127, 127).long()
    y = xs * const["pow2"][(1 - e) + _OFFSET].unsqueeze(1)
    level = const["level"]
    h = torch.searchsorted(level, y.contiguous(), right=False).clamp(0, len(LEVEL) - 1)
    l = torch.where((h == 0) | (level[h] <= y), h, h - 1)
    lo, hi = level[l], level[h]
    dl, dh = (y - lo).abs(), (hi - y).abs()
    nearest = torch.where((dl < dh) | ((dl == dh) & ((l - 7).abs() % 2 == 0)), lo, hi)       # parity of the mantissa bit
    return e, y, lo, hi, nearest


def _solve(y, lo, hi, nearest, eps: float):
    """Dynamic programme over the total number of tick increments of a block, as _solve of the reference."""
    n = y.shape[0]
    diff = (hi - lo).long()
    width = int(diff.sum(dim=1).max()) + 1
    j = torch.arange(width, device=y.device).unsqueeze(0)
    inf = torch.tensor(float("inf"), dtype=torch.float64, device=y.device)
    cost = torch.full((n, width), float("inf"), dtype=torch.float64, device=y.device)
    cost[:, 0] = 0.0
    take = torch.empty((N, n, width), dtype=torch.bool, device=y.device)
    for i in range(N):
        prev = j - diff[:, i, None]
        down = cost + (lo[:, i, None] - y[:, i, None]).square()
        up = cost.gather(1, prev.clamp_min(0)) + (hi[:, i, None] - y[:, i, None]).square()
        up = torch.where(prev < 0, inf, up)
        take[i] = up < down
        cost = torch.minimum(up, down)
    baseline = (nearest - lo).sum(dim=1).long().unsqueeze(1)
    feasible = torch.isfinite(cost)
    if eps != float("inf"):
        feasible &= cost <= (1.0 + eps) * cost.gather(1, baseline)
    err = (j - (y - lo).sum(dim=1, keepdim=True)).abs()
    err = torch.where(feasible, err, inf)
    good = err == err.amin(dim=1, keepdim=True)               # smallest projected error, then SSE, then the RNE codes
    sse = torch.where(good, cost, inf)
    idx = sse.argmin(dim=1, keepdim=True)
    keep = (sse.gather(1, baseline) == sse.gather(1, idx)).squeeze(1)
    q = lo.clone()
    for i in reversed(range(N)):
        use = take[i].gather(1, idx).squeeze(1)
        step = use.long() * diff[:, i]
        q[:, i] += step.to(q.dtype)
        idx = idx - step.unsqueeze(1)
    if bool((idx != 0).any()):
        raise AssertionError("backtracking did not end at zero increments")
    q[keep] = nearest[keep]
    return q


@torch.inference_mode()
def encode(x: torch.Tensor, ids: torch.Tensor, eps: float = 0.01, detail: bool = False, block_batch: int = 32768):
    """x [..., d] (d a multiple of 32), ids integer, broadcastable to [..., d / 32]. Returns the decoded tensor in the
    dtype of x; with detail=True also the 4-bit codes [..., d] (uint8, bit 3 = sign), the scale bytes [..., d / 32]
    and the signed ticks (float64, value = ticks * 2^(e - 1))."""
    if x.shape[-1] % N or x.numel() == 0:
        raise ValueError("expected a nonempty tensor with 32-channel blocks")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("non-finite V")
    if eps is not None and not eps >= 0:
        raise ValueError("invalid block SSE allowance")
    const = _const(x.device)
    blocks_shape = x.shape[:-1] + (x.shape[-1] // N,)
    ids = torch.as_tensor(ids, device=x.device).long().expand(blocks_shape).reshape(-1)
    if bool(((ids < 0) | (ids > N)).any()):
        raise ValueError("ids must lie in [0, 32]")
    blocks = x.double().reshape(-1, N)
    ticks = torch.empty_like(blocks)
    exponent = torch.empty(blocks.shape[0], dtype=torch.long, device=x.device)
    for start in range(0, blocks.shape[0], block_batch):
        part = slice(start, start + block_batch)
        signs = const["hadamard"][(ids[part] - 1).clamp_min(0)]
        e, y, lo, hi, nearest = _prepare(blocks[part] * signs, const)
        q = nearest
        joint = ids[part] > 0
        if eps is not None and bool(joint.any()):
            q = nearest.clone()
            q[joint] = _solve(y[joint], lo[joint], hi[joint], nearest[joint], eps)
        ticks[part] = q * signs
        exponent[part] = e
    value = (ticks * const["pow2"][exponent - 1 + _OFFSET].unsqueeze(1)).reshape(x.shape).to(x.dtype)
    if not detail:
        return value
    negative = (ticks < 0) | ((ticks == 0) & torch.signbit(blocks))
    codes = (torch.searchsorted(const["mag"], ticks.abs().contiguous()) | (negative.long() << 3)).to(torch.uint8)
    return value, {"codes": codes.reshape(x.shape), "scale": (exponent + 127).to(torch.uint8).reshape(blocks_shape),
                   "ticks": ticks.reshape(x.shape)}


def pack(codes: torch.Tensor) -> torch.Tensor:
    """4-bit codes [..., d] -> bytes [..., d / 2], element 2i in the low nibble (the reference's linear packing)."""
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def payload_bytes(head_dim: int = 128) -> dict:
    blocks = head_dim // N
    return {"mxfp4": {"element_bytes": head_dim // 2, "scale_bytes": blocks, "bytes_per_head": head_dim // 2 + blocks,
                      "bits_per_value": 8 * (head_dim // 2 + blocks) / head_dim},
            "int4_g128": {"code_bytes": head_dim // 2, "scale_bytes_fp16": 2, "offset_bytes_fp16": 2,
                          "bytes_per_head": head_dim // 2 + 4, "bits_per_value": 8 * (head_dim // 2 + 4) / head_dim}}


def build(e14, base, incremental: bool = False):
    """Hooks class: INT4 nearest V (scripts/pq_vround.py) unless a layer is listed in set_policy()."""
    import pq_vround
    parent = pq_vround.build(e14, base, "nearest", None, incremental=incremental)

    class MXV(parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.mx_tables: dict[int, torch.Tensor] = {}     # layer -> ids [kv_heads, blocks]
            self.mx_float: set[int] = set()                  # layers whose V is not quantized
            self.mx_eps = 0.01
            self.mx_cache: dict[int, tuple] = {}
            self.mx_use_cache = True                         # tests: False encodes the whole context at every call
            self.mx_calls: dict | None = None                # tests: per layer the kind of every call, input and output
            self.mx_stats = {"blocks_encoded": 0, "tokens_from_cache": 0}
            self.mx_observer = None                          # replays: called after the attention of the layers it names

        def attention(self, module, query, key, value, attention_mask, **kwargs):
            """The parent's attention; an observer with .layers gets (layer, module, first query position, attention
            weights, V of the whole context before quantization, output) of multi-token (reference path) calls."""
            observer = self.mx_observer
            layer = self.layer_of[id(module)]
            if observer is None or layer not in observer.layers:
                return super().attention(module, query, key, value, attention_mask, **kwargs)
            self.v_keep_weights = True
            result = super().attention(module, query, key, value, attention_mask, **kwargs)
            weights, self.last_weights, self.v_keep_weights = self.last_weights, None, False
            observer(layer, module, key.shape[-2] - query.shape[-2], weights, value, result[0])
            return result

        def set_policy(self, tables: dict | None = None, float_layers=(), eps: float = 0.01) -> None:
            """tables: {layer: [[4 ids] per KV head]}; float_layers: V kept in floating point there; else INT4."""
            self.mx_tables = {int(layer): torch.as_tensor(ids).long() for layer, ids in (tables or {}).items()}
            self.mx_float = {int(layer) for layer in float_layers}
            if self.mx_float & set(self.mx_tables):
                raise ValueError("a layer is either MX or float")
            self.mx_eps = eps
            self.mx_cache = {}
            if hasattr(self, "reset"):
                self.reset()                                 # incremental path: cached values belong to the old policy

        def _mx(self, layer: int, value: torch.Tensor, cache: bool) -> torch.Tensor:
            ids = self.mx_tables[layer].to(value.device)
            if ids.shape != (value.shape[1], value.shape[-1] // N):
                raise ValueError(f"table of layer {layer} has shape {tuple(ids.shape)}")
            ids = ids.view(1, value.shape[1], 1, -1)
            if not cache:
                self.mx_stats["blocks_encoded"] += value.numel() // N
                return encode(value, ids, self.mx_eps)
            # every source token is encoded once: the groups are per token, so a longer context only adds rows
            known_in, known_out = self.mx_cache.get(layer, (None, None))
            done = 0
            if (known_in is not None and known_in.shape[0] == value.shape[0] and known_in.shape[2] <= value.shape[2]
                    and torch.equal(value[:, :, :known_in.shape[2]], known_in)):
                done = known_in.shape[2]
            if done == value.shape[2]:
                self.mx_stats["tokens_from_cache"] += done
                return known_out
            fresh = encode(value[:, :, done:], ids, self.mx_eps)
            self.mx_stats["blocks_encoded"] += fresh.numel() // N
            self.mx_stats["tokens_from_cache"] += done
            out = fresh if done == 0 else torch.cat([known_out, fresh], dim=2)
            self.mx_cache[layer] = (value.clone(), out)
            return out

        def value_qdq(self, module, value: torch.Tensor, path: str = "reference") -> torch.Tensor:
            layer = self.layer_of[id(module)]
            if layer in self.mx_float:
                kind, out = "float", value
            elif layer in self.mx_tables:
                kind, out = "mx", self._mx(layer, value, cache=self.mx_use_cache and path == "reference")
            else:
                kind, out = "int4", super().value_qdq(module, value, path)
            if self.mx_calls is not None:
                self.mx_calls.setdefault(layer, []).append((kind, value, out))
            return out

    return MXV


def load_runtime(model: str = "m1", tag: str = "c0", incremental: bool = False):
    """The C0 model with the MXV hooks (INT4 nearest until set_policy is called). Returns model, hooks, info."""
    import os
    import pq_pipeline
    from nar import e14_w4a4kv4 as e14
    from nar import experiment as base
    os.environ["RQ_FAST_RUNTIME"] = "1" if incremental else "0"
    net, hooks, info = pq_pipeline.load_runtime(model, tag, "w4a4kv4_vnearest")
    settings = dict(activation_kind=hooks.activation_kind, quantize_kv=True)
    rotations = hooks.rotations
    hooks.close()
    mxv = build(e14, base, incremental=incremental)(net, rotations, **settings)
    mxv.install()
    return net, mxv, {**info, "v_runtime": "scripts/pq_mxv.py: INT4 nearest unless set_policy() names a layer",
                      "incremental": incremental}
