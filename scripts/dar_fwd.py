#!/usr/bin/env python3
"""Explicit forward pass of a Qwen2 / Qwen3 decoder built from the tensors of its transformers modules
(task of 2026-12-22: DAR-Zero, DAR-Lite and the MX-WA policy need gradients at places a module hook cannot reach, and
arithmetic in a chosen precision).

The pass is cut into the pieces the trials tap:

  u = rms(h)                       RMSNorm output before its weight ("site", entries qkv and gateup)
  x = u * weight                   input shared by q/k/v (resp. gate/up): taps.act(layer, kind, x)
  q, k, v = linears; taps.vrot     (R2 of the PrismQuant runtime); q_norm / k_norm for Qwen3; RoPE
  attention(q, k, v)               supplied by the caller (floating point with a detached prefix, the 'now' variant,
                                   or the C0 cache quantizers of scripts/dar_mx_rl.py)
  o_proj (taps.act kind 'o'), residual, second norm, gate/up, SiLU, taps.drot (R4), taps.act kind 'down', down_proj

`Taps` with its defaults is the unchanged floating-point model; check_against() compares with the transformers forward.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

ENTRIES = ("qkv", "gateup")
HEAD_CHUNK = 8


class Taps:
    def site(self, layer: int, entry: str, u: torch.Tensor) -> torch.Tensor:        # before the norm weight
        return u

    def act(self, layer: int, kind: str, x: torch.Tensor) -> torch.Tensor:          # qkv | o | gateup | down
        return x

    def vrot(self, layer: int, v: torch.Tensor) -> torch.Tensor:                    # v_proj output [..., kv_heads * head_dim]
        return v

    def drot(self, layer: int, x: torch.Tensor) -> torch.Tensor:                    # down_proj input before its quantizer
        return x

    def weight(self, layer: int, name: str, weight: torch.Tensor) -> torch.Tensor:  # q k v o gate up down
        return weight


class Net:
    def __init__(self, model, dtype=torch.float32):
        config = model.config
        self.heads, self.kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // self.heads
        self.hidden, self.eps, self.dtype = config.hidden_size, config.rms_norm_eps, dtype
        self.device = model.model.embed_tokens.weight.device
        self.scaling = self.head_dim ** -0.5
        if config.hidden_act != "silu":
            raise ValueError(config.hidden_act)

        def take(tensor):
            return None if tensor is None else tensor.detach().to(dtype)

        self.embedding = model.model.embed_tokens.weight.detach()
        self.inv_freq = model.model.rotary_emb.inv_freq.detach().double().to(self.device)
        self.layers = []
        for block in model.model.layers:
            attn, mlp = block.self_attn, block.mlp
            entry = {"g1": take(block.input_layernorm.weight), "g2": take(block.post_attention_layernorm.weight),
                     "qn": take(attn.q_norm.weight) if hasattr(attn, "q_norm") else None,
                     "kn": take(attn.k_norm.weight) if hasattr(attn, "k_norm") else None}
            for name, module in (("q", attn.q_proj), ("k", attn.k_proj), ("v", attn.v_proj), ("o", attn.o_proj),
                                 ("gate", mlp.gate_proj), ("up", mlp.up_proj), ("down", mlp.down_proj)):
                entry[name] = (take(module.weight), take(module.bias))
            self.layers.append(entry)
        self.final_weight = take(model.model.norm.weight)
        self.head = model.lm_head.weight.detach()
        if model.lm_head.bias is not None:
            raise ValueError("lm_head with a bias")

    # ---- pieces ---------------------------------------------------------------------------------------------
    def rms(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)

    def rope(self, positions: torch.Tensor):
        """cos, sin [..., T, head_dim] for integer positions [..., T]; float32 arithmetic as transformers unless the
        net is float64."""
        work = torch.float64 if self.dtype == torch.float64 else torch.float32
        freqs = positions.to(work).unsqueeze(-1) * self.inv_freq.to(work)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(self.dtype), emb.sin().to(self.dtype)

    @staticmethod
    def _rotate(x, cos, sin):
        half = x.shape[-1] // 2
        return x * cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * sin

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embedding[ids].to(self.dtype)

    def linear(self, layer: int, name: str, x: torch.Tensor, taps: Taps) -> torch.Tensor:
        weight, bias = self.layers[layer][name]
        return F.linear(x, taps.weight(layer, name, weight), bias)

    def pre_attention(self, layer: int, h: torch.Tensor, cos, sin, taps: Taps, z=None):
        """h [B, T, d] -> q [B, H, T, hd], k, v [B, KV, T, hd] (k after RoPE)."""
        entry = self.layers[layer]
        u = taps.site(layer, "qkv", self.rms(h))
        if z is not None:
            u = u + z
        x = taps.act(layer, "qkv", u * entry["g1"])
        batch, length = h.shape[0], h.shape[1]
        q = self.linear(layer, "q", x, taps).view(batch, length, self.heads, self.head_dim)
        k = self.linear(layer, "k", x, taps).view(batch, length, self.kv_heads, self.head_dim)
        v = taps.vrot(layer, self.linear(layer, "v", x, taps)).view(batch, length, self.kv_heads, self.head_dim)
        if entry["qn"] is not None:
            q, k = self.rms(q) * entry["qn"], self.rms(k) * entry["kn"]
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cos, sin = cos.unsqueeze(-3), sin.unsqueeze(-3)
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin), v

    def post_attention(self, layer: int, h: torch.Tensor, attended: torch.Tensor, taps: Taps, z=None) -> torch.Tensor:
        """attended [B, T, H * hd] (the o_proj input)."""
        entry = self.layers[layer]
        h = h + self.linear(layer, "o", taps.act(layer, "o", attended), taps)
        u = taps.site(layer, "gateup", self.rms(h))
        if z is not None:
            u = u + z
        x = taps.act(layer, "gateup", u * entry["g2"])
        inner = F.silu(self.linear(layer, "gate", x, taps)) * self.linear(layer, "up", x, taps)
        inner = taps.act(layer, "down", taps.drot(layer, inner))
        return h + self.linear(layer, "down", inner, taps)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear((self.rms(h) * self.final_weight).to(self.head.dtype), self.head)

    def repeat(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.repeat_interleave(self.heads // self.kv_heads, dim=1)


# ---- floating-point attention with a detached prefix -----------------------------------------------------------------
def causal_mask(queries: int, prefix: int, device) -> torch.Tensor:
    return torch.arange(prefix + queries, device=device).unsqueeze(0) <= torch.arange(prefix, prefix + queries, device=device).unsqueeze(1)


def attend(net: Net, q, k, v, prefix_k=None, prefix_v=None) -> torch.Tensor:
    """Every query sees the prefix and the keys up to its own position. Returns [B, T, H * hd]."""
    if prefix_k is not None:
        k, v = torch.cat([prefix_k, k], dim=2), torch.cat([prefix_v, v], dim=2)
    queries = q.shape[2]
    mask = causal_mask(queries, k.shape[2] - queries, q.device)
    out = F.scaled_dot_product_attention(q, net.repeat(k), net.repeat(v), attn_mask=mask)
    return out.transpose(1, 2).reshape(q.shape[0], queries, -1)


def attend_now(net: Net, q, k, v, prefix_k=None, prefix_v=None) -> torch.Tensor:
    """The same values; gradients only along a position's own column: K and V of every other position are detached,
    the own position's K and V keep their gradient. The gradient of sum_u log p_u(y_u) with respect to a site input at
    position u is then d log p_u(y_u) / d x_u exactly (a later target is reached through K/V only)."""
    queries = q.shape[2]
    kd, vd = k.detach(), v.detach()
    if prefix_k is not None:
        kd, vd = torch.cat([prefix_k, kd], dim=2), torch.cat([prefix_v, vd], dim=2)
    prefix = kd.shape[2] - queries
    mask = ~causal_mask(queries, prefix, q.device)
    group = net.heads // net.kv_heads
    parts = []
    for first in range(0, net.heads, HEAD_CHUNK):                      # bounded memory: a few heads at a time
        heads = torch.arange(first, min(first + HEAD_CHUNK, net.heads), device=q.device)
        source = heads // group                                          # the KV head of every query head
        qc, kc, vc = q[:, heads], k[:, source], v[:, source]
        scores = torch.matmul(qc, kd[:, source].transpose(-1, -2)).mul_(net.scaling)
        own = (qc.detach() * (kc - kc.detach())).sum(-1) * net.scaling   # zero; carries d score_uu / d k_u
        scores.diagonal(offset=prefix, dim1=-2, dim2=-1).add_(own)
        scores.masked_fill_(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, vd[:, source])
        parts.append(out + weights.diagonal(offset=prefix, dim1=-2, dim2=-1).unsqueeze(-1) * (vc - vc.detach()))
    return torch.cat(parts, dim=1).transpose(1, 2).reshape(q.shape[0], queries, -1)


def run(net: Net, ids: torch.Tensor, start: int, prefix=None, taps: Taps | None = None, z=None, attention=attend,
        checkpointed: bool = False):
    """ids [T] (one sequence window) at positions start .. start + T - 1 after `prefix` (per layer (k, v), detached).
    z [layers, 2, T, d] or None: added at the two sites of every layer. Returns the last hidden state [1, T, d] and the
    window's (k, v) per layer (detached)."""
    from torch.utils.checkpoint import checkpoint
    taps = taps or Taps()
    positions = torch.arange(start, start + ids.shape[0], device=net.device)
    cos, sin = net.rope(positions)
    h = net.embed(ids.to(net.device)).unsqueeze(0)
    cache = []
    for layer in range(len(net.layers)):
        pk, pv = prefix[layer] if prefix is not None else (None, None)

        def block(h, zq, zg, layer=layer, pk=pk, pv=pv):
            q, k, v = net.pre_attention(layer, h, cos, sin, taps, zq)
            return net.post_attention(layer, h, attention(net, q, k, v, pk, pv), taps, zg), k, v

        if checkpointed:
            h, k, v = checkpoint(block, h, z[layer, 0], z[layer, 1], use_reentrant=False)
        else:
            h, k, v = block(h, None if z is None else z[layer, 0], None if z is None else z[layer, 1])
        cache.append((k.detach(), v.detach()))
    return h, cache


def join(prefix, cache):
    if prefix is None:
        return cache
    return [(torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2)) for (pk, pv), (k, v) in zip(prefix, cache)]


@torch.no_grad()
def check_against(model, net: Net, ids: torch.Tensor) -> dict:
    """Largest difference of the log-probabilities to the transformers forward on one window."""
    ids = ids.to(net.device)
    reference = torch.log_softmax(model(input_ids=ids.unsqueeze(0)).logits[0].float(), dim=-1)
    hidden, _cache = run(net, ids, 0)
    mine = torch.log_softmax(net.logits(hidden)[0].float(), dim=-1)
    half = ids.shape[0] // 2
    first, cache = run(net, ids[:half], 0)
    second, _ = run(net, ids[half:], half, prefix=cache)
    split = torch.log_softmax(net.logits(torch.cat([first, second], dim=1))[0].float(), dim=-1)
    now, _ = run(net, ids[half:], half, prefix=cache, attention=attend_now)
    now = torch.log_softmax(net.logits(now)[0].float(), dim=-1)
    return {"tokens": int(ids.shape[0]), "max_abs_logp_diff": float((reference - mine).abs().max()),
            "mean_kl": float((reference.exp() * (reference - mine)).sum(-1).mean()),
            "prefix_split_max_abs_logp_diff": float((mine - split).abs().max()),
            "now_attention_max_abs_logp_diff": float((split[half:] - now).abs().max())}
