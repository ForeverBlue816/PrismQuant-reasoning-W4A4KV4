#!/usr/bin/env python3
"""Independent MXFP4 W4A4 with BF16 K/V on the original coordinates (docs/2026-12-26, configs/mx_independent/).

No rotation, norm fusion, GPTQ or K/V quantizer. The seven linears q k v o gate up down of every layer get MXFP4 weights
(blocks of 32 along the input dimension) and MXFP4 inputs; embeddings, biases, norms, the LM head and K/V stay BF16.

qdq(x, mode) follows docs/2026-12-26/kit/mx_overlap.py (modes ceil6, stats8, mid7, mse3, ordered, lane) in float32:
for BF16 inputs x / s, the distances to the grid and the switch costs are exact in float32, so the result is bit for bit
the reference's (scripts/test_mx_ind.py); mse3 sums its block errors in float64 as the reference does.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
ROOT = EXP.parent / "models" / "mx_ind"
N = 32
MODES = ("ceil6", "stats8", "mid7", "mse3", "ordered", "lane")
ENTRIES = {"qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), "o": ("self_attn.o_proj",),
           "gateup": ("mlp.gate_proj", "mlp.up_proj"), "down": ("mlp.down_proj",)}
LINEARS = [name for names in ENTRIES.values() for name in names]


def exponent(a: torch.Tensor, mode: str) -> torch.Tensor:
    frac, exp = torch.frexp(a)
    if mode == "ceil6":
        exp = exp + (frac > 0.75).to(exp.dtype)
    elif mode != "stats8":
        exp = exp + (frac >= 0.875).to(exp.dtype)
    return torch.where(a == 0, torch.full_like(exp, -127), exp - 3).clamp_(-127, 127)


def pow2(e: torch.Tensor) -> torch.Tensor:
    return torch.ldexp(torch.ones(e.shape, dtype=torch.float32, device=e.device), e)


def nearest(r: torch.Tensor) -> torch.Tensor:
    """Nearest of 0 .5 1 1.5 2 3 4 6, ties to the even code."""
    return torch.where(r < 2, torch.round(2 * r) * 0.5, torch.where(r < 4, torch.round(r), torch.where(r <= 5, 4.0, 6.0)))


def blocks_of(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] % N or not x.numel():
        raise ValueError("the last dimension must be a nonempty multiple of 32")
    return x.float().reshape(*x.shape[:-1], -1, N)


def _switch(r: torch.Tensor, u: torch.Tensor, m: torch.Tensor, mode: str) -> torch.Tensor:
    """r, u [blocks, 32], m [blocks] in [6, 7): the values u with the first k_j switches made."""
    changed = (u == 0.5) | (u == 1.5)
    j = torch.floor(32 * (m - 6)).clamp_(0, 31).long()
    k = (changed.sum(-1) + j - 31).clamp_(min=0).unsqueeze(-1)
    if mode == "ordered":
        cost = torch.where(changed, 0.25 - (r - u).abs(), torch.inf)
        rank = torch.argsort(torch.argsort(cost, dim=-1, stable=True), dim=-1)
    else:
        rank = torch.cumsum(changed, dim=-1) - 1
    return torch.where(changed & (rank < k), torch.round(r), u)


def quantize(x: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Blocks [..., K / 32, 32] of signed values in units of 2^e, and e [..., K / 32]."""
    y = blocks_of(x)
    v = y.abs()
    a = v.amax(-1)
    e = exponent(a, "mid7" if mode in ("ordered", "lane", "mse3") else mode)
    r = v * pow2(-e).unsqueeze(-1)
    u = nearest(r)
    if mode == "mse3":
        base, best = e, (u.double() * pow2(e).double().unsqueeze(-1) - v.double()).square().sum(-1)
        for offset in (-1, 1):
            other = (base + offset).clamp(-127, 127)
            candidate = nearest(v * pow2(-other).unsqueeze(-1))
            loss = (candidate.double() * pow2(other).double().unsqueeze(-1) - v.double()).square().sum(-1)
            take = loss < best
            e, u, best = torch.where(take, other, e), torch.where(take.unsqueeze(-1), candidate, u), torch.minimum(best, loss)
    elif mode in ("ordered", "lane"):
        m = r.amax(-1)
        band = (m >= 6) & (m < 7)
        flat_r, flat_u, index = r.reshape(-1, N), u.reshape(-1, N), band.reshape(-1).nonzero().squeeze(1)
        if index.numel():
            u = flat_u.index_copy(0, index, _switch(flat_r[index], flat_u[index], m.reshape(-1)[index], mode)).reshape(u.shape)
    return torch.copysign(u, y), e


ROWS = 1024


def qdq(x: torch.Tensor, mode: str) -> torch.Tensor:
    flat = x.reshape(-1, x.shape[-1])      # ROWS rows at a time: blocks are independent, and 8K tokens x 8,960 channels do not fit 24 GB at once
    out = torch.empty_like(flat)
    for start in range(0, flat.shape[0], ROWS):
        part = flat[start:start + ROWS]
        u, e = quantize(part, mode)
        out[start:start + ROWS] = (u * pow2(e).unsqueeze(-1)).reshape(part.shape).to(x.dtype)
    return out.reshape(x.shape)


# ------------------------------------------------------------------------------------- weight files (17 bytes a block)
def encode(x: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    u, e = quantize(x, mode)
    q = u.abs()
    index = torch.where(q <= 2, q * 2, torch.where(q <= 4, q + 2, 7.0)).to(torch.uint8) | (torch.signbit(u).to(torch.uint8) << 3)
    codes = index.reshape(x.shape)
    return codes[..., ::2] | (codes[..., 1::2] << 4), (e + 127).to(torch.uint8)


def decode(packed: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    codes = torch.stack([packed & 15, packed >> 4], dim=-1).reshape(*packed.shape[:-1], -1)
    magnitude = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=codes.device)[(codes & 7).long()]
    value = torch.where(codes >= 8, -magnitude, magnitude).reshape(*scale.shape, N)
    return (value * pow2(scale.int() - 127).unsqueeze(-1)).reshape(codes.shape).to(dtype)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for piece in iter(lambda: handle.read(1 << 24), b""):
            digest.update(piece)
    return digest.hexdigest()


def linears(model):
    for index, layer in enumerate(model.model.layers):
        for name in LINEARS:
            yield index, name, layer.get_submodule(name)


def weight_file(model_key: str, mode: str, model=None) -> dict:
    """Record of the packed MXFP4 weights; written from the original BF16 checkpoint when it does not exist yet."""
    path, record_path = ROOT / f"{model_key}_{mode}.pt", EXP / f"runs/mx_ind/weights/{model_key}_{mode}.json"
    if record_path.exists():
        return json.loads(record_path.read_text())
    if model is None:
        raise FileNotFoundError(record_path)
    ROOT.mkdir(parents=True, exist_ok=True)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    payload, error, energy, size = {}, 0.0, 0.0, 0
    for index, name, module in linears(model):
        weight = module.weight.data
        packed, scale = encode(weight, mode)
        value = decode(packed, scale)
        if not torch.equal(value, qdq(weight, mode)):
            raise RuntimeError(f"packed weight differs from the quantizer: layer {index} {name}")
        payload[f"{index}.{name}"] = {"p": packed.cpu(), "s": scale.cpu()}
        error += float((value.double() - weight.double()).square().sum())
        energy += float(weight.double().square().sum())
        size += packed.numel() + scale.numel()
    part = path.with_name(f"{path.name}.{os.uname().nodename}.{os.getpid()}")      # shards may write the same file: identical contents, atomic
    torch.save({"model": model_key, "mode": mode, "layers": payload}, part)
    os.replace(part, path)
    import rq_common as rq
    record = {"written": time.strftime("%F %T"), "model": rq.MODELS[model_key]["id"], "revision": Path(rq.snapshot_path(rq.MODELS[model_key]["id"])).name,
              "mode": mode, "file": str(path), "sha256": sha256(path), "payload_bytes": size, "bytes_per_block": 17,
              "relative_squared_error": error / energy, "linears": len(payload)}
    part = record_path.with_name(f"{record_path.name}.{os.uname().nodename}.{os.getpid()}")
    part.write_text(json.dumps(record, indent=1))
    os.replace(part, record_path)
    return record


class Hooks:
    """MXFP4 inputs of the seven linears; one quantization for q/k/v and one for gate/up."""
    def __init__(self, model, mode: str | None):
        self.mode, self.capture, self.handles, self.calls = mode, None, [], 0
        self.capture_layers = range(10 ** 6)
        for index, layer in enumerate(model.model.layers):
            for entry, names in ENTRIES.items():
                shared: dict = {}
                for name in names:
                    self.handles.append(layer.get_submodule(name).register_forward_pre_hook(self.make(index, entry, shared)))

    def make(self, index: int, entry: str, shared: dict):
        def hook(_module, inputs):
            x = inputs[0]
            if shared.get("x") is not x:
                shared["x"] = x
                if self.capture is not None and index in self.capture_layers:
                    self.capture[index, entry] = x.detach()[0]
                shared["q"] = x if self.mode is None else qdq(x, self.mode)
                self.calls += 1
                shared["left"] = len(ENTRIES[entry])
            q = shared["q"]
            shared["left"] -= 1
            if not shared["left"]:      # the last linear of the entry: keep neither tensor (all layers of three models would be 38 GB)
                shared.clear()
            return (q,)
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()


def install(model, model_key: str, w: str, a: str) -> dict:
    """w, a: bf16 or a mode. Weights are decoded from the packed file (BF16 holds every decoded value exactly)."""
    info = {"scope": "7 linears a layer, original coordinates; K/V, embeddings, norms, biases, LM head BF16", "W": w, "A": a, "weights": None}
    if w != "bf16":
        record = weight_file(model_key, w, model)
        if sha256(Path(record["file"])) != record["sha256"]:
            raise RuntimeError("weight file does not have its recorded sha256")
        payload = torch.load(record["file"], map_location="cpu", weights_only=True)["layers"]
        for index, name, module in linears(model):
            entry = payload[f"{index}.{name}"]
            module.weight.data.copy_(decode(entry["p"].to(module.weight.device), entry["s"].to(module.weight.device)))
        info["weights"] = {key: record[key] for key in ("file", "sha256", "revision", "payload_bytes")}
    model._mx_ind = Hooks(model, None if a == "bf16" else a)
    return info


def load(model_key: str, config: str):
    """config 'W:A', e.g. mid7:ordered."""
    from transformers import AutoModelForCausalLM
    import rq_common as rq
    w, a = config.split(":")
    for mode in (w, a):
        if mode != "bf16" and mode not in MODES:
            raise ValueError(config)
    model = AutoModelForCausalLM.from_pretrained(rq.snapshot_path(rq.MODELS[model_key]["id"]), torch_dtype=torch.bfloat16).cuda().eval()
    return model, {"mx_independent": install(model, model_key, w, a)}
