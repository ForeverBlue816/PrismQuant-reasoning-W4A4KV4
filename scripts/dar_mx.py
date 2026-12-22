#!/usr/bin/env python3
"""MXFP4 weights and input activations on the PrismQuant C0 runtime (task of 2026-12-22, section 5.1).

Format (OCP microscaling, the oracle docs/2026-12-22/dar_mx_checks.py): contiguous blocks of 32 along the reduction
dimension K of the GEMM, i.e. the input dimension: every output row of a weight [out, K], every token of an input
[..., K]. A block stores 32 E2M1 elements (sign and 0, 0.5, 1, 1.5, 2, 3, 4, 6) and one E8M0 exponent
e = clip(ceil(log2(amax / 6)), -127, 127) (-127 for an all-zero block); value = element * 2^e; round to nearest, ties
to the even mantissa. 17 bytes a block. No offset.

MX-WA = the C0 runtime (rotations, norm fusion, K4, V4, 32-token window, attention code) with, for q/k/v/o/gate/up/down
of every layer,
  weight   QDQ_MX of the original weight after C0's norm fusion and rotations (e14._prepare_rotated_model), never of a
           dequantized GPTQ weight; biases, embedding, lm_head and norms as in C0
  input    QDQ_MX of the input at the place of the INT4 A4 quantizer (after R4 for down_proj); the INT4 quantizer is
           not called.

Steps of one job (`--steps`, in this order; a failed self-test stops the job):
  selftest  format against the oracle (synthetic cases, real W, real A), batch invariance, coverage, no INT4 A call
  freeze    checkpoint <name>: packed codes and exponents of the 7 linears of every layer + record with sha256
  runtime   the frozen checkpoint through scripts/pq_pipeline.py (quant config mxwa_<name>, the generation path):
            weights bitwise equal to the bank; decoding against one teacher-forced pass (for information: a W4A4
            network turns a floating-point difference into another realisation of the quantization noise, see
            scripts/test_fast_runtime.py; the exact comparison of sampling and replay is scripts/dar_mx_rl.py selftest)
  kl        KL(BF16 || .) on the first 8 construction sequences: C0, W only, A only, W+A (and float partners)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
MX_ROOT = EXP.parent / "models" / "mxwa"
N = 32
MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MAG: dict = {}


# ---------------------------------------------------------------------------------------------- format -----------
def _pow2(like: torch.Tensor) -> torch.Tensor:
    """Exact 2^k for k = -127 .. 127 in the dtype of `like` (index k + 127); 2^-127 is a subnormal of float32, still exact."""
    key = ("pow2", str(like.device), like.dtype)
    if key not in _MAG:
        _MAG[key] = torch.tensor([2.0 ** k for k in range(-127, 128)], dtype=torch.float64).to(device=like.device, dtype=like.dtype)
    return _MAG[key]


def _split(x: torch.Tensor):
    """blocks [..., K / 32, 32] (float32 or float64), exponent e [..., K / 32], |x| / 2^e."""
    if x.shape[-1] % N or x.numel() == 0:
        raise ValueError("expected a nonempty tensor whose last dimension is a multiple of 32")
    work = x if x.dtype in (torch.float32, torch.float64) else x.float()
    blocks = work.reshape(*work.shape[:-1], work.shape[-1] // N, N)
    amax = blocks.abs().amax(dim=-1)
    frac, exp = torch.frexp(amax)                                  # amax = frac * 2^exp, frac in [0.5, 1)
    e = torch.where(amax == 0, torch.full_like(exp, -127), exp - 3 + (frac > 0.75).to(exp.dtype)).clamp_(-127, 127).long()
    return blocks, e, blocks.abs() * _pow2(blocks)[127 - e].unsqueeze(-1)


def _round(val: torch.Tensor) -> torch.Tensor:
    """Nearest of 0, 0.5, 1, 1.5, 2, 3, 4, 6; ties to the even mantissa (torch.round is half-to-even)."""
    top = torch.full_like(val, 6.0).masked_fill_(val <= 5, 4.0)
    return torch.where(val < 2, torch.round(val * 2) * 0.5, torch.where(val < 4, torch.round(val), top))


def qdq(x: torch.Tensor) -> torch.Tensor:
    blocks, e, val = _split(x)
    out = torch.copysign(_round(val), blocks) * _pow2(blocks)[e + 127].unsqueeze(-1)
    return out.reshape(x.shape).to(x.dtype)


def qdq_ste(x: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator; the exponent carries no gradient."""
    return x + (qdq(x.detach()) - x.detach())


def encode(x: torch.Tensor):
    """codes uint8 [..., K] (bits 0-2 = index of the magnitude, bit 3 = sign), exponent bytes uint8 [..., K / 32]
    (e + 127), number of saturated elements (|x| / 2^e above 6: only when e is clipped)."""
    blocks, e, val = _split(x)
    q = _round(val)
    index = torch.where(q <= 2, q * 2, torch.where(q <= 4, q + 2, torch.full_like(q, 7.0)))
    codes = index.to(torch.uint8) | (torch.signbit(blocks).to(torch.uint8) << 3)
    return codes.reshape(x.shape), (e + 127).to(torch.uint8), int((val > 6).sum())


def decode(codes: torch.Tensor, scale: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    key = (str(codes.device), dtype)
    if key not in _MAG:
        _MAG[key] = torch.tensor(MAG, dtype=dtype, device=codes.device)
    value = _MAG[key][(codes & 7).long()]
    value = torch.where((codes & 8) > 0, -value, value)
    blocks = value.reshape(*codes.shape[:-1], codes.shape[-1] // N, N)
    return (blocks * _pow2(blocks)[scale.long()].unsqueeze(-1)).reshape(codes.shape)


def pack(codes: torch.Tensor) -> torch.Tensor:
    """Element 2i in the low nibble of byte i (the oracle's layout)."""
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def unpack(packed: torch.Tensor) -> torch.Tensor:
    return torch.stack([packed & 15, packed >> 4], dim=-1).reshape(*packed.shape[:-1], 2 * packed.shape[-1])


def oracle():
    spec = importlib.util.spec_from_file_location("dar_mx_checks", EXP / "docs/2026-12-22/dar_mx_checks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def against_oracle(ref, x: torch.Tensor) -> dict:
    """Codes, exponent bytes and decoded values of `x` (any float dtype) against the NumPy oracle on the same values."""
    codes, scale, _sat = encode(x)
    p_ref, s_ref = ref.mx_encode(x.double().cpu().numpy())
    v_ref = ref.mx_decode(p_ref, s_ref)
    mine = qdq(x).double().cpu().numpy()
    return {"values": int(x.numel()),
            "codes_equal": bool(np.array_equal(pack(codes).cpu().numpy(), p_ref)),
            "exponents_equal": bool(np.array_equal(scale.cpu().numpy(), s_ref)),
            "decoded_equal": bool(np.array_equal(mine, v_ref) and np.array_equal(np.signbit(mine), np.signbit(v_ref))),
            "decode_of_encode_equal": bool(torch.equal(decode(codes, scale, torch.float64), qdq(x).double()))}


# ---------------------------------------------------------------------------------------------- runtime ----------
def wrap(parent):
    """Hooks class of the generation path (reference or incremental): MXFP4 inputs instead of INT4 A4."""
    class MXWA(parent):
        mx_activation = True

        def quantize_input(self, module, inputs):
            if self.mx_activation and self.activation_kind is not None:
                return (qdq(inputs[0]),) + tuple(inputs[1:])
            return super().quantize_input(module, inputs)

    return MXWA


def wrap_dar(parent):
    """scripts/dar_runtime.py with a second activation mode and a third weight bank ('wmx')."""
    class MXDAR(parent):
        a_mx = False
        capture = None            # {(layer, kind): input} of the layers in capture_layers (first call each)
        capture_layers = ()
        int4_calls = 0            # calls that reached the INT4 A quantizer
        amx_calls = None           # {module id: calls} with MXFP4

        def quantize_input(self, module, inputs):
            layer, kind = self.kind_of[id(module)]
            if self.capture is not None and layer in self.capture_layers and (layer, kind) not in self.capture:
                self.capture[(layer, kind)] = inputs[0].detach().clone()
            if self.a_mx:
                if kind in self.a_float:
                    return inputs
                if self.amx_calls is not None:
                    self.amx_calls[id(module)] = self.amx_calls.get(id(module), 0) + 1
                return (qdq(inputs[0]),) + tuple(inputs[1:])
            if kind not in self.a_float and self.a_single is None:
                self.int4_calls += 1
            return super().quantize_input(module, inputs)

    return MXDAR


def checkpoint_paths(model: str, name: str) -> tuple[Path, Path]:
    return MX_ROOT / f"{model}_{name}.pt", EXP / "runs" / "quantize" / f"{model}_mxwa_{name}.json"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for piece in iter(lambda: handle.read(1 << 24), b""):
            digest.update(piece)
    return digest.hexdigest()


def save_checkpoint(model: str, name: str, tag: str, layers: list[dict], extra: dict) -> dict:
    """layers: per layer {linear name: float weight [out, K]} (already the values to encode). Writes the packed codes
    and exponent bytes and the record. Returns the record."""
    path, record_path = checkpoint_paths(model, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload, coverage = [], []
    saturated = 0
    for index, weights in enumerate(layers):
        entry = {}
        for linear, weight in weights.items():
            codes, scale, sat = encode(weight)
            saturated += sat
            entry[linear] = {"p": pack(codes).cpu(), "s": scale.cpu()}
            coverage.append({"layer": index, "linear": linear, "shape": list(weight.shape), "blocks": int(scale.numel()),
                             "bytes": int(scale.numel()) * 17, "padding_bytes": 0})
        payload.append(entry)
    torch.save({"model": model, "name": name, "tag": tag, "format": "MXFP4: 32 E2M1 + 1 E8M0 a block, low nibble first",
                "layers": payload}, path)
    record = {"written": time.strftime("%F %T"), "model": model, "name": name, "rotation_tag": tag, "file": str(path),
              "sha256": sha256_of(path), "file_bytes": path.stat().st_size,
              "logical_bytes": sum(item["bytes"] for item in coverage), "saturated_elements": saturated,
              "weight": "MXFP4", "activation": "MXFP4", "kv": "C0", "rotation": "C0" if tag == "c0" else tag,
              "coverage": coverage, **extra}
    record_path.write_text(json.dumps(record, indent=1))
    return record


def load_weights(net, model: str, name: str, tag: str) -> dict:
    """Decodes the frozen codes into the 7 linears of every layer of `net` (the runtime's model)."""
    from nar import e14_w4a4kv4 as e14
    path, record_path = checkpoint_paths(model, name)
    record = json.loads(record_path.read_text())
    if record["rotation_tag"] != tag:
        raise ValueError(f"checkpoint {name} belongs to the rotations of {record['rotation_tag']}, not {tag}")
    if sha256_of(path) != record["sha256"]:
        raise ValueError(f"{path} does not have the recorded sha256")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if len(payload["layers"]) != len(net.model.layers):
        raise ValueError("layer count")
    for layer, entry in zip(net.model.layers, payload["layers"]):
        modules = {linear: module for group in e14._linear_groups(layer) for linear, module in group}
        if set(modules) != set(entry):
            raise ValueError("linear names")
        for linear, module in modules.items():
            device = module.weight.device
            value = decode(unpack(entry[linear]["p"].to(device)), entry[linear]["s"].to(device), torch.float32)
            if value.shape != module.weight.shape:
                raise ValueError(f"{linear}: {tuple(value.shape)}")
            module.weight.data.copy_(value.to(module.weight.dtype))
    return {"checkpoint": name, "sha256": record["sha256"], "weight": "MXFP4", "activation": "MXFP4", "kv": "C0",
            "rotation": record["rotation"], "linears": 7 * len(payload["layers"])}


def not_covered(net) -> list[dict]:
    from nar import e14_w4a4kv4 as e14
    covered = {id(module.weight) for layer in net.model.layers for group in e14._linear_groups(layer) for _n, module in group}
    return [{"parameter": key, "shape": list(value.shape)} for key, value in net.named_parameters() if id(value) not in covered]


# ---------------------------------------------------------------------------------------------- steps ------------
def load_dar(model: str, tag: str):
    import dar_runtime
    net, hooks, info = dar_runtime.load(model, tag, float_weights=True, wrap=wrap_dar)
    hooks.w_bank["wmx"] = [{linear: qdq(weight) for linear, weight in bank.items()} for bank in hooks.w_bank["wf"]]
    return net, hooks, info


def set_pass(hooks, w: str, a: str) -> None:
    """w: w4 | wf | wmx; a: a4 | af | amx. K4 and V4 as in C0."""
    hooks.set_switches(w=True, a=a != "af", k=True)
    hooks.a_mx = a == "amx"
    hooks.set_weights(w)


def rows_of(model: str, count: int) -> list[dict]:
    rows = [json.loads(line) for line in open(EXP / f"data/dar/{model}_construction.jsonl") if line.strip()]
    return rows[:count]


@torch.inference_mode()
def selftest(cli, net, hooks, out: Path) -> bool:
    ref = oracle()
    ref.check()
    report: dict = {"oracle_check": "PASS"}
    device = "cuda"
    # ---- synthetic cases --------------------------------------------------------------------------------------
    rng = np.random.default_rng(20261222)
    half = np.tile([.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6.], 4)
    half[16:] *= -1
    powers = np.repeat(np.array([0., 2. ** -127, 1., 3., 6., np.nextafter(6., np.inf), 12., 2. ** 127])[:, None], 32, axis=1)
    signed_zero = np.zeros((2, 32))
    signed_zero[1] = -0.0
    mixed = rng.normal(size=(64, 1536)) * np.exp(rng.normal(size=(64, 1)) * 6)
    mixed[3, 32:64] = 0.0
    mixed[5, :32] = -0.0
    cases = {"half_grid": half[None], "power_boundaries": powers, "zero_and_signed_zero": signed_zero, "mixed_scales": mixed,
             "boundaries_scaled": np.concatenate([half[None] * 2.0 ** k for k in (-40, -3, 0, 7, 30)])}
    synthetic = {}
    for key, value in cases.items():
        synthetic[key] = against_oracle(ref, torch.tensor(value, dtype=torch.float64, device=device))
    f32 = torch.tensor(mixed, dtype=torch.float32, device=device)
    synthetic["mixed_scales_float32"] = against_oracle(ref, f32)
    zero = qdq(torch.tensor(signed_zero, dtype=torch.float64, device=device))
    synthetic["signed_zero_kept"] = bool(torch.equal(torch.signbit(zero).cpu(), torch.tensor(np.signbit(signed_zero))) and bool((zero == 0).all()))
    codes, scale, _ = encode(torch.zeros((1, 32), dtype=torch.float64, device=device))
    synthetic["zero_block_exponent_byte"] = int(scale.item())
    report["synthetic"] = synthetic
    ok = all(all(v for k, v in item.items() if k != "values") for item in synthetic.values() if isinstance(item, dict))
    ok &= synthetic["signed_zero_kept"] and synthetic["zero_block_exponent_byte"] == 0
    # ---- real weights -----------------------------------------------------------------------------------------
    layers = len(net.model.layers)
    picked = sorted({0, layers // 2, layers - 1})
    weights, stats = [], {}
    for index, (wf, w4, wmx) in enumerate(zip(hooks.w_bank["wf"], hooks.w_bank["w4"], hooks.w_bank["wmx"])):
        for linear, weight in wf.items():
            codes, scale, sat = encode(weight)
            same = bool(torch.equal(decode(codes, scale), wmx[linear]))
            item = stats.setdefault(linear, {"decode_equal": True, "saturated": 0, "mx_error": 0.0, "gptq_int4_change": 0.0,
                                             "norm": 0.0, "exponent_min": 127, "exponent_max": -127, "zero_codes": 0, "values": 0})
            item["decode_equal"] &= same
            item["saturated"] += sat
            item["mx_error"] += float((wmx[linear] - weight).double().square().sum())
            item["gptq_int4_change"] += float((w4[linear].float() - weight).double().square().sum())
            item["norm"] += float(weight.double().square().sum())
            item["exponent_min"] = min(item["exponent_min"], int(scale.min()) - 127)
            item["exponent_max"] = max(item["exponent_max"], int(scale.max()) - 127)
            item["zero_codes"] += int(((codes & 7) == 0).sum())
            item["values"] += weight.numel()
            if index in picked:
                weights.append({"layer": index, "linear": linear, **against_oracle(ref, weight)})
    for item in stats.values():
        item["mx_relative_error"] = item.pop("mx_error") / item["norm"]
        item["gptq_int4_relative_change"] = item.pop("gptq_int4_change") / item.pop("norm")
        item["zero_code_share"] = item.pop("zero_codes") / item["values"]
    report["weights"] = {"oracle_layers": picked, "oracle": weights, "all_layers": stats}
    ok &= all(item["codes_equal"] and item["exponents_equal"] and item["decoded_equal"] and item["decode_of_encode_equal"] for item in weights)
    ok &= all(item["decode_equal"] and item["saturated"] == 0 for item in stats.values())
    # ---- real activations, coverage -----------------------------------------------------------------------------
    import dar_wak
    row = rows_of(cli.model, 1)[0]
    tensor = torch.tensor(row["ids"][:1024], dtype=torch.long)
    set_pass(hooks, "wmx", "amx")
    hooks.capture, hooks.capture_layers, hooks.amx_calls, hooks.int4_calls = {}, set(picked), {}, 0
    for _low, _hidden in dar_wak.forward(net, tensor, 512, 1):
        pass
    captured, hooks.capture = hooks.capture, None
    calls, hooks.amx_calls = hooks.amx_calls, None
    modules = [module for layer in net.model.layers for module in (
        layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj,
        layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)]
    report["coverage"] = {"linears": len(modules), "linears_with_mx_input": sum(calls.get(id(module), 0) > 0 for module in modules),
                          "calls_per_linear": sorted(set(calls.values())), "int4_activation_calls_in_the_mx_pass": hooks.int4_calls,
                          "not_covered": not_covered(net)}
    ok &= report["coverage"]["linears_with_mx_input"] == len(modules) and hooks.int4_calls == 0
    from nar import e14_w4a4kv4 as e14
    from nar import experiment as base
    activations = []
    for (layer, kind), value in sorted(captured.items()):
        check = against_oracle(ref, value[:, :256])
        int4, _, _, _ = base.dynamic_asym_int4(value, e14.GROUP)
        norm = float(value.double().square().sum())
        activations.append({"layer": layer, "entry": kind, "shape": list(value.shape), **check,
                            "mx_relative_error": float((qdq(value) - value).double().square().sum()) / norm,
                            "int4_relative_error": float((int4.to(value.dtype) - value).double().square().sum()) / norm,
                            "saturated": encode(value)[2]})
    report["activations"] = activations
    ok &= all(item["codes_equal"] and item["exponents_equal"] and item["decoded_equal"] and item["saturated"] == 0 for item in activations)
    # ---- batch invariance ----------------------------------------------------------------------------------------
    value = captured[(picked[1], "gateup")][0]                      # [T, K]
    usable = value[: value.shape[0] // 4 * 4]
    batch = usable.reshape(4, -1, usable.shape[-1])
    whole = qdq(batch)
    report["batch"] = {
        "rows_one_by_one": bool(torch.equal(whole, torch.stack([qdq(item) for item in batch]))),
        "flattened": bool(torch.equal(whole.reshape(usable.shape), qdq(usable))),
        "split_in_two": bool(torch.equal(whole, torch.cat([qdq(batch[:1]), qdq(batch[1:])]))),
        "token_by_token": bool(torch.equal(qdq(usable[:64]), torch.cat([qdq(usable[i:i + 1]) for i in range(64)]))),
        "ste_value": bool(torch.equal(qdq_ste(usable[:64]), qdq(usable[:64])))}
    ok &= all(report["batch"].values())
    set_pass(hooks, "w4", "a4")
    report["passed"] = bool(ok)
    (out / "selftest.json").write_text(json.dumps(report, indent=1))
    print("[dar_mx] selftest", "PASSED" if ok else "FAILED", json.dumps({k: v for k, v in report.items() if k in ("coverage", "batch")}, default=str)[:1500], flush=True)
    return bool(ok)


def freeze(cli, net, hooks, out: Path) -> dict:
    path, record_path = checkpoint_paths(cli.model, cli.name)
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if sha256_of(path) != record["sha256"]:
            raise RuntimeError("the frozen checkpoint changed on disk")
        print(f"[dar_mx] {cli.name} is already frozen: {record['sha256']}", flush=True)
        return record
    extra = {"source": "e14._prepare_rotated_model (original weights, C0 norm fusion and rotations), QDQ_MX along the input dimension",
             "command": " ".join(sys.argv), "not_covered": not_covered(net),
             "selftest": str((out / "selftest.json").relative_to(EXP))}
    record = save_checkpoint(cli.model, cli.name, cli.tag, hooks.w_bank["wf"], extra)
    print(f"[dar_mx] frozen {cli.name}: {record['sha256']} {record['file_bytes']} bytes", flush=True)
    return record


@torch.inference_mode()
def runtime_check(cli, hooks, out: Path) -> bool:
    """The generation path with the frozen checkpoint."""
    import pq_pipeline
    import rq_common as rq
    os.environ["RQ_FAST_RUNTIME"] = "1"
    model, fast, info = pq_pipeline.load_runtime(cli.model, cli.tag, f"mxwa_{cli.name}")
    model._rq_hooks = fast
    from nar import e14_w4a4kv4 as e14
    equal = True
    for layer, bank in zip(model.model.layers, hooks.w_bank["wmx"]):
        for group in e14._linear_groups(layer):
            for linear, module in group:
                equal &= bool(torch.equal(module.weight.data.float(), bank[linear].to(module.weight.device)))
    row = rows_of(cli.model, 1)[0]
    ids = row["ids"]
    device = model.model.embed_tokens.weight.device

    def full(length: int) -> torch.Tensor:
        if hasattr(fast, "reset"):
            fast.reset()
        tokens = torch.tensor(ids[:length], device=device).unsqueeze(0)
        hidden = model.model(input_ids=tokens, position_ids=torch.arange(length, device=device).unsqueeze(0),
                             past_key_values=rq._new_cache(), use_cache=True).last_hidden_state[0]
        return torch.log_softmax(model.lm_head(hidden).float(), dim=-1)

    def decoded(prefill: int, steps: int) -> torch.Tensor:
        if hasattr(fast, "reset"):
            fast.reset()
        tokens = torch.tensor(ids[:prefill], device=device).unsqueeze(0)
        mask = torch.ones((1, prefill + steps), dtype=torch.long, device=device)
        logits, cache = rq._backbone_step(model, tokens, mask[:, :prefill], torch.arange(prefill, device=device).unsqueeze(0), rq._new_cache())
        rows = [logits[0]]
        for step in range(steps):
            token = torch.tensor([[ids[prefill + step]]], device=device)
            logits, cache = rq._backbone_step(model, token, mask[:, :prefill + step + 1],
                                              torch.tensor([[prefill + step]], device=device), cache)
            rows.append(logits[0])
        return torch.log_softmax(torch.stack(rows), dim=-1)

    def compare(a: torch.Tensor, b: torch.Tensor) -> dict:
        a, b = a.double(), b.double()
        return {"positions": int(a.shape[0]), "mean_kl": float((a.exp() * (a - b)).sum(-1).mean()),
                "top1_agreement": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
                "max_abs_logp_diff_first_position": float((a[0] - b[0]).abs().max())}

    result = {"weights_equal_to_the_bank": equal, "runtime": info.get("kv_runtime"), "mx": info.get("mx"), "pairs": []}
    reference = full(1024)
    again = full(1024)
    result["pairs"].append({"pair": "one pass of 1024 tokens against the same pass again", **compare(reference, again)})
    shorter = full(1000)
    result["pairs"].append({"pair": "one pass of 1024 tokens against one pass of 1000 tokens (yardstick: another shape, same code)",
                            **compare(reference[:1000], shorter)})
    for prefill in (2, 4, 8, 31, 32, 33, 63, 64, 65, 96, 97, 500):
        steps = 80
        try:
            rows = decoded(prefill, steps)
        except Exception as error:  # noqa: BLE001
            result["pairs"].append({"pair": f"prefill {prefill}", "prefill": prefill, "error": repr(error)[:300]})
            continue
        result["pairs"].append({"pair": f"prefill {prefill} + {steps} decoded tokens against one pass", "prefill": prefill,
                                **compare(reference[prefill - 1:prefill + steps], rows)})
    first = [item["max_abs_logp_diff_first_position"] for item in result["pairs"] if item.get("prefill", 99) <= 8 and "error" not in item]
    result["first_position_after_a_short_prefill_max_abs_logp_diff"] = max(first) if first else None
    (out / "runtime.json").write_text(json.dumps(result, indent=1, default=str))
    print("[dar_mx] runtime", json.dumps(result, default=str)[:3000], flush=True)
    del model, fast
    torch.cuda.empty_cache()
    return bool(equal)


PASSES = {"C0": ("w4", "a4"), "Wmx_A4": ("wmx", "a4"), "W4_Amx": ("w4", "amx"), "Wmx_Amx": ("wmx", "amx"),
          "Wf_Af": ("wf", "af"), "Wmx_Af": ("wmx", "af"), "Wf_Amx": ("wf", "amx"), "Wf_A4": ("wf", "a4"), "W4_Af": ("w4", "af")}


@torch.inference_mode()
def kl_table(cli, net, hooks, out: Path) -> None:
    import dar_wak
    import r2_measure as rm
    import rq_common as rq
    reference = rm.load_reference(argparse.Namespace(model=cli.model), "default")
    rows = rows_of(cli.model, 8)
    names = cli.passes or list(PASSES)
    table = {name: [] for name in names}
    target = out / f"kl_{cli.tag}.json"
    for count, row in enumerate(rows):
        ids, first = row["ids"], row["measure_start"]
        tensor = torch.tensor(ids, dtype=torch.long)
        log_ref = torch.empty((len(ids) - first, reference.lm_head.out_features), dtype=torch.float32, device="cuda")
        for low, hidden in dar_wak.forward(reference, tensor, 512, first):
            log_ref[low - (first - 1):low - (first - 1) + hidden.shape[0]] = torch.log_softmax(reference.lm_head(hidden).float(), dim=-1)
        for name in names:
            set_pass(hooks, *PASSES[name])
            total = 0.0
            for low, hidden in dar_wak.forward(net, tensor, 512, first):
                a = log_ref[low - (first - 1):low - (first - 1) + hidden.shape[0]]
                c = torch.log_softmax(net.lm_head(hidden).float().to("cuda"), dim=-1)
                total += float((a.exp() * (a - c)).sum(-1).double().sum())
            table[name].append(total / (len(ids) - first))
        print(f"[dar_mx] kl {count + 1}/{len(rows)} {row['id']} " + " ".join(f"{name} {table[name][-1]:.4f}" for name in names), flush=True)
        del log_ref
    set_pass(hooks, "w4", "a4")
    rng = np.random.default_rng(20261221)
    picks = rng.integers(0, len(rows), size=(20000, len(rows)))
    summary = {}
    for name in names:
        values = np.array(table[name])
        entry = {"mean": float(values.mean()), "per_sequence": table[name]}
        if "C0" in table and name != "C0":
            diff = values - np.array(table["C0"])
            boot = diff[picks].mean(1)
            entry["minus_C0"] = float(diff.mean())
            entry["minus_C0_interval"] = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
        summary[name] = entry
    target.write_text(json.dumps({"command": " ".join(sys.argv), "model": cli.model, "rotation_tag": cli.tag,
                                  "sequences": [row["id"] for row in rows], "metric": "mean KL(BF16 || pass) over the measured positions of a sequence, then over the sequences",
                                  "passes": {name: PASSES[name] for name in names}, "summary": summary, **rq.environment_record()}, indent=1, default=str))
    del reference
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m1")
    parser.add_argument("--tag", default="c0", help="checkpoint whose rotations are used (c0; g1r1haar for the one comparison without training)")
    parser.add_argument("--name", default="mx0")
    parser.add_argument("--steps", nargs="+", default=["selftest", "freeze", "runtime", "kl"], choices=["selftest", "freeze", "runtime", "kl"])
    parser.add_argument("--passes", nargs="*", choices=list(PASSES))
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    if cli.tag != "c0" and set(cli.steps) - {"kl"}:
        raise SystemExit("a checkpoint is frozen for C0's rotations only")
    import rq_common as rq
    net, hooks, info = load_dar(cli.model, cli.tag)
    (out / f"meta_{cli.tag}.json").write_text(json.dumps({"command": " ".join(sys.argv), "args": vars(cli), "runtime": info,
                                                          **rq.environment_record()}, indent=1, default=str))
    if "selftest" in cli.steps:
        if not selftest(cli, net, hooks, out):
            raise SystemExit("[dar_mx] self-test failed; nothing is frozen")
        (out / "selftest.PASSED").write_text(time.strftime("%F %T"))
    if "freeze" in cli.steps:
        if not (out / "selftest.PASSED").exists():
            raise SystemExit("[dar_mx] no passed self-test")
        freeze(cli, net, hooks, out)
    if "runtime" in cli.steps:
        if not runtime_check(cli, hooks, out):
            raise SystemExit("[dar_mx] the runtime does not hold the frozen weights")
    if "kl" in cli.steps:
        kl_table(cli, net, hooks, out)
    (out / f"DONE_{cli.tag}").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
