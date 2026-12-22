#!/usr/bin/env python3
"""Runtime switches for the attribution of the C0 loss (task of 2026-12-21, section 4).

The C0 runtime (W4, A4, K4, V INT4 nearest, the checkpoint's rotations) with three independent switches:

  W   the 7 linear weights of every layer: the GPTQ checkpoint, or the original weights after the same norm fusion and
      the same rotations (rebuilt with the pipeline's own _prepare_rotated_model; never a dequantized GPTQ weight)
  A   the activation quantizer at the input of the linears, per entry class:
        qkv     input shared by q_proj, k_proj, v_proj
        o       input of o_proj
        gateup  input shared by gate_proj, up_proj
        down    input of down_proj (after R4)
  K   the key quantizer of the attention (completed 32-token chunks); off = keys in floating point, same code path

V stays INT4 nearest (scripts/pq_vround.py) unless set_policy(float_layers=...) of the parent class is used. Nothing
else changes: rotations, groups, window, attention code and cache handling are those of the parent hooks.
"""
from __future__ import annotations

import os

import torch

A_KINDS = ("qkv", "o", "gateup", "down")
_STATE = {"k_float": False, "patched": False}


def _patch_key_quantizer(e14) -> None:
    if _STATE["patched"]:
        return
    original = e14._kivi_key_qdq

    def key_qdq(key, valid=None):
        return key if _STATE["k_float"] else original(key, valid)

    e14._kivi_key_qdq = key_qdq
    _STATE["patched"] = True


def build(e14, base):
    import pq_mxv
    parent = pq_mxv.build(e14, base, incremental=False)
    _patch_key_quantizer(e14)

    class DAR(parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.a_float: set[str] = set()
            self.kind_of: dict[int, tuple[int, str]] = {}
            self.a_single = None        # (layer, entry class, first position of the call, position): A4 there only
            self.w_state = "w4"
            self.w_bank: dict[str, list] = {}

        def install(self) -> None:
            super().install()
            for layer, block in enumerate(self.model.model.layers):
                attn, mlp = block.self_attn, block.mlp
                for kind, modules in (("qkv", (attn.q_proj, attn.k_proj, attn.v_proj)), ("o", (attn.o_proj,)),
                                      ("gateup", (mlp.gate_proj, mlp.up_proj)), ("down", (mlp.down_proj,))):
                    for module in modules:
                        self.kind_of[id(module)] = (layer, kind)

        def quantize_input(self, module, inputs):
            layer, kind = self.kind_of[id(module)]
            if self.a_single is not None:
                target_layer, target_kind, start, position = self.a_single
                value = inputs[0]
                if kind != target_kind or layer != target_layer or not start <= position < start + value.shape[-2]:
                    return inputs
                index = position - start
                out = value.clone()
                piece, _, _, _ = base.dynamic_asym_int4(value[..., index:index + 1, :], e14.GROUP)
                out[..., index:index + 1, :] = piece.to(value.dtype)
                return (out,) + inputs[1:]
            if kind in self.a_float:
                return inputs
            return super().quantize_input(module, inputs)

        # ---- switches -----------------------------------------------------------------------------------------
        def set_switches(self, w: bool = True, a=True, k: bool = True) -> None:
            """True = quantized as in C0. `a` may be True, False or the set of entry classes kept in floating point."""
            self.a_float = set() if a is True else set(A_KINDS) if a is False else set(a)
            if self.a_float - set(A_KINDS):
                raise ValueError(self.a_float)
            _STATE["k_float"] = not k
            self.set_weights("w4" if w else "wf")
            self.mx_cache = {}

        def set_weights(self, state: str) -> None:
            if state == self.w_state:
                return
            for layer, bank in zip(self.model.model.layers, self.w_bank[state]):
                modules = {name: module for group in e14._linear_groups(layer) for name, module in group}
                for name, module in modules.items():
                    module.weight.data.copy_(bank[name])
            self.w_state = state

    return DAR


def load(model: str = "m1", tag: str = "c0", float_weights: bool = True, wrap=None):
    """Returns model, hooks, info. With float_weights the bank holds both weight sets (on the GPU)."""
    import pq_pipeline
    from nar import e14_w4a4kv4 as e14
    from nar import experiment as base
    os.environ["RQ_FAST_RUNTIME"] = "0"
    net, hooks, info = pq_pipeline.load_runtime(model, tag, "w4a4kv4_vnearest")
    settings = dict(activation_kind=hooks.activation_kind, quantize_kv=True)
    rotations = hooks.rotations
    hooks.close()
    hooks_class = build(e14, base)
    if wrap is not None:        # a subclass with more modes (scripts/dar_mx.py)
        hooks_class = wrap(hooks_class)
    dar = hooks_class(net, rotations, **settings)
    dar.install()
    info = {**info, "runtime": "scripts/dar_runtime.py on scripts/pq_mxv.py (INT4 nearest V)"}
    if float_weights:
        key, _model_id, workdir, e22 = pq_pipeline.setup(model, tag)
        variant = pq_pipeline.variant_of(workdir)
        args = pq_pipeline.namespace(e22, key, workdir, ["evaluate", "--row", pq_pipeline.ROWS[variant["rotation"]],
                                                         "--benchmark", "wikitext"])
        dar.w_bank["w4"] = [{name: tensor.to("cuda") for name, tensor in e14._layer_state(layer).items()}
                            for layer in net.model.layers]
        original, _rotations, _fold = e14._prepare_rotated_model(workdir, key, variant["rotation"], args.seed,
                                                                 args.weight_row_batch)
        dar.w_bank["wf"] = [{name: tensor.to("cuda", dtype=torch.float32) for name, tensor in e14._layer_state(layer).items()}
                            for layer in original.model.layers]
        same_embed = bool(torch.equal(original.model.embed_tokens.weight.float().cpu(), net.model.embed_tokens.weight.float().cpu()))
        same_head = bool(torch.equal(original.lm_head.weight.float().cpu(), net.lm_head.weight.float().cpu()))
        changed = sum(int(not torch.equal(a[name], b[name])) for a, b in zip(dar.w_bank["w4"], dar.w_bank["wf"]) for name in a)
        del original
        torch.cuda.empty_cache()
        info["float_weights"] = {"source": "e14._prepare_rotated_model: original weights, same norm fusion and rotations",
                                 "embedding_equal": same_embed, "lm_head_equal": same_head,
                                 "linear_weights_that_differ": changed, "linear_weights": 7 * len(dar.w_bank["w4"])}
        if not (same_embed and same_head):
            raise AssertionError("embedding or head of the two weight sets differ")
    return net, dar, info
