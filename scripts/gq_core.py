#!/usr/bin/env python3
"""A4 with fitted range, and hooks that expose the inputs of the linears (task "improve the quantizer or GPTQ",
2026-12-31). Codes, group size and stored metadata are those of C0: 4-bit codes, one FP16 scale and one FP16 offset per
token and 128-group; only the choice of the two numbers changes.

  min    C0: offset = group minimum, scale = range / 15
  mean   C0 codes and scale, offset = mean(x) - scale * mean(codes)  (section 3 of docs/2026-12-31b/START_HERE.md)
  fit    range shrunk by the best of 4 factors about its centre, least-squares scale and offset for the codes, new codes,
         least squares again; never worse than `min` in squared error before the FP16 rounding of the two numbers.
         The least-squares offset keeps the group mean, so `fit` contains `mean`.
"""
from __future__ import annotations

import torch

SHRINK = (1.0, 0.92, 0.85, 0.78)


def _codes(x, z, s):
    return ((x - z) / s).round_().clamp_(0, 15)


def _least_squares(x, xm, q, s_old):
    qm = q.mean(-1, keepdim=True)
    dq = q - qm
    var = dq.square().sum(-1, keepdim=True)
    s = torch.where(var > 0, ((x - xm) * dq).sum(-1, keepdim=True) / var.clamp_min(1e-12), s_old)
    s = torch.where(s > 0, s, s_old)
    return xm - s * qm, s


def a4(x: torch.Tensor, group: int = 128, mode: str = "fit") -> torch.Tensor:
    shape, dtype = x.shape, x.dtype
    x = x.float().reshape(*shape[:-1], -1, group)
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    s0 = (hi - lo) / 15
    s0 = torch.where(s0.to(torch.float16) > 0, s0, torch.ones_like(s0))
    if mode in ("min", "mean"):
        s, z = s0.to(torch.float16).float(), lo.to(torch.float16).float()
        q = _codes(x, z, s)
        if mode == "mean":
            z = (x.mean(-1, keepdim=True) - s * q.mean(-1, keepdim=True)).to(torch.float16).float()
        return (q * s + z).reshape(shape).to(dtype)
    if mode != "fit":
        raise ValueError(mode)
    centre = lo + 7.5 * s0
    best = None
    for k in SHRINK:
        s = s0 * k
        z = centre - 7.5 * s
        e = (_codes(x, z, s) * s + z - x).square_().sum(-1, keepdim=True)
        if best is None:
            best, scale = e, s
        else:
            better = e < best
            best, scale = torch.where(better, e, best), torch.where(better, s, scale)
    xm = x.mean(-1, keepdim=True)
    z = centre - 7.5 * scale
    z, s = _least_squares(x, xm, _codes(x, z, scale), scale)
    q = _codes(x, z, s)
    z, s = _least_squares(x, xm, q, s)
    s16 = s.to(torch.float16).float()
    s = torch.where(s16 > 0, s16, torch.ones_like(s16))
    z = (xm - s * q.mean(-1, keepdim=True)).to(torch.float16).float()      # the offset absorbs the rounding of the scale
    return (q * s + z).reshape(shape).to(dtype)


def wrap(parent_of):
    """dar_runtime.load(..., wrap=wrap(rm_measure.tail_attention)): the A4 mode is `mode:<name>` in hooks.a_float (or
    hooks.a_mode), `tap(layer, kind, x)` sees every input of a linear before A4 and may return a replacement."""
    def build(parent):
        class Fit(parent_of(parent)):
            a_mode, tap = "min", None

            def quantize_input(self, module, inputs):
                layer, kind = self.kind_of[id(module)]
                if kind in self.a_float:
                    if self.tap is not None:
                        self.tap(layer, kind, inputs[0], None)
                    return inputs
                mode = next((x[5:] for x in self.a_float if x.startswith("mode:")), self.a_mode)
                out = super().quantize_input(module, inputs) if mode == "min" else (a4(inputs[0], mode=mode),) + inputs[1:]
                if self.tap is not None:
                    self.tap(layer, kind, inputs[0], out[0])
                return out
        return Fit
    return build


def runtime(hooks_class):
    """The hooks of a generation runtime with the fitted range at every A4 input (quant_config w4a4kv4_fit)."""
    class Fitted(hooks_class):
        def quantize_input(self, module, inputs):
            return (a4(inputs[0]),) + inputs[1:]
    return Fitted


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(64, 4, 2560) * torch.rand(64, 4, 1).exp()
    x[0, 0] = 3.0                                                    # a constant row
    x[1, 0, 5] = 400.0                                               # one large entry
    e = {m: (a4(x, mode=m) - x).square().reshape(64, 4, 20, 128).sum(-1) for m in ("min", "mean", "fit")}
    assert float(e["min"][0, 0].max()) == 0 and float(e["fit"][0, 0].max()) == 0
    assert bool((e["fit"] <= e["min"] * 1.01 + 1e-6).all()), "fit is worse than min somewhere"
    means = (a4(x, mode="fit") - x).reshape(64, 4, 20, 128).mean(-1).abs().max()
    print("fit / min squared error", round(float(e["fit"].sum() / e["min"].sum()), 4), "| typical group",
          round(float((e["fit"][2:] / e["min"][2:]).mean()), 4), "| largest group-mean error of fit", float(means))
