#!/usr/bin/env python3
"""CPU checks of scripts/pq_vround.py (no model needed).

1. joint_codes against the NumPy reference of the task note (round_group), with and without sign masks, including
   clipped inputs and ties; against brute force over floor/ceil choices for small groups.
2. v_qdq(mode="nearest") against nar.experiment.dynamic_asym_int4, bit for bit, including constant groups, tiny
   ranges and fp16 corner cases.
3. Invariants of joint and signed: code range, integer sum = round(sum y), |group-mean error| <= s / (2 g) against
   the clipped input (a float32 dequantization tolerance is reported separately), degenerate groups unchanged.
4. A slice of the tokens gives the same result as the slice of the whole (what the incremental path relies on).
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pq_vround as vr  # noqa: E402


def round_group(y, signs=None):
    """The NumPy reference from the task note, unchanged."""
    x = np.asarray(y, dtype=np.float64)
    if x.ndim == 0 or x.shape[-1] == 0 or not np.isfinite(x).all():
        raise ValueError("nonempty, finite groups required")
    x = np.clip(x, 0, 15)
    signs = np.ones(x.shape[-1]) if signs is None else np.asarray(signs)
    if signs.shape != (x.shape[-1],) or not np.isin(signs, [-1, 1]).all():
        raise ValueError("one fixed sign per channel")
    v = np.where(signs > 0, x, 15 - x)
    lo = np.floor(v).astype(np.int64)
    target = np.rint(v.sum(axis=-1, keepdims=True)).astype(np.int64)
    k = target - lo.sum(axis=-1, keepdims=True)
    order = np.argsort(-(v - lo), axis=-1, kind="stable")
    rank = np.argsort(order, axis=-1)
    q = lo + (rank < k)
    assert np.array_equal(q.sum(axis=-1, keepdims=True), target)
    assert np.all((q >= 0) & (q <= 15))
    return np.where(signs > 0, q, 15 - q).astype(np.uint8)


def main() -> None:
    from nar import experiment as base
    rng = np.random.default_rng(20261214)
    report = {}

    # 1. codes against the NumPy reference and brute force
    assert vr.joint_codes(torch.tensor([2.49, 3.48, 4.47, 5.46])).tolist() == [3, 4, 4, 5]
    cases = 0
    for g in (1, 2, 4, 8, 128):
        tests = np.vstack([rng.uniform(-1, 16, (400, g)), np.zeros(g), np.full(g, 15), np.full(g, .5), np.full(g, 2.125),
                           np.round(rng.uniform(0, 15, (50, g)) * 2) / 2])          # many exact ties
        for sign in (None, rng.permutation(np.repeat([-1, 1], [g // 2, g - g // 2]))):
            flip = None if sign is None else torch.tensor(sign < 0)
            ours = vr.joint_codes(torch.tensor(tests), flip).numpy()
            assert np.array_equal(ours, round_group(tests, sign)), (g, sign)
            cases += len(tests)
            if g <= 8:
                bits = np.array(list(product([0, 1], repeat=g)))
                s = np.ones(g) if sign is None else sign
                for y, q in zip(np.clip(tests, 0, 15), ours):
                    z = np.where(s > 0, y, 15 - y)
                    options = np.floor(z) + bits
                    ok = (options.max(1) <= 15) & (options.sum(1) == np.rint(z.sum()))
                    best = ((options[ok] - z) ** 2).sum(1).min()
                    assert abs(best - ((q - y) ** 2).sum()) < 1e-10
                    assert abs((q - y) @ s) <= .5 + 1e-10
    report["codes_vs_numpy_reference"] = {"groups_compared": cases, "passed": True}

    # 2. nearest mode against the pipeline's quantizer, bit for bit
    torch.manual_seed(0)
    g = 128
    inputs = [torch.randn(3, 2, 40, g), torch.randn(3, 2, 40, g) * 1e-3, torch.randn(3, 2, 40, g) * 50 + 7,
              torch.full((1, 2, 5, g), 0.37), torch.zeros(1, 2, 5, g), torch.randn(1, 2, 5, g) * 1e-9,
              torch.randn(1, 2, 5, g) * 1e-6 + 3.0, torch.randn(2, 2, 33, g).to(torch.bfloat16).float()]
    inputs[0][0, 0, 3] = 1.25          # a constant group inside a regular tensor
    identical = 0
    for x in inputs:
        expected, scale16, zero16, q = base.dynamic_asym_int4(x, g)
        got, info = vr.v_qdq(base, x, g, "nearest", detail=True)
        assert torch.equal(expected, got) and torch.equal(q, info["codes"].to(torch.uint8))
        assert torch.equal(scale16.float(), info["scale"].squeeze(-1)) and torch.equal(zero16.float(), info["zero"].squeeze(-1))
        identical += x[..., 0].numel()
    report["nearest_vs_pipeline_quantizer"] = {"groups_compared": identical, "bitwise_identical": True}

    # 3. invariants of joint and signed
    worst = {"joint": {"sum": 0.0, "mean_units": 0.0, "mean_real_over_bound": 0.0}, "signed": {"sum": 0.0}}
    flip = torch.stack([vr.sign_mask(0, 9, head, g) for head in range(2)]).lt(0).view(1, 2, 1, 1, g)
    assert int(flip.sum()) == g and vr.sign_mask(0, 9, 0, g).ne(vr.sign_mask(0, 9, 1, g)).any()
    changed = total = 0
    names = ["N(0,1)", "N(0,1) x 1e-3", "N(7,50)", "constant 0.37", "zeros", "N(0,1) x 1e-9", "3 + N(0,1) x 1e-6", "bf16-representable N(0,1)"]
    per_input = {}
    for name, x in zip(names, inputs):
        for mode, mask in (("joint", None), ("signed", flip)):
            deq, info = vr.v_qdq(base, x, g, mode, mask, detail=True)
            near = vr.v_qdq(base, x, g, "nearest")
            live = ~info["degenerate"]
            q, y = info["codes"], info["y"].double().clamp(0, 15)
            assert float(q.min()) >= 0 and float(q.max()) <= 15 and torch.equal(q, q.round())
            assert torch.equal(torch.where(live, torch.zeros_like(q), q), torch.where(live, torch.zeros_like(q), info["nearest"]))
            assert torch.equal(deq[(~live).squeeze(-1).squeeze(-1)], near[(~live).squeeze(-1).squeeze(-1)])
            error = q.double() - y
            signed = error if mask is None else torch.where(mask, -error, error)
            total_sum = (signed.sum(-1) * live.squeeze(-1)).abs().max()
            assert float(total_sum) <= 0.5 + 1e-9, (mode, float(total_sum))
            target = y if mask is None else torch.where(mask, 15 - y, y)
            codes = q.double() if mask is None else torch.where(mask, 15 - q.double(), q.double())
            assert torch.equal((codes.sum(-1) * live.squeeze(-1)), (torch.round(target.sum(-1)) * live.squeeze(-1)))
            worst[mode]["sum"] = max(worst[mode]["sum"], float(total_sum))
            if mode == "joint":
                changed += int(((q != info["nearest"]) & live).sum())
                total += int(live.sum()) * g
                worst[mode]["mean_units"] = max(worst[mode]["mean_units"], float((error.mean(-1) * live.squeeze(-1)).abs().max()))
                # in real units against the clipped input x_c = y s + z: |mean(x_hat) - mean(x_c)| <= s / (2 g), plus
                # the float32 rounding of q s + z (reported as a ratio to the bound)
                scale, zero = info["scale"].double(), info["zero"].double()
                clipped = y * scale + zero
                gap = (base.group_view(deq.float(), g).double().mean(-1, keepdim=True) - clipped.mean(-1, keepdim=True)).abs()
                ratio = (gap / (scale / (2 * g)))[live]
                if ratio.numel():
                    per_input[name] = float(ratio.max())
                    worst[mode]["mean_real_over_bound"] = max(worst[mode]["mean_real_over_bound"], float(ratio.max()))
    assert worst["joint"]["mean_units"] <= 0.5 / g + 1e-12
    report["invariants"] = {**worst, "bound_in_units": 0.5 / g, "codes_changed_share_joint": changed / total, "passed": True,
                            "mean_real_over_bound_by_input": per_input,
                            "note": "mean_real_over_bound: |mean(x_hat) - mean(clipped x)| / (s / 2g) with the float32 "
                                    "dequantization included; the excess over 1 is float32 rounding of q s + z, large only where "
                                    "the step is near the float32 spacing of the offset"}

    # 4. slices
    x = inputs[0]
    for mode, mask in (("nearest", None), ("joint", None), ("signed", flip)):
        whole = vr.v_qdq(base, x, g, mode, mask)
        assert torch.equal(whole[..., 7:29, :], vr.v_qdq(base, x[..., 7:29, :], g, mode, mask))
        assert torch.equal(whole[1:2], vr.v_qdq(base, x[1:2], g, mode, mask))
    report["slices"] = {"passed": True}
    print(json.dumps(report, indent=1))
    out = Path(__file__).resolve().parent.parent / "runs/v_rounding/tests/unit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("PASS")


if __name__ == "__main__":
    main()
