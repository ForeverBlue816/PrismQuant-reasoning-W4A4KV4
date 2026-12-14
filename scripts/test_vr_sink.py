#!/usr/bin/env python3
"""CPU test of the local-replay accumulators (scripts/vr_local.py::Sink) on synthetic tensors.

A random o_proj weight, random attention weights (causal, two chunks) and random values stand in for one layer.
1. Brute force. For single source tokens, B_t is built explicitly (attention weights of the query heads sharing the
   KV head times the o_proj column blocks, stacked over the measured queries that read the token outside the window):
   rho, |B|_F^2 and |B e|^2 of every variant must equal the accumulated values. The L2 sums must equal a direct
   computation with all heads and positions inside the norm.
2. Estimator against theory. Values with independent uniform fractional parts: the measured B/A ratio of each rho bin
   against 1 + 2/g - (1 + 1/g) rho, and the L1 ratios against 1/g, 1 + 2/g and 1 + (g-1)/g^2. A second weight with a
   planted sensitivity to the constant direction puts groups above the balance point.
Writes runs/v_rounding/tests/sink.json.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent / "research"))
import pq_vround  # noqa: E402
import vr_local  # noqa: E402
from nar import experiment as base  # noqa: E402

G, KV, SHARE, WINDOW = 128, 2, 6, 32
HEADS = KV * SHARE
BINS = [0, 0.5 / 128, 1 / 128, 2 / 129, 0.05, 0.25, 1.0]


def run(weight: torch.Tensor, total: int, start: int, seed: int, chunk: int = 512):
    generator = torch.Generator().manual_seed(seed)
    value = torch.randn((1, KV, total, G), generator=generator) * (0.5 + torch.rand((1, KV, total, 1), generator=generator))
    value = value + 0.3 * torch.randn((1, KV, total, 1), generator=generator)
    module = types.SimpleNamespace(o_proj=types.SimpleNamespace(weight=weight))
    sink = vr_local.Sink([0], start, total, base, pq_vround, BINS)
    all_weights = []
    for first in range(0, total, chunk):
        stop = min(first + chunk, total)
        scores = torch.randn((1, HEADS, stop - first, stop), generator=generator) * 2
        causal = torch.arange(stop).unsqueeze(0) <= torch.arange(first, stop).unsqueeze(1)
        weights = torch.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1)
        sink.chunk(0, module, first, weights, value[:, :, :stop])
        all_weights.append((first, weights))
    summary, arrays = sink.finalize()
    return value, all_weights, sink, summary["0"], arrays


def brute(weight, value, all_weights, sink, start: int, kv: int, token: int):
    """B_t for one source token and KV head, stacked over the measured queries that read it outside the window."""
    blocks = weight.double().view(weight.shape[0], KV, SHARE, G)[:, kv]                # [out, share, g]
    rows = []
    for first, weights in all_weights:
        for local in range(weights.shape[2]):
            position = first + local
            if position < start or token > position - WINDOW:
                continue
            w = weights[0].view(KV, SHARE, weights.shape[2], -1)[kv, :, local, token].double()
            rows.append(torch.einsum("j,djc->dc", w, blocks))
    stacked = torch.cat(rows) if rows else torch.zeros((0, G), dtype=torch.float64)
    u = torch.full((G,), G ** -0.5, dtype=torch.float64)
    errors, _ = sink.errors(0, value)
    out = {"norm": float(stacked.square().sum()), "rho": float((stacked @ u).square().sum() / stacked.square().sum().clamp_min(1e-300))}
    for name in ("A", "B", "C"):
        out[name] = float((stacked @ errors[name][0, kv, token].double()).square().sum())
    return out


def direct_l2(weight, value, all_weights, sink, start: int):
    errors, _ = sink.errors(0, value)
    out = {name: {"attention": 0.0, "linear": 0.0, "a4": 0.0} for name in errors}
    for first, weights in all_weights:
        stop = weights.shape[3]
        for local in range(weights.shape[2]):
            position = first + local
            if position < start:
                continue
            w = weights[0, :, local]                                                    # [heads, stop]
            outside = (torch.arange(stop) <= position - WINDOW).float()
            star = torch.cat([w[h] @ value[0, h // SHARE, :stop] for h in range(HEADS)])
            star_a4 = base.dynamic_asym_int4(star.unsqueeze(0), G)[0][0]
            for name, error in errors.items():
                delta = torch.cat([(w[h] * outside) @ error[0, h // SHARE, :stop] for h in range(HEADS)])
                out[name]["attention"] += float(delta.double().square().sum())
                out[name]["linear"] += float((weight @ delta).double().square().sum())
                through = weight @ (base.dynamic_asym_int4((star + delta).unsqueeze(0), G)[0][0] - star_a4)
                out[name]["a4"] += float(through.double().square().sum())
    return out


def close(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= tolerance * max(abs(a), abs(b), 1e-30)


def main() -> None:
    torch.manual_seed(0)
    result, ok = {}, True
    # 1. brute force on a short sequence (two chunks: 512 + 138 tokens)
    weight = torch.randn((HEADS * G, HEADS * G)) / (HEADS * G) ** 0.5
    total, start = 650, 40
    value, all_weights, sink, summary, arrays = run(weight, total, start, seed=1)
    checks = []
    for kv, token in ((0, 0), (0, 5), (1, 39), (0, 300), (1, 479), (1, 480), (0, 600), (1, 617), (0, 618), (1, 649)):
        want = brute(weight, value, all_weights, sink, start, kv, token)
        got = {"norm": float(arrays["L0_norm"][kv, token]), "rho": float(arrays["L0_rho_u"][kv, token]),
               **{name: float(arrays[f"L0_measured_{name}"][kv, token]) for name in ("A", "B", "C")}}
        same = all(close(want[key], got[key], 2e-4) for key in want) if want["norm"] > 0 else got["norm"] == 0
        checks.append({"kv_head": kv, "token": token, "brute_force": want, "accumulated": got, "equal": same})
        ok &= same
    result["single_tokens"] = checks
    result["tokens_never_read_outside_window"] = summary["tokens_never_read_outside_window"]
    ok &= summary["tokens_never_read_outside_window"] == WINDOW         # the last 32 tokens
    want = direct_l2(weight, value, all_weights, sink, start)
    got = summary["L2"]["variants"]
    result["L2"] = {name: {key: {"direct": want[name][key], "accumulated": got[name][key],
                                 "equal": close(want[name][key], got[name][key], 2e-4)} for key in ("attention", "linear", "a4")}
                    for name in want}
    ok &= all(item["equal"] for entry in result["L2"].values() for item in entry.values())
    ok &= summary["L2"]["reference"]["queries"] == total - start
    ok &= summary["L1"]["tokens"] == total - WINDOW

    # 2. estimator against theory
    g = G
    theory = {"mean_direction": 1 / g, "complement": 1 + 2 / g, "total": 1 + (g - 1) / g ** 2}
    l1 = summary["L1"]
    measured = {"mean_direction": sum(l1["B"]["u"]) / sum(l1["A"]["u"]),
                "complement": (sum(l1["B"]["total"]) - sum(l1["B"]["u"])) / (sum(l1["A"]["total"]) - sum(l1["A"]["u"])),
                "total": sum(l1["B"]["total"]) / sum(l1["A"]["total"]),
                "C_along_its_direction": sum(l1["C"]["c0"]) / sum(l1["A"]["c0"]), "C_along_u": sum(l1["C"]["u"]) / sum(l1["A"]["u"]),
                "codes_changed_B": sum(l1["B"]["codes_changed"]) / (KV * l1["tokens"] * g)}
    result["L1_synthetic"] = {"theory": theory, "measured": measured}
    ok &= close(measured["complement"], theory["complement"], 0.01) and close(measured["total"], theory["total"], 0.01)
    ok &= 0.5 / g < measured["mean_direction"] < 2 / g and 0.5 / g < measured["C_along_its_direction"] < 2 / g
    ok &= 0.8 < measured["C_along_u"] < 1.25

    planted = weight.clone()                                # every column block gains a strong response to the constant vector
    u = torch.full((G,), G ** -0.5)
    planted += 0.35 * torch.randn((HEADS * G, HEADS, 1)).mul(u.view(1, 1, G)).reshape(HEADS * G, HEADS * G)
    table = {}
    for label, w, seed in (("random weight", weight, 2), ("planted constant-direction sensitivity", planted, 3)):
        _, _, _, _, arr = run(w, 1536, 40, seed=seed)
        norm = torch.tensor(arr["L0_norm"]).double()
        keep = norm > 0
        rho = torch.tensor(arr["L0_rho_u"]).double()[keep]
        weightings = (torch.tensor(arr["L0_scale"]).double().square() * norm)[keep]
        a, b = torch.tensor(arr["L0_measured_A"])[keep], torch.tensor(arr["L0_measured_B"])[keep]
        mean_rho = float((weightings * rho).sum() / weightings.sum())
        entry = {"groups": int(keep.sum()), "weighted_mean_rho": mean_rho, "share_above_balance": float((rho > 2 / (g + 1)).double().mean()),
                 "predicted_B_over_A": 1 + 2 / g - (1 + 1 / g) * mean_rho, "measured_B_over_A": float(b.sum() / a.sum())}
        table[label] = entry
        ok &= abs(entry["predicted_B_over_A"] - entry["measured_B_over_A"]) < 0.02
    ok &= table["random weight"]["weighted_mean_rho"] < 2 / (g + 1) < table["planted constant-direction sensitivity"]["weighted_mean_rho"]
    ok &= table["planted constant-direction sensitivity"]["measured_B_over_A"] < 1 < table["random weight"]["measured_B_over_A"]
    result["rho_synthetic"] = table
    result["passed"] = bool(ok)
    out = ROOT / "runs/v_rounding/tests/sink.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps({"L1_synthetic": result["L1_synthetic"], "rho_synthetic": table,
                      "single_tokens_equal": [c["equal"] for c in checks],
                      "L2_equal": {n: {k: v["equal"] for k, v in e.items()} for n, e in result["L2"].items()}}, indent=1))
    print("PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
