#!/usr/bin/env python3
"""Where the future sensitivity of the R1 entries comes from (configs/dar/amendment_6.json, 'mechanism'; exploratory,
descriptive: no rotation is built from it).

Floating-point model (float32), the selection sequences, windows and detached prefix of scripts/dar_zero.py.

Per window:
  1. one clean pass; per layer the attention every position of the window receives from later positions of the window
     (mean over heads and the largest per-head sum; in total and by distance of the reading position);
  2. `--targets` target positions drawn from the window's targets; for each, y ~ the model's own distribution and one
     backward pass of log p_u(y_u). The shared q/k/v input has three taps, at the inputs of q_proj, k_proj and v_proj
     (after the norm weight; the gradient is turned into the coordinates of section 3, before the weight, by the chain
     rule), so g = g_Q + g_K + g_V; the gate/up entry keeps the one tap of section 3. Per layer and distance class
     (target position - source position: 0, 1-8, 9-32, 33-128, 129-512, above 512) the sums over the sources of the
     3 x 3 Gram matrix [g_p . g_p'] and of ||g_gateup||^2 are stored.

In expectation over y the scores of different targets are uncorrelated, so the sum over all targets of these
per-target squares is the joint weight w of section 3; the sample of targets estimates it (x targets / sampled).

Check at the first window: the three taps against the single tap of scripts/dar_zero.py on one target.
Report: scripts/analysis/dar_mech_report.py (CPU).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import dar_fwd as fwd  # noqa: E402
import dar_zero as dz  # noqa: E402

EDGES = (0, 8, 32, 128, 512)                      # classes: 0 | 1-8 | 9-32 | 33-128 | 129-512 | > 512
CLASSES = ("0", "1-8", "9-32", "33-128", "129-512", ">512")
PATHS = ("q", "k", "v")
RECEIVED = ("all", "largest head") + CLASSES[1:]


def classes_of(distance: torch.Tensor) -> torch.Tensor:
    return torch.bucketize(distance, torch.tensor(EDGES, device=distance.device))


class Received:
    """Attention function of a clean pass that also records what every key of the window receives from later queries."""
    def __init__(self, layers: int, length: int, device):
        self.store = torch.zeros((layers, len(RECEIVED), length), device=device)
        self.layer = 0
        distance = torch.arange(length, device=device).unsqueeze(1) - torch.arange(length, device=device).unsqueeze(0)   # query - key
        self.later = distance > 0
        self.cls = classes_of(distance.clamp_min(0))

    def __call__(self, net, q, k, v, prefix_k=None, prefix_v=None):
        out = fwd.attend(net, q, k, v, prefix_k, prefix_v)
        keys = k if prefix_k is None else torch.cat([prefix_k, k], dim=2)
        queries, prefix = q.shape[2], keys.shape[2] - q.shape[2]
        visible = fwd.causal_mask(queries, prefix, q.device)
        group = net.heads // net.kv_heads
        mean = torch.zeros((queries, queries), device=q.device)
        best = torch.zeros(queries, device=q.device)
        for first in range(0, net.heads, fwd.HEAD_CHUNK):
            heads = torch.arange(first, min(first + fwd.HEAD_CHUNK, net.heads), device=q.device)
            scores = torch.matmul(q[:, heads], keys[:, heads // group].transpose(-1, -2)).mul_(net.scaling)
            scores.masked_fill_(~visible, float("-inf"))
            weights = torch.softmax(scores.float(), dim=-1)[0, :, :, prefix:] * self.later      # [heads, query, key of the window]
            mean += weights.sum(0)
            best = torch.maximum(best, weights.sum(1).max(0).values)
            del scores, weights
        mean /= net.heads
        self.store[self.layer, 0] = mean.sum(0)
        self.store[self.layer, 1] = best
        for index in range(1, len(CLASSES)):
            self.store[self.layer, 1 + index] = (mean * (self.cls == index)).sum(0)
        self.layer += 1
        return out


def run_paths(net, ids: torch.Tensor, start: int, prefix, zq: torch.Tensor, zg: torch.Tensor) -> torch.Tensor:
    """The floating-point pass with zq [L, 3, T, d] added to the inputs of q_proj, k_proj, v_proj (after the norm
    weight) and zg [L, T, d] at the gate/up site (before the weight, as in section 3). Returns the last hidden state."""
    from torch.utils.checkpoint import checkpoint
    taps = fwd.Taps()
    cos, sin = net.rope(torch.arange(start, start + ids.shape[0], device=net.device))
    cos, sin = cos.unsqueeze(-3), sin.unsqueeze(-3)
    h = net.embed(ids.to(net.device)).unsqueeze(0)
    for layer in range(len(net.layers)):
        pk, pv = prefix[layer] if prefix is not None else (None, None)

        def block(h, z3, z1, layer=layer, pk=pk, pv=pv):
            entry = net.layers[layer]
            x = net.rms(h) * entry["g1"]
            batch, length = h.shape[0], h.shape[1]
            q = net.linear(layer, "q", x + z3[0], taps).view(batch, length, net.heads, net.head_dim)
            k = net.linear(layer, "k", x + z3[1], taps).view(batch, length, net.kv_heads, net.head_dim)
            v = net.linear(layer, "v", x + z3[2], taps).view(batch, length, net.kv_heads, net.head_dim)
            if entry["qn"] is not None:
                q, k = net.rms(q) * entry["qn"], net.rms(k) * entry["kn"]
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            q, k = net._rotate(q, cos, sin), net._rotate(k, cos, sin)
            return net.post_attention(layer, h, fwd.attend(net, q, k, v, pk, pv), taps, z1)

        h = checkpoint(block, h, zq[layer], zg[layer], use_reentrant=False)
    return h


def target_gradient(setup, ids, window, prefix, row: int, y: int):
    """d log p_u(y) / d (tap) for the target row `row` of the window: q/k/v taps [L, 3, T, d] in the coordinates before
    the norm weight, gate/up tap [L, T, d]."""
    net = setup.net
    shape = (setup.layers, ids.shape[0], setup.d)
    zq = torch.zeros((setup.layers, 3, ids.shape[0], setup.d), device=net.device, requires_grad=True)
    zg = torch.zeros(shape, device=net.device, requires_grad=True)
    hidden = run_paths(net, ids, window["start"], prefix, zq, zg)
    position = window["lo"] - window["start"] + row
    score = torch.log_softmax(net.logits(hidden[0, position:position + 1]).float(), dim=-1)[0, y]
    score.backward()
    gamma = torch.stack([entry["g1"] for entry in net.layers])                      # [L, d]
    return zq.grad * gamma[:, None, None, :], zg.grad, position


def accumulate(gq: torch.Tensor, gg: torch.Tensor, position: int, sources: int):
    """Sums over the sources (all, and those of section 3: the window without its last 256 positions) by distance
    class: Gram [L, C, 3, 3], gate/up [L, C]."""
    layers, count = gq.shape[0], position + 1
    distance = position - torch.arange(count, device=gq.device)
    cls = classes_of(distance)
    allowed = (torch.arange(count, device=gq.device) < sources).double()
    gram = torch.zeros((2, layers, len(CLASSES), 3, 3), dtype=torch.float64, device=gq.device)
    gate = torch.zeros((2, layers, len(CLASSES)), dtype=torch.float64, device=gq.device)
    for layer in range(layers):
        g = gq[layer, :, :count].double()                                           # [3, count, d]
        per_source = torch.einsum("ptd,qtd->tpq", g, g)                             # [count, 3, 3]
        own = gg[layer, :count].double().square().sum(-1)
        gram[0, layer].index_add_(0, cls, per_source)
        gram[1, layer].index_add_(0, cls, per_source * allowed[:, None, None])
        gate[0, layer].index_add_(0, cls, own)
        gate[1, layer].index_add_(0, cls, own * allowed)
    return gram, gate


def tap_check(setup, ids, window, prefix, row: int, y_all: torch.Tensor) -> dict:
    """Three taps against the single tap of section 3 for one target."""
    gq, gg, _position = target_gradient(setup, ids, window, prefix, row, int(y_all[row]))
    single, _score = dz.grad_pass(setup, ids, window, prefix, y_all.unsqueeze(1), fwd.attend, rows=[row])
    q_error = float((gq.sum(1) - single[:, 0]).norm() / single[:, 0].norm().clamp_min(1e-30))
    g_error = float((gg - single[:, 1]).norm() / single[:, 1].norm().clamp_min(1e-30))
    return {"target_row": row, "qkv_three_taps_against_one_relative_error": q_error, "gateup_relative_error": g_error,
            "passed": q_error < 1e-3 and g_error < 1e-3}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="m2")
    parser.add_argument("--targets", type=int, default=32)
    parser.add_argument("--rows", type=int, help="first N sequences (tests)")
    parser.add_argument("--limit", type=int, help="tokens per sequence (tests)")
    parser.add_argument("--out", required=True)
    cli = parser.parse_args()
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    setup = dz.Setup(cli.model)
    (out / "meta.json").write_text(json.dumps({"command": " ".join(sys.argv), "args": vars(cli), "window": dz.WINDOW, "tail": dz.TAIL,
                                               "classes": CLASSES, "paths": PATHS, "received": RECEIVED,
                                               **setup.rq.environment_record()}, indent=1, default=str))
    rows = setup.rows("selection", cli.rows)
    started = time.time()
    for index, row in enumerate(rows):
        ids = torch.tensor(row["ids"][:cli.limit] if cli.limit else row["ids"], device="cuda")
        prefix = None
        for window in dz.windows_of(row, cli.limit):
            piece = ids[window["start"]:window["stop"]]
            path = out / f"{row['id']}_w{window['index']}.npz"
            lo, hi = window["lo"] - window["start"], window["hi"] - window["start"]
            received = Received(setup.layers, piece.shape[0], "cuda")
            with torch.no_grad():
                hidden, cache = fwd.run(setup.net, piece, window["start"], prefix, attention=received)
                logp = torch.log_softmax(setup.net.logits(hidden[0, lo:hi]).float(), dim=-1) if hi > lo else None
            del hidden
            if not path.exists() and logp is not None:
                generator = torch.Generator(device="cuda").manual_seed(dz.seed_of(20261223, "mech", index, window["index"]))
                y_all = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(1)              # one y per target
                chosen = torch.randperm(hi - lo, generator=generator, device="cuda")[:cli.targets].sort().values.tolist()
                if not (out / "tap_check.json").exists():
                    check = tap_check(setup, piece, window, prefix, chosen[len(chosen) // 2], y_all)
                    (out / "tap_check.json").write_text(json.dumps(check, indent=1))
                    print("[dar_mech] tap check", json.dumps(check), flush=True)
                    if not check["passed"]:
                        raise SystemExit("[dar_mech] three taps do not add up to the single tap")
                gram = torch.zeros((2, setup.layers, len(CLASSES), 3, 3), dtype=torch.float64, device="cuda")
                gate = torch.zeros((2, setup.layers, len(CLASSES)), dtype=torch.float64, device="cuda")
                per_target = torch.zeros((len(chosen), 2, setup.layers, len(CLASSES)), dtype=torch.float64, device="cuda")   # all sources: q/k/v total, gate/up
                for number, target in enumerate(chosen):
                    gq, gg, position = target_gradient(setup, piece, window, prefix, target, int(y_all[target]))
                    with torch.no_grad():
                        one_gram, one_gate = accumulate(gq, gg, position, window["sources"])
                    gram += one_gram
                    gate += one_gate
                    per_target[number, 0], per_target[number, 1] = one_gram[0].sum((-1, -2)), one_gate[0]
                    del gq, gg
                np.savez_compressed(path, gram=gram.cpu().numpy(), gate=gate.cpu().numpy(), per_target=per_target.cpu().numpy(),
                                    target_rows=np.array(chosen), targets=np.int64(hi - lo), sampled=np.int64(len(chosen)),
                                    received=received.store.cpu().numpy().astype(np.float32),
                                    **{k: np.int64(v) for k, v in window.items()})
                share = gram[0].sum((0, 2, 3)) / gram[0].sum().clamp_min(1e-30)
                print(f"[dar_mech] {row['id']} window {window['index']} targets {hi - lo} sampled {len(chosen)} q/k/v share by distance "
                      + " ".join(f"{name} {float(value):.3f}" for name, value in zip(CLASSES, share))
                      + f" {(time.time() - started) / 60:.1f} min", flush=True)
            del logp, received
            prefix = fwd.join(prefix, cache)
        del prefix
        torch.cuda.empty_cache()
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
