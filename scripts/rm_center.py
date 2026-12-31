#!/usr/bin/env python3
"""How far GPTQ and the A4 quantizer already satisfy the group-mean condition (section 3 of
docs/2026-12-31b/START_HERE.md; measurement only, the runtime is not changed).

  rm_center.py --model m1 --rows data/dar/m1_construction.jsonl --sequences 6 --out runs/mechanism/center_m1.json

Notation of the instruction, in the quantizer's coordinates: x is the input of a linear before A4, a its A4 value, W the
rotated original weight, V the GPTQ weight, P the projection on the group means (groups of 128). States x come from the
C0 runtime on real sequences, at sampled positions. Per entry class (mean over layers and projections of the ratios):

  x_in_P        |P x|^2 / |x|^2
  ea_in_P       |P (a - x)|^2 / |a - x|^2; an error without structure would give 1/128 = 0.0078
  ew_in_P       the same for the rows of V - W
  out_A_P       share of |W P (a - x)|^2 in |W (a - x)|^2
  out_W_P       share of |(V - W) P x|^2 in |(V - W) x|^2
  err_*         |output error|^2 / |W x|^2 of V a against W x: as is, offsets of A corrected, offsets of W corrected, both,
                both with the corrected offsets rounded to FP16 (codes and scales are never changed)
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
import dar_runtime  # noqa: E402
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

G = 128


def mean_part(x):
    return x.reshape(*x.shape[:-1], -1, G).mean(-1, keepdim=True).expand(*x.shape[:-1], -1, G).reshape(x.shape)


def rounded_offset(x, base):
    """A4 with the offset z = mean(x) - s mean(q), z in FP16; codes and scale as in the runtime."""
    a, scale, zero, q = base.dynamic_asym_int4(x, G)
    s = scale.float().unsqueeze(-1)
    q = q.float().reshape(*x.shape[:-1], -1, G)
    z = (x.reshape(q.shape).mean(-1, keepdim=True) - s * q.mean(-1, keepdim=True)).to(torch.float16).float()
    return (q * s + z).reshape(x.shape), a


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", required=True)
    cli.add_argument("--tag", default="c0")
    cli.add_argument("--rows", required=True)
    cli.add_argument("--sequences", type=int, default=6)
    cli.add_argument("--tokens", type=int, default=4096)
    cli.add_argument("--positions", type=int, default=64, help="per 2,048-token chunk")
    cli.add_argument("--out", required=True)
    cli = cli.parse_args()
    grabbed = {}

    def wrap(parent):
        class Watch(parent):
            def quantize_input(self, module, inputs):
                key = self.kind_of[id(module)]
                if key not in grabbed:
                    x = inputs[0][0]
                    pick = torch.randperm(x.shape[0], generator=torch.Generator().manual_seed(len(grabbed)))[:cli.positions]
                    grabbed[key] = x[pick.to(x.device)].float()
                return super().quantize_input(module, inputs)
        return Watch

    net, hooks, info = dar_runtime.load(cli.model, cli.tag, float_weights=False, wrap=wrap)
    import pq_pipeline
    from nar import e14_w4a4kv4 as e14
    from nar import experiment as base
    key, _id, workdir, e22 = pq_pipeline.setup(cli.model, cli.tag)
    variant = pq_pipeline.variant_of(workdir)
    args = pq_pipeline.namespace(e22, key, workdir, ["evaluate", "--row", pq_pipeline.ROWS[variant["rotation"]], "--benchmark", "wikitext"])
    original, _r, _f = e14._prepare_rotated_model(workdir, key, variant["rotation"], args.seed, args.weight_row_batch)
    kinds = {"self_attn.q_proj": "qkv", "self_attn.k_proj": "qkv", "self_attn.v_proj": "qkv", "self_attn.o_proj": "o",
             "mlp.gate_proj": "gateup", "mlp.up_proj": "gateup", "mlp.down_proj": "down"}
    total, weight = {}, {}
    pairs = []
    for l, (source, target) in enumerate(zip(original.model.layers, net.model.layers)):
        for group in e14._linear_groups(target):
            for name, module in group:
                w = source.get_submodule(name).weight.data.float().cuda()
                v = module.weight.data.float()
                pairs.append((l, name, w, v))
                e = v - w
                weight.setdefault(name, []).append(float(mean_part(e).square().sum() / e.square().sum()))
    rows = [json.loads(line) for line in open(EXP / cli.rows)][:cli.sequences]
    started = time.time()
    for row in rows:
        ids = torch.tensor(row["ids"][:cli.tokens])
        stepper = rm.Stepper(net)
        for start in range(0, len(ids), 2048):
            grabbed.clear()
            stepper(ids[start:start + 2048].unsqueeze(0), start)
            for l, name, w, v in pairs:
                x = grabbed[(l, kinds[name])]
                fixed16, a = rounded_offset(x, base)
                fixed = a + mean_part(x - a)
                e, px = a - x, mean_part(x)
                vc = v + mean_part(w - v)
                sq = lambda t: t.square().sum()  # noqa: E731
                ref = x @ w.T
                scale = sq(ref)
                dw = v - w
                values = {"x_in_P": sq(px) / sq(x), "ea_in_P": sq(mean_part(e)) / sq(e), "out_A_P": sq(mean_part(e) @ w.T) / sq(e @ w.T),
                          "out_W_P": sq(px @ dw.T) / sq(x @ dw.T), "err_now": sq(a @ v.T - ref) / scale, "err_A": sq(fixed @ v.T - ref) / scale,
                          "err_W": sq(a @ vc.T - ref) / scale, "err_both": sq(fixed @ vc.T - ref) / scale, "err_both_fp16": sq(fixed16 @ vc.T - ref) / scale}
                store = total.setdefault((l, name), {k: [] for k in values})
                for k, t in values.items():
                    store[k].append(float(t))
    report = {"model": cli.model, "tag": cli.tag, "command": " ".join(sys.argv), "sequences": len(rows), "minutes": round((time.time() - started) / 60, 2),
              "isotropic_share": 1 / G, "projections": {}, **rq.environment_record()}
    for name in kinds:
        cells = [v for (l, n), v in total.items() if n == name]
        mean = {k: float(np.mean([np.mean(c[k]) for c in cells])) for k in cells[0]}
        now = np.array([np.mean(c["err_now"]) for c in cells])
        entry = {k: round(v, 5) for k, v in mean.items()}
        entry["ew_in_P"] = round(float(np.mean(weight[name])), 5)
        for k in ("err_A", "err_W", "err_both", "err_both_fp16"):
            entry[k + "_over_now"] = round(float(np.exp(np.mean(np.log(np.array([np.mean(c[k]) for c in cells]) / now)))), 4)
        report["projections"][name] = entry
        print(cli.model, name, entry)
    report["per_layer_err_both_over_now"] = {name: [round(float(np.mean(total[(l, name)]["err_both"]) / np.mean(total[(l, name)]["err_now"])), 4)
                                                    for l in range(len(net.model.layers))] for name in kinds}
    path = EXP / cli.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
