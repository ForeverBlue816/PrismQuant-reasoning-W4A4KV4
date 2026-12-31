#!/usr/bin/env python3
"""GPTQ of a PrismQuant checkpoint against the inputs the quantized model really sees.

The pipeline's GPTQ (C0) minimises |W x - V x|^2 on the inputs x of the floating-point model. At run time V receives
x_hat = A4(x_q), with x_q the state of the quantized model. Here, per linear and with two parallel streams over the same tokens
(fp: rotated floating-point model; q: layers already quantized, A4 and KV4 on),

  minimise  E |W t - V x_hat|^2 + d |V - W|^2,   t = alpha x_fp + (1 - alpha) x_q,   d = 0.01 mean diag E[x_hat x_hat^T]

The minimiser over real V is W* = (W E[t x_hat^T] + d W)(E[x_hat x_hat^T] + d I)^-1, and the rest is the usual quadratic
form around W*, so the pipeline's own GPTQ engine (same grid, groups, damping, order) runs on W* with that Hessian.
alpha 0 corrects for the noise of A4 only, alpha 1 also for the drift of the earlier layers. (alpha 1 is the asymmetric
calibration known from GPTAQ, arXiv:2504.02692; new here are A4/KV4 with PrismQuant's rotations and offsets in the loop.)
--plain: the C0 objective on the same tokens (t = x_hat = x_fp), the control for the calibration data.

  gq_refit.py --model m2 --tag gqA --factors-from c0 --variant-of zall --a4 fit --alpha 1 --calib data/gq/m2_calib_32x8192.pt

Writes a normal pipeline workdir pq_work/<model>_<tag> (loadable by pq_pipeline.load_runtime) and
runs/gq/refit/<model>_<tag>.json with the output errors of every linear. Finished layers are kept (resumable)."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
KINDS = ("qkv", "o", "gateup", "down")


class Stop(Exception):
    pass


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", required=True)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--factors-from", default="c0")
    cli.add_argument("--variant-of", required=True, help="tag whose rotations are used")
    cli.add_argument("--calib", required=True)
    cli.add_argument("--a4", default="min", choices=["min", "mean", "fit"])
    cli.add_argument("--alpha", type=float, default=1.0)
    cli.add_argument("--plain", action="store_true")
    cli.add_argument("--damp", type=float, default=0.01)
    cli.add_argument("--sequences", type=int)
    cli.add_argument("--layers", type=int, help="stop after this many layers (test)")
    cli = cli.parse_args()
    import dar_runtime
    import gq_core
    import pq_pipeline
    import rm_measure
    import rq_common as rq
    from nar import e14_w4a4kv4 as e14
    from nar import experiment as base
    clock = time.time()
    workdir = pq_pipeline.workdir_for(cli.model, cli.tag)
    source = pq_pipeline.workdir_for(cli.model, cli.variant_of)
    variant = pq_pipeline.variant_of(source)
    pq_pipeline.share_factors(cli.model, cli.tag, cli.factors_from)
    (workdir / "RQ_VARIANT.json").write_text(json.dumps({**variant, "gq": vars(cli)}))
    key, model_id, workdir, e22 = pq_pipeline.setup(cli.model, cli.tag)
    args = pq_pipeline.namespace(e22, key, workdir, ["gptq", "--rotation", variant["rotation"]])
    settings = e14.WEIGHT_PROTOCOLS[e22.PROTOCOL]
    output = e14.checkpoint_dir(e22.artifact_root(), key, variant["rotation"], args.seed, e22.PROTOCOL)
    assert cli.tag not in ("c0", "zall", "zdar") and Path(workdir).resolve() in Path(output).resolve().parents, output
    if (output / "DONE.json").exists():
        print("checkpoint exists", output)
        return
    output.mkdir(parents=True, exist_ok=True)
    tokens = torch.load(EXP / cli.calib)[:cli.sequences]
    count, length = tokens.shape
    model, rotations, fold = e14._prepare_rotated_model(workdir, key, variant["rotation"], args.seed, args.weight_row_batch)
    model.requires_grad_(False)
    hooks = gq_core.wrap(rm_measure.tail_attention)(dar_runtime.build(e14, base))(model, rotations, activation_kind=e22.ACTIVATION_KIND, quantize_kv=True)
    hooks.install()
    hooks.a_mode = cli.a4
    layers = model.model.layers
    everything = set(KINDS)

    def stream(name):
        """fp: no quantizer, the default attention; q: A4 and KV4."""
        hooks.a_float = set() if name == "q" else everything
        model.config._attn_implementation = hooks.attention_key if name == "q" else hooks.previous_attention
        hooks.mx_cache = {}

    log_path = EXP / f"runs/gq/refit/{cli.model}_{cli.tag}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output / "gq_partial.json"
    table = json.loads(partial.read_text()) if partial.exists() else []
    with torch.inference_mode():
        fp = torch.stack([model.model.embed_tokens(t.cuda().unsqueeze(0))[0] for t in tokens]).float()
        qs = fp.clone()
        position_ids = torch.arange(length, device="cuda").unsqueeze(0)
        rotary = model.model.rotary_emb.cuda()(fp[:1], position_ids)
        forward = lambda layer, h: e14._layer_forward(layer, h.unsqueeze(0), position_ids, rotary)[0]  # noqa: E731
        for index, layer in enumerate(layers):
            if cli.layers is not None and index >= cli.layers:
                print("test: stopped after", index, "layers")
                return
            begin = time.time()
            path = output / f"layer_{index:02d}.pt"
            store, seen = {k: [] for k in KINDS}, set()

            def keep(l, kind, x, xq):
                if kind not in seen:
                    seen.add(kind)
                    store[kind].append(x[0].float().clone())

            stream("fp")
            hooks.tap = None if path.exists() else keep
            new_fp = torch.empty_like(fp)
            for s in range(count):
                seen.clear()
                new_fp[s] = forward(layer, fp[s])
            hooks.tap = None
            if path.exists():
                e14._load_layer_state(layer, path)
            else:
                for group, kind in zip(e14._linear_groups(layer), KINDS):
                    d = store[kind][0].shape[-1]
                    hqq = torch.zeros(d, d, dtype=torch.float64, device="cuda")
                    htq, htt = torch.zeros_like(hqq), torch.zeros_like(hqq)
                    got = []

                    def take(l, k, x, xq):
                        if k == kind:
                            got.append((x[0].float(), xq[0].float()))
                            raise Stop

                    for s in range(count):
                        x_fp = store[kind][s]
                        if cli.plain:
                            t = xh = x_fp
                        else:
                            stream("q")
                            hooks.tap = take
                            got.clear()
                            try:
                                forward(layer, qs[s])
                            except Stop:
                                pass
                            hooks.tap = None
                            x_q, xh = got[0]
                            t = cli.alpha * x_fp + (1 - cli.alpha) * x_q
                        hqq += (xh.T @ xh).double()
                        htq += (t.T @ xh).double()
                        htt += (t.T @ t).double()
                        got.clear()
                    n = count * length
                    hqq, htq, htt = hqq / n, htq / n, htt / n
                    kept, rows_before = {name: module.weight.data.clone() for name, module in group}, len(table)
                    for damp in (cli.damp, 10 * cli.damp, 100 * cli.damp):      # single-precision products and a few very large inputs
                        try:
                            delta = damp * float(hqq.diagonal().mean())
                            eye = torch.arange(d, device="cuda")
                            damped = hqq.clone()
                            damped[eye, eye] += delta
                            chol = torch.linalg.cholesky(damped)
                            for name, module in group:
                                w = module.weight.data.double()
                                rhs = w @ htq + delta * w
                                star = w if cli.plain else torch.cholesky_solve(rhs.T, chol).T
                                error = lambda v: float((w @ htt * w).sum() - 2 * (w @ htq * v).sum() + (v @ hqq * v).sum())  # noqa: E731
                                scale = float((w @ htt * w).sum())
                                before, ideal = error(w) / scale, error(star) / scale
                                engine = e14.GPTQ(module, sym=settings["weight_sym"], hessian_dtype=torch.float32, product_dtype=torch.float32)
                                module.weight.data.copy_(star.to(module.weight.dtype))
                                engine.hessian, engine.nsamples = (2 * length * hqq).float(), count
                                engine.fasterquant(blocksize=128, percdamp=damp, groupsize=settings["weight_groupsize"], act_order=settings["act_order"])
                                final = error(module.weight.data.double()) / scale
                                table.append({"layer": index, "module": name, "float_W": before, "best_real_V": ideal, "quantized_V": final,
                                              "moved": float((star - w).norm() / w.norm()), "damp": damp})
                                del engine
                            break
                        except torch.linalg.LinAlgError:
                            print(f"[gq_refit] layer {index} {kind}: not positive definite with damp {damp}", flush=True)
                            del table[rows_before:]
                            for name, module in group:
                                module.weight.data.copy_(kept[name])
                    else:
                        raise RuntimeError(f"layer {index} {kind}: no damping works")
                    del kept
                    store[kind] = None
                    del hqq, htq, htt, damped, chol
                    torch.cuda.empty_cache()
                base.atomic_torch_save(path, e14._layer_state(layer))
                partial.write_text(json.dumps(table))
            stream("q")
            new_q = torch.empty_like(qs) if not cli.plain else None
            if new_q is not None:
                for s in range(count):
                    new_q[s] = forward(layer, qs[s])
                drift = float((new_q - new_fp).square().sum() / new_fp.square().sum())
                qs = new_q
            else:
                drift = None
            fp = new_fp
            row = [r for r in table if r["layer"] == index]
            print(f"[gq_refit] layer {index} {time.time() - begin:.0f}s drift {drift} " +
                  " ".join(f"{r['module'].split('.')[-1]} {r['float_W']:.4f}>{r['best_real_V']:.4f}>{r['quantized_V']:.4f}" for r in row), flush=True)
    hooks.close()
    record = {"command": " ".join(sys.argv), "settings": vars(cli), "variant": variant, "sequences": count, "sequence_length": length,
              "seconds_this_job": time.time() - clock, "linears": table, **rq.environment_record()}
    log_path.write_text(json.dumps(record, indent=1, default=str))
    base.atomic_json(output / "DONE.json", {"gptq": {"bits": 4, "protocol": e22.PROTOCOL, "groupsize": settings["weight_groupsize"], "symmetric": settings["weight_sym"],
                     "percdamp": cli.damp, "calibration_sequences": count, "sequence_length": length, "calibration_dataset": cli.calib,
                     "gq": vars(cli)}, "model": key, "model_id": model_id, "rotation": variant["rotation"], "fold": fold})
    partial.unlink(missing_ok=True)
    print("[gq_refit] done", output, f"{(time.time() - clock) / 60:.1f} min")


if __name__ == "__main__":
    main()
