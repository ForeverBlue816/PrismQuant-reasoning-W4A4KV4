#!/usr/bin/env python3
"""Stage B of the independent MXFP4 study: downstream error of each input encoder on real activations, no generation by
a quantized model. Definitions and rules: configs/mx_independent/prereg.json.

For one BF16-generated sequence (prompt + at most 8,192 tokens), three teacher-forced passes give the inputs of every
site (4 entries x layers): x in the BF16 model, x' in the mid7 W + mid7 A model and in the ceil6 W + ceil6 A model.
With W the original and Wq the mid7 weights of the site (all its linears concatenated), per token and encoder Q:
  d0  = |Wq Q(x) - W x|^2 / d_out           dd = |Wq [Q(x') - Q(x)] - W (x' - x)|^2 / d_out
  da  = |Wq [Q(x') - Q(x) - (x' - x)]|^2 / d_out
and for mid7 in blocks whose exponent differs between x and x' (peers: not the maximum of x or of x'):
  noswitch  dd with the peers' scale-switch term Q_e'(x') - Q_e(x') removed (peers inside the range of both scales)
  peer, rest, cross  the peers' decoded change alone, everything else, and twice their inner product (sum = dd)
Files per question: <out>/<idx>.npy [sites, series, tokens] float32 and <idx>.json (events, perturbation tests).
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(HERE), str(EXP / "docs/2026-12-26/kit")]
import mx_ind as mi
import rq_common as rq

UP = ("mid7", "ceil6")
SERIES = [f"d0:{m}" for m in mi.MODES] + [f"{k}:{u}:{m}" for u in UP for k in ("dd", "da") for m in mi.MODES] + \
         [f"{k}:{u}" for u in UP for k in ("noswitch", "peer", "rest", "cross")] + [f"rel:{u}" for u in UP]
PERTURB_LAYERS, PERTURB_TOKENS = (0, 9, 18, 27), 384
GROUP = 4
CHUNK = 2048


def site_events(x, xs, series_row, wq, dw, start, out_dim, events, up):
    """Events of the mid7 encoder and its decomposition; x, xs [T, d] float32, dw = W (xs - x)."""
    bx, by = mi.blocks_of(x), mi.blocks_of(xs)
    ax, ix = bx.abs().max(-1); ay, iy = by.abs().max(-1)
    ex, ey = mi.exponent(ax, "mid7"), mi.exponent(ay, "mid7")
    ux, _ = mi.quantize(x, "mid7"); uy, _ = mi.quantize(xs, "mid7")
    sx, sy = mi.pow2(ex).unsqueeze(-1), mi.pow2(ey).unsqueeze(-1)
    qx, qy = ux * sx, uy * sy
    switched = (ex != ey).unsqueeze(-1)
    slot = torch.arange(mi.N, device=x.device)
    peers = (slot != ix.unsqueeze(-1)) & (slot != iy.unsqueeze(-1))
    change = qy - qx
    held = torch.copysign(mi.nearest(by.abs() / sx), by) * sx
    inside = torch.maximum(bx.abs(), by.abs()) <= 6 * torch.minimum(sx, sy)
    term = torch.where(switched & peers & inside, qy - held, 0.0)
    part = torch.where(switched & peers, change, 0.0)
    full = change.reshape(x.shape) @ wq - dw
    peer = part.reshape(x.shape) @ wq
    rest = full - peer
    stop = start + x.shape[0]
    for key, value in (("noswitch", (full - term.reshape(x.shape) @ wq).square().sum(-1)), ("peer", peer.square().sum(-1)),
                       ("rest", rest.square().sum(-1)), ("cross", 2 * (peer * rest).sum(-1))):
        series_row[SERIES.index(f"{key}:{up}"), start:stop] = value / out_dim
    m = ax / sx.squeeze(-1)
    n = ((ux.abs() == .5) | (ux.abs() == 1.5)).sum(-1)
    band = (m >= 6) & (m < 7)
    e = events.setdefault(up, {k: 0 for k in ("blocks", "band", "exponent_changed", "max_changed", "peers_changed_in_switched", "peers_changed", "max_steps_sum")} | {"n_hist": np.zeros(33, int)})
    e["blocks"] += m.numel(); e["band"] += int(band.sum()); e["exponent_changed"] += int(switched.sum()); e["max_changed"] += int((ix != iy).sum())
    moved = (change != 0) & peers
    e["peers_changed_in_switched"] += int((moved & switched).sum()); e["peers_changed"] += int(moved.sum())
    e["max_steps_sum"] += float(((ay - ax).abs() / (mi.pow2(torch.frexp(ax)[1] - 8))).clamp(max=1e4).sum())      # BF16 steps
    e["n_hist"] += torch.bincount(n[band], minlength=33).cpu().numpy()


def perturb(x, w, wq, out_dim, generator) -> dict:
    """|...|^2 per token for small known changes of x: the block maxima one BF16 step up / down, Gaussian noise of relative RMS."""
    flat = mi.blocks_of(x)
    top = flat.abs().argmax(-1, keepdim=True)
    bits = x.to(torch.bfloat16).reshape(flat.shape).view(torch.int16)
    cases = {}
    for name, step in (("max+1", 1), ("max-1", -1)):
        move = torch.zeros_like(bits).scatter(-1, top, step) * (flat != 0)
        cases[name] = (bits + move.to(torch.int16)).view(torch.bfloat16).reshape(x.shape).float()
    rms = x.square().mean(-1, keepdim=True).sqrt()
    for eps in (.001, .01, .05):
        cases[f"rms{eps}"] = (x + eps * rms * torch.randn(x.shape, generator=generator, device=x.device)).to(torch.bfloat16).float()
    out = {}
    for name, y in cases.items():
        dw = (y - x) @ w
        out[name] = {m: (((mi.qdq(y, m) - mi.qdq(x, m)) @ wq - dw).square().sum(-1) / out_dim).cpu().numpy().tolist() for m in mi.MODES}
    return out


def finish(name: str, out: Path, shards: int) -> None:
    """After the last shard: the technical checks, the release of the confirmation set (it depends on these checks only, never
    on a measured error), and the report."""
    try:
        (out / "FINISH.lock").touch(exist_ok=False)
    except FileExistsError:
        return
    expected = [json.loads(line)["idx"] for line in open(EXP / f"data/mx_ind/m1_{name}.jsonl")]
    checks = [json.loads((out / f"checks.{i}of{shards}.json").read_text()) for i in range(shards)]
    verdict = {"set": name, "questions": len(expected), "all_questions_measured": all((out / f"{i}.json").exists() and (out / f"{i}.npy").exists() for i in expected),
               "hooks_off_equal_bf16_logits": all(c["hooks_off_equal_bf16_logits"] for c in checks),
               "reference_encoder_equal_on_real_inputs": all(c["kit_equal_on_real_inputs"] for c in checks),
               "decomposition_max_relative_error": max(c["decomposition_max_relative_error"] for c in checks)}
    verdict["passed"] = bool(all(verdict[k] for k in ("all_questions_measured", "hooks_off_equal_bf16_logits", "reference_encoder_equal_on_real_inputs"))
                             and verdict["decomposition_max_relative_error"] < 1e-4)
    verdict["written"] = time.strftime("%FT%TZ", time.gmtime())
    (out / "VERDICT.json").write_text(json.dumps(verdict, indent=1))
    print("[mx_ind_local] checks", json.dumps(verdict), flush=True)
    if not verdict["passed"]:
        raise SystemExit("technical checks failed; nothing is released")
    if name == "construction":
        (EXP / "configs/mx_independent/CONFIRMATION_RELEASED.json").write_text(json.dumps({"released_by": "technical checks of the construction set", **verdict}, indent=1) + "\n")
    subprocess.run([sys.executable, "scripts/analysis/mx_ind_report.py", name], check=True, cwd=EXP)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True, choices=["construction", "confirmation"])
    p.add_argument("--shard", default="0/1")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", required=True)
    cli = p.parse_args()
    if cli.set == "confirmation" and not (EXP / "configs/mx_independent/CONFIRMATION_RELEASED.json").exists():
        raise SystemExit("the confirmation set is not released")
    out = EXP / cli.out; out.mkdir(parents=True, exist_ok=True)
    shard, shards = map(int, cli.shard.split("/"))
    rows = [json.loads(line) for line in open(EXP / f"data/mx_ind/m1_{cli.set}.jsonl")][shard::shards][:cli.limit]
    traces = EXP / f"runs/mx_ind/traces/m1_{cli.set}.{shard}of{shards}"
    if not (traces / "DONE").exists():      # the fixed BF16 prefixes; questions are dealt to shards as here
        data = out / f"questions.{shard}of{shards}.jsonl"
        data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        subprocess.run([sys.executable, "scripts/gen_eval.py", "--backend", "bf16", "--model", "m1", "--data", str(data), "--max-new-tokens", "8192",
                        "--batch-size", "32", "--out", str(traces)], check=True, cwd=EXP)
    generated = {r["idx"]: r for r in (json.loads(line) for line in open(traces / "traces.jsonl"))}
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = rq.snapshot_path(rq.MODELS["m1"]["id"])
    tokenizer = AutoTokenizer.from_pretrained(path)
    new = lambda: AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()
    models = {"bf16": new()}
    probe = torch.randint(0, 1000, (1, 300), device="cuda")
    before = models["bf16"](probe).logits
    info = {"bf16": mi.install(models["bf16"], "m1", "bf16", "bf16")}
    checks = {"hooks_off_equal_bf16_logits": bool(torch.equal(before, models["bf16"](probe).logits))}
    for mode in UP:
        models[mode] = new(); info[mode] = mi.install(models[mode], "m1", mode, mode)
    layers = len(models["bf16"].model.layers)
    sites = [(layer, entry) for layer in range(layers) for entry in mi.ENTRIES]
    def weight(model, layer, entry):
        return torch.cat([model.model.layers[layer].get_submodule(n).weight.data.float() for n in mi.ENTRIES[entry]]).T
    (out / f"meta.{shard}of{shards}.json").write_text(json.dumps({"command": " ".join(sys.argv), "sites": sites, "series": SERIES, "models": info, "gpu": torch.cuda.get_device_name(0), **rq.environment_record()}, indent=1, default=str))
    started = time.time()
    for row in rows:
        target = out / f"{row['idx']}.npy"
        if (out / f"{row['idx']}.json").exists():
            continue
        prompt = tokenizer(rq.build_prompt(tokenizer, row["problem"]), add_special_tokens=False)["input_ids"]
        trace = generated[row["idx"]]
        ids = torch.tensor([prompt + trace["output_ids"]], device="cuda")
        length = ids.shape[1]
        captured = {}
        check_kit = "kit_equal_on_real_inputs" not in checks
        equal = True
        data = np.zeros((len(sites), len(SERIES), length), np.float32)
        report = {"idx": row["idx"], "level": row["level"], "prompt": len(prompt), "tokens": length, "hit_limit": trace["hit_max_new_tokens"], "events": [], "perturb": {}}
        generator = torch.Generator("cuda").manual_seed(20261226 + row["idx"])
        for number, site in enumerate(sites):
            if number % (GROUP * len(mi.ENTRIES)) == 0:      # inputs of GROUP layers at a time: the same forward again, to fit 24 GB
                captured.clear()
                for name, model in models.items():
                    captured[name] = {}
                    model._mx_ind.capture, model._mx_ind.capture_layers = captured[name], range(site[0], site[0] + GROUP)
                    model.model(input_ids=ids, use_cache=False)
                    model._mx_ind.capture = None
            if check_kit and number % 7 == 0:      # the reference encoder on real inputs
                import mx_overlap as kit
                x = captured["mid7"][site][:64].float()
                equal &= all(np.array_equal(kit.qdq(x.cpu().numpy(), m), mi.qdq(x, m).double().cpu().numpy()) for m in mi.MODES)
            w, wq = weight(models["bf16"], *site), weight(models["mid7"], *site)
            out_dim, events, buffer = w.shape[1], {}, torch.zeros(len(SERIES), length, device="cuda")
            for start in range(0, length, CHUNK):
                x = captured["bf16"][site][start:start + CHUNK].float()
                stop = start + x.shape[0]
                others = {u: captured[u][site][start:stop].float() for u in UP}
                wx = x @ w
                dw = {u: (y - x) @ w for u, y in others.items()}
                dq = {u: (y - x) @ wq for u, y in others.items()}
                for m in mi.MODES:
                    base = mi.qdq(x, m)
                    buffer[SERIES.index(f"d0:{m}"), start:stop] = (base @ wq - wx).square().sum(-1) / out_dim
                    for u, y in others.items():
                        moved = (mi.qdq(y, m) - base) @ wq
                        buffer[SERIES.index(f"dd:{u}:{m}"), start:stop] = (moved - dw[u]).square().sum(-1) / out_dim
                        buffer[SERIES.index(f"da:{u}:{m}"), start:stop] = (moved - dq[u]).square().sum(-1) / out_dim
                for u, y in others.items():
                    site_events(x, y, buffer, wq, dw[u], start, out_dim, events, u)
                    buffer[SERIES.index(f"rel:{u}"), start:stop] = (y - x).norm(dim=-1) / x.norm(dim=-1).clamp(min=1e-30)
            data[number] = buffer.cpu().numpy()
            report["events"].append({u: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in e.items()} for u, e in events.items()})
            if site[0] in PERTURB_LAYERS:
                pick = torch.randperm(length, generator=generator, device="cuda")[:PERTURB_TOKENS]
                report["perturb"][f"{site[0]}.{site[1]}"] = perturb(captured["bf16"][site][pick].float(), w, wq, out_dim, generator)
        if check_kit:
            index = SERIES.index
            parts = data[:, index("peer:mid7")] + data[:, index("rest:mid7")] + data[:, index("cross:mid7")]
            checks.update(kit_equal_on_real_inputs=equal, decomposition_max_relative_error=float(np.max(np.abs(parts - data[:, index("dd:mid7:mid7")]) / (data[:, index("peer:mid7")] + data[:, index("rest:mid7")] + 1e-30))))
        assert np.isfinite(data).all()
        np.save(target, data)
        (out / f"{row['idx']}.json").write_text(json.dumps(report))
        print(f"[mx_ind_local] {row['idx']} {length} tokens {(time.time() - started) / 60:.1f} min peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GB", flush=True)
        (out / f"checks.{shard}of{shards}.json").write_text(json.dumps(checks, indent=1))
    if not cli.limit:
        (out / f"DONE.{shard}of{shards}").write_text(time.strftime("%F %T"))
        if all((out / f"DONE.{i}of{shards}").exists() for i in range(shards)):
            finish(cli.set, out, shards)


if __name__ == "__main__":
    main()
