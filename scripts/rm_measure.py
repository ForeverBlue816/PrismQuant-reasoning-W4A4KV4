#!/usr/bin/env python3
"""Next-token distributions of BF16 and of the PrismQuant runtime at chosen positions of identical token sequences
(sections 2A and 2B of docs/2026-12-31b/START_HERE.md). Every pass reads the whole sequence from its first token with
its own cache.

  rm_measure.py --model m2 --rows data/mechanism/<file>.jsonl --weights w4 --passes c0 ... --out runs/mechanism/<dir>

A row is either {"id", "ids", "probes": [{"pos", "cands": [token ids]}]} or a program of scripts/rm_tasks.py, whose
question goes through the chat template and whose reasoning text is appended; the probes are then the read values and
the candidates the ten digits. `pos` is the index of the probed token: its distribution is the output at pos - 1.

One process holds one weight state (--weights w4: the GPTQ checkpoint; wf: the original weights after the same norm
fusion and rotations). Passes:
  w4: c0, c0_ref (reference attention code), c0_verify (c0; every attention call is also computed by the
      reference code on the same input and the largest relative difference is printed), c0_c256 (other chunk size), w4only, no_qkv, no_o, no_gateup, no_down (one activation quantizer off), no_a, no_k, no_v, no_kv
  wf: allfloat (rotations only), a4only, kv4only, a4kv4, a_qkv, a_gateup (one activation quantizer on)
bf16 (always first) and bf16_c256 use the original model in its own precision.

Output <out>/<id>.npz: pos, cands (n, K; then the 8 most probable tokens of bf16 with --top 8), and per pass
logp_* (T = 1), samp_* (probability under the sampling settings; 0 when truncated), ent_*, top_* (most probable token),
topp_*. A file per row; finished rows are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

BORN = time.time()
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import dar_runtime  # noqa: E402
import r2_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

ALL = {"qkv", "o", "gateup", "down"}
W4 = {"c0": {}, "c0_ref": {"slow": True}, "c0_verify": {"verify": True}, "c0_c256": {"chunk": 256}, "w4only": {"a": False, "k": False, "v": False}, "no_a": {"a": False}, "no_k": {"k": False},
      "no_v": {"v": False}, "no_kv": {"k": False, "v": False}, **{f"no_{x}": {"a": {x}} for x in ("qkv", "o", "gateup", "down")}}
WF = {"allfloat": {"a": False, "k": False, "v": False}, "a4only": {"k": False, "v": False}, "kv4only": {"a": False}, "a4kv4": {},
      **{f"a_{x}": {"a": ALL - {x}, "k": False, "v": False} for x in ("qkv", "o", "gateup", "down")}}


def tail_attention(parent):
    """The reference attention of a multi-position call with the same operations, but the two corrections (K of the open
    32-token chunk, the last 32 V) are computed on the columns where their masks can be non-zero, one KV head at a time.
    `slow` = the reference code itself (pass c0_ref). Batch of one, no padding."""
    from nar import e14_w4a4kv4 as e14
    R = e14.KV_RESIDUAL_LENGTH

    class Tail(parent):
        slow, verify, worst = False, False, 0.0

        def attention(self, module, query, key, value, attention_mask, **kwargs):
            if self.verify:
                self.verify = False
                fast = self.attention(module, query, key, value, attention_mask, **kwargs)
                self.slow = True
                plain = self.attention(module, query, key, value, attention_mask, **kwargs)[0]
                self.slow, self.verify = False, True
                self.worst = max(self.worst, float((fast[0] - plain).norm(dim=-1).div(plain.norm(dim=-1).clamp_min(1e-30)).max()))
                return fast
            if self.slow or query.shape[-2] == 1 or query.shape[0] != 1:
                return super().attention(module, query, key, value, attention_mask, **kwargs)
            heads, Q, d = query.shape[1:]
            kv_heads, L = key.shape[1], key.shape[2]
            g, first = heads // kv_heads, L - Q
            scaling = kwargs.get("scaling", getattr(module, "scaling", d ** -0.5))
            kq, vq = e14._kivi_key_qdq(key, None), self.value_qdq(module, value)
            low, vlow = first // R * R, max(first - R + 1, 0)
            at = torch.arange(first, L, device=query.device).unsqueeze(1)
            col = torch.arange(L, device=query.device).unsqueeze(0)
            k_full = ((col[:, low:] <= at) & (col[:, low:] >= at // R * R)).repeat(g, 1)
            v_full = ((col[:, vlow:] <= at) & (col[:, vlow:] > at - R)).repeat(g, 1)
            future = (col[:, first:] > at).repeat(g, 1)
            out = []
            for h in range(kv_heads):
                q = query[0, h * g:(h + 1) * g].reshape(g * Q, d)
                w = q @ kq[0, h].T
                w[:, low:] += (q @ (key[0, h, low:] - kq[0, h, low:]).T).masked_fill_(~k_full, 0)
                w.mul_(scaling)
                w[:, first:].masked_fill_(future, torch.finfo(w.dtype).min)
                w = torch.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
                o = w @ vq[0, h]
                o += w[:, vlow:].masked_fill(~v_full, 0) @ (value[0, h, vlow:] - vq[0, h, vlow:])
                out.append(o.view(g, Q, d))
            return torch.cat(out).transpose(0, 1).unsqueeze(0).contiguous(), None

    return Tail


def tokenize(record, tok, digits):
    """Chat template + question, then the reasoning text; the probes are its read values."""
    head = tok.apply_chat_template([{"role": "user", "content": record["question"]}], tokenize=False, add_generation_prompt=True)
    if not head.rstrip().endswith("<think>"):
        head += "<think>\n"
    first = tok(head, add_special_tokens=False)["input_ids"]
    enc = tok(record["text"], add_special_tokens=False, return_offsets_mapping=True)
    where = {span[0]: k for k, span in enumerate(enc["offset_mapping"])}
    probes = []
    for r in record["reads"]:
        k = where[r["char"]]
        assert enc["input_ids"][k] == digits[r["value"]], (r, enc["input_ids"][k])
        probes.append({"pos": len(first) + k, "cands": digits})
    return {"id": record["name"], "ids": first + enc["input_ids"], "probes": probes}


def sampled(logits, settings):
    """Probabilities after temperature, top-k, top-p, in the order of the generation loop."""
    p = torch.softmax(logits / settings["temperature"], dim=-1)
    order = torch.sort(p, dim=-1, descending=True)
    keep = torch.ones_like(p, dtype=torch.bool)
    if settings["top_k"]:
        keep[:, settings["top_k"]:] = False
    kept = order.values * keep
    kept = kept / kept.sum(-1, keepdim=True)
    before = kept.cumsum(-1) - kept
    kept = torch.where(before < settings["top_p"], kept, 0.0)
    kept = kept / kept.sum(-1, keepdim=True)
    return torch.zeros_like(p).scatter_(1, order.indices, kept)


@torch.inference_mode()
def read(model, ids, at, chunk):
    """Logits at the sorted positions `at` (float32)."""
    stepper, out = rm.Stepper(model), []
    last = int(at[-1]) + 1
    for start in range(0, last, chunk):
        piece = ids[start:min(start + chunk, last)]
        hidden = stepper(piece.unsqueeze(0), start)
        inside = at[(at >= start) & (at < start + chunk)] - start
        if len(inside):
            out.append(model.lm_head(hidden[inside.to(hidden.device)]).float().to("cuda"))
    return torch.cat(out)


def float_weights(net, model, tag):
    """The original weights after the same norm fusion and rotations, copied into the runtime's modules."""
    import pq_pipeline
    from nar import e14_w4a4kv4 as e14
    key, _id, workdir, e22 = pq_pipeline.setup(model, tag)
    variant = pq_pipeline.variant_of(workdir)
    args = pq_pipeline.namespace(e22, key, workdir, ["evaluate", "--row", pq_pipeline.ROWS[variant["rotation"]], "--benchmark", "wikitext"])
    original, _r, _f = e14._prepare_rotated_model(workdir, key, variant["rotation"], args.seed, args.weight_row_batch)
    changed = 0
    for source, target in zip(original.model.layers, net.model.layers):
        state = e14._layer_state(source)
        for group in e14._linear_groups(target):
            for name, module in group:
                value = state[name].to(module.weight.device, module.weight.dtype)
                changed += int(not torch.equal(value, module.weight.data))
                module.weight.data.copy_(value)
    assert torch.equal(original.model.embed_tokens.weight.float().cpu(), net.model.embed_tokens.weight.float().cpu())
    del original
    torch.cuda.empty_cache()
    return changed


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", required=True)
    cli.add_argument("--tag", default="c0")
    cli.add_argument("--rows", nargs="+", required=True)
    cli.add_argument("--weights", default="w4", choices=["none", "w4", "wf"])
    cli.add_argument("--passes", nargs="*", default=[])
    cli.add_argument("--repeat", action="store_true", help="bf16_c256")
    cli.add_argument("--chunk", type=int, default=1024)
    cli.add_argument("--top", type=int, default=0)
    cli.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    cli.add_argument("--limit", type=int, help="rows per file")
    cli.add_argument("--minutes", type=float, help="start no new row after this time; the DONE file is then not written")
    cli.add_argument("--out", required=True)
    cli = cli.parse_args()
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    path = rq.snapshot_path(rq.MODELS[cli.model]["id"])
    tok = AutoTokenizer.from_pretrained(path)
    digits = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]
    rows = [json.loads(line) for name in cli.rows for line in list(open(EXP / name))[:cli.limit]]
    rows = [r if "ids" in r else tokenize(r, tok, digits) for r in rows][cli.shard[0]::cli.shard[1]]
    settings = rq.MODELS[cli.model]["sampling"]
    reference = rm.load_reference(argparse.Namespace(model=cli.model), "default")
    net = hooks = info = None
    if cli.weights != "none":
        net, hooks, info = dar_runtime.load(cli.model, cli.tag, float_weights=False, wrap=tail_attention)
        if cli.weights == "wf":
            info["linear_weights_replaced"] = float_weights(net, cli.model, cli.tag)
        layers = list(range(len(net.model.layers)))
    table = W4 if cli.weights == "w4" else WF
    meta = {"command": " ".join(sys.argv), "args": vars(cli), "quantized": info, "started": time.strftime("%F %T"), **rq.environment_record()}
    (out / f"meta.{cli.weights}.{cli.shard[0]}-{cli.shard[1]}.json").write_text(json.dumps(meta, indent=1, default=str))
    started, tokens, longest = time.time(), 0, 0.0
    for count, row in enumerate(rows):
        target = out / f"{row['id']}.npz"
        if target.exists() or not row["probes"]:
            continue
        row_started = time.time()
        if cli.minutes and row_started - BORN + 1.15 * longest > 60 * cli.minutes:
            print(f"[rm_measure] time budget used, {count} of {len(rows)} rows passed", flush=True)
            return
        ids = torch.tensor(row["ids"], dtype=torch.long)
        order = sorted(range(len(row["probes"])), key=lambda k: row["probes"][k]["pos"])
        at = torch.tensor([row["probes"][k]["pos"] - 1 for k in order])
        cands = torch.tensor([row["probes"][k]["cands"] for k in order], device="cuda")
        store = {"pos": at.numpy() + 1, "order": np.array(order)}
        spent = {}

        def record(name, model, chunk):
            nonlocal cands
            begin = time.time()
            logits = read(model, ids, at, chunk)
            if name == "bf16" and cli.top:
                cands = torch.cat([cands, logits.topk(cli.top, dim=-1).indices], 1)
            logp = torch.log_softmax(logits, dim=-1)
            store[f"logp_{name}"] = logp.gather(1, cands).cpu().numpy().astype(np.float32)
            store[f"samp_{name}"] = sampled(logits, settings).gather(1, cands).cpu().numpy().astype(np.float32)
            store[f"ent_{name}"] = -(logp.exp() * logp).sum(-1).cpu().numpy().astype(np.float32)
            best = logp.max(-1)
            store[f"top_{name}"], store[f"topp_{name}"] = best.indices.cpu().numpy().astype(np.int32), best.values.exp().cpu().numpy().astype(np.float32)
            spent[name] = round(time.time() - begin, 2)

        record("bf16", reference, cli.chunk)
        if cli.repeat:
            record("bf16_c256", reference, 256)
        for name in cli.passes:
            p = table[name.split("@")[0]]            # name@4096: the same pass with another chunk size
            hooks.set_policy(float_layers=() if p.get("v", True) else layers)
            a = p.get("a", True)
            hooks.a_float = set() if a is True else set(ALL) if a is False else set(a)
            dar_runtime._STATE["k_float"] = not p.get("k", True)
            hooks.mx_cache, hooks.slow = {}, p.get("slow", False)
            hooks.verify, hooks.worst = p.get("verify", False), 0.0
            record(name, net, int(name.split("@")[1]) if "@" in name else p.get("chunk", cli.chunk))
            if hooks.verify:
                print(f"[rm_measure] {row['id']} attention against the reference code, largest relative difference {hooks.worst:.2e}", flush=True)
        store["cands"] = cands.cpu().numpy().astype(np.int32)
        temporary = out / f".{row['id']}.tmp.npz"
        np.savez_compressed(temporary, **store)
        os.replace(temporary, target)
        tokens, longest = tokens + len(row["ids"]), max(longest, time.time() - row_started)
        if count < 3 or count % 10 == 0:
            print(f"[rm_measure] {count + 1}/{len(rows)} {row['id']} {len(row['ids'])} tokens {spent} total {(time.time() - started) / 60:.1f} min", flush=True)
    (out / f"DONE.{cli.weights}.{cli.shard[0]}-{cli.shard[1]}").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
