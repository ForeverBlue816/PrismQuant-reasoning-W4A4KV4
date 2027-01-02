#!/usr/bin/env python3
"""What does each quantization path change on the same text? Teacher forced on held-out BF16 trajectories:
gq_probe.py --model m2 --tag c0 --weights w4 --passes c0 w4only c0fit --rows data/gq/m2_kl16.jsonl --out runs/gq/probe/m2_c0_w4

For every position after the prompt, at temperature 1 and under the sampler of the generations:
  copy    probability of the token that followed the last earlier occurrence of the 4 (8) tokens just written
  doubt   mass on words that begin a doubt or another attempt, where a paragraph begins
  break   mass on tokens that end a paragraph;  own: probability of the token BF16 wrote;  entropy
One npz per sequence with the arrays <measure>_<pass>, and the reference pass bf16."""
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
import gq_core  # noqa: E402
import gq_measure  # noqa: E402,F401  (adds the fitted passes to the tables of rm_measure)
import r2_measure as r2  # noqa: E402
import rm_measure as rm  # noqa: E402
import rq_common as rq  # noqa: E402

DOUBT = ("Wait", "But", "Hmm", "Alternatively", "However", "Hold", "Maybe", "Actually", "No", "Another", "Perhaps", "Oh", "Let")


def copy_targets(ids, size):
    """Token after the last earlier occurrence of the `size` tokens before each position, and its distance; -1 if none."""
    last, target, distance = {}, np.full(len(ids), -1), np.zeros(len(ids), int)
    for t in range(size, len(ids)):
        g = tuple(ids[t - size:t])
        if g in last:
            target[t], distance[t] = ids[last[g]], t - last[g]
        last[g] = t
    return target, distance


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", required=True)
    cli.add_argument("--tag", default="c0")
    cli.add_argument("--weights", default="w4", choices=["w4", "wf"])
    cli.add_argument("--passes", nargs="+", required=True)
    cli.add_argument("--rows", required=True)
    cli.add_argument("--minutes", type=float, default=1e9)
    cli.add_argument("--out", required=True)
    cli = cli.parse_args()
    out = EXP / cli.out
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(rq.snapshot_path(rq.MODELS[cli.model]["id"]))
    reference = r2.load_reference(argparse.Namespace(model=cli.model), "default")
    net, hooks, info = dar_runtime.load(cli.model, cli.tag, float_weights=False, wrap=gq_core.wrap(rm.tail_attention))
    if cli.weights == "wf":
        info["linear_weights_replaced"] = rm.float_weights(net, cli.model, cli.tag)
    size = net.config.vocab_size
    words = [tok.decode([k]) for k in range(min(size, len(tok)))]
    doubt = torch.tensor([k for k, w in enumerate(words) if w.strip() in DOUBT], device="cuda")
    ends = np.array([w.endswith("\n\n") for w in words])
    breaks = torch.tensor(np.nonzero(ends)[0], device="cuda")
    (out / "meta.json").write_text(json.dumps({"command": " ".join(sys.argv), "doubt_tokens": len(doubt), "break_tokens": len(breaks), "quantized": info, **rq.environment_record()}, indent=1, default=str))
    table, layers, longest = rm.W4 if cli.weights == "w4" else rm.WF, list(range(len(net.model.layers))), 0
    for row in map(json.loads, open(EXP / cli.rows)):
        target = out / f"{row['id']}.npz"
        if target.exists():
            continue
        begin = time.time()
        if begin - BORN + 1.15 * longest > 60 * cli.minutes:
            print("[gq_probe] time budget used", flush=True)
            return
        ids, first = np.array(row["ids"]), row["first"]
        c4, d4 = copy_targets(row["ids"], 4)
        c8, d8 = copy_targets(row["ids"], 8)
        starts = np.zeros(len(ids), bool)
        starts[1:] = ends[ids[:-1]]
        store = {"position": np.arange(first, len(ids)), "wrote": ids[first:], "copy4": c4[first:], "copy8": c8[first:], "distance4": d4[first:], "distance8": d8[first:], "starts": starts[first:]}
        tensor = torch.tensor(ids)

        def record(name, model):
            step, parts = r2.Stepper(model), []
            for a in range(0, len(ids) - 1, 1024):
                hidden = step(tensor[a:min(a + 1024, len(ids) - 1)].unsqueeze(0), a)
                pos = np.arange(a + 1, a + 1 + hidden.shape[0])                       # the token each state predicts
                use = torch.tensor(np.nonzero(pos >= first)[0], device="cuda")
                if not len(use):
                    continue
                for few in use.split(256):                                             # the sort of a whole chunk needs 5 GB
                    logits = model.lm_head(hidden[few.to(hidden.device)]).float().cuda()
                    p, s = torch.softmax(logits, -1), rm.sampled(logits, rq.MODELS[cli.model]["sampling"])
                    at = pos[few.cpu().numpy()]
                    part = {}
                    for label, dist in (("", p), ("sampler_", s)):
                        for key, want in (("copy4", c4), ("copy8", c8), ("own", ids)):
                            w = torch.tensor(np.maximum(want[at], 0), device="cuda").unsqueeze(1)
                            part[label + key] = dist.gather(1, w).squeeze(1)
                        part[label + "doubt"], part[label + "break"] = dist[:, doubt].sum(1), dist[:, breaks].sum(1)
                    part["entropy"] = -(p * torch.log(p.clamp_min(1e-30))).sum(1)
                    parts.append({k: v.float().cpu().numpy() for k, v in part.items()})
            for k in parts[0]:
                store[f"{k}_{name}"] = np.concatenate([q[k] for q in parts]).astype(np.float32)

        record("bf16", reference)
        for name in cli.passes:
            p = table[name]
            hooks.set_policy(float_layers=() if p.get("v", True) else layers)
            a = p.get("a", True)
            hooks.a_float = set() if a is True else set(rm.ALL) if a is False else set(a)
            dar_runtime._STATE["k_float"] = not p.get("k", True)
            hooks.mx_cache, hooks.slow, hooks.verify = {}, False, False
            record(name, net)
        tmp = out / f".{row['id']}.tmp.npz"
        np.savez_compressed(tmp, **store)
        os.replace(tmp, target)
        longest = max(longest, time.time() - begin)
        print(f"[gq_probe] {row['id']} {time.time() - begin:.0f}s", flush=True)
    (out / "DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
